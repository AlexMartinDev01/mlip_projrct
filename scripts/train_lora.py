import os
import csv
import json
import time
import copy
import argparse
from datetime import datetime
import numpy as np
import torch
import torch.nn as nn
import torch.nn.utils.parametrize as parametrize
from ase.io import read
from mace.calculators import mace_mp, MACECalculator
from mace.data import AtomicData, config_from_atoms
from mace.data.utils import KeySpecification
from mace.tools import AtomicNumberTable
from mace.tools.torch_geometric import DataLoader


class LoRAParametrization(nn.Module):
    """通用等变 2D-View LoRA：支持对行维度施加元素掩码（用于 node_embedding: 89 × 128）"""
    def __init__(self, orig_shape, rank=8, alpha=16.0, elem_mask=None, is_shared=True,
                 device="cuda", dtype=torch.float32):
        super().__init__()
        self.orig_shape = tuple(orig_shape)
        self.rank = rank
        self.scaling = alpha / rank
        self.is_shared = is_shared

        if len(orig_shape) == 2:
            rows, cols = orig_shape
        elif len(orig_shape) == 3:
            rows, cols = orig_shape[0] * orig_shape[1], orig_shape[2]
        else:
            total = orig_shape[0]
            cols = 128 if total % 128 == 0 else int(np.sqrt(total))
            rows = total // cols

        self.lora_A = nn.Parameter(torch.empty((rank, cols), device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros((rows, rank), device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=np.sqrt(5))

        if elem_mask is not None and elem_mask.shape[0] == rows:
            self.register_buffer("elem_mask", elem_mask.to(device=device, dtype=dtype))
        else:
            self.elem_mask = None

    def _compute_delta(self):
        b = self.lora_B * self.elem_mask if self.elem_mask is not None else self.lora_B
        return (b @ self.lora_A) * self.scaling

    def forward(self, W_0):
        return W_0 + self._compute_delta().reshape(self.orig_shape)

    def delta_w_l2(self):
        return torch.sum(self._compute_delta() ** 2)


class TuckerLoRAParametrization(nn.Module):
    """非对称 3D Tucker-LoRA：显式指定真实元素轴 elem_axis (weights_max=0, skip_tp=1)"""
    def __init__(self, orig_shape, tensor_shape_3d, ranks=(8, 32, 32), elem_axis=0, alpha=32.0,
                 elem_mask=None, is_shared=False, device="cuda", dtype=torch.float32):
        super().__init__()
        self.orig_shape = tuple(orig_shape)
        self.elem_axis = elem_axis
        self.is_shared = is_shared
        d1, d2, d3 = tensor_shape_3d
        r1, r2, r3 = min(ranks[0], d1), min(ranks[1], d2), min(ranks[2], d3)
        self.scaling = alpha / max(r1, r2, r3)

        self.U1 = nn.Parameter(torch.empty((d1, r1), device=device, dtype=dtype))
        self.U2 = nn.Parameter(torch.empty((d2, r2), device=device, dtype=dtype))
        self.U3 = nn.Parameter(torch.empty((d3, r3), device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.U1, a=np.sqrt(5))
        nn.init.kaiming_uniform_(self.U2, a=np.sqrt(5))
        nn.init.kaiming_uniform_(self.U3, a=np.sqrt(5))

        # 核心张量 G 初始化为 0，确保第 0 步 ΔW = 0，无损继承预训练起点
        self.core = nn.Parameter(torch.zeros((r1, r2, r3), device=device, dtype=dtype))

        expected_dim = tensor_shape_3d[elem_axis]
        if elem_mask is not None and elem_mask.shape[0] == expected_dim:
            self.register_buffer("elem_mask", elem_mask.to(device=device, dtype=dtype))
        else:
            self.elem_mask = None

    def _compute_delta(self):
        u1, u2, u3 = self.U1, self.U2, self.U3
        if self.elem_mask is not None:
            if self.elem_axis == 0:
                u1 = u1 * self.elem_mask
            elif self.elem_axis == 1:
                u2 = u2 * self.elem_mask
            elif self.elem_axis == 2:
                u3 = u3 * self.elem_mask
        delta_3d = torch.einsum("abc,ia,jb,kc->ijk", self.core, u1, u2, u3)
        return delta_3d * self.scaling

    def forward(self, W_0):
        return W_0 + self._compute_delta().reshape(self.orig_shape)

    def delta_w_l2(self):
        return torch.sum(self._compute_delta() ** 2)


def inject_lora(model, mode="2d", rank=8, tucker_ranks=(8, 32, 32), alpha=16.0,
                shared_alpha=None, elem_mask=None, freeze_shared=False,
                device="cuda", dtype=torch.float32):
    """冻结原模型权重，注入 2D EqLoRA 或 3D Tucker-LoRA；支持元素掩码与共享层冻结/锚定"""
    for param in model.parameters():
        param.requires_grad = False

    num_elements = len(model.atomic_numbers)  # MACE-MP-0 为 89
    r_elem, r_c1, r_c2 = tucker_ranks
    lora_pairs = []
    tucker_count = 0
    masked_count = 0
    shared_count = 0

    for name, module in list(model.named_modules()):
        if "readouts" in name or isinstance(module, nn.ParameterList):
            continue

        for attr_name, param in list(module.named_parameters(recurse=False)):
            if param.numel() < 1024:
                continue
            if param.ndim == 2 and min(param.shape) < rank:
                continue
            if param.ndim == 1 and param.numel() % 128 != 0:
                continue
            if param.ndim > 3:
                continue

            is_node_emb = ("node_embedding" in name and param.ndim == 1 and param.numel() == num_elements * 128)
            is_skip_tp = ("skip_tp" in name and param.ndim == 1 and param.numel() == 128 * num_elements * 128)
            is_sym_3d = (param.ndim == 3 and param.shape[0] == num_elements)
            is_elem_layer = (is_node_emb or is_skip_tp or is_sym_3d)

            if freeze_shared and not is_elem_layer:
                continue

            use_tucker = False
            tensor_shape_3d = None
            elem_axis = 0
            layer_ranks = (r_elem, r_c1, r_c2)

            if mode == "3d_tucker":
                if is_sym_3d:
                    # weights_max: (89, 23, 128)，元素轴在第 0 维
                    use_tucker = True
                    tensor_shape_3d = tuple(param.shape)
                    elem_axis = 0
                    layer_ranks = (r_elem, r_c1, r_c2)
                elif is_skip_tp:
                    # e3nn 底层真实排布为 (128, 89, 128)，元素轴在第 1 维
                    use_tucker = True
                    tensor_shape_3d = (128, num_elements, 128)
                    elem_axis = 1
                    layer_ranks = (r_c1, r_elem, r_c2)

            if use_tucker:
                lora_p = TuckerLoRAParametrization(
                    param.shape, tensor_shape_3d, ranks=layer_ranks, elem_axis=elem_axis,
                    alpha=alpha, elem_mask=elem_mask, is_shared=False, device=device, dtype=dtype
                )
                tucker_count += 1
                if lora_p.elem_mask is not None:
                    masked_count += 1
            else:
                layer_mask = elem_mask if (is_node_emb and elem_mask is not None) else None
                eff_alpha = shared_alpha if shared_alpha is not None else alpha
                lora_p = LoRAParametrization(
                    param.shape, rank=rank, alpha=eff_alpha,
                    elem_mask=layer_mask, is_shared=(not is_elem_layer),
                    device=device, dtype=dtype
                )
                if lora_p.elem_mask is not None:
                    masked_count += 1
                if lora_p.is_shared:
                    shared_count += 1

            parametrize.register_parametrization(module, attr_name, lora_p)
            lora_pairs.append((f"{name}.{attr_name}", lora_p))

    if not freeze_shared:
        for name, param in model.named_parameters():
            if "readouts" in name:
                param.requires_grad = True

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    ratio_pct = 100.0 * trainable_params / total_params
    mask_status = (
        f"开启 (激活 {int(elem_mask.sum().item())}/{num_elements} 元素，保护 {masked_count} 个元素专属层)"
        if elem_mask is not None else "关闭"
    )
    print(f"等变 LoRA 注入完成！模式={mode} | freeze_shared={freeze_shared} | 元素掩码={mask_status}")
    print(f"共注入 {len(lora_pairs)} 个张量 (3D Tucker={tucker_count}, 共享 2D={shared_count}) | "
          f"2D rank={rank} (alpha={shared_alpha if shared_alpha is not None else alpha}) | "
          f"3D tucker_ranks(elem,c1,c2)={tucker_ranks} (alpha={alpha})")
    print(f"总参数量: {total_params:,} | 可训练参数量: {trainable_params:,} ({ratio_pct:.2f}%)")
    return lora_pairs, total_params, trainable_params, ratio_pct


def merge_and_save(model, save_path, val_file, expected_val_f):
    """手动精确合并全部 LoRA/Tucker 权重并卸载外壳，保存后立刻用 MACECalculator 自检"""
    with torch.no_grad():
        for _, module in list(model.named_modules()):
            if hasattr(module, "parametrizations"):
                for attr_name in list(module.parametrizations.keys()):
                    merged_w = getattr(module, attr_name).detach().clone()
                    parametrize.remove_parametrizations(module, attr_name, leave_parametrized=False)
                    setattr(module, attr_name, nn.Parameter(merged_w))

    save_dir = os.path.dirname(save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    torch.save(model, save_path)
    print(f"已手动合并权重并保存标准模型 -> {save_path}")

    with torch.enable_grad():
        calc = MACECalculator(model_paths=save_path, device="cuda", default_dtype="float32")
        frames = read(val_file, index=":")
        errs = [np.abs(calc.get_forces(a) - a.get_forces()) for a in frames]
        loaded_val_f = float(np.mean(errs) * 1000.0)
    print(f"[出厂自检] 训练内存 Val F_MAE: {expected_val_f:.2f} meV/Å | 存盘读回 Val F_MAE: {loaded_val_f:.2f} meV/Å")


def build_dataloader(xyz_path, z_table, r_max, batch_size, shuffle=True):
    key_spec = KeySpecification(
        info_keys={"energy": "REF_energy"},
        arrays_keys={"forces": "REF_forces"},
    )
    frames = read(xyz_path, index=":")
    data_list = []
    active_z = set()
    for atoms in frames:
        active_z.update(int(z) for z in atoms.get_atomic_numbers())
        atoms.info["REF_energy"] = float(atoms.get_potential_energy())
        atoms.arrays["REF_forces"] = np.array(atoms.get_forces(), dtype=np.float64)
        config = config_from_atoms(atoms, key_specification=key_spec)
        data_list.append(AtomicData.from_config(config, z_table=z_table, cutoff=r_max))

    assert torch.abs(data_list[0].forces).max().item() > 1e-4, "力标签全为 0，数据读取失败！"
    return DataLoader(data_list, batch_size=batch_size, shuffle=shuffle), sorted(active_z)


@torch.no_grad()
def align_atomic_energy_offset(model, loader, device, active_z=None, model_z=None):
    """计算单原子能量偏置并写入模型；开启掩码时仅更新目标元素，保护其余 85 种无机元素"""
    per_atom_diffs = []
    for batch in loader:
        batch = batch.to(device)
        out = model(batch.to_dict(), training=False, compute_force=False)
        n_atoms = torch.bincount(batch.batch).float()
        per_atom_diffs.append(((batch.energy - out["energy"]) / n_atoms).cpu().numpy())

    shift_per_atom = float(np.mean(np.concatenate(per_atom_diffs)))
    if active_z is not None and model_z is not None:
        for z in active_z:
            idx = model_z.index(z)
            model.atomic_energies_fn.atomic_energies[..., idx] += shift_per_atom
        print(f"已仅对目标元素 {active_z} 写入单原子能量偏置 ({shift_per_atom:+.4f} eV/atom)，"
              f"其余 {len(model_z) - len(active_z)} 种元素基准原封不动")
    else:
        model.atomic_energies_fn.atomic_energies += shift_per_atom
        print(f"已将单原子能量基准偏置 ({shift_per_atom:+.4f} eV/atom) 写入全部元素")


def evaluate_val(model, val_loader, device):
    model.eval()
    e_errs, f_errs = [], []
    for batch in val_loader:
        batch = batch.to(device)
        out = model(batch.to_dict(), training=False, compute_force=True)
        e_errs.append(torch.abs(out["energy"].detach() - batch.energy).cpu().numpy())
        f_errs.append(torch.abs(out["forces"].detach() - batch.forces).cpu().numpy())

    e_mae = float(np.mean(np.concatenate(e_errs)) * 1000.0)
    f_mae = float(np.mean(np.concatenate(f_errs)) * 1000.0)
    return e_mae, f_mae


def save_history_csv(history_rows, csv_path):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    fieldnames = [
        "epoch", "lr", "train_loss_total", "train_loss_e", "train_loss_f",
        "delta_w_l2", "val_e_mae_meV", "val_f_mae_meV_A"
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history_rows)


def append_summary_csv(summary_row, csv_path="results/train_summary.csv"):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    file_exists = os.path.exists(csv_path)
    fieldnames = list(summary_row.keys())
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(summary_row)


def save_layer_drift_json(lora_pairs, json_path):
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    with torch.no_grad():
        drift_dict = {name: round(float(mod.delta_w_l2().item()), 6) for name, mod in lora_pairs}
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(drift_dict, f, indent=2, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_file", type=str, default="data/3bpa/train_fps_centroid_50.xyz")
    parser.add_argument("--val_file", type=str, default="data/3bpa/val_10.xyz")
    parser.add_argument("--save_path", type=str, required=True)
    parser.add_argument("--mode", type=str, default="2d", choices=["2d", "3d_tucker"])
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--tucker_ranks", type=str, default="8,32,32")
    parser.add_argument("--mask_elements", action="store_true")
    parser.add_argument("--freeze_shared", action="store_true", help="彻底冻结共享公共层与 readouts")
    parser.add_argument("--alpha", type=float, default=16.0)
    parser.add_argument("--shared_alpha", type=float, default=None, help="2D/共享层 LoRA 缩放系数（默认等于 alpha）")
    parser.add_argument("--reg_weight", type=float, default=0.0, help="全局 LoRA L2 正则系数")
    parser.add_argument("--shared_reg", type=float, default=0.0, help="仅作用于共享层与 readouts 的强锚定弹簧系数")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    tucker_ranks = tuple(int(x.strip()) for x in args.tucker_ranks.split(","))
    assert len(tucker_ranks) == 3, "--tucker_ranks 必须包含 3 个整数 (r_elem, r_c1, r_c2)"

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    calc = mace_mp(model="small", device=str(device), default_dtype="float32")
    model = calc.models[0].to(device).float()
    model_z = [int(z) for z in model.atomic_numbers]
    z_table = AtomicNumberTable(model_z)
    r_max = float(model.r_max)

    train_loader, active_z = build_dataloader(args.train_file, z_table, r_max, args.batch_size, shuffle=True)
    val_loader, _ = build_dataloader(args.val_file, z_table, r_max, args.batch_size, shuffle=False)

    elem_mask = None
    if args.mask_elements:
        elem_mask = torch.zeros((len(model_z), 1), device=device, dtype=torch.float32)
        for z in active_z:
            elem_mask[model_z.index(z), 0] = 1.0
        print(f"已构建元素掩码：仅激活原子序数 {active_z}，其余 {len(model_z) - len(active_z)} 种元素严格冻结为 0")

    align_atomic_energy_offset(
        model, train_loader, device,
        active_z=active_z if args.mask_elements else None,
        model_z=model_z if args.mask_elements else None,
    )

    lora_pairs, total_params, trainable_params, ratio_pct = inject_lora(
        model, mode=args.mode, rank=args.rank, tucker_ranks=tucker_ranks,
        alpha=args.alpha, shared_alpha=args.shared_alpha,
        elem_mask=elem_mask, freeze_shared=args.freeze_shared, device=device
    )
    lora_modules = [m for _, m in lora_pairs]

    # 共享层弹簧锚点：仅拉住全元素共享的 2D LoRA 层与 readouts，不限制带掩码的元素专属层
    shared_lora_modules = [m for _, m in lora_pairs if m.is_shared]
    readout_anchors = [
        (p, p.detach().clone())
        for n, p in model.named_parameters()
        if ("readouts" in n and p.requires_grad)
    ]
    if args.shared_reg > 0.0:
        print(f"已启用共享层锚定弹簧：shared_reg={args.shared_reg} "
              f"(约束 {len(shared_lora_modules)} 个共享 LoRA 层 + {len(readout_anchors)} 个 readout 张量)")

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-4)

    best_val_f = float("inf")
    best_epoch = 0
    best_state = None
    history_rows = []
    t0 = time.time()

    print(f"\n开始训练 (mode={args.mode}, mask={args.mask_elements}, freeze_shared={args.freeze_shared}, "
          f"shared_reg={args.shared_reg}, epochs={args.epochs}, seed={args.seed})...")
    for epoch in range(1, args.epochs + 1):
        model.train()
        sum_total, sum_e, sum_f = 0.0, 0.0, 0.0
        n_batches = len(train_loader)

        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()

            out = model(batch.to_dict(), training=True, compute_force=True)
            loss_e = torch.mean((out["energy"] - batch.energy) ** 2)
            loss_f = torch.mean((out["forces"] - batch.forces) ** 2)
            loss = 1.0 * loss_e + 100.0 * loss_f

            if args.reg_weight > 0.0 and lora_modules:
                reg_loss = sum(m.delta_w_l2() for m in lora_modules)
                loss = loss + args.reg_weight * reg_loss

            if args.shared_reg > 0.0:
                shared_l2 = torch.tensor(0.0, device=device)
                if shared_lora_modules:
                    shared_l2 = shared_l2 + sum(m.delta_w_l2() for m in shared_lora_modules)
                if readout_anchors:
                    shared_l2 = shared_l2 + sum(torch.sum((p - p0) ** 2) for p, p0 in readout_anchors)
                loss = loss + args.shared_reg * shared_l2

            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], max_norm=10.0)
            optimizer.step()

            sum_total += loss.item()
            sum_e += loss_e.item()
            sum_f += loss_f.item()

        cur_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        with torch.no_grad():
            dw_l2 = float(sum(m.delta_w_l2() for m in lora_modules).item()) if lora_modules else 0.0
            sh_l2 = 0.0
            if shared_lora_modules:
                sh_l2 += float(sum(m.delta_w_l2() for m in shared_lora_modules).item())
            if readout_anchors:
                sh_l2 += float(sum(torch.sum((p - p0) ** 2) for p, p0 in readout_anchors).item())

        val_e_str, val_f_str = "", ""
        if epoch % 5 == 0 or epoch == 1 or epoch == args.epochs:
            val_e, val_f = evaluate_val(model, val_loader, device)
            val_e_str, val_f_str = f"{val_e:.3f}", f"{val_f:.3f}"

            if val_f < best_val_f:
                best_val_f = val_f
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())

            print(f"Epoch {epoch:3d}/{args.epochs} | Loss: {sum_total/n_batches:.4f} | "
                  f"Val E_MAE: {val_e:.2f} meV | Val F_MAE: {val_f:.2f} meV/Å | "
                  f"DeltaW_L2: {dw_l2:.2f} | Shared_L2: {sh_l2:.3f}")

        history_rows.append({
            "epoch": epoch,
            "lr": f"{cur_lr:.6e}",
            "train_loss_total": f"{sum_total / n_batches:.6f}",
            "train_loss_e": f"{sum_e / n_batches:.6f}",
            "train_loss_f": f"{sum_f / n_batches:.6f}",
            "delta_w_l2": f"{dw_l2:.6f}",
            "val_e_mae_meV": val_e_str,
            "val_f_mae_meV_A": val_f_str,
        })

    elapsed = time.time() - t0
    peak_vram_gb = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if torch.cuda.is_available() else 0.0
    print(f"\n训练完成！耗时: {elapsed:.1f}s | 显存峰值: {peak_vram_gb:.2f} GB | "
          f"最优验证力 MAE: {best_val_f:.2f} meV/Å (Epoch {best_epoch})")

    if best_state is not None:
        model.load_state_dict(best_state)

    with torch.no_grad():
        best_dw_l2 = float(sum(m.delta_w_l2() for m in lora_modules).item()) if lora_modules else 0.0

    model_stem = os.path.splitext(os.path.basename(args.save_path))[0]
    save_history_csv(history_rows, f"logs/{model_stem}_history.csv")
    save_layer_drift_json(lora_pairs, f"logs/{model_stem}_layer_drift.json")
    append_summary_csv({
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "save_path": args.save_path,
        "train_file": args.train_file,
        "rank": args.rank,
        "alpha": args.alpha,
        "reg_weight": args.shared_reg if args.shared_reg > 0.0 else args.reg_weight,
        "lr": args.lr,
        "epochs": args.epochs,
        "seed": args.seed,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "trainable_ratio_pct": round(ratio_pct, 2),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "train_time_sec": round(elapsed, 1),
        "best_epoch": best_epoch,
        "best_val_f_mae_meV_A": round(best_val_f, 3),
        "best_delta_w_l2": round(best_dw_l2, 4),
    })

    merge_and_save(model, args.save_path, args.val_file, best_val_f)


if __name__ == "__main__":
    main()