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
    """支持全元素层广播行掩码的 2D-View LoRA（覆盖 node_embedding / sym_3d / skip_tp）"""
    def __init__(self, orig_shape, rank=8, alpha=16.0, row_mask=None, is_shared=True,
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

        self.rows = rows
        self.cols = cols
        self.lora_A = nn.Parameter(torch.empty((rank, cols), device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros((rows, rank), device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=np.sqrt(5))

        if row_mask is not None:
            assert row_mask.shape == (rows, 1), f"row_mask 形状 {row_mask.shape} 与 rows={rows} 不匹配"
            self.register_buffer("elem_mask", row_mask.to(device=device, dtype=dtype))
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
    """与原 train_lora.py 完全一致的 3D Tucker-LoRA"""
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


def build_2d_row_mask(elem_mask, kind, param_shape, num_elements):
    """为 2D 展平后的三类元素专属张量构造严格等价的零泄漏广播行掩码"""
    if elem_mask is None:
        return None
    if kind == "node_emb":
        # (89, 128) -> rows=89
        return elem_mask.clone()
    if kind == "sym_3d":
        # 原张量 (89, d1, d2) -> 2D 行索引 r = z * d1 + k
        d0, d1, _ = param_shape
        assert d0 == num_elements
        return elem_mask.view(num_elements, 1, 1).expand(num_elements, d1, 1).reshape(num_elements * d1, 1)
    if kind == "skip_tp":
        # e3nn 真实布局 (128, 89, 128) 展平为 (128*89, 128) -> 2D 行索引 r = c1 * 89 + z
        return elem_mask.view(1, num_elements, 1).expand(128, num_elements, 1).reshape(128 * num_elements, 1)
    return None


def inject_lora_fair(model, mode="2d_masked", rank=16, elem_rank=2, tucker_ranks=(8, 32, 32),
                     alpha=32.0, elem_alpha=None, shared_alpha=32.0, elem_mask=None,
                     freeze_shared=False, device="cuda", dtype=torch.float32):
    """严格单变量注入：2d_masked 与 3d_tucker 在共享层、node_embedding、readout 上完全一致"""
    for param in model.parameters():
        param.requires_grad = False

    num_elements = len(model.atomic_numbers)
    r_elem, r_c1, r_c2 = tucker_ranks
    eff_shared_alpha = shared_alpha if shared_alpha is not None else alpha
    eff_elem_alpha = elem_alpha if elem_alpha is not None else float(2 * elem_rank)

    lora_pairs = []
    elem_3d_count = 0
    masked_count = 0
    shared_count = 0
    layer_manifest = []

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

            if mode == "3d_tucker" and (is_sym_3d or is_skip_tp):
                if is_sym_3d:
                    tensor_shape_3d = tuple(param.shape)
                    elem_axis = 0
                    layer_ranks = (r_elem, r_c1, r_c2)
                else:
                    tensor_shape_3d = (128, num_elements, 128)
                    elem_axis = 1
                    layer_ranks = (r_c1, r_elem, r_c2)
                lora_p = TuckerLoRAParametrization(
                    param.shape, tensor_shape_3d, ranks=layer_ranks, elem_axis=elem_axis,
                    alpha=alpha, elem_mask=elem_mask, is_shared=False, device=device, dtype=dtype
                )
                elem_3d_count += 1
                kind_tag = f"tucker_{'sym3d' if is_sym_3d else 'skiptp'}"
            elif mode == "2d_masked" and (is_sym_3d or is_skip_tp):
                kind = "sym_3d" if is_sym_3d else "skip_tp"
                rmask = build_2d_row_mask(elem_mask, kind, param.shape, num_elements)
                lora_p = LoRAParametrization(
                    param.shape, rank=elem_rank, alpha=eff_elem_alpha,
                    row_mask=rmask, is_shared=False, device=device, dtype=dtype
                )
                elem_3d_count += 1
                kind_tag = f"masked2d_{kind}_r{elem_rank}"
            else:
                # node_embedding 与 12 个共享层在 2d_masked 与 3d_tucker 下 100% 相同
                rmask = build_2d_row_mask(elem_mask, "node_emb", param.shape, num_elements) if is_node_emb else None
                lora_p = LoRAParametrization(
                    param.shape, rank=rank, alpha=eff_shared_alpha,
                    row_mask=rmask, is_shared=(not is_elem_layer), device=device, dtype=dtype
                )
                kind_tag = "node_emb_2d" if is_node_emb else "shared_2d"

            if elem_mask is not None and is_elem_layer:
                assert lora_p.elem_mask is not None, f"元素层 {name}.{attr_name} 掩码未生效！"
            if lora_p.elem_mask is not None:
                masked_count += 1
            if lora_p.is_shared:
                shared_count += 1

            parametrize.register_parametrization(module, attr_name, lora_p)
            full_name = f"{name}.{attr_name}"
            lora_pairs.append((full_name, lora_p))
            layer_manifest.append({
                "layer": full_name,
                "orig_shape": str(tuple(param.shape)),
                "kind": kind_tag,
                "is_shared": lora_p.is_shared,
                "masked": lora_p.elem_mask is not None,
                "adapter_params": sum(p.numel() for p in lora_p.parameters()),
            })

    if not freeze_shared:
        for name, param in model.named_parameters():
            if "readouts" in name:
                param.requires_grad = True

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    ratio_pct = 100.0 * trainable_params / total_params
    print(f"[Fair注入] mode={mode} | freeze_shared={freeze_shared} | masked_layers={masked_count} | "
          f"elem3d={elem_3d_count}, shared={shared_count}")
    print(f"  shared_rank={rank} (alpha={eff_shared_alpha}) | elem_rank={elem_rank} (alpha={eff_elem_alpha}) | "
          f"tucker_ranks={tucker_ranks} (alpha={alpha})")
    print(f"  注入后总参数={total_params:,} | 可训练={trainable_params:,} ({ratio_pct:.2f}%)")
    return lora_pairs, total_params, trainable_params, ratio_pct, layer_manifest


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
    return DataLoader(data_list, batch_size=batch_size, shuffle=shuffle), sorted(active_z)


@torch.no_grad()
def align_atomic_energy_offset(model, loader, device, active_z=None, model_z=None):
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
        print(f"已仅对目标元素 {active_z} 写入 E0 偏置 ({shift_per_atom:+.4f} eV/atom)")
    else:
        model.atomic_energies_fn.atomic_energies += shift_per_atom
        print(f"已对全部 89 元素写入 E0 偏置 ({shift_per_atom:+.4f} eV/atom)")


def evaluate_val_predictions(model, val_loader, device):
    model.eval()
    e_preds, f_preds, e_refs, f_refs = [], [], [], []
    for batch in val_loader:
        batch = batch.to(device)
        out = model(batch.to_dict(), training=False, compute_force=True)
        e_preds.append(out["energy"].detach().cpu().numpy())
        f_preds.append(out["forces"].detach().cpu().numpy())
        e_refs.append(batch.energy.detach().cpu().numpy())
        f_refs.append(batch.forces.detach().cpu().numpy())
    e_p = np.concatenate(e_preds)
    f_p = np.concatenate(f_preds)
    e_r = np.concatenate(e_refs)
    f_r = np.concatenate(f_refs)
    e_mae = float(np.mean(np.abs(e_p - e_r)) * 1000.0)
    f_mae = float(np.mean(np.abs(f_p - f_r)) * 1000.0)
    return e_mae, f_mae, e_p, f_p


def compute_group_grad_norm(params):
    sq = 0.0
    for p in params:
        if p.grad is not None:
            sq += float(torch.sum(p.grad.detach() ** 2).item())
    return float(np.sqrt(sq))


def merge_and_verify_exact(model, save_path, val_loader, device):
    """精确合并并执行逐构型/逐力分量最大绝对误差校验（非仅均值 MAE）"""
    pre_e_mae, pre_f_mae, pre_e, pre_f = evaluate_val_predictions(model, val_loader, device)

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

    reloaded = torch.load(save_path, map_location=device, weights_only=False)
    post_e_mae, post_f_mae, post_e, post_f = evaluate_val_predictions(reloaded, val_loader, device)
    max_de = float(np.max(np.abs(post_e - pre_e)) * 1000.0)
    max_df = float(np.max(np.abs(post_f - pre_f)) * 1000.0)
    print(
        f"[逐项无损合并检验] Val F_MAE: {pre_f_mae:.3f} -> {post_f_mae:.3f} meV/Å | "
        f"逐帧最大 |ΔE| = {max_de:.3e} meV | 逐分量最大 |ΔF| = {max_df:.3e} meV/Å"
    )
    return max_de, max_df


def main():
    parser = argparse.ArgumentParser(description="严格公平对照与真实梯度流向监测训练脚本")
    parser.add_argument("--train_file", type=str, required=True)
    parser.add_argument("--val_file", type=str, required=True)
    parser.add_argument("--save_path", type=str, required=True)
    parser.add_argument("--mode", type=str, default="2d_masked", choices=["2d_masked", "3d_tucker"])
    parser.add_argument("--rank", type=int, default=16, help="共享层与 node_embedding 秩")
    parser.add_argument("--elem_rank", type=int, default=2, help="2d_masked 元素3D层秩")
    parser.add_argument("--tucker_ranks", type=str, default="8,32,32")
    parser.add_argument("--mask_elements", action="store_true")
    parser.add_argument("--freeze_shared", action="store_true")
    parser.add_argument("--alpha", type=float, default=32.0)
    parser.add_argument("--elem_alpha", type=float, default=None, help="2d_masked 元素层 alpha (默认 2*elem_rank)")
    parser.add_argument("--shared_alpha", type=float, default=32.0)
    parser.add_argument("--shared_reg", type=float, default=5e-4)
    parser.add_argument("--elem_reg", type=float, default=0.0, help="元素专属层弱弹性锚定系数 (默认 0.0)")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    tucker_ranks = tuple(int(x.strip()) for x in args.tucker_ranks.split(","))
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

    align_atomic_energy_offset(
        model, train_loader, device,
        active_z=active_z if args.mask_elements else None,
        model_z=model_z if args.mask_elements else None,
    )

    lora_pairs, total_params, trainable_params, ratio_pct, layer_manifest = inject_lora_fair(
        model, mode=args.mode, rank=args.rank, elem_rank=args.elem_rank, tucker_ranks=tucker_ranks,
        alpha=args.alpha, elem_alpha=args.elem_alpha, shared_alpha=args.shared_alpha,
        elem_mask=elem_mask, freeze_shared=args.freeze_shared, device=device,
    )
    print(f"  [正则配置] shared_reg={args.shared_reg:.2e} | elem_reg={args.elem_reg:.2e}")

    elem_lora_modules = [m for _, m in lora_pairs if not m.is_shared]
    shared_lora_modules = [m for _, m in lora_pairs if m.is_shared]
    readout_anchors = [
        (p, p.detach().clone()) for n, p in model.named_parameters()
        if ("readouts" in n and p.requires_grad)
    ]

    elem_params = [p for m in elem_lora_modules for p in m.parameters() if p.requires_grad]
    shared_params = (
        [p for m in shared_lora_modules for p in m.parameters() if p.requires_grad]
        + [p for p, _ in readout_anchors]
    )

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-4)

    best_val_f = float("inf")
    best_epoch = 0
    best_state = None
    history_rows = []
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        sum_total, sum_e, sum_f = 0.0, 0.0, 0.0
        g_elem_list, g_shared_list = [], []
        task_g_elem, task_g_shared = "", ""
        n_batches = len(train_loader)

        for b_idx, batch in enumerate(train_loader):
            batch = batch.to(device)
            optimizer.zero_grad()

            out = model(batch.to_dict(), training=True, compute_force=True)
            loss_e = torch.mean((out["energy"] - batch.energy) ** 2)
            loss_f = torch.mean((out["forces"] - batch.forces) ** 2)
            loss_task = 1.0 * loss_e + 100.0 * loss_f

            # 每 10 轮的首 batch 单独测一次“纯任务损失梯度”流向 elem vs. shared
            if b_idx == 0 and (epoch == 1 or epoch % 10 == 0 or epoch == args.epochs):
                loss_task.backward(retain_graph=True)
                task_g_elem = f"{compute_group_grad_norm(elem_params):.6f}"
                task_g_shared = f"{compute_group_grad_norm(shared_params):.6f}"
                optimizer.zero_grad()

            loss = loss_task
            if args.shared_reg > 0.0:
                shared_l2 = torch.tensor(0.0, device=device)
                if shared_lora_modules:
                    shared_l2 = shared_l2 + sum(m.delta_w_l2() for m in shared_lora_modules)
                if readout_anchors:
                    shared_l2 = shared_l2 + sum(torch.sum((p - p0) ** 2) for p, p0 in readout_anchors)
                loss = loss + args.shared_reg * shared_l2

            if args.elem_reg > 0.0 and elem_lora_modules:
                elem_l2 = sum(m.delta_w_l2() for m in elem_lora_modules)
                loss = loss + args.elem_reg * elem_l2

            loss.backward()
            g_elem_list.append(compute_group_grad_norm(elem_params))
            g_shared_list.append(compute_group_grad_norm(shared_params))
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], max_norm=10.0)
            optimizer.step()

            sum_total += loss.item()
            sum_e += loss_e.item()
            sum_f += loss_f.item()

        cur_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        with torch.no_grad():
            el_l2 = float(sum(m.delta_w_l2() for m in elem_lora_modules).item()) if elem_lora_modules else 0.0
            sh_l2 = 0.0
            if shared_lora_modules:
                sh_l2 += float(sum(m.delta_w_l2() for m in shared_lora_modules).item())
            if readout_anchors:
                sh_l2 += float(sum(torch.sum((p - p0) ** 2) for p, p0 in readout_anchors).item())

        val_e_str, val_f_str = "", ""
        if epoch % 5 == 0 or epoch == 1 or epoch == args.epochs:
            val_e, val_f, _, _ = evaluate_val_predictions(model, val_loader, device)
            val_e_str, val_f_str = f"{val_e:.3f}", f"{val_f:.3f}"
            if val_f < best_val_f:
                best_val_f = val_f
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
            if epoch % 20 == 0 or epoch == 1 or epoch == args.epochs:
                print(
                    f"Epoch {epoch:3d}/{args.epochs} | Val F: {val_f:.2f} | "
                    f"Elem_L2: {el_l2:.2f} | Shared_L2: {sh_l2:.3f} | "
                    f"Grad(elem/shared): {np.mean(g_elem_list):.2f}/{np.mean(g_shared_list):.2f}"
                )

        history_rows.append({
            "epoch": epoch, "lr": f"{cur_lr:.6e}",
            "train_loss_total": f"{sum_total / n_batches:.6f}",
            "elem_dw_l2": f"{el_l2:.6f}", "shared_dw_l2": f"{sh_l2:.6f}",
            "total_grad_elem": f"{np.mean(g_elem_list):.6f}",
            "total_grad_shared": f"{np.mean(g_shared_list):.6f}",
            "task_grad_elem": task_g_elem, "task_grad_shared": task_g_shared,
            "val_e_mae_meV": val_e_str, "val_f_mae_meV_A": val_f_str,
        })

    elapsed = time.time() - t0
    peak_vram_gb = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if torch.cuda.is_available() else 0.0
    if best_state is not None:
        model.load_state_dict(best_state)

    # 防覆盖日志命名（含父目录名）
    rel_tag = os.path.splitext(args.save_path.replace("\\", "/"))[0].replace("models/", "").replace("/", "__")
    os.makedirs("logs/fair_audit", exist_ok=True)
    hist_path = f"logs/fair_audit/{rel_tag}_history.csv"
    with open(hist_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(history_rows[0].keys()))
        w.writeheader()
        w.writerows(history_rows)

    man_path = f"logs/fair_audit/{rel_tag}_layers.json"
    with open(man_path, "w", encoding="utf-8") as f:
        json.dump(layer_manifest, f, indent=2, ensure_ascii=False)

    max_de, max_df = merge_and_verify_exact(model, args.save_path, val_loader, device)
    print(f"完成! 耗时 {elapsed:.1f}s | 峰值显存 {peak_vram_gb:.3f} GiB | Best Val F={best_val_f:.2f} (Ep {best_epoch})")


if __name__ == "__main__":
    main()