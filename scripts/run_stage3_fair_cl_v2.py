import os
import gc
import csv
import copy
import json
import time
from datetime import datetime
import numpy as np
import torch
from ase.io import read
from ase.build import bulk
from mace.calculators import mace_mp, MACECalculator
from mace.data import AtomicData, config_from_atoms
from mace.data.utils import KeySpecification
from mace.tools import AtomicNumberTable
from mace.tools.torch_geometric import DataLoader

from train_lora_fair import build_dataloader, align_atomic_energy_offset, evaluate_val_predictions
from eval_p2b_eos_and_oxides import PURE_INORGANIC_SPECS, build_eos_frames, fit_eos_properties
from run_p6b_multiseed_dual_reg import build_perturbed_frames


def eval_eos_metrics(calc, specs, ref_dict=None):
    eos_dict = {}
    da0s, db0s = [], []
    scales = np.linspace(0.95, 1.05, 9)
    for sym, cs, a0 in specs:
        fr = build_eos_frames(sym, cs, a0, scales)
        a_eq, b_gpa, _ = fit_eos_properties(calc, fr)
        eos_dict[sym] = (a_eq, b_gpa)
        if ref_dict is not None and sym in ref_dict and a_eq is not None and b_gpa is not None:
            a_ref, b_ref = ref_dict[sym]
            if a_ref is not None and b_ref is not None:
                da0s.append(abs(a_eq - a_ref) / max(abs(a_ref), 1e-8) * 100.0)
                db0s.append(abs(b_gpa - b_ref) / max(abs(b_ref), 1e-8) * 100.0)
    if ref_dict is None:
        return 0.0, 0.0, eos_dict
    return (float(np.mean(da0s)) if da0s else 999.0), (float(np.mean(db0s)) if db0s else 999.0), eos_dict

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEEDS = (42, 43, 44)
OUT_ROOT = os.path.join("experiments", "cl_fair_v2")
MODEL_DIR = os.path.join(OUT_ROOT, "models")
RES_DIR = os.path.join(OUT_ROOT, "results")

# 与盲评 8 晶体 {Cu, Al, Au, Mo, Si, Ge, NaCl, GaAs} 及重叠测试集 {MgO, CaO, AlN, SiC, TiC, ZrC, BN, ZnO, LiH} 100% 不相交的独立源域代理晶体
DISJOINT_FISHER_PROXY_SPECS = [
    ("Fe",  "bcc",      2.866, None),
    ("Ni",  "fcc",      3.524, None),
    ("Ag",  "fcc",      4.085, None),
    ("W",   "bcc",      3.165, None),
    ("KCl", "rocksalt", 6.293, None),
    ("Mg",  "hcp",      3.209, 5.211),
]

OVERLAP_EVAL_SPECS = [
    ("MgO", "rocksalt",   4.212, None),
    ("CaO", "rocksalt",   4.811, None),
    ("AlN", "wurtzite",   3.112, 4.982),
    ("SiC", "zincblende", 4.350, None),
    ("BN",  "zincblende", 3.615, None),
]


def build_crystal_frames_list(specs, n_frames=8, sigma=0.05, seed=42):
    rng = np.random.default_rng(seed)
    groups = {}
    for sym, crys, a0, c0 in specs:
        if crys in ("wurtzite", "hcp"):
            base = bulk(sym, crys, a=a0, c=c0).repeat((2, 2, 2))
        else:
            base = bulk(sym, crys, a=a0, cubic=True)
            if len(base) < 8:
                base = base.repeat((2, 2, 2))
        fr = []
        for _ in range(n_frames):
            x = base.copy()
            x.positions += rng.normal(0.0, sigma, size=x.positions.shape)
            fr.append(x)
        groups[sym] = fr
    return groups


def compute_isolated_source_fisher(z_table, r_max, n_probes=4, seed=42):
    """
    在完全独立于盲评集的 6 种无机代理晶体 (48 帧) 上，用 Hutchinson Rademacher 探针
    无偏估计源域能量+力输出的对角 Gauss-Newton 矩阵（严格避免原厂权重处的零残差退化）。
    """
    print("\n" + "=" * 88)
    print("[Stage 3B-Diag] 在 6 种独立源域代理晶体 (Fe, Ni, Ag, W, KCl, Mg; 48 帧) 上估计对角 Gauss-Newton Fisher")
    print("=" * 88, flush=True)

    proxy_groups = build_crystal_frames_list(DISJOINT_FISHER_PROXY_SPECS, n_frames=8, sigma=0.05, seed=seed)
    proxy_frames = [a for _, fr in proxy_groups.items() for a in fr]

    c0 = mace_mp(model="small", device=DEVICE, default_dtype="float32")
    for a in proxy_frames:
        a.calc = c0
        e0 = float(a.get_potential_energy())
        f0 = np.array(a.get_forces(), dtype=np.float64)
        a.calc = None
        a.info["REF_energy"] = e0
        a.arrays["REF_forces"] = f0

    ks = KeySpecification(info_keys={"energy": "REF_energy"}, arrays_keys={"forces": "REF_forces"})
    dlist = [AtomicData.from_config(config_from_atoms(a, key_specification=ks), z_table=z_table, cutoff=r_max) for a in proxy_frames]
    src_loader = DataLoader(dlist, batch_size=1, shuffle=False)

    m0 = c0.models[0].to(DEVICE).float()
    for p in m0.parameters():
        p.requires_grad = True
    m0.eval()

    fisher = {n: torch.zeros_like(p, device=DEVICE) for n, p in m0.named_parameters()}
    gen = torch.Generator(device=DEVICE)
    gen.manual_seed(seed)
    total_probes = 0

    for batch in src_loader:
        batch = batch.to(DEVICE)
        for _ in range(n_probes):
            m0.zero_grad()
            out = m0(batch.to_dict(), training=True, compute_force=True)
            e_pred = out["energy"]
            f_pred = out["forces"]
            z_e = torch.randint(0, 2, e_pred.shape, generator=gen, device=DEVICE).float() * 2.0 - 1.0
            z_f = torch.randint(0, 2, f_pred.shape, generator=gen, device=DEVICE).float() * 2.0 - 1.0
            n_comp = float(f_pred.numel())
            probe_scalar = torch.sum(z_e * e_pred) + np.sqrt(100.0 / max(n_comp, 1.0)) * torch.sum(z_f * f_pred)
            probe_scalar.backward()
            for n, p in m0.named_parameters():
                if p.grad is not None:
                    fisher[n] += (p.grad.detach() ** 2)
            total_probes += 1

    raw_vals = []
    for n in fisher:
        fisher[n] /= float(max(total_probes, 1))
        raw_vals.append(fisher[n].detach().cpu().numpy().ravel())
    flat_raw = np.concatenate(raw_vals)
    nonzero_frac = float(np.mean(flat_raw > 0.0))
    zero_frac = float(np.mean(flat_raw == 0.0))
    mean_raw = float(np.mean(flat_raw))

    # 归一化使全局均值为 1.0（未激活元素的行保持 0，不人为赋予虚假 floor，再做上界截断防数值爆炸）
    norm_vals = []
    for n in fisher:
        fisher[n] = torch.clamp(fisher[n] / max(mean_raw, 1e-12), min=0.0, max=1e3).detach()
        norm_vals.append(fisher[n].detach().cpu().numpy().ravel())
    flat_norm = np.concatenate(norm_vals)

    diag = {
        "proxy_crystals": [x[0] for x in DISJOINT_FISHER_PROXY_SPECS],
        "n_proxy_frames": len(proxy_frames),
        "n_hutchinson_probes_per_frame": n_probes,
        "total_probes": total_probes,
        "disjoint_from_eval8_and_overlap": True,
        "raw_stats": {
            "total_params": int(flat_raw.size),
            "zero_fraction": round(zero_frac, 4),
            "nonzero_fraction": round(nonzero_frac, 4),
            "mean": float(f"{mean_raw:.4e}"),
            "p50": float(f"{np.percentile(flat_raw, 50):.4e}"),
            "p90": float(f"{np.percentile(flat_raw, 90):.4e}"),
            "p99": float(f"{np.percentile(flat_raw, 99):.4e}"),
            "max": float(f"{np.max(flat_raw):.4e}"),
        },
        "normalized_stats": {
            "mean": round(float(np.mean(flat_norm)), 4),
            "p50": round(float(np.percentile(flat_norm, 50)), 4),
            "p90": round(float(np.percentile(flat_norm, 90)), 4),
            "p99": round(float(np.percentile(flat_norm, 99)), 4),
            "max": round(float(np.max(flat_norm)), 4),
        },
    }
    with open(os.path.join(RES_DIR, "ewc_fisher_diagnostics.json"), "w", encoding="utf-8") as f:
        json.dump(diag, f, indent=2, ensure_ascii=False)
    print("  [Fisher 前置诊断]:", json.dumps(diag, indent=2), flush=True)
    assert nonzero_frac > 0.05, "Fisher 矩阵几乎全零，发生退化！"

    del m0, c0
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return fisher


def train_cl_model(save_path, lr, lam, seed, train_loader, val_loader, active_z, model_z, fisher_dict=None):
    if os.path.exists(save_path):
        # 仍测一次验证力 MAE 以保证网格记录完整
        m = torch.load(save_path, map_location=DEVICE, weights_only=False).float()
        _, vf, _, _ = evaluate_val_predictions(m, val_loader, DEVICE)
        del m; gc.collect()
        return save_path, vf, -1, 0.0

    torch.manual_seed(seed)
    np.random.seed(seed)
    t0 = time.time()
    calc = mace_mp(model="small", device=DEVICE, default_dtype="float32")
    model = calc.models[0].to(DEVICE).float()
    align_atomic_energy_offset(model, train_loader, DEVICE, active_z=active_z, model_z=model_z)
    w0 = {n: p.detach().clone() for n, p in model.named_parameters()}
    for p in model.parameters():
        p.requires_grad = True

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=200, eta_min=min(1e-5, lr * 0.05))

    best_val_f = float("inf")
    best_ep = 0
    best_state = None
    reg_ratio_ep10 = 0.0

    for epoch in range(1, 201):
        model.train()
        for b_i, batch in enumerate(train_loader):
            batch = batch.to(DEVICE)
            optimizer.zero_grad()
            out = model(batch.to_dict(), training=True, compute_force=True)
            loss_e = torch.mean((out["energy"] - batch.energy) ** 2)
            loss_f = torch.mean((out["forces"] - batch.forces) ** 2)
            loss_task = 1.0 * loss_e + 100.0 * loss_f

            reg = torch.tensor(0.0, device=DEVICE)
            for n, p in model.named_parameters():
                diff_sq = (p - w0[n]) ** 2
                if fisher_dict is not None and n in fisher_dict:
                    reg = reg + torch.sum(fisher_dict[n] * diff_sq)
                else:
                    reg = reg + torch.sum(diff_sq)
            reg_term = lam * reg
            if epoch == 10 and b_i == 0:
                reg_ratio_ep10 = float(reg_term.detach().item() / max(loss_task.detach().item(), 1e-12))

            loss = loss_task + reg_term
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            optimizer.step()

        scheduler.step()
        if epoch == 1 or epoch % 5 == 0 or epoch == 200:
            _, val_f, _, _ = evaluate_val_predictions(model, val_loader, DEVICE)
            if val_f < best_val_f:
                best_val_f = val_f
                best_ep = epoch
                best_state = copy.deepcopy(model.state_dict())

    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save(model, save_path)
    sec = round(time.time() - t0, 1)
    del model, calc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return save_path, round(best_val_f, 3), best_ep, round(reg_ratio_ep10, 4)


def eval_forces_mae(calc, frames, ref_forces=None):
    errs = []
    for i, a in enumerate(frames):
        x = a.copy()
        x.calc = calc
        f_ref = a.get_forces() if ref_forces is None else ref_forces[i]
        errs.append(np.abs(x.get_forces() - f_ref).ravel() * 1000.0)
    return float(np.mean(np.concatenate(errs)))


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(RES_DIR, exist_ok=True)

    c0 = mace_mp(model="small", device=DEVICE, default_dtype="float32")
    m0 = c0.models[0].to(DEVICE).float()
    model_z = [int(z) for z in m0.atomic_numbers]
    z_table = AtomicNumberTable(model_z)
    r_max = float(m0.r_max)
    del m0

    train_loader, active_z = build_dataloader("data/3bpa/train_fps_centroid_50.xyz", z_table, r_max, 4, shuffle=True)
    val_loader, _ = build_dataloader("data/3bpa/val_10.xyz", z_table, r_max, 4, shuffle=False)

    # 1. 先计算并诊断独立源域对角 Gauss-Newton Fisher
    fisher = compute_isolated_source_fisher(z_table, r_max, n_probes=4, seed=42)

    # 2. 验证集调参预算 (seed=42): 给 L2-SP 与 EWC 相同的 lr 候选集 {3e-4, 1e-3, 3e-3} x lam {5e-4, 5e-2}
    print("\n" + "=" * 88)
    print("[Stage 3A/3B] 验证集学习率与正则调参 (seed=42, lr in {3e-4, 1e-3, 3e-3} x lam in {5e-4, 5e-2})")
    print("=" * 88, flush=True)

    grid_rows = []
    selected_configs = []
    for algo, fdict in [("L2SP", None), ("DiagEWC_iso", fisher)]:
        for lam in (5e-4, 5e-2):
            best_lr, best_vf = None, float("inf")
            for lr in (3e-4, 1e-3, 3e-3):
                mp = os.path.join(MODEL_DIR, f"{algo}_lam{lam:.0e}_lr{lr:.0e}_s42.model")
                _, vf, bep, rratio = train_cl_model(mp, lr, lam, 42, train_loader, val_loader, active_z, model_z, fisher_dict=fdict)
                grid_rows.append({
                    "algo": algo, "lambda": lam, "lr": lr, "seed": 42,
                    "best_val_f_meV_A": vf, "best_epoch": bep, "reg_to_task_ratio_ep10": rratio, "model_path": mp,
                })
                print(f"  [Val Grid] {algo:11s} lam={lam:.0e} lr={lr:.0e} | Best Val F={vf:6.2f} meV/A (ep={bep:3d}, reg/task@10={rratio:.4f})", flush=True)
                if vf < best_vf:
                    best_vf = vf
                    best_lr = lr
            selected_configs.append((algo, lam, best_lr, fdict))
            print(f"  --> 选定 {algo} (lam={lam:.0e}) 最优验证学习率: lr={best_lr:.0e} (Val F={best_vf:.2f})", flush=True)

    with open(os.path.join(RES_DIR, "cl_val_grid_s42.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(grid_rows[0].keys()))
        w.writeheader()
        w.writerows(grid_rows)

    # 3. 对选定的 4 组配置补齐 3 种子 (42, 43, 44) 并统一盲评
    print("\n" + "=" * 88)
    print("[Stage 3 评测] 对验证选优配置补齐 3 种子并统一评测 3BPA + 8 不相交晶体/EOS + 5 重叠晶体")
    print("=" * 88, flush=True)

    fr_300 = read("data/3bpa/test_300K.xyz", index=":")
    fr_1200 = read("data/3bpa/test_1200K.xyz", index=":")
    pure_groups = build_perturbed_frames(PURE_INORGANIC_SPECS, n_frames=8, sigma=0.05, seed=42)
    pure_frames = [a for _, fr in pure_groups.items() for a in fr]
    ov_groups = build_crystal_frames_list(OVERLAP_EVAL_SPECS, n_frames=8, sigma=0.05, seed=42)

    ref_pure_f = []
    for a in pure_frames:
        x = a.copy(); x.calc = c0
        ref_pure_f.append(x.get_forces().copy())
    ref_ov_f = {}
    for sym, fr in ov_groups.items():
        ref_ov_f[sym] = []
        for a in fr:
            x = a.copy(); x.calc = c0
            ref_ov_f[sym].append(x.get_forces().copy())
    _, _, ref_eos = eval_eos_metrics(c0, PURE_INORGANIC_SPECS)
    del c0
    gc.collect()

    raw_rows = []
    sum_rows = []
    for algo, lam, best_lr, fdict in selected_configs:
        tag = f"{algo}_lam{lam:.0e}_lr{best_lr:.0e}"
        per_seed = []
        for seed in SEEDS:
            mp = os.path.join(MODEL_DIR, f"{tag}_s{seed}.model")
            mp, vf, bep, _ = train_cl_model(mp, best_lr, lam, seed, train_loader, val_loader, active_z, model_z, fisher_dict=fdict)
            calc = MACECalculator(model_paths=mp, device=DEVICE, default_dtype="float32")
            f300 = eval_forces_mae(calc, fr_300)
            f1200 = eval_forces_mae(calc, fr_1200)
            inorg_f = eval_forces_mae(calc, pure_frames, ref_pure_f)
            da0, db0, _ = eval_eos_metrics(calc, PURE_INORGANIC_SPECS, ref_dict=ref_eos)
            ov_f = {sym: eval_forces_mae(calc, ov_groups[sym], ref_ov_f[sym]) for sym in ov_groups}
            del calc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            rec = {
                "method": tag, "algo": algo, "lambda": lam, "lr": best_lr, "seed": seed,
                "val_f_meV_A": vf,
                "f300_meV_A": round(f300, 2), "f1200_meV_A": round(f1200, 2),
                "inorg8_f_meV_A": round(inorg_f, 2),
                "eos_da0_pct": round(da0, 3), "eos_db0_pct": round(db0, 2),
                "MgO_f_meV_A": round(ov_f["MgO"], 2), "CaO_f_meV_A": round(ov_f["CaO"], 2),
                "AlN_f_meV_A": round(ov_f["AlN"], 2), "SiC_f_meV_A": round(ov_f["SiC"], 2),
                "BN_f_meV_A": round(ov_f["BN"], 2),
            }
            raw_rows.append(rec)
            per_seed.append(rec)
            print(
                f"  [评测] {tag:28s} s={seed} | 300K={f300:.2f} | 1200K={f1200:.2f} | "
                f"Inorg8={inorg_f:.2f} (dB0={db0:.2f}%) | SiC={ov_f['SiC']:.1f} | BN={ov_f['BN']:.1f}",
                flush=True,
            )

        sr = {"method": tag, "algo": algo, "lambda": lam, "lr": best_lr, "n_seeds": 3}
        for k in ("f300_meV_A", "f1200_meV_A", "inorg8_f_meV_A", "eos_da0_pct", "eos_db0_pct", "MgO_f_meV_A", "CaO_f_meV_A", "AlN_f_meV_A", "SiC_f_meV_A", "BN_f_meV_A"):
            vals = [x[k] for x in per_seed]
            sr[f"{k}_mean"] = round(float(np.mean(vals)), 2)
            sr[f"{k}_std"] = round(float(np.std(vals, ddof=1)), 2)
        sum_rows.append(sr)

    with open(os.path.join(RES_DIR, "cl_fair_v2_raw.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
        w.writeheader()
        w.writerows(raw_rows)

    with open(os.path.join(RES_DIR, "cl_fair_v2_summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sum_rows[0].keys()))
        w.writeheader()
        w.writerows(sum_rows)

    print("\n=== Stage 3 公平持续学习基线汇总 (n=3) ===", flush=True)
    for sr in sum_rows:
        print(
            f"  {sr['method']:28s} | 300K={sr['f300_meV_A_mean']:.2f}±{sr['f300_meV_A_std']:.2f} | "
            f"Inorg8={sr['inorg8_f_meV_A_mean']:.2f}±{sr['inorg8_f_meV_A_std']:.2f} (dB0={sr['eos_db0_pct_mean']:.2f}%) | "
            f"SiC={sr['SiC_f_meV_A_mean']:.1f}±{sr['SiC_f_meV_A_std']:.1f} | BN={sr['BN_f_meV_A_mean']:.1f}±{sr['BN_f_meV_A_std']:.1f}",
            flush=True,
        )
    print("\n[Stage 3 完成！已停机等待门禁 G3 验收。]", flush=True)


if __name__ == "__main__":
    main()
