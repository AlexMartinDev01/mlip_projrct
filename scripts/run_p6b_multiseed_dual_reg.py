import os
import gc
import csv
import glob
import subprocess
import sys
import numpy as np
import torch
from ase.build import bulk
from ase.io import read
from mace.calculators import mace_mp, MACECalculator

from eval_p2b_eos_and_oxides import (
    PURE_INORGANIC_SPECS, OVERLAP_CRYSTAL_SPECS,
    build_eos_frames, fit_eos_properties,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_DIR = "models/p6_elem_reg"
OUT_DETAIL_CSV = "results/p6b_multiseed_dual_reg_detail.csv"
OUT_SUMMARY_CSV = "results/p6b_multiseed_dual_reg_summary.csv"

SEEDS = (42, 43, 44)
DUAL_REG_CONFIGS = [
    ("Tucker3D_SReg5e4_EReg5e5", "5e-5"),
    ("Tucker3D_SReg5e4_EReg2e4", "2e-4"),
]


def resolve_path(candidates, glob_pat):
    for p in candidates:
        if os.path.exists(p):
            return p
    hits = sorted(glob.glob(glob_pat, recursive=True))
    if hits:
        return hits[0]
    raise FileNotFoundError(f"找不到数据文件，已尝试: {candidates} 与 {glob_pat}")


def build_perturbed_frames(specs, n_frames=8, sigma=0.05, seed=42):
    rng = np.random.default_rng(seed)
    res = {}
    for item in specs:
        formula, struct, a_init = item[0], item[1], item[2]
        base = bulk(formula, struct, a=a_init, cubic=True)
        frames = []
        for _ in range(n_frames):
            a = base.copy()
            a.positions += rng.normal(0.0, sigma, size=a.positions.shape)
            frames.append(a)
        res[formula] = frames
    return res


def eval_3bpa_force_mae(calc, frames):
    errs = []
    for atoms in frames:
        a = atoms.copy()
        a.calc = calc
        f_pred = a.get_forces()
        f_ref = atoms.get_forces()
        errs.append(np.abs(f_pred - f_ref).ravel())
    return float(np.mean(np.concatenate(errs)) * 1000.0)


def read_audit_metrics(model_path):
    """读取 logs/fair_audit 中最优验证轮次的 Elem_L2 / Shared_L2 与终轮任务梯度比"""
    rel_tag = os.path.splitext(model_path.replace("\\", "/"))[0].replace("models/", "").replace("/", "__")
    hp = f"logs/fair_audit/{rel_tag}_history.csv"
    if not os.path.exists(hp):
        return np.nan, np.nan, np.nan, -1
    with open(hp, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return np.nan, np.nan, np.nan, -1

    val_rows = [r for r in rows if r.get("val_f_mae_meV_A")]
    best_row = min(val_rows, key=lambda r: float(r["val_f_mae_meV_A"])) if val_rows else rows[-1]
    elem_l2 = float(best_row["elem_dw_l2"])
    shared_l2 = float(best_row["shared_dw_l2"])
    best_ep = int(best_row["epoch"])

    grad_rows = [r for r in rows if r.get("task_grad_elem") and r.get("task_grad_shared")]
    if grad_rows:
        g_last = grad_rows[-1]
        grad_ratio = float(g_last["task_grad_elem"]) / max(float(g_last["task_grad_shared"]), 1e-12)
    else:
        grad_ratio = np.nan
    return elem_l2, shared_l2, grad_ratio, best_ep


def run_multiseed_training(train_file, val_file):
    os.makedirs(MODEL_DIR, exist_ok=True)
    for name, ereg in DUAL_REG_CONFIGS:
        for seed in SEEDS:
            save_path = os.path.join(MODEL_DIR, f"{name}_n50_s{seed}.model")
            if os.path.exists(save_path):
                print(f"[跳过已存在] {save_path}")
                continue
            cmd = [
                sys.executable, "train_lora_fair.py",
                "--train_file", train_file,
                "--val_file", val_file,
                "--save_path", save_path,
                "--mode", "3d_tucker",
                "--rank", "16",
                "--tucker_ranks", "8,32,32",
                "--alpha", "32.0",
                "--shared_alpha", "32.0",
                "--mask_elements",
                "--shared_reg", "5e-4",
                "--elem_reg", ereg,
                "--epochs", "200",
                "--batch_size", "4",
                "--lr", "3e-3",
                "--seed", str(seed),
            ]
            print(f"\n>>> 启动训练: {name} (shared_reg=5e-4, elem_reg={ereg}, seed={seed})")
            subprocess.run(cmd, check=True)


def evaluate_multiseed_comparison(test_300_path, test_1200_path):
    print("\n" + "=" * 128)
    print("3 种子统一评测 (seeds 42/43/44): 3BPA (300K/1200K) + 8 晶非磁性漂移 & EOS + 4 交叠晶体 (含 SiC C/Si 拆解)")
    fr_300 = read(test_300_path, index=":")
    fr_1200 = read(test_1200_path, index=":")
    pure_groups = build_perturbed_frames(PURE_INORGANIC_SPECS, n_frames=8, sigma=0.05, seed=42)
    pure_frames = [a for _, fr in pure_groups.items() for a in fr]
    overlap_groups = build_perturbed_frames(OVERLAP_CRYSTAL_SPECS, n_frames=8, sigma=0.05, seed=42)

    scales = np.linspace(0.96, 1.04, 9)
    eos_frames_map = {f: build_eos_frames(f, st, a0, scales) for f, st, a0 in PURE_INORGANIC_SPECS}

    # 计算原厂基准
    c0 = mace_mp(model="small", device=DEVICE, default_dtype="float32")
    ref_pure_e, ref_pure_f = [], []
    for a in pure_frames:
        x = a.copy(); x.calc = c0
        ref_pure_e.append(float(x.get_potential_energy()) / len(x))
        ref_pure_f.append(x.get_forces().copy())
    ref_pure_e = np.array(ref_pure_e)

    ref_overlap_f = {}
    for formula, frames in overlap_groups.items():
        ref_overlap_f[formula] = []
        for a in frames:
            x = a.copy(); x.calc = c0
            ref_overlap_f[formula].append(x.get_forces().copy())

    ref_eos = {formula: fit_eos_properties(c0, frs) for formula, frs in eos_frames_map.items()}

    del c0
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    eval_targets = [
        ("Masked2D_r2_SReg5e4",      [f"models/p5_fair_ablation/Masked2D_r2_SReg5e4_n50_s{s}.model" for s in SEEDS]),
        ("Tucker3D_SReg5e4_EReg0",   [f"models/p1a_multiseed/Tucker3D_SReg5e4_n50_s{s}.model" for s in SEEDS]),
        ("Tucker3D_SReg5e4_EReg5e5", [f"{MODEL_DIR}/Tucker3D_SReg5e4_EReg5e5_n50_s{s}.model" for s in SEEDS]),
        ("Tucker3D_SReg5e4_EReg2e4", [f"{MODEL_DIR}/Tucker3D_SReg5e4_EReg2e4_n50_s{s}.model" for s in SEEDS]),
    ]

    header = (
        f"{'Method (3 seeds)':25s} | {'300K F':>11s} | {'1200K F':>12s} | {'Inorg F':>11s} | "
        f"{'Inorg E':>10s} | {'EOS dB0%':>10s} | {'MgO F':>11s} | {'SiC F (C / Si)':>25s}"
    )
    print("\n" + header)
    print("-" * len(header))

    detail_rows = []
    summary_rows = []

    for method, paths in eval_targets:
        valid = [(s, p) for s, p in zip(SEEDS, paths) if os.path.exists(p)]
        if not valid:
            print(f"[缺失跳过] {method}")
            continue

        m_list = []
        for seed, mp in valid:
            elem_l2, shared_l2, grad_ratio, best_ep = read_audit_metrics(mp)
            calc = MACECalculator(model_paths=mp, device=DEVICE, default_dtype="float32")
            f300 = eval_3bpa_force_mae(calc, fr_300)
            f1200 = eval_3bpa_force_mae(calc, fr_1200)

            pe, pf = [], []
            for idx, a in enumerate(pure_frames):
                x = a.copy(); x.calc = calc
                pe.append(float(x.get_potential_energy()) / len(x))
                pf.append(np.abs(x.get_forces() - ref_pure_f[idx]).ravel())
            inorg_raw_e = float(np.mean(np.abs(np.array(pe) - ref_pure_e)) * 1000.0)
            inorg_f = float(np.mean(np.concatenate(pf)) * 1000.0)

            db0_list, da0_list = [], []
            for formula, frs in eos_frames_map.items():
                prop = fit_eos_properties(calc, frs)
                rprop = ref_eos[formula]
                if isinstance(prop, dict):
                    a_p, b_p = prop["a0"], prop["B0"]
                    a_r, b_r = rprop["a0"], rprop["B0"]
                else:
                    a_p, b_p = prop[0], prop[1]
                    a_r, b_r = rprop[0], rprop[1]
                da0_list.append(abs(a_p - a_r) / abs(a_r) * 100.0)
                db0_list.append(abs(b_p - b_r) / abs(b_r) * 100.0)
            eos_db0 = float(np.mean(db0_list))
            eos_da0 = float(np.mean(da0_list))

            ov_res = {}
            sic_c_errs, sic_si_errs = [], []
            for formula, frames in overlap_groups.items():
                errs = []
                for idx, a in enumerate(frames):
                    x = a.copy(); x.calc = calc
                    diff = np.abs(x.get_forces() - ref_overlap_f[formula][idx])
                    errs.append(diff.ravel())
                    if formula == "SiC":
                        z_arr = a.get_atomic_numbers()
                        sic_c_errs.append(diff[z_arr == 6].ravel())
                        sic_si_errs.append(diff[z_arr == 14].ravel())
                ov_res[formula] = float(np.mean(np.concatenate(errs)) * 1000.0)

            sic_c_f = float(np.mean(np.concatenate(sic_c_errs)) * 1000.0)
            sic_si_f = float(np.mean(np.concatenate(sic_si_errs)) * 1000.0)

            row = {
                "method": method,
                "seed": seed,
                "best_epoch": best_ep,
                "elem_l2_best": round(elem_l2, 2) if not np.isnan(elem_l2) else "",
                "shared_l2_best": round(shared_l2, 2) if not np.isnan(shared_l2) else "",
                "task_grad_ratio_ep200": round(grad_ratio, 3) if not np.isnan(grad_ratio) else "",
                "f300_meV_A": round(f300, 2),
                "f1200_meV_A": round(f1200, 2),
                "inorg8_f_meV_A": round(inorg_f, 2),
                "inorg8_raw_e_meV_at": round(inorg_raw_e, 2),
                "eos_da0_pct": round(eos_da0, 3),
                "eos_db0_pct": round(eos_db0, 2),
                "MgO_f": round(ov_res["MgO"], 2),
                "CaO_f": round(ov_res["CaO"], 2),
                "AlN_f": round(ov_res["AlN"], 2),
                "SiC_f": round(ov_res["SiC"], 2),
                "SiC_C_f": round(sic_c_f, 2),
                "SiC_Si_f": round(sic_si_f, 2),
                "model_path": mp,
            }
            detail_rows.append(row)
            m_list.append(row)

            del calc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        def ms(k):
            vals = [float(r[k]) for r in m_list if r[k] != ""]
            if not vals:
                return np.nan, np.nan
            return float(np.mean(vals)), (float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)

        f3m, f3s = ms("f300_meV_A")
        f12m, f12s = ms("f1200_meV_A")
        infm, infs = ms("inorg8_f_meV_A")
        inem, ines = ms("inorg8_raw_e_meV_at")
        dam, das = ms("eos_da0_pct")
        bm, bs = ms("eos_db0_pct")
        mgom, mgos = ms("MgO_f")
        caom, caos = ms("CaO_f")
        alnm, alns = ms("AlN_f")
        sicm, sics = ms("SiC_f")
        siccm, siccs = ms("SiC_C_f")
        sicsim, sicsis = ms("SiC_Si_f")
        elm, els = ms("elem_l2_best")
        shm, shs = ms("shared_l2_best")

        sic_str = f"{sicm:6.1f}±{sics:5.1f} ({siccm:4.0f}/{sicsim:4.0f})"
        print(
            f"{method:25s} | {f3m:5.2f}±{f3s:4.2f} | {f12m:6.2f}±{f12s:4.2f} | "
            f"{infm:5.2f}±{infs:4.2f} | {inem:5.1f}±{ines:4.1f} | {bm:4.2f}±{bs:4.2f} | "
            f"{mgom:5.1f}±{mgos:4.1f} | {sic_str:>25s}"
        )

        summary_rows.append({
            "method": method,
            "n_seeds": len(m_list),
            "elem_l2": f"{elm:.1f}±{els:.1f}" if not np.isnan(elm) else "N/A",
            "shared_l2": f"{shm:.1f}±{shs:.1f}" if not np.isnan(shm) else "N/A",
            "f300_meV_A": f"{f3m:.2f}±{f3s:.2f}",
            "f1200_meV_A": f"{f12m:.2f}±{f12s:.2f}",
            "inorg8_f_meV_A": f"{infm:.2f}±{infs:.2f}",
            "inorg8_raw_e_meV_at": f"{inem:.1f}±{ines:.1f}",
            "eos_da0_pct": f"{dam:.3f}±{das:.3f}",
            "eos_db0_pct": f"{bm:.2f}±{bs:.2f}",
            "MgO_f": f"{mgom:.1f}±{mgos:.1f}",
            "CaO_f": f"{caom:.1f}±{caos:.1f}",
            "AlN_f": f"{alnm:.1f}±{alns:.1f}",
            "SiC_f": f"{sicm:.1f}±{sics:.1f}",
            "SiC_C_f": f"{siccm:.1f}±{siccs:.1f}",
            "SiC_Si_f": f"{sicsim:.1f}±{sicsis:.1f}",
        })

    os.makedirs("results", exist_ok=True)
    if detail_rows:
        with open(OUT_DETAIL_CSV, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(detail_rows[0].keys()))
            w.writeheader()
            w.writerows(detail_rows)
    if summary_rows:
        with open(OUT_SUMMARY_CSV, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            w.writeheader()
            w.writerows(summary_rows)
    print(f"\n逐种子明细已保存 -> {OUT_DETAIL_CSV}")
    print(f"3 种子均值±标准差汇总已保存 -> {OUT_SUMMARY_CSV}")


if __name__ == "__main__":
    train_file = resolve_path(
        ["data/3bpa/train_fps_centroid_50.xyz", "data/3bpa/train_fps_centroid50.xyz"],
        "data/3bpa/*centroid*50*.xyz",
    )
    val_file = resolve_path(["data/3bpa/val_10.xyz"], "data/3bpa/*val*.xyz")
    test_300 = resolve_path(
        ["data/3bpa/test_300K.xyz", "data/3bpa/dataset_3BPA/test_300K.xyz"],
        "data/3bpa/**/test_300K.xyz",
    )
    test_1200 = resolve_path(
        ["data/3bpa/test_1200K.xyz", "data/3bpa/dataset_3BPA/test_1200K.xyz"],
        "data/3bpa/**/test_1200K.xyz",
    )
    print(f"锁定数据路径:\n  train={train_file}\n  val={val_file}\n  test300={test_300}\n  test1200={test_1200}")
    run_multiseed_training(train_file, val_file)
    evaluate_multiseed_comparison(test_300, test_1200)