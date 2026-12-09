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
MODEL_DIR = "models/p5_fair_ablation"
OUT_CSV = "results/p5_fair_ablation_summary.csv"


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


def run_training_suite(train_file, val_file):
    os.makedirs(MODEL_DIR, exist_ok=True)
    jobs = []
    # 1. 严格公平 Masked-2D (r=2 参数精确对齐 Tucker3D, r=3 略超预算) × 3 seeds
    for seed in (42, 43, 44):
        jobs.append(("Masked2D_r2_SReg0", seed, [
            "--mode", "2d_masked", "--rank", "16", "--elem_rank", "2",
            "--elem_alpha", "4.0", "--shared_alpha", "32.0", "--mask_elements",
            "--shared_reg", "0.0", "--seed", str(seed),
        ]))
        jobs.append(("Masked2D_r2_SReg5e4", seed, [
            "--mode", "2d_masked", "--rank", "16", "--elem_rank", "2",
            "--elem_alpha", "4.0", "--shared_alpha", "32.0", "--mask_elements",
            "--shared_reg", "5e-4", "--seed", str(seed),
        ]))
        jobs.append(("Masked2D_r3_SReg5e4", seed, [
            "--mode", "2d_masked", "--rank", "16", "--elem_rank", "3",
            "--elem_alpha", "6.0", "--shared_alpha", "32.0", "--mask_elements",
            "--shared_reg", "5e-4", "--seed", str(seed),
        ]))

    # 2. Tucker3D (seed 42) 补录真实逐轮任务梯度流向与逐分量无损合并校验
    for name, sreg in [("Tucker3D_GradAudit_SReg0", "0.0"), ("Tucker3D_GradAudit_SReg5e4", "5e-4")]:
        jobs.append((name, 42, [
            "--mode", "3d_tucker", "--rank", "16", "--tucker_ranks", "8,32,32",
            "--alpha", "32.0", "--shared_alpha", "32.0", "--mask_elements",
            "--shared_reg", sreg, "--seed", "42",
        ]))

    for method, seed, extra_args in jobs:
        save_path = os.path.join(MODEL_DIR, f"{method}_n50_s{seed}.model")
        if os.path.exists(save_path):
            print(f"[跳过已存在] {save_path}")
            continue
        cmd = [
            sys.executable, "train_lora_fair.py",
            "--train_file", train_file, "--val_file", val_file,
            "--save_path", save_path, "--epochs", "200", "--batch_size", "4", "--lr", "3e-3",
        ] + extra_args
        print(f"\n>>> 启动训练: {method} (seed={seed})")
        subprocess.run(cmd, check=True)


def evaluate_all_fair_models(test_300_path, test_1200_path):
    print("\n" + "=" * 96)
    print("统一评测：3BPA (300K/1200K) + 8 晶非磁性漂移 & EOS + 4 交叠晶体 (MgO/CaO/SiC/AlN)")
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

    ref_eos = {}
    for formula, frs in eos_frames_map.items():
        ref_eos[formula] = fit_eos_properties(c0, frs)

    del c0
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    eval_targets = [
        ("Masked2D_r2_SReg0",    [f"{MODEL_DIR}/Masked2D_r2_SReg0_n50_s{s}.model" for s in (42, 43, 44)]),
        ("Masked2D_r2_SReg5e4",  [f"{MODEL_DIR}/Masked2D_r2_SReg5e4_n50_s{s}.model" for s in (42, 43, 44)]),
        ("Masked2D_r3_SReg5e4",  [f"{MODEL_DIR}/Masked2D_r3_SReg5e4_n50_s{s}.model" for s in (42, 43, 44)]),
        ("Tucker3D_SReg0",       [f"models/p1a_multiseed/Tucker3D_SReg0_n50_s{s}.model" for s in (42, 43, 44)]),
        ("Tucker3D_SReg5e4",     [f"models/p1a_multiseed/Tucker3D_SReg5e4_n50_s{s}.model" for s in (42, 43, 44)]),
    ]

    all_rows = []
    print(f"\n{'Method':22s} | {'300K F':>11s} | {'1200K F':>12s} | {'Inorg F':>11s} | {'Inorg E':>10s} | {'EOS |dB0|%':>11s} | {'MgO / SiC F':>18s}")
    print("-" * 112)

    for method, paths in eval_targets:
        valid = [p for p in paths if os.path.exists(p)]
        if not valid:
            continue
        m_list = []
        for mp in valid:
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
                # 兼容 tuple 或 dict 返回值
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
            for formula, frames in overlap_groups.items():
                errs = []
                for idx, a in enumerate(frames):
                    x = a.copy(); x.calc = calc
                    errs.append(np.abs(x.get_forces() - ref_overlap_f[formula][idx]).ravel())
                ov_res[formula] = float(np.mean(np.concatenate(errs)) * 1000.0)

            row = {
                "method": method, "model_path": mp,
                "f300_meV_A": round(f300, 2), "f1200_meV_A": round(f1200, 2),
                "inorg8_f_meV_A": round(inorg_f, 2), "inorg8_raw_e_meV_at": round(inorg_raw_e, 2),
                "eos_da0_pct": round(eos_da0, 3), "eos_db0_pct": round(eos_db0, 2),
                "MgO_f": round(ov_res["MgO"], 2), "CaO_f": round(ov_res["CaO"], 2),
                "SiC_f": round(ov_res["SiC"], 2), "AlN_f": round(ov_res["AlN"], 2),
            }
            all_rows.append(row)
            m_list.append(row)

            del calc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        def ms(k):
            v = [r[k] for r in m_list]
            return np.mean(v), (np.std(v, ddof=1) if len(v) > 1 else 0.0)

        f3m, f3s = ms("f300_meV_A")
        f12m, f12s = ms("f1200_meV_A")
        infm, infs = ms("inorg8_f_meV_A")
        inem, ines = ms("inorg8_raw_e_meV_at")
        bm, bs = ms("eos_db0_pct")
        mgo_m, _ = ms("MgO_f")
        sic_m, _ = ms("SiC_f")
        print(
            f"{method:22s} | {f3m:5.2f}±{f3s:4.2f} | {f12m:6.2f}±{f12s:4.2f} | "
            f"{infm:5.2f}±{infs:4.2f} | {inem:5.1f}±{ines:4.1f} | {bm:5.2f}±{bs:4.2f} | "
            f"{mgo_m:6.1f} / {sic_m:7.1f}"
        )

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    print(f"\n完整公平消融明细已保存 -> {OUT_CSV}")


def summarize_gradient_flow():
    print("\n" + "=" * 96)
    print("真实训练任务梯度流向审计 (task_grad_elem / task_grad_shared 随轮次演变)")
    for tag in ("Tucker3D_GradAudit_SReg0_n50_s42", "Tucker3D_GradAudit_SReg5e4_n50_s42",
                "Masked2D_r2_SReg0_n50_s42", "Masked2D_r2_SReg5e4_n50_s42"):
        hp = f"logs/fair_audit/p5_fair_ablation__{tag}_history.csv"
        if not os.path.exists(hp):
            continue
        with open(hp, "r", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["task_grad_elem"]]
        print(f"\n  [{tag}]")
        for r in rows[::3] + ([rows[-1]] if rows else []):
            ge = float(r["task_grad_elem"])
            gs = float(r["task_grad_shared"])
            ratio = ge / max(gs, 1e-12)
            print(
                f"    Ep {int(r['epoch']):3d} | Elem_L2={float(r['elem_dw_l2']):7.2f}, "
                f"Shared_L2={float(r['shared_dw_l2']):6.3f} | "
                f"TaskGrad elem={ge:7.3f}, shared={gs:7.3f} (elem/shared={ratio:.2f}x)"
            )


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
    run_training_suite(train_file, val_file)
    evaluate_all_fair_models(test_300, test_1200)
    summarize_gradient_flow()