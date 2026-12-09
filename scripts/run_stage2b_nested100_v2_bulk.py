import os
import gc
import csv
import sys
import json
import time
import hashlib
import subprocess
from datetime import datetime
import numpy as np
import pandas as pd
import torch
from ase.io import read
from mace.calculators import mace_mp, MACECalculator

import run_p2a_lips as p2a
from eval_p2b_eos_and_oxides import PURE_INORGANIC_SPECS
from run_p6b_multiseed_dual_reg import build_perturbed_frames

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEEDS = (42, 43, 44)
VER = "nested100_v2"
ROOT = os.path.join("experiments", VER)
DATA_DIR = os.path.join(ROOT, "data")
MODEL_DIR = os.path.join(ROOT, "models")
LOG_DIR = os.path.join(ROOT, "logs")
RES_DIR = os.path.join(ROOT, "results")


def file_md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def eval_xyz_mae(calc, frames):
    e_true = np.array([a.get_potential_energy() for a in frames])
    e_pred, f_errs = [], []
    for a in frames:
        x = a.copy()
        x.calc = calc
        e_pred.append(x.get_potential_energy())
        f_errs.append(np.abs(x.get_forces() - a.get_forces()).ravel() * 1000.0)
    e_pred = np.array(e_pred)
    shift = np.mean(e_true - e_pred)
    e_mae = float(np.mean(np.abs((e_pred + shift) - e_true)) * 1000.0)
    f_mae = float(np.mean(np.concatenate(f_errs)))
    return e_mae, f_mae


def main():
    print("\n" + "=" * 88)
    print(f"[Stage 2B] 批量训练并独立评测 {VER} 全部 24 个严格嵌套 100 帧模型 (复用已验收试跑 s=42)")
    print("=" * 88, flush=True)

    with open(os.path.join(RES_DIR, "dataset_audit.json"), "r", encoding="utf-8") as f:
        audit = json.load(f)

    p_3bpa = audit["3BPA"]["path"]
    md5_3bpa = audit["3BPA"]["file_md5"]
    p_lips = audit["LiPS"]["path"]
    md5_lips = audit["LiPS"]["file_md5"]
    assert file_md5(p_3bpa) == md5_3bpa, "3BPA nested100_v2 数据哈希异常！"
    assert file_md5(p_lips) == md5_lips, "LiPS nested100_v2 数据哈希异常！"

    methods_cfg = [
        ("EqLoRA_r4", ["--mode", "2d", "--rank", "4", "--alpha", "8"], "train_lora.py"),
        ("Tucker3D_SReg0", ["--mode", "3d_tucker", "--rank", "16", "--shared_alpha", "32", "--tucker_ranks", "8,32,32", "--alpha", "32", "--mask_elements", "--shared_reg", "0.0"], "train_lora.py"),
        ("Tucker3D_SReg5e4", ["--mode", "3d_tucker", "--rank", "16", "--shared_alpha", "32", "--tucker_ranks", "8,32,32", "--alpha", "32", "--mask_elements", "--shared_reg", "0.0005"], "train_lora.py"),
        ("Tucker3D_SReg5e4_EReg2e4", ["--mode", "3d_tucker", "--rank", "16", "--shared_alpha", "32.0", "--tucker_ranks", "8,32,32", "--alpha", "32.0", "--mask_elements", "--shared_reg", "5e-4", "--elem_reg", "2e-4"], "train_lora_fair.py"),
    ]

    # --- 1. 3BPA 12 models ---
    print("\n--- [2B.1] 3BPA nested100_v2 (12 模型) ---", flush=True)
    fr_300 = read("data/3bpa/test_300K.xyz", index=":")
    fr_1200 = read("data/3bpa/test_1200K.xyz", index=":")
    pure_groups = build_perturbed_frames(PURE_INORGANIC_SPECS, n_frames=8, sigma=0.05, seed=42)
    pure_frames = [a for _, fr in pure_groups.items() for a in fr]

    c0 = mace_mp(model="small", device=DEVICE, default_dtype="float32")
    ref_pure_f = []
    for a in pure_frames:
        x = a.copy(); x.calc = c0
        ref_pure_f.append(x.get_forces().copy())
    del c0
    gc.collect()

    raw_3bpa_csv = os.path.join(RES_DIR, "3bpa_nested100_v2_raw.csv")
    rows_3bpa = []
    done_3bpa = set()
    if os.path.exists(raw_3bpa_csv):
        rows_3bpa = list(csv.DictReader(open(raw_3bpa_csv, encoding="utf-8")))
        done_3bpa = {(r["method"], int(r["seed"])) for r in rows_3bpa}

    for m_name, m_args, script_name in methods_cfg:
        for seed in SEEDS:
            if (m_name, seed) in done_3bpa:
                print(f"  [已评测跳过] 3BPA {m_name} s={seed}", flush=True)
                continue
            mp = os.path.join(MODEL_DIR, f"3bpa_{m_name}_n100_s{seed}.model")
            log_p = os.path.join(LOG_DIR, f"3bpa_{m_name}_n100_s{seed}.log")
            tsec = 0.0
            if not os.path.exists(mp):
                cmd = [
                    sys.executable, script_name,
                    "--train_file", p_3bpa,
                    "--val_file", "data/3bpa/val_10.xyz",
                    "--save_path", mp,
                    "--epochs", "200", "--batch_size", "4", "--lr", "3e-3",
                    "--seed", str(seed),
                ] + m_args
                print(f"  -> [3BPA 训练] {m_name} s={seed} (train_md5={md5_3bpa[:8]})", flush=True)
                t0 = time.time()
                with open(log_p, "w", encoding="utf-8") as lf:
                    lf.write(f"version={VER}\ntrain_file={p_3bpa}\ntrain_md5={md5_3bpa}\n")
                    lf.flush()
                    subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, check=True)
                tsec = round(time.time() - t0, 1)

            calc = MACECalculator(model_paths=mp, device=DEVICE, default_dtype="float32")
            e300, f300 = eval_xyz_mae(calc, fr_300)
            e1200, f1200 = eval_xyz_mae(calc, fr_1200)
            in_errs = []
            for idx, a in enumerate(pure_frames):
                x = a.copy(); x.calc = calc
                in_errs.append(np.abs(x.get_forces() - ref_pure_f[idx]).ravel() * 1000.0)
            inorg_f = float(np.mean(np.concatenate(in_errs)))
            del calc; gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            rec = {
                "version": VER, "method": m_name, "train_frames": 100, "seed": seed,
                "train_md5": md5_3bpa, "model_path": mp, "model_md5": file_md5(mp), "train_sec": tsec,
                "e300_mae_meV": round(e300, 3), "f300_mae_meV_A": round(f300, 3),
                "e1200_mae_meV": round(e1200, 3), "f1200_mae_meV_A": round(f1200, 3),
                "inorg_f_meV_A": round(inorg_f, 3),
            }
            rows_3bpa.append(rec)
            with open(raw_3bpa_csv, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows_3bpa[0].keys()))
                w.writeheader(); w.writerows(rows_3bpa)
            print(f"  [3BPA 完成] {m_name:24s} s={seed} | 300K={f300:.2f} | 1200K={f1200:.2f} | Inorg={inorg_f:.2f} ({tsec}s)", flush=True)

    df3 = pd.DataFrame(rows_3bpa)
    sum3 = []
    for m, g in df3.groupby("method", sort=False):
        rec = {"version": VER, "method": m, "train_frames": 100, "n_seeds": len(g)}
        for c in ("e300_mae_meV", "f300_mae_meV_A", "e1200_mae_meV", "f1200_mae_meV_A", "inorg_f_meV_A"):
            vals = g[c].astype(float)
            rec[f"{c}_mean"] = round(float(vals.mean()), 3)
            rec[f"{c}_std"] = round(float(vals.std(ddof=1)) if len(vals) > 1 else 0.0, 3)
        sum3.append(rec)
    pd.DataFrame(sum3).to_csv(os.path.join(RES_DIR, "3bpa_nested100_v2_summary.csv"), index=False)

    # --- 2. LiPS 12 models ---
    print("\n--- [2B.2] LiPS nested100_v2 (12 模型) ---", flush=True)
    test_lips = read("data/lips/test_lips_300.xyz", index=":")
    inorg_ref, org_ref = p2a.precompute_bidirectional_references()

    raw_lips_csv = os.path.join(RES_DIR, "lips_nested100_v2_raw.csv")
    rows_lips = []
    done_lips = set()
    if os.path.exists(raw_lips_csv):
        rows_lips = list(csv.DictReader(open(raw_lips_csv, encoding="utf-8")))
        done_lips = {(r["method"], int(r["seed"])) for r in rows_lips}

    for m_name, m_args, script_name in methods_cfg:
        for seed in SEEDS:
            if (m_name, seed) in done_lips:
                print(f"  [已评测跳过] LiPS {m_name} s={seed}", flush=True)
                continue
            mp = os.path.join(MODEL_DIR, f"lips_{m_name}_n100_s{seed}.model")
            log_p = os.path.join(LOG_DIR, f"lips_{m_name}_n100_s{seed}.log")
            tsec = 0.0
            if not os.path.exists(mp):
                cmd = [
                    sys.executable, script_name,
                    "--train_file", p_lips,
                    "--val_file", "data/lips/val_10.xyz",
                    "--save_path", mp,
                    "--epochs", "200", "--batch_size", "4", "--lr", "3e-3",
                    "--seed", str(seed),
                ] + m_args
                print(f"  -> [LiPS 训练] {m_name} s={seed} (train_md5={md5_lips[:8]})", flush=True)
                t0 = time.time()
                with open(log_p, "w", encoding="utf-8") as lf:
                    lf.write(f"version={VER}\ntrain_file={p_lips}\ntrain_md5={md5_lips}\n")
                    lf.flush()
                    subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, check=True)
                tsec = round(time.time() - t0, 1)

            calc = MACECalculator(model_paths=mp, device=DEVICE, default_dtype="float32")
            ea, rele, fmae = p2a.eval_lips_test(calc, test_lips)
            in_raw, in_rel, in_f = p2a.eval_retention(calc, inorg_ref)
            org_raw, org_rel, org_f = p2a.eval_retention(calc, org_ref)
            del calc; gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            rec = {
                "version": VER, "method": m_name, "train_frames": 100, "seed": seed,
                "train_md5": md5_lips, "model_path": mp, "model_md5": file_md5(mp), "train_sec": tsec,
                "lips_e_meV_at": round(ea, 3), "lips_rel_e_meV_at": round(rele, 3), "lips_f_meV_A": round(fmae, 3),
                "inorg_raw_e_meV_at": round(in_raw, 3), "inorg_rel_e_meV_at": round(in_rel, 3), "inorg_f_meV_A": round(in_f, 3),
                "org_raw_e_meV_at": round(org_raw, 3), "org_rel_e_meV_at": round(org_rel, 3), "org_f_meV_A": round(org_f, 3),
            }
            rows_lips.append(rec)
            with open(raw_lips_csv, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows_lips[0].keys()))
                w.writeheader(); w.writerows(rows_lips)
            print(f"  [LiPS 完成] {m_name:24s} s={seed} | LiPS F={fmae:.2f} | Inorg={in_f:.2f} | Org3BPA={org_f:.2f} ({tsec}s)", flush=True)

    dfl = pd.DataFrame(rows_lips)
    suml = []
    num_l = ["lips_e_meV_at", "lips_rel_e_meV_at", "lips_f_meV_A", "inorg_raw_e_meV_at", "inorg_rel_e_meV_at", "inorg_f_meV_A", "org_raw_e_meV_at", "org_rel_e_meV_at", "org_f_meV_A"]
    for m, g in dfl.groupby("method", sort=False):
        rec = {"version": VER, "method": m, "train_frames": 100, "n_seeds": len(g)}
        for c in num_l:
            vals = g[c].astype(float)
            rec[f"{c}_mean"] = round(float(vals.mean()), 3)
            rec[f"{c}_std"] = round(float(vals.std(ddof=1)) if len(vals) > 1 else 0.0, 3)
        suml.append(rec)
    pd.DataFrame(suml).to_csv(os.path.join(RES_DIR, "lips_nested100_v2_summary.csv"), index=False)

    print(f"\n[Stage 2B ({VER}) 全部 24 个模型训练与独立评测圆满完成！]", flush=True)


if __name__ == "__main__":
    main()
