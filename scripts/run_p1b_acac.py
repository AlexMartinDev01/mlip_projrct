import os
import gc
import csv
import sys
import json
import time
import argparse
import subprocess
from collections import defaultdict
from datetime import datetime
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ase.io import read
from mace.calculators import mace_mp, MACECalculator
from eval_inorganic_retention import build_inorganic_testset


MANIFEST_PATH = "data/acac/manifest.json"
RAW_CSV = "results/p1b_acac_raw.csv"
SUMMARY_CSV = "results/p1b_acac_summary.csv"
OUT_PNG = "results/p1b_acac_curves.png"

# 与 3BPA 100% 一致的超参数（零针对性调参，验证跨分子普适性）
METHOD_CONFIGS = {
    "EqLoRA_r4": ["--mode", "2d", "--rank", "4", "--alpha", "8"],
    "Tucker3D_SReg0": [
        "--mode", "3d_tucker", "--rank", "16", "--shared_alpha", "32",
        "--tucker_ranks", "8,32,32", "--alpha", "32",
        "--mask_elements", "--shared_reg", "0.0",
    ],
    "Tucker3D_SReg5e4": [
        "--mode", "3d_tucker", "--rank", "16", "--shared_alpha", "32",
        "--tucker_ranks", "8,32,32", "--alpha", "32",
        "--mask_elements", "--shared_reg", "0.0005",
    ],
    "Tucker3D_StrictZero": [
        "--mode", "3d_tucker", "--rank", "16", "--shared_alpha", "32",
        "--tucker_ranks", "8,32,32", "--alpha", "32",
        "--mask_elements", "--freeze_shared",
    ],
}


def pick_primary_tests(test_files):
    """自动识别 300K 与 600K 主测试集，并保留氢转移/二面角反应能垒扫描集"""
    t300, t600 = None, None
    extras = {}
    for k, path in sorted(test_files.items()):
        kl = k.lower()
        if "train" in kl:
            continue
        if "300" in kl and t300 is None:
            t300 = (k, path)
        elif "600" in kl and t600 is None:
            t600 = (k, path)
        else:
            extras[k] = path
    assert t300 is not None and t600 is not None, f"未同时找到 300K 与 600K 测试集: {list(test_files.keys())}"
    return t300, t600, extras


def eval_xyz_with_calc(calc, frames, per_atom_shift=0.0, energy_only=False):
    """同时兼容能量+力测试集，以及纯能量反应能垒扫描集"""
    e_errs, f_errs, pred_e, ref_e = [], [], [], []
    for atoms in frames:
        re = float(atoms.get_potential_energy())
        rf = None
        if not energy_only:
            try:
                rf = atoms.get_forces()
            except Exception:
                rf = None

        a = atoms.copy()
        a.calc = calc
        pe = float(a.get_potential_energy()) + per_atom_shift * len(a)
        pred_e.append(pe)
        ref_e.append(re)
        e_errs.append(abs(pe - re) * 1000.0)

        if rf is not None:
            pf = a.get_forces()
            f_errs.append(np.abs(pf - rf) * 1000.0)

    pred_e = np.array(pred_e, dtype=np.float64)
    ref_e = np.array(ref_e, dtype=np.float64)
    e_mae = float(np.mean(e_errs))
    f_mae = float(np.mean(np.concatenate([x.ravel() for x in f_errs]))) if f_errs else None

    diff = pred_e - ref_e
    rel_e_mae = float(np.mean(np.abs(diff - np.mean(diff))) * 1000.0)
    # 反应能垒高度误差：|ΔE_pred - ΔE_ref| (meV)
    ref_barrier = float(np.max(ref_e) - np.min(ref_e))
    pred_barrier = float(np.max(pred_e) - np.min(pred_e))
    barrier_err = abs(pred_barrier - ref_barrier) * 1000.0
    return e_mae, f_mae, rel_e_mae, barrier_err


def precompute_inorganic_reference():
    frames = build_inorganic_testset(n_per_crystal=8, seed=42)
    crystals = np.array([a.info["crystal"] for a in frames])
    base_calc = mace_mp(model="small", device="cuda", default_dtype="float32")
    ref_e, ref_f = [], []
    for atoms in frames:
        a = atoms.copy()
        a.calc = base_calc
        ref_e.append(a.get_potential_energy() / len(a))
        ref_f.append(a.get_forces().copy())
    del base_calc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return frames, crystals, np.array(ref_e), ref_f


def eval_inorganic_with_calc(calc, frames, crystals, ref_e, ref_f):
    pred_e, f_diffs = [], []
    for atoms, rf in zip(frames, ref_f):
        a = atoms.copy()
        a.calc = calc
        pred_e.append(a.get_potential_energy() / len(a))
        f_diffs.append(np.abs(a.get_forces() - rf) * 1000.0)
    pred_e = np.array(pred_e)

    raw_e = float(np.mean(np.abs(pred_e - ref_e)) * 1000.0)
    rel_errs = []
    for cname in np.unique(crystals):
        mask = (crystals == cname)
        diff_c = pred_e[mask] - ref_e[mask]
        rel_errs.append(np.abs(diff_c - np.mean(diff_c)) * 1000.0)
    rel_e = float(np.mean(np.concatenate(rel_errs)))
    f_mae = float(np.mean(np.concatenate([x.ravel() for x in f_diffs])))
    return raw_e, rel_e, f_mae


def load_done_keys(csv_path):
    done = set()
    if not os.path.exists(csv_path):
        return done
    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            done.add((row["method"], int(row["train_frames"]), int(row["seed"])))
    return done


def append_csv(row, fields, csv_path):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    exists = os.path.exists(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def mean_std(vals):
    arr = np.array(vals, dtype=np.float64)
    return float(np.mean(arr)), (float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0)


def summarize_and_plot(extra_names):
    if not os.path.exists(RAW_CSV):
        return
    groups = defaultdict(list)
    with open(RAW_CSV, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            groups[(row["method"], int(row["train_frames"]))].append(row)

    base_metrics = [
        "e300_mae_meV", "f300_mae_meV_A",
        "e600_mae_meV", "f600_mae_meV_A",
        "inorg_raw_e_meV_at", "inorg_rel_e_meV_at", "inorg_f_meV_A",
    ]
    for ex in extra_names:
        base_metrics.extend([f"{ex}_rel_e_meV", f"{ex}_barrier_err_meV"])

    methods_order = ["ZeroShot", "EqLoRA_r4", "Tucker3D_SReg0", "Tucker3D_SReg5e4", "Tucker3D_StrictZero"]
    present = [m for m in methods_order if any(k[0] == m for k in groups)]
    frames_list = sorted({k[1] for k in groups if k[1] > 0})

    summary_rows = []
    stats_map = {}

    print("\n=== P1-B (AcAc 跨分子泛化) 多随机种子统计汇总 (Mean ± Std) ===")
    header = (
        f"{'Method':20s} | {'N':>2s} | {'S':>1s} | "
        f"{'300K E (meV)':>13s} | {'300K F (meV/Å)':>14s} | "
        f"{'600K E (meV)':>13s} | {'600K F (meV/Å)':>14s} | "
        f"{'Inorg RawE':>10s} | {'Inorg F (meV/Å)':>15s}"
    )
    print(header)
    print("-" * len(header))

    for method in present:
        ns = [0] if method == "ZeroShot" else frames_list
        for n in ns:
            rows = groups.get((method, n), [])
            if not rows:
                continue
            rec = {"method": method, "train_frames": n, "n_seeds": len(rows)}
            stats_map[(method, n)] = {}
            for col in base_metrics:
                vals = [float(r[col]) for r in rows if r.get(col, "") not in ("", "None", None)]
                if not vals:
                    continue
                m, s = mean_std(vals)
                rec[f"{col}_mean"] = round(m, 3)
                rec[f"{col}_std"] = round(s, 3)
                stats_map[(method, n)][col] = (m, s)
            summary_rows.append(rec)

            def fmt(col):
                m, s = stats_map[(method, n)][col]
                return f"{m:6.2f}±{s:4.2f}" if len(rows) > 1 else f"{m:6.2f}     "

            raw_m, _ = stats_map[(method, n)]["inorg_raw_e_meV_at"]
            print(
                f"{method:20s} | {n:2d} | {len(rows):1d} | "
                f"{fmt('e300_mae_meV'):>13s} | {fmt('f300_mae_meV_A'):>14s} | "
                f"{fmt('e600_mae_meV'):>13s} | {fmt('f600_mae_meV_A'):>14s} | "
                f"{raw_m:10.1f} | {fmt('inorg_f_meV_A'):>15s}"
            )

    if extra_names:
        print("\n--- 反应能垒外推考卷 (曲线 Rel E MAE / 能垒高度误差 Barrier Err, meV) ---")
        for ex in extra_names:
            print(f"[{ex}]")
            for method in present:
                ns = [0] if method == "ZeroShot" else frames_list
                for n in ns:
                    if (method, n) not in stats_map or f"{ex}_rel_e_meV" not in stats_map[(method, n)]:
                        continue
                    em, es = stats_map[(method, n)][f"{ex}_rel_e_meV"]
                    bm, bs = stats_map[(method, n)][f"{ex}_barrier_err_meV"]
                    print(f"  {method:20s} (N={n:2d}): Rel E = {em:6.2f}±{es:4.2f} meV | Barrier Err = {bm:6.2f}±{bs:4.2f} meV")

    with open(SUMMARY_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"\n已保存 AcAc 统计汇总表 -> {SUMMARY_CSV}")

    # 绘制 2x2 曲线图（与 3BPA P1-A 视觉风格严格统一）
    style_map = {
        "EqLoRA_r4":        ("2D EqLoRA r=4 (3.23%)",    "#DD8452", "s", "--"),
        "Tucker3D_SReg0":   ("Tucker3D SReg0 (3.17%)",   "#55A868", "^", ":"),
        "Tucker3D_SReg5e4": ("Tucker3D SReg5e4 (Ours)",  "#C44E52", "o", "-"),
    }
    plot_methods = [m for m in ("EqLoRA_r4", "Tucker3D_SReg0", "Tucker3D_SReg5e4") if m in present]
    if not plot_methods or not frames_list:
        return

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.8), dpi=200)
    panels = [
        (axes[0, 0], "f300_mae_meV_A", "(a) AcAc 300 K Force MAE",  "Force MAE (meV/Å)"),
        (axes[0, 1], "f600_mae_meV_A", "(b) AcAc 600 K Force MAE",  "Force MAE (meV/Å)"),
        (axes[1, 0], "e300_mae_meV",   "(c) AcAc 300 K Energy MAE", "Energy MAE (meV)"),
        (axes[1, 1], "inorg_f_meV_A",  "(d) Inorganic Force Drift", "Force Drift (meV/Å)"),
    ]
    for ax, col, title, ylabel in panels:
        for method in plot_methods:
            xs, ys, es = [], [], []
            for n in frames_list:
                if (method, n) in stats_map and col in stats_map[(method, n)]:
                    m, s = stats_map[(method, n)][col]
                    xs.append(n)
                    ys.append(m)
                    es.append(s)
            xs, ys, es = np.array(xs), np.array(ys), np.array(es)
            label, color, marker, ls = style_map[method]
            ax.plot(xs, ys, label=label, color=color, marker=marker, linestyle=ls, lw=2.0, ms=6)
            ax.fill_between(xs, ys - es, ys + es, color=color, alpha=0.18)
        ax.set_xticks(frames_list)
        ax.set_xlabel("Training Frames (Centroid-FPS)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8.5, frameon=False)

    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=200)
    plt.close()
    print(f"已生成 AcAc 多随机种子对比图 -> {OUT_PNG}")


def main():
    parser = argparse.ArgumentParser(description="P1-B: AcAc 跨分子泛化批量训练与全维评测")
    parser.add_argument(
        "--methods", nargs="+",
        default=["EqLoRA_r4", "Tucker3D_SReg0", "Tucker3D_SReg5e4"],
        choices=list(METHOD_CONFIGS.keys()),
    )
    parser.add_argument("--frames", nargs="+", type=int, default=[10, 25, 50])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--skip_strict_zero", action="store_true", help="跳过 50 帧 StrictZero 验证")
    args = parser.parse_args()

    if not os.path.exists(MANIFEST_PATH):
        raise FileNotFoundError(f"未找到 {MANIFEST_PATH}，请先运行 python prepare_acac_data.py")

    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    val_file = manifest["val_file"]
    train_files = {int(k): v for k, v in manifest["train_files"].items()}
    (name300, path300), (name600, path600), extra_paths = pick_primary_tests(manifest["test_files"])

    frames_300 = read(path300, index=":")
    frames_600 = read(path600, index=":")
    extra_frames = {k: read(p, index=":") for k, p in extra_paths.items()}
    extra_names = list(extra_frames.keys())
    print(f"已加载 AcAc 测试集: {name300} ({len(frames_300)} 帧), {name600} ({len(frames_600)} 帧), 反应能垒扫描: {extra_names}")

    fields = [
        "timestamp", "method", "train_frames", "seed", "model_path",
        "e300_mae_meV", "f300_mae_meV_A", "e600_mae_meV", "f600_mae_meV_A",
        "inorg_raw_e_meV_at", "inorg_rel_e_meV_at", "inorg_f_meV_A", "train_sec",
    ]
    for ex in extra_names:
        fields.extend([f"{ex}_rel_e_meV", f"{ex}_barrier_err_meV"])

    print("正在预计算 64 帧纯无机晶体原厂基准...")
    inorg_frames, crystals, ref_e, ref_f = precompute_inorganic_reference()

    os.makedirs("models/p1b_acac", exist_ok=True)
    done_keys = load_done_keys(RAW_CSV)

    # 1. ZeroShot 基准（仅运行一次）
    if ("ZeroShot", 0, 42) not in done_keys:
        print("\n" + "=" * 88)
        print("[ZeroShot] 评测原厂 MACE-MP-0-small 在 AcAc 上的零样本表现...")
        zs_calc = mace_mp(model="small", device="cuda", default_dtype="float32")
        ref_train50 = read(train_files[50], index=":")
        shifts = []
        for a in ref_train50:
            ac = a.copy()
            ac.calc = zs_calc
            shifts.append((a.get_potential_energy() - ac.get_potential_energy()) / len(a))
        shift = float(np.mean(shifts))

        e300, f300, _, _ = eval_xyz_with_calc(zs_calc, frames_300, per_atom_shift=shift)
        e600, f600, _, _ = eval_xyz_with_calc(zs_calc, frames_600, per_atom_shift=shift)
        row = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "method": "ZeroShot", "train_frames": 0, "seed": 42, "model_path": "mace_mp_small",
            "e300_mae_meV": round(e300, 3), "f300_mae_meV_A": round(f300, 3),
            "e600_mae_meV": round(e600, 3), "f600_mae_meV_A": round(f600, 3),
            "inorg_raw_e_meV_at": 0.0, "inorg_rel_e_meV_at": 0.0, "inorg_f_meV_A": 0.0,
            "train_sec": 0.0,
        }
        for ex, efs in extra_frames.items():
            _, _, erel_mae, b_err = eval_xyz_with_calc(zs_calc, efs, per_atom_shift=shift, energy_only=True)
            row[f"{ex}_rel_e_meV"] = round(erel_mae, 3)
            row[f"{ex}_barrier_err_meV"] = round(b_err, 3)
        append_csv(row, fields, RAW_CSV)
        print(f"  [ZeroShot] 300K: {e300:.2f} meV / {f300:.2f} meV/Å | 600K: {e600:.2f} meV / {f600:.2f} meV/Å")
        del zs_calc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 2. 批量微调任务列表（3 方法 × 3 帧数 × 3 种子 + StrictZero 50帧验证）
    tasks = [(m, n, s) for m in args.methods for n in args.frames for s in args.seeds]
    if not args.skip_strict_zero and ("Tucker3D_StrictZero" not in args.methods):
        tasks.append(("Tucker3D_StrictZero", 50, 42))

    t_all = time.time()
    for idx, (method, n_frames, seed) in enumerate(tasks, 1):
        print("\n" + "=" * 88)
        print(f"[AcAc 进度 {idx}/{len(tasks)}] Method={method} | Frames={n_frames} | Seed={seed}")
        if (method, n_frames, seed) in done_keys:
            print("  -> 已完成记录，自动跳过。")
            continue

        model_path = f"models/p1b_acac/{method}_n{n_frames}_s{seed}.model"
        train_sec = 0.0

        if not os.path.exists(model_path):
            cmd = [
                sys.executable, "train_lora.py",
                "--train_file", train_files[n_frames],
                "--val_file", val_file,
                "--save_path", model_path,
                "--epochs", str(args.epochs),
                "--seed", str(seed),
            ] + METHOD_CONFIGS[method]
            print("  -> 启动训练:", " ".join(cmd))
            t0 = time.time()
            proc = subprocess.run(cmd)
            if proc.returncode != 0:
                raise RuntimeError(f"训练失败: {method} n={n_frames} seed={seed}")
            train_sec = time.time() - t0
        else:
            print(f"  -> 检测到已有模型 {model_path}，跳过训练直接评测。")

        calc = MACECalculator(model_paths=model_path, device="cuda", default_dtype="float32")
        e300, f300, _, _ = eval_xyz_with_calc(calc, frames_300)
        e600, f600, _, _ = eval_xyz_with_calc(calc, frames_600)
        raw_e, rel_e, inorg_f = eval_inorganic_with_calc(calc, inorg_frames, crystals, ref_e, ref_f)

        row = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "method": method, "train_frames": n_frames, "seed": seed, "model_path": model_path,
            "e300_mae_meV": round(e300, 3), "f300_mae_meV_A": round(f300, 3),
            "e600_mae_meV": round(e600, 3), "f600_mae_meV_A": round(f600, 3),
            "inorg_raw_e_meV_at": round(raw_e, 3), "inorg_rel_e_meV_at": round(rel_e, 3),
            "inorg_f_meV_A": round(inorg_f, 3), "train_sec": round(train_sec, 1),
        }
        for ex, efs in extra_frames.items():
            _, _, erel_mae, b_err = eval_xyz_with_calc(calc, efs, energy_only=True)
            row[f"{ex}_rel_e_meV"] = round(erel_mae, 3)
            row[f"{ex}_barrier_err_meV"] = round(b_err, 3)

        del calc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        append_csv(row, fields, RAW_CSV)
        print(
            f"  [完成] 300K: {e300:.2f} / {f300:.2f} | 600K: {e600:.2f} / {f600:.2f} | "
            f"Inorg RawE/RelE/F: {raw_e:.2f} / {rel_e:.2f} / {inorg_f:.2f}"
        )

    print(f"\nAcAc 全部任务耗时: {(time.time() - t_all)/60.0:.1f} 分钟")
    summarize_and_plot(extra_names)


if __name__ == "__main__":
    main()