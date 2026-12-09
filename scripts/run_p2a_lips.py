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
from ase.build import bulk
from ase.io import read
from mace.calculators import mace_mp, MACECalculator


MANIFEST_PATH = "data/lips/manifest.json"
ORG_RETENTION_PATH = "data/3bpa/test_300K.xyz"
RAW_CSV = "results/p2a_lips_raw.csv"
SUMMARY_CSV = "results/p2a_lips_summary.csv"
OUT_PNG = "results/p2a_lips_curves.png"

# 与 3BPA / AcAc 100% 一致的超参数（零针对性调参，证明全周期表开箱即用）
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

# 8 种与 {Li, P, S} 完全元素不相交的纯无机单晶
DISJOINT_INORG_SPECS = [
    ("Cu",   "fcc",        3.613),
    ("Al",   "fcc",        4.053),
    ("Au",   "fcc",        4.168),
    ("Mo",   "bcc",        3.157),
    ("Si",   "diamond",    5.464),
    ("Ge",   "diamond",    5.736),
    ("NaCl", "rocksalt",   5.690),
    ("GaAs", "zincblende", 5.737),
]


def build_disjoint_inorganic_testset(n_per_crystal=8, stdev=0.05, seed=42):
    rng = np.random.default_rng(seed)
    frames = []
    for formula, cs, a0 in DISJOINT_INORG_SPECS:
        base = bulk(formula, cs, a=a0, cubic=True)
        if len(base) < 8:
            base = base.repeat((2, 2, 2))
        for _ in range(n_per_crystal):
            a = base.copy()
            a.set_positions(a.get_positions() + rng.normal(0.0, stdev, size=a.get_positions().shape))
            a.info["group"] = formula
            frames.append(a)
    return frames


def precompute_bidirectional_references():
    """预计算原厂 MACE-MP-0-small 在 64 帧无关无机晶体 + 30 帧未见有机分子(3BPA) 上的参考基准"""
    inorg_frames = build_disjoint_inorganic_testset()
    org_frames = []
    if os.path.exists(ORG_RETENTION_PATH):
        org_raw = read(ORG_RETENTION_PATH, index=":30")
        for a in org_raw:
            ac = a.copy()
            ac.calc = None
            ac.info["group"] = "3BPA"
            org_frames.append(ac)

    base_calc = mace_mp(model="small", device="cuda", default_dtype="float32")

    def run_ref(frames):
        ref_e, ref_f, groups = [], [], []
        for atoms in frames:
            a = atoms.copy()
            a.calc = base_calc
            ref_e.append(float(a.get_potential_energy()) / len(a))
            ref_f.append(a.get_forces().copy())
            groups.append(atoms.info["group"])
        return frames, np.array(groups), np.array(ref_e), ref_f

    inorg_ref = run_ref(inorg_frames)
    org_ref = run_ref(org_frames) if org_frames else None

    del base_calc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return inorg_ref, org_ref


def eval_retention(calc, ref_pack):
    if ref_pack is None:
        return 0.0, 0.0, 0.0
    frames, groups, ref_e, ref_f = ref_pack
    pred_e, f_diffs = [], []
    for atoms, rf in zip(frames, ref_f):
        a = atoms.copy()
        a.calc = calc
        pred_e.append(float(a.get_potential_energy()) / len(a))
        f_diffs.append(np.abs(a.get_forces() - rf) * 1000.0)
    pred_e = np.array(pred_e)
    raw_e = float(np.mean(np.abs(pred_e - ref_e)) * 1000.0)
    rel_errs = []
    for g in np.unique(groups):
        mask = (groups == g)
        diff_g = pred_e[mask] - ref_e[mask]
        rel_errs.append(np.abs(diff_g - np.mean(diff_g)) * 1000.0)
    rel_e = float(np.mean(np.concatenate(rel_errs)))
    f_mae = float(np.mean(np.concatenate([x.ravel() for x in f_diffs])))
    return raw_e, rel_e, f_mae


def eval_lips_test(calc, frames, per_atom_shift=0.0):
    e_atom_errs, pred_ea, ref_ea, f_errs = [], [], [], []
    for atoms in frames:
        re = float(atoms.get_potential_energy()) / len(atoms)
        rf = atoms.get_forces()
        a = atoms.copy()
        a.calc = calc
        pe = float(a.get_potential_energy()) / len(a) + per_atom_shift
        pf = a.get_forces()
        pred_ea.append(pe)
        ref_ea.append(re)
        e_atom_errs.append(abs(pe - re) * 1000.0)
        f_errs.append(np.abs(pf - rf) * 1000.0)

    pred_ea, ref_ea = np.array(pred_ea), np.array(ref_ea)
    e_mae_at = float(np.mean(e_atom_errs))
    diff = pred_ea - ref_ea
    rel_e_mae_at = float(np.mean(np.abs(diff - np.mean(diff))) * 1000.0)
    f_mae = float(np.mean(np.concatenate([x.ravel() for x in f_errs])))
    return e_mae_at, rel_e_mae_at, f_mae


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


def summarize_and_plot():
    if not os.path.exists(RAW_CSV):
        return
    groups = defaultdict(list)
    with open(RAW_CSV, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            groups[(row["method"], int(row["train_frames"]))].append(row)

    metrics = [
        "lips_e_meV_at", "lips_rel_e_meV_at", "lips_f_meV_A",
        "inorg_raw_e_meV_at", "inorg_rel_e_meV_at", "inorg_f_meV_A",
        "org_raw_e_meV_at", "org_rel_e_meV_at", "org_f_meV_A",
    ]
    methods_order = ["ZeroShot", "EqLoRA_r4", "Tucker3D_SReg0", "Tucker3D_SReg5e4", "Tucker3D_StrictZero"]
    present = [m for m in methods_order if any(k[0] == m for k in groups)]
    frames_list = sorted({k[1] for k in groups if k[1] > 0})

    summary_rows, stats_map = [], {}
    print("\n=== P2-A (LiPS 周期性固态电解质 + 双向抗遗忘) 统计汇总 (Mean ± Std) ===")
    header = (
        f"{'Method':20s} | {'N':>2s} | {'S':>1s} | "
        f"{'LiPS E (meV/at)':>15s} | {'LiPS F (meV/Å)':>14s} | "
        f"{'Inorg RawE':>10s} | {'Inorg F (meV/Å)':>15s} | "
        f"{'Org(3BPA) F':>13s}"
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
            for col in metrics:
                vals = [float(r[col]) for r in rows if r.get(col, "") != ""]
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
                f"{fmt('lips_e_meV_at'):>15s} | {fmt('lips_f_meV_A'):>14s} | "
                f"{raw_m:10.1f} | {fmt('inorg_f_meV_A'):>15s} | "
                f"{fmt('org_f_meV_A'):>13s}"
            )

    with open(SUMMARY_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"\n已保存 LiPS 统计汇总表 -> {SUMMARY_CSV}")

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
        (axes[0, 0], "lips_f_meV_A",   "(a) LiPS Force MAE (PBC)",               "Force MAE (meV/Å)"),
        (axes[0, 1], "lips_e_meV_at",  "(b) LiPS Energy MAE (PBC)",              "Energy MAE (meV/atom)"),
        (axes[1, 0], "inorg_f_meV_A",  "(c) Unseen Inorganic Drift (8 Crystals)","Force Drift (meV/Å)"),
        (axes[1, 1], "org_f_meV_A",    "(d) Unseen Organic Drift (3BPA)",        "Force Drift (meV/Å)"),
    ]
    for ax, col, title, ylabel in panels:
        for method in plot_methods:
            xs, ys, es = [], [], []
            for n in frames_list:
                if (method, n) in stats_map:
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
    print(f"已生成 LiPS 双向防遗忘对比图 -> {OUT_PNG}")


def main():
    parser = argparse.ArgumentParser(description="P2-A: LiPS 周期性固态电解质微调与双向抗遗忘评测")
    parser.add_argument(
        "--methods", nargs="+",
        default=["EqLoRA_r4", "Tucker3D_SReg0", "Tucker3D_SReg5e4"],
        choices=list(METHOD_CONFIGS.keys()),
    )
    parser.add_argument("--frames", nargs="+", type=int, default=[10, 25, 50])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--skip_strict_zero", action="store_true")
    args = parser.parse_args()

    if not os.path.exists(MANIFEST_PATH):
        raise FileNotFoundError(f"未找到 {MANIFEST_PATH}，请先运行 python prepare_lips_data.py")

    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    val_file = manifest["val_file"]
    train_files = {int(k): v for k, v in manifest["train_files"].items()}
    test_frames = read(manifest["test_file"], index=":")
    print(f"已加载 LiPS 时间隔离测试集: {len(test_frames)} 帧 ({len(test_frames[0])} 原子/帧)")

    fields = [
        "timestamp", "method", "train_frames", "seed", "model_path",
        "lips_e_meV_at", "lips_rel_e_meV_at", "lips_f_meV_A",
        "inorg_raw_e_meV_at", "inorg_rel_e_meV_at", "inorg_f_meV_A",
        "org_raw_e_meV_at", "org_rel_e_meV_at", "org_f_meV_A",
        "train_sec",
    ]

    print("正在预计算双向抗遗忘原厂基准（64 帧未见无机晶体 + 30 帧未见有机 3BPA）...")
    inorg_ref, org_ref = precompute_bidirectional_references()

    os.makedirs("models/p2a_lips", exist_ok=True)
    done_keys = load_done_keys(RAW_CSV)

    # 1. ZeroShot 摸底
    if ("ZeroShot", 0, 42) not in done_keys:
        print("\n" + "=" * 88)
        print("[ZeroShot] 评测原厂 MACE-MP-0-small 在 LiPS 测试集上的表现...")
        zs_calc = mace_mp(model="small", device="cuda", default_dtype="float32")
        train50 = read(train_files[50], index=":")
        shifts = []
        for a in train50:
            ac = a.copy()
            ac.calc = zs_calc
            shifts.append((a.get_potential_energy() - ac.get_potential_energy()) / len(a))
        shift = float(np.mean(shifts))

        ea, rele, fmae = eval_lips_test(zs_calc, test_frames, per_atom_shift=shift)
        append_csv({
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "method": "ZeroShot", "train_frames": 0, "seed": 42, "model_path": "mace_mp_small",
            "lips_e_meV_at": round(ea, 3), "lips_rel_e_meV_at": round(rele, 3), "lips_f_meV_A": round(fmae, 3),
            "inorg_raw_e_meV_at": 0.0, "inorg_rel_e_meV_at": 0.0, "inorg_f_meV_A": 0.0,
            "org_raw_e_meV_at": 0.0, "org_rel_e_meV_at": 0.0, "org_f_meV_A": 0.0,
            "train_sec": 0.0,
        }, fields, RAW_CSV)
        print(f"  [ZeroShot] LiPS E: {ea:.2f} meV/at (Rel {rele:.2f}) | F: {fmae:.2f} meV/Å")
        del zs_calc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 2. 批量任务（先按 seed 外层循环，方便先收齐 1 套完整种子曲线再补齐 3 种子）
    tasks = [(m, n, s) for s in args.seeds for m in args.methods for n in args.frames]
    if not args.skip_strict_zero and ("Tucker3D_StrictZero" not in args.methods):
        tasks.append(("Tucker3D_StrictZero", 50, 42))

    t_all = time.time()
    for idx, (method, n_frames, seed) in enumerate(tasks, 1):
        print("\n" + "=" * 88)
        print(f"[LiPS 进度 {idx}/{len(tasks)}] Method={method} | Frames={n_frames} | Seed={seed}")
        if (method, n_frames, seed) in done_keys:
            print("  -> 已完成记录，自动跳过。")
            continue

        model_path = f"models/p2a_lips/{method}_n{n_frames}_s{seed}.model"
        train_sec = 0.0

        if not os.path.exists(model_path):
            cmd = [
                sys.executable, "train_lora.py",
                "--train_file", train_files[n_frames],
                "--val_file", val_file,
                "--save_path", model_path,
                "--epochs", str(args.epochs),
                "--batch_size", str(args.batch_size),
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
        ea, rele, fmae = eval_lips_test(calc, test_frames)
        in_raw, in_rel, in_f = eval_retention(calc, inorg_ref)
        org_raw, org_rel, org_f = eval_retention(calc, org_ref)

        del calc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        append_csv({
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "method": method, "train_frames": n_frames, "seed": seed, "model_path": model_path,
            "lips_e_meV_at": round(ea, 3), "lips_rel_e_meV_at": round(rele, 3), "lips_f_meV_A": round(fmae, 3),
            "inorg_raw_e_meV_at": round(in_raw, 3), "inorg_rel_e_meV_at": round(in_rel, 3), "inorg_f_meV_A": round(in_f, 3),
            "org_raw_e_meV_at": round(org_raw, 3), "org_rel_e_meV_at": round(org_rel, 3), "org_f_meV_A": round(org_f, 3),
            "train_sec": round(train_sec, 1),
        }, fields, RAW_CSV)
        print(
            f"  [完成] LiPS E/F: {ea:.2f} meV/at / {fmae:.2f} meV/Å | "
            f"Inorg RawE/F: {in_raw:.1f} / {in_f:.2f} | Org(3BPA) RawE/F: {org_raw:.1f} / {org_f:.2f}"
        )

    print(f"\nLiPS 全部任务耗时: {(time.time() - t_all)/60.0:.1f} 分钟")
    summarize_and_plot()


if __name__ == "__main__":
    main()