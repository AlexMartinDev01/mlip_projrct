import os
import re
import gc
import csv
import sys
import time
import shutil
import argparse
import subprocess
from datetime import datetime
import numpy as np
import torch
from mace.calculators import mace_mp, MACECalculator
from eval_inorganic_retention import build_inorganic_testset


# 方法配置：严格锁定与定型实验一致的超参数
METHOD_CONFIGS = {
    "EqLoRA_r4": {
        "train_args": ["--mode", "2d", "--rank", "4", "--alpha", "8"],
        "reuse_50_s42": None,  # 统一以 alpha=8 重训保证三组种子超参 100% 一致
    },
    "Tucker3D_SReg5e4": {
        "train_args": [
            "--mode", "3d_tucker", "--rank", "16", "--shared_alpha", "32",
            "--tucker_ranks", "8,32,32", "--alpha", "32",
            "--mask_elements", "--shared_reg", "0.0005",
        ],
        "reuse_50_s42": "models/mace_fps_tucker_r16_sreg5e4.model",
    },
    "Tucker3D_SReg0": {
        "train_args": [
            "--mode", "3d_tucker", "--rank", "16", "--shared_alpha", "32",
            "--tucker_ranks", "8,32,32", "--alpha", "32",
            "--mask_elements", "--shared_reg", "0.0",
        ],
        "reuse_50_s42": "models/mace_fps_tucker_r16_sreg0.model",
    },
}

RAW_CSV = "results/p1a_multiseed_raw.csv"
CSV_FIELDS = [
    "timestamp", "method", "train_frames", "seed", "model_path",
    "e300_mae_meV", "f300_mae_meV_A", "e1200_mae_meV", "f1200_mae_meV_A",
    "inorg_raw_e_meV_at", "inorg_rel_e_meV_at", "inorg_f_meV_A",
    "train_sec",
]


def resolve_train_file(n_frames):
    candidates = [
        f"data/3bpa/train_fps_centroid_{n_frames}.xyz",
        f"data/3bpa/train_fps_{n_frames}.xyz",
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        f"未找到 {n_frames} 帧训练集！已检查: {candidates}，请先运行 dir data\\3bpa 核对文件名。"
    )


def load_done_keys(csv_path):
    done = set()
    if not os.path.exists(csv_path):
        return done
    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            done.add((row["method"], int(row["train_frames"]), int(row["seed"])))
    return done


def append_raw_csv(row, csv_path=RAW_CSV):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    exists = os.path.exists(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def eval_3bpa_via_script(model_path, tag, n_frames):
    """直接调用 eval_model.py 确保与既往所有评测的 200 帧切片 100% 一致"""
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    cmd = [
        sys.executable, "eval_model.py",
        "--model", model_path,
        "--method", tag,
        "--train_frames", str(n_frames),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    output = (proc.stdout or "") + "\n" + (proc.stderr or "")
    if proc.returncode != 0:
        print(output)
        raise RuntimeError(f"eval_model.py 运行失败 (code={proc.returncode})")

    m300 = re.search(r"3bpa_300K\s*->\s*能量\s*MAE:\s*([0-9.]+)\s*meV\s*\|\s*力\s*MAE:\s*([0-9.]+)", output)
    m1200 = re.search(r"3bpa_1200K\s*->\s*能量\s*MAE:\s*([0-9.]+)\s*meV\s*\|\s*力\s*MAE:\s*([0-9.]+)", output)
    if not m300 or not m1200:
        print(output)
        raise RuntimeError("未能从 eval_model.py 输出中解析出 300K/1200K 误差，请检查输出格式。")

    return float(m300.group(1)), float(m300.group(2)), float(m1200.group(1)), float(m1200.group(2))


def precompute_inorganic_reference():
    """在开跑前一次性计算原厂 MACE-MP-0-small 在 64 帧纯无机晶体上的基准值并释放显存"""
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


def eval_inorganic_model(model_path, frames, crystals, ref_e, ref_f):
    calc = MACECalculator(model_paths=model_path, device="cuda", default_dtype="float32")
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

    del calc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return raw_e, rel_e, f_mae


def main():
    parser = argparse.ArgumentParser(description="P1-A: 3BPA 多随机种子批量训练与全维评测")
    parser.add_argument(
        "--methods", nargs="+",
        default=["EqLoRA_r4", "Tucker3D_SReg5e4"],
        choices=list(METHOD_CONFIGS.keys()),
        help="要运行的方法列表（默认先跑两大主力对照；可追加 Tucker3D_SReg0）",
    )
    parser.add_argument("--frames", nargs="+", type=int, default=[10, 25, 50])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=200)
    args = parser.parse_args()

    # 1. 开跑前检查全部训练集文件是否存在，防止跑一半报错
    train_files = {n: resolve_train_file(n) for n in args.frames}
    print("已确认训练集文件:")
    for n, p in train_files.items():
        print(f"  - {n:2d} 帧 -> {p}")

    # 2. 一次性预计算纯无机晶体参考真值
    print("\n正在预计算 64 帧纯无机晶体原厂参考值...")
    inorg_frames, crystals, ref_e, ref_f = precompute_inorganic_reference()
    print("原厂参考值就绪，已释放父进程显存。\n")

    os.makedirs("models/p1a_multiseed", exist_ok=True)
    done_keys = load_done_keys(RAW_CSV)

    tasks = [(m, n, s) for m in args.methods for n in args.frames for s in args.seeds]
    total_tasks = len(tasks)
    t_all = time.time()

    for idx, (method, n_frames, seed) in enumerate(tasks, 1):
        print("=" * 88)
        print(f"[进度 {idx}/{total_tasks}] Method={method} | Frames={n_frames} | Seed={seed}")

        if (method, n_frames, seed) in done_keys:
            print("  -> 已在 results/p1a_multiseed_raw.csv 中完成记录，自动跳过。")
            continue

        cfg = METHOD_CONFIGS[method]
        model_path = f"models/p1a_multiseed/{method}_n{n_frames}_s{seed}.model"
        train_sec = 0.0

        # 检查是否可复用已验证的 50 帧 seed=42 模型
        reuse_src = cfg.get("reuse_50_s42")
        if not os.path.exists(model_path) and n_frames == 50 and seed == 42 and reuse_src and os.path.exists(reuse_src):
            shutil.copy2(reuse_src, model_path)
            print(f"  -> 复用已验证模型: {reuse_src} -> {model_path}")

        if not os.path.exists(model_path):
            cmd = [
                sys.executable, "train_lora.py",
                "--train_file", train_files[n_frames],
                "--save_path", model_path,
                "--epochs", str(args.epochs),
                "--seed", str(seed),
            ] + cfg["train_args"]

            print("  -> 启动训练:", " ".join(cmd))
            t0 = time.time()
            proc = subprocess.run(cmd)
            if proc.returncode != 0:
                raise RuntimeError(f"训练失败: {method} n={n_frames} seed={seed}")
            train_sec = time.time() - t0
        else:
            print(f"  -> 检测到已有模型文件 {model_path}，跳过训练直接评测。")

        # 评测 3BPA 300K / 1200K
        tag = f"P1A_{method}_s{seed}"
        e300, f300, e1200, f1200 = eval_3bpa_via_script(model_path, tag, n_frames)

        # 评测 64 帧纯无机晶体保真度
        raw_e, rel_e, inorg_f = eval_inorganic_model(model_path, inorg_frames, crystals, ref_e, ref_f)

        print(
            f"  [完成] 300K: {e300:.2f} / {f300:.2f} | 1200K: {e1200:.2f} / {f1200:.2f} | "
            f"Inorg RawE/RelE/F: {raw_e:.2f} / {rel_e:.2f} / {inorg_f:.2f}"
        )

        append_raw_csv({
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "method": method,
            "train_frames": n_frames,
            "seed": seed,
            "model_path": model_path,
            "e300_mae_meV": round(e300, 3),
            "f300_mae_meV_A": round(f300, 3),
            "e1200_mae_meV": round(e1200, 3),
            "f1200_mae_meV_A": round(f1200, 3),
            "inorg_raw_e_meV_at": round(raw_e, 3),
            "inorg_rel_e_meV_at": round(rel_e, 3),
            "inorg_f_meV_A": round(inorg_f, 3),
            "train_sec": round(train_sec, 1),
        })

    total_min = (time.time() - t_all) / 60.0
    print("\n" + "=" * 88)
    print(f"P1-A 全部任务执行完毕！总耗时: {total_min:.1f} 分钟 | 明细已存 -> {RAW_CSV}")


if __name__ == "__main__":
    main()