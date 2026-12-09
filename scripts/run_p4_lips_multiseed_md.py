import os
import gc
import csv
import time
import argparse
from collections import defaultdict
import numpy as np
import torch
from ase import units
from ase.io import read, write
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

from run_p4_lips_md_diffusion import (
    OUT_DIR, REF_TRAJ_RDF, RAW_AIMD_50PS, MODELS,
    load_calc, compute_partial_rdfs, unwrap_trajectory_positions, compute_msd_and_diffusion,
)
from run_p5_pre_review_checks import fit_msd_fixed_window

RAW_CSV = os.path.join(OUT_DIR, "p4_lips_md_50ps_multiseed_raw.csv")
SUM_CSV = os.path.join(OUT_DIR, "p4_lips_md_50ps_multiseed_summary.csv")


def run_or_load_traj(name, model_path, init_atoms, seed, eq_ps=2.0, prod_ps=50.0, dt_fs=2.0, temp_K=520.0, friction=0.001, save_every=10):
    if seed == 2026:
        traj_path = os.path.join(OUT_DIR, f"{name}_520K_50ps_weak.xyz")
        meta_path = os.path.join(OUT_DIR, f"{name}_520K_50ps_weak_meta.csv")
    else:
        traj_path = os.path.join(OUT_DIR, f"{name}_520K_50ps_weak_s{seed}.xyz")
        meta_path = os.path.join(OUT_DIR, f"{name}_520K_50ps_weak_s{seed}_meta.csv")

    if os.path.exists(traj_path) and os.path.exists(meta_path):
        print(f"[{name} s={seed}] 复用已有轨迹 -> {traj_path}", flush=True)
        frames = read(traj_path, index=":")
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = next(csv.DictReader(f))
        return frames, float(meta["mean_temp_K"]), float(meta["std_temp_K"]), float(meta["ms_per_step"]), traj_path

    print(f"\n{'='*80}\n[{name} s={seed}] 启动 50 ps 弱阻尼 MD (eq={eq_ps}ps + prod={prod_ps}ps, dt={dt_fs}fs)...", flush=True)
    calc = load_calc(model_path)
    atoms = init_atoms.copy()
    atoms.calc = calc

    rng = np.random.default_rng(seed)
    MaxwellBoltzmannDistribution(atoms, temperature_K=temp_K, rng=rng)
    Stationary(atoms)

    dyn = Langevin(
        atoms,
        timestep=dt_fs * units.fs,
        temperature_K=temp_K,
        friction=friction / units.fs,
        fixcm=True,
        rng=rng,
    )

    eq_steps = int(round(eq_ps * 1000.0 / dt_fs))
    prod_steps = int(round(prod_ps * 1000.0 / dt_fs))
    total_steps = eq_steps + prod_steps

    collected, temps = [], []
    t_start = time.time()
    exec_steps = 0

    for step in range(1, total_steps + 1):
        dyn.run(1)
        exec_steps += 1
        if step > eq_steps and (step - eq_steps) % save_every == 0:
            pos = atoms.get_positions()
            if not np.all(np.isfinite(pos)):
                print(f"  [警告] {name} s={seed} 在 step={step} 出现 NaN!", flush=True)
                break
            temps.append(float(atoms.get_temperature()))
            snap = atoms.copy()
            snap.calc = None
            collected.append(snap)
        if step % 6500 == 0:
            cur_t = float(atoms.get_temperature())
            el = (time.time() - t_start) / 60.0
            print(f"  [{name} s={seed}] step {step:5d}/{total_steps} | T={cur_t:6.1f} K | 已用时 {el:.1f} min", flush=True)

    elapsed = time.time() - t_start
    ms_per_step = (elapsed / max(exec_steps, 1)) * 1000.0
    mean_t = float(np.mean(temps)) if temps else float("nan")
    std_t = float(np.std(temps)) if temps else float("nan")

    os.makedirs(OUT_DIR, exist_ok=True)
    write(traj_path, collected, format="extxyz")
    with open(meta_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["model", "seed", "n_frames", "mean_temp_K", "std_temp_K", "ms_per_step"])
        w.writeheader()
        w.writerow({
            "model": name, "seed": seed, "n_frames": len(collected),
            "mean_temp_K": round(mean_t, 2), "std_temp_K": round(std_t, 2),
            "ms_per_step": round(ms_per_step, 3),
        })

    print(f"[{name} s={seed}] 完成! {len(collected)} 帧 | T={mean_t:.1f}±{std_t:.1f} K | 耗时 {elapsed/60.0:.1f} min", flush=True)
    del calc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return collected, mean_t, std_t, ms_per_step, traj_path


def main():
    parser = argparse.ArgumentParser(description="P4-LiPS 50 ps 弱阻尼 MD 多随机种子 (n=3) 统计")
    parser.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027, 2028])
    parser.add_argument("--models", nargs="+", default=["Tucker3D_SReg5e4", "ZeroShot", "Tucker3D_SReg0", "EqLoRA_r4"])
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    ref_rdf_frames = read(REF_TRAJ_RDF, index=":")
    init_atoms = ref_rdf_frames[0].copy()
    init_atoms.calc = None
    syms = np.array(init_atoms.get_chemical_symbols())
    dt_save_ps = 0.02

    r_centers, ref_rdfs = compute_partial_rdfs(ref_rdf_frames)
    dr = float(r_centers[1] - r_centers[0])

    aimd_frames = read(RAW_AIMD_50PS, index="::10")
    aimd_unw = unwrap_trajectory_positions(aimd_frames, remove_com=True)
    _, aimd_msd_li, aimd_msd_ps, aimd_d = compute_msd_and_diffusion(aimd_unw, syms, dt_save_ps=dt_save_ps, max_lag_ps=10.0)
    aimd_h1 = fit_msd_fixed_window(aimd_unw[:len(aimd_unw)//2], syms, dt_save_ps, 2.0, 8.0)
    aimd_h2 = fit_msd_fixed_window(aimd_unw[len(aimd_unw)//2:], syms, dt_save_ps, 2.0, 8.0)
    print(f"AIMD_Ref_50ps: D_Li={aimd_d*1e5:.3f} (h1={aimd_h1:.3f}, h2={aimd_h2:.3f})", flush=True)

    model_map = dict(MODELS)
    raw_rows = [{
        "model": "AIMD_Ref_50ps", "seed": 0, "n_frames": len(aimd_frames),
        "mean_temp_K": 520.0, "std_temp_K": 0.0, "ms_per_step": 0.0,
        "D_Li_1e5_cm2_s": round(aimd_d * 1e5, 3),
        "D_first25ps": round(aimd_h1, 3), "D_last25ps": round(aimd_h2, 3),
        "msd_Li_10ps_A2": round(float(aimd_msd_li[-1]), 3),
        "msd_PS_10ps_A2": round(float(aimd_msd_ps[-1]), 3),
        "rdf_mean_L1": 0.0,
    }]

    for name in args.models:
        mp = model_map[name]
        for seed in args.seeds:
            frames, mean_t, std_t, ms_step, _ = run_or_load_traj(name, mp, init_atoms, seed)
            rdf_sub = frames[::max(1, len(frames) // 500)]
            _, rdfs = compute_partial_rdfs(rdf_sub)
            unw = unwrap_trajectory_positions(frames, remove_com=True)
            _, msd_li, msd_ps, d_li = compute_msd_and_diffusion(unw, syms, dt_save_ps=dt_save_ps, max_lag_ps=10.0)
            half = len(unw) // 2
            d_h1 = fit_msd_fixed_window(unw[:half], syms, dt_save_ps, 2.0, 8.0)
            d_h2 = fit_msd_fixed_window(unw[half:], syms, dt_save_ps, 2.0, 8.0)
            rdf_l1 = float(np.mean([
                np.sum(np.abs(rdfs[p] - ref_rdfs[p])) * dr for p in ("Li-S", "P-S", "Li-Li")
            ]))
            row = {
                "model": name, "seed": seed, "n_frames": len(frames),
                "mean_temp_K": round(mean_t, 1), "std_temp_K": round(std_t, 1),
                "ms_per_step": round(ms_step, 2),
                "D_Li_1e5_cm2_s": round(d_li * 1e5, 3),
                "D_first25ps": round(d_h1, 3), "D_last25ps": round(d_h2, 3),
                "msd_Li_10ps_A2": round(float(msd_li[-1]), 3),
                "msd_PS_10ps_A2": round(float(msd_ps[-1]), 3),
                "rdf_mean_L1": round(rdf_l1, 4),
            }
            raw_rows.append(row)
            print(f"  -> [{name} s={seed}] D_Li={row['D_Li_1e5_cm2_s']:.3f} (h1={d_h1:.3f}, h2={d_h2:.3f}) | RDF_L1={rdf_l1:.4f}", flush=True)

            with open(RAW_CSV, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
                w.writeheader()
                w.writerows(raw_rows)

    grouped = defaultdict(list)
    for r in raw_rows:
        grouped[r["model"]].append(r)

    sum_rows = []
    cols = ["D_Li_1e5_cm2_s", "D_first25ps", "D_last25ps", "msd_Li_10ps_A2", "msd_PS_10ps_A2", "rdf_mean_L1"]
    print("\n=== LiPS 50 ps 弱阻尼 MD 多种子汇总 (Mean ± Std) ===", flush=True)
    for m in ["AIMD_Ref_50ps"] + args.models:
        rs = grouped.get(m, [])
        if not rs:
            continue
        sr = {"model": m, "n_seeds": len(rs)}
        for c in cols:
            vals = [float(x[c]) for x in rs]
            sr[f"{c}_mean"] = round(float(np.mean(vals)), 3)
            sr[f"{c}_std"] = round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 3)
        sum_rows.append(sr)
        print(f"  {m:18s} (n={len(rs)}) | D_Li={sr['D_Li_1e5_cm2_s_mean']:.3f}±{sr['D_Li_1e5_cm2_s_std']:.3f} | RDF_L1={sr['rdf_mean_L1_mean']:.4f}±{sr['rdf_mean_L1_std']:.4f}", flush=True)

    with open(SUM_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sum_rows[0].keys()))
        w.writeheader()
        w.writerows(sum_rows)
    print(f"\n多种子汇总已保存 -> {SUM_CSV}", flush=True)


if __name__ == "__main__":
    main()
