import os
import gc
import csv
import glob
import time
import argparse
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ase import units
from ase.io import read, write
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary, ZeroRotation
from mace.calculators import MACECalculator

OUT_DIR = "results/p4_md_3bpa"
INIT_POOL = "data/3bpa/test_300K.xyz"

MODELS = [
    ("FullFT",           "models/mace_fps_centroid50_e200.model"),
    ("EqLoRA_r4",        "models/p1a_multiseed/EqLoRA_r4_n50_s42.model"),
    ("Tucker3D_SReg0",   "models/p1a_multiseed/Tucker3D_SReg0_n50_s42.model"),
    ("Tucker3D_SReg5e4", "models/p1a_multiseed/Tucker3D_SReg5e4_n50_s42.model"),
]


def find_largest_1200k_reference():
    candidates = []
    for pat in ("data/3bpa/*1200*.xyz", "data/3bpa/**/*1200*.xyz"):
        candidates.extend(glob.glob(pat, recursive=True))
    candidates = sorted(set(candidates))
    best_path, best_frames = None, []
    for p in candidates:
        try:
            fr = read(p, index=":")
            if len(fr) > len(best_frames):
                best_path, best_frames = p, fr
        except Exception:
            pass
    if not best_frames:
        raise FileNotFoundError("在 data/3bpa/ 下未找到 1200K 参考轨迹文件。")
    print(f"已自动锁定最大 DFT 1200K 参考集: {best_path} ({len(best_frames)} 帧)")
    return best_path, best_frames


def detect_3bpa_dihedrals(atoms):
    """基于 3BPA 分子成键拓扑自动定位柔性桥链三个二面角 (alpha, beta, gamma) 的原子索引"""
    syms = atoms.get_chemical_symbols()
    dists = atoms.get_all_distances()
    n = len(syms)
    heavy = [i for i, s in enumerate(syms) if s != "H"]

    # 重原子邻接表（成键阈值 1.72 Å）
    adj = {i: [] for i in heavy}
    for i in heavy:
        for j in heavy:
            if i != j and dists[i, j] < 1.72:
                adj[i].append(j)

    o_list = [i for i in heavy if syms[i] == "O"]
    if len(o_list) != 1:
        raise RuntimeError(f"3BPA 应含 1 个 O 原子，实际检测到 {len(o_list)} 个")
    o_idx = o_list[0]
    o_nbrs = adj[o_idx]
    if len(o_nbrs) != 2:
        raise RuntimeError(f"桥氧原子重原子配位数异常: {o_nbrs}")

    # 区分吡啶环碳 (3 个重原子邻居) 与亚甲基 -CH2- 碳 (2 个重原子邻居)
    if len(adj[o_nbrs[0]]) > len(adj[o_nbrs[1]]):
        c_pyr, c_ch2 = o_nbrs[0], o_nbrs[1]
    else:
        c_pyr, c_ch2 = o_nbrs[1], o_nbrs[0]

    # 苯环 ipso 碳：c_ch2 除 O 外的唯一重原子邻居
    c_ph_list = [x for x in adj[c_ch2] if x != o_idx]
    c_ph = c_ph_list[0]

    # 吡啶环 C2（连有 N 原子的邻碳）
    pyr_nbrs = [x for x in adj[c_pyr] if x != o_idx]
    c_pyr_n = [x for x in pyr_nbrs if any(syms[k] == "N" for k in adj[x])]
    c_pyr_adj = c_pyr_n[0] if c_pyr_n else min(pyr_nbrs)

    # 苯环邻位碳（确定性取较小索引，参考集与 MD 共享同一套索引）
    ph_nbrs = sorted([x for x in adj[c_ph] if x != c_ch2])
    c_ph_adj = ph_nbrs[0]

    dihedrals = {
        "alpha": (c_pyr_adj, c_pyr, o_idx, c_ch2),
        "beta":  (c_pyr, o_idx, c_ch2, c_ph),
        "gamma": (o_idx, c_ch2, c_ph, c_ph_adj),
    }
    print(f"自动拓扑识别 3BPA 二面角索引: {dihedrals}")
    return dihedrals


def compute_dihedral_deg(pos, idx4):
    p0, p1, p2, p3 = pos[idx4[0]], pos[idx4[1]], pos[idx4[2]], pos[idx4[3]]
    b0 = -1.0 * (p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    b1 /= (np.linalg.norm(b1) + 1e-12)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    x = np.dot(v, w)
    y = np.dot(np.cross(b1, v), w)
    return float(np.degrees(np.arctan2(y, x)))


def extract_observables(frames, dihedrals, r_bins, d_bins):
    all_dists = []
    bond_dists = []
    dih_vals = {k: [] for k in ("alpha", "beta", "gamma")}
    # 用第一帧拓扑识别共价键对（用于监测高温是否断键）
    d0 = frames[0].get_all_distances()
    n = len(frames[0])
    iu = np.triu_indices(n, k=1)
    bond_mask = d0[iu] < 1.65

    max_bond_overall = 0.0
    for atoms in frames:
        pos = atoms.get_positions()
        dm = atoms.get_all_distances()
        pair_d = dm[iu]
        all_dists.append(pair_d)
        bd = pair_d[bond_mask]
        bond_dists.append(bd)
        max_bond_overall = max(max_bond_overall, float(np.max(bd)))
        for k, idx4 in dihedrals.items():
            dih_vals[k].append(compute_dihedral_deg(pos, idx4))

    all_dists = np.concatenate(all_dists)
    bond_dists = np.concatenate(bond_dists)

    rdf_h, _ = np.histogram(all_dists, bins=r_bins, density=True)
    rdf_p = rdf_h / (np.sum(rdf_h) + 1e-12)

    b_bins = np.linspace(0.8, 2.2, 71)
    bh, _ = np.histogram(bond_dists, bins=b_bins, density=True)
    bp = bh / (np.sum(bh) + 1e-12)

    dih_p = {}
    for k in ("alpha", "beta", "gamma"):
        dh, _ = np.histogram(dih_vals[k], bins=d_bins, density=True)
        dih_p[k] = dh / (np.sum(dh) + 1e-12)

    return rdf_p, bp, dih_p, max_bond_overall


def hist_l1_and_overlap(p, q):
    l1 = float(np.sum(np.abs(p - q)))
    overlap = float(np.sum(np.minimum(p, q)))
    return l1, overlap


def run_single_model_md(name, model_path, init_frames, args):
    traj_path = os.path.join(OUT_DIR, f"{name}_1200K_30ps.xyz")
    meta_path = os.path.join(OUT_DIR, f"{name}_meta.csv")

    if os.path.exists(traj_path) and os.path.exists(meta_path) and not args.force:
        print(f"[{name}] 检测到已有完整 30 ps 轨迹 -> {traj_path}（自动跳过重跑）")
        frames = read(traj_path, index=":")
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = next(csv.DictReader(f))
        return frames, float(meta["mean_temp_K"]), float(meta["std_temp_K"]), float(meta["ms_per_step"])

    print(f"\n{'='*86}\n[{name}] 启动 1200 K 终版精修 MD: {len(init_frames)} 条独立轨迹 × {args.ps_per_traj} ps (dt={args.dt_fs} fs)")
    calc = MACECalculator(model_paths=model_path, device="cuda", default_dtype="float32")

    steps_per_traj = int(round(args.ps_per_traj * 1000.0 / args.dt_fs))
    eq_steps = int(round(args.eq_ps * 1000.0 / args.dt_fs))
    total_steps_per_traj = eq_steps + steps_per_traj
    save_every = args.save_every

    collected = []
    temps = []
    t_start = time.time()
    total_executed_steps = 0

    for t_idx, start_atoms in enumerate(init_frames):
        atoms = start_atoms.copy()
        atoms.pbc = False
        atoms.calc = calc
        rng = np.random.default_rng(1000 + t_idx * 37)
        MaxwellBoltzmannDistribution(atoms, temperature_K=args.temp_K, rng=rng)
        Stationary(atoms)
        ZeroRotation(atoms)

        # dt=0.5 fs + fixcm=False：确保全部 3N 自由度精准热浴平衡在 1200 K，无温漂
        dyn = Langevin(
            atoms,
            timestep=args.dt_fs * units.fs,
            temperature_K=args.temp_K,
            friction=args.friction / units.fs,
            fixcm=False,
            rng=rng,
        )

        exploded = False
        for step in range(1, total_steps_per_traj + 1):
            dyn.run(1)
            total_executed_steps += 1
            if step > eq_steps and (step - eq_steps) % save_every == 0:
                pos = atoms.get_positions()
                if not np.all(np.isfinite(pos)) or np.max(np.abs(pos - pos.mean(axis=0))) > 25.0:
                    print(f"  [警告] {name} 轨迹 #{t_idx+1} 在 step={step} 发生结构发散！")
                    exploded = True
                    break
                temps.append(float(atoms.get_temperature()))
                snap = atoms.copy()
                snap.calc = None
                collected.append(snap)
            if step % 4000 == 0:
                cur_t = float(atoms.get_temperature())
                el = time.time() - t_start
                print(
                    f"  [{name}] 轨迹 {t_idx+1}/{len(init_frames)} | "
                    f"step {step:5d}/{total_steps_per_traj} | T={cur_t:6.1f} K | 已用时 {el/60.0:.1f} min"
                )
        if exploded:
            break

    elapsed = time.time() - t_start
    ms_per_step = (elapsed / max(total_executed_steps, 1)) * 1000.0
    mean_t = float(np.mean(temps)) if temps else float("nan")
    std_t = float(np.std(temps)) if temps else float("nan")

    os.makedirs(OUT_DIR, exist_ok=True)
    write(traj_path, collected, format="extxyz")
    with open(meta_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["model", "n_frames", "mean_temp_K", "std_temp_K", "ms_per_step"])
        w.writeheader()
        w.writerow({
            "model": name, "n_frames": len(collected),
            "mean_temp_K": round(mean_t, 2), "std_temp_K": round(std_t, 2),
            "ms_per_step": round(ms_per_step, 3),
        })

    print(
        f"[{name}] 完成！采样 {len(collected)} 帧 | 均温: {mean_t:.1f}±{std_t:.1f} K | "
        f"推理速度: {ms_per_step:.2f} ms/step | 轨迹 -> {traj_path}"
    )

    del calc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return collected, mean_t, std_t, ms_per_step


def main():
    parser = argparse.ArgumentParser(description="P4: 3BPA 1200K 终版精修 30 ps MD 与物理构象验证")
    parser.add_argument("--models", nargs="+", default=[m[0] for m in MODELS])
    parser.add_argument("--n_traj", type=int, default=3, help="独立起点轨迹条数 (默认 3)")
    parser.add_argument("--ps_per_traj", type=float, default=10.0, help="每条轨迹采样时长 ps (默认 10 -> 共 30 ps)")
    parser.add_argument("--eq_ps", type=float, default=1.0, help="每条轨迹丢弃的平衡期 ps (默认 1.0)")
    parser.add_argument("--dt_fs", type=float, default=0.5, help="积分步长 fs (默认 0.5)")
    parser.add_argument("--temp_K", type=float, default=1200.0)
    parser.add_argument("--friction", type=float, default=0.01, help="Langevin 摩擦系数 fs^-1")
    parser.add_argument("--save_every", type=int, default=20, help="每隔多少步保存 1 帧 (20×0.5fs=10fs)")
    parser.add_argument("--force", action="store_true", help="强制覆盖已有轨迹重跑")
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    _, ref_frames = find_largest_1200k_reference()
    pool = read(INIT_POOL, index=":")
    init_indices = np.linspace(0, len(pool) - 1, args.n_traj, dtype=int).tolist()
    init_frames = [pool[i] for i in init_indices]
    print(f"选取 {args.n_traj} 个独立初始构型索引: {init_indices} (总采样时长 = {args.n_traj * args.ps_per_traj:.1f} ps)")

    dihedrals = detect_3bpa_dihedrals(ref_frames[0])
    r_bins = np.linspace(0.5, 10.5, 201)
    r_centers = 0.5 * (r_bins[:-1] + r_bins[1:])
    d_bins = np.linspace(-180.0, 180.0, 73)
    d_centers = 0.5 * (d_bins[:-1] + d_bins[1:])

    ref_rdf, ref_bond, ref_dih, ref_max_b = extract_observables(ref_frames, dihedrals, r_bins, d_bins)

    summary_rows = []
    rdf_curves = {"r_A": r_centers, "DFT_1200K": ref_rdf}
    dih_curves = {k: {"deg": d_centers, "DFT_1200K": ref_dih[k]} for k in ("alpha", "beta", "gamma")}

    selected = [(n, p) for n, p in MODELS if n in args.models and os.path.exists(p)]
    for name, path in selected:
        frames, mean_t, std_t, ms_step = run_single_model_md(name, path, init_frames, args)
        rdf_p, bond_p, dih_p, max_b = extract_observables(frames, dihedrals, r_bins, d_bins)

        rdf_l1, rdf_ov = hist_l1_and_overlap(rdf_p, ref_rdf)
        _, bond_ov = hist_l1_and_overlap(bond_p, ref_bond)
        a_l1, a_ov = hist_l1_and_overlap(dih_p["alpha"], ref_dih["alpha"])
        b_l1, b_ov = hist_l1_and_overlap(dih_p["beta"], ref_dih["beta"])
        g_l1, g_ov = hist_l1_and_overlap(dih_p["gamma"], ref_dih["gamma"])
        mean_dih_ov = (a_ov + b_ov + g_ov) / 3.0

        summary_rows.append({
            "model": name,
            "n_frames": len(frames),
            "mean_temp_K": round(mean_t, 1),
            "std_temp_K": round(std_t, 1),
            "ms_per_step": round(ms_step, 2),
            "max_bond_A": round(max_b, 3),
            "rdf_L1": round(rdf_l1, 5),
            "rdf_overlap_pct": round(rdf_ov * 100.0, 2),
            "bond_overlap_pct": round(bond_ov * 100.0, 2),
            "alpha_overlap_pct": round(a_ov * 100.0, 2),
            "beta_overlap_pct": round(b_ov * 100.0, 2),
            "gamma_overlap_pct": round(g_ov * 100.0, 2),
            "mean_dih_overlap_pct": round(mean_dih_ov * 100.0, 2),
        })
        rdf_curves[name] = rdf_p
        for k in ("alpha", "beta", "gamma"):
            dih_curves[k][name] = dih_p[k]

    # 保存汇总与逐点直方图数据（供后续纯 CPU 矢量出 Fig. 4）
    sum_csv = os.path.join(OUT_DIR, "p4_3bpa_md_30ps_summary.csv")
    with open(sum_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    def save_curve_dict(d, path):
        keys = list(d.keys())
        n_rows = len(d[keys[0]])
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(keys)
            for i in range(n_rows):
                w.writerow([round(float(d[k][i]), 6) for k in keys])

    save_curve_dict(rdf_curves, os.path.join(OUT_DIR, "p4_3bpa_rdf_hist.csv"))
    for k in ("alpha", "beta", "gamma"):
        save_curve_dict(dih_curves[k], os.path.join(OUT_DIR, f"p4_3bpa_dih_{k}_hist.csv"))

    print("\n=== P4 3BPA 1200K 30 ps 终版精修 MD 物理体检汇总 ===")
    print(f"{'Model':18s} | {'T (K)':>11s} | {'ms/st':>6s} | {'MaxB(Å)':>7s} | {'RDF L1':>8s} | {'RDF Ov%':>7s} | {'α/β/γ Ov%':>19s}")
    print("-" * 92)
    for r in summary_rows:
        t_str = f"{r['mean_temp_K']:.0f}±{r['std_temp_K']:.0f}"
        d_str = f"{r['alpha_overlap_pct']:.1f}/{r['beta_overlap_pct']:.1f}/{r['gamma_overlap_pct']:.1f}"
        print(
            f"{r['model']:18s} | {t_str:>11s} | {r['ms_per_step']:6.2f} | {r['max_bond_A']:7.3f} | "
            f"{r['rdf_L1']:8.5f} | {r['rdf_overlap_pct']:7.2f} | {d_str:>19s}"
        )

    # 快速诊断对比图
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.6), dpi=200)
    styles = {
        "DFT_1200K":        ("#222222", "-",  2.2),
        "FullFT":           ("#7F8C8D", ":",  1.5),
        "EqLoRA_r4":        ("#D95F02", "--", 1.6),
        "Tucker3D_SReg0":   ("#1B9E77", "-.", 1.6),
        "Tucker3D_SReg5e4": ("#C0392B", "-",  1.9),
    }

    ax = axes[0, 0]
    for k, y in rdf_curves.items():
        if k == "r_A":
            continue
        c, ls, lw = styles.get(k, ("#333333", "-", 1.5))
        ax.plot(r_centers, y, label=k, color=c, ls=ls, lw=lw)
    ax.set_title("(a) Intramolecular Pair Distribution h(r) @ 1200 K (30 ps)")
    ax.set_xlabel("Distance r (Å)")
    ax.set_ylabel("Normalized Probability")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.25)

    for ax, k, title in [
        (axes[0, 1], "alpha", "(b) Flexible Dihedral α"),
        (axes[1, 0], "beta",  "(c) Bridge Dihedral β"),
        (axes[1, 1], "gamma", "(d) Phenyl Dihedral γ"),
    ]:
        for m, y in dih_curves[k].items():
            if m == "deg":
                continue
            c, ls, lw = styles.get(m, ("#333333", "-", 1.5))
            ax.plot(d_centers, y, label=m, color=c, ls=ls, lw=lw)
        ax.set_title(title)
        ax.set_xlabel("Dihedral Angle (deg)")
        ax.set_ylabel("Normalized Probability")
        ax.set_xlim(-180, 180)
        ax.grid(alpha=0.25)

    plt.tight_layout()
    png_p = os.path.join(OUT_DIR, "p4_3bpa_md_30ps_check.png")
    plt.savefig(png_p, dpi=200)
    plt.close()
    print(f"\n汇总与诊断图已保存 -> {sum_csv} & {png_p}")


if __name__ == "__main__":
    main()