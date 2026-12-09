import os
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

import re
import time
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from ase import units
from ase.build import bulk
from ase.md.langevin import Langevin
from ase.md.verlet import VelocityVerlet
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from mace.calculators import mace_mp

CRYSTAL_CONFIGS = {
    "c-BN": {
        "formula": "BN",
        "crystalstructure": "zincblende",
        "a": 3.615,
        "d0": 3.615 * np.sqrt(3.0) / 4.0,  # 1.56534 A (matches Table S11c)
        "rdf_rmax": 3.50,                   # < L/2 = 3.615 A
    },
    "SiC": {
        "formula": "SiC",
        "crystalstructure": "zincblende",
        "a": 4.360,
        "d0": 4.360 * np.sqrt(3.0) / 4.0,  # 1.88794 A (matches Table S11c)
        "rdf_rmax": 4.20,                   # < L/2 = 4.360 A
    },
}


def resolve_path(project_root: Path, raw_p: str):
    p = Path(str(raw_p))
    if p.exists():
        return p.resolve()
    p2 = (project_root / p).resolve()
    return p2 if p2.exists() else None


def find_s9_paths(project_root: Path):
    s9_csv = project_root / "experiments" / "routeA_supplement" / "results" / "table_s9_raw.csv"
    df = pd.read_csv(s9_csv)
    path_col = next(c for c in df.columns if ".model" in str(df[c].iloc[0]).lower())
    method_col = "method" if "method" in df.columns else df.columns[0]
    seed_col = "seed" if "seed" in df.columns else None
    out = {}
    for _, r in df.iterrows():
        m = str(r[method_col])
        s = int(r[seed_col]) if seed_col else int(re.search(r"s(\d+)", str(r[path_col])).group(1))
        p = resolve_path(project_root, r[path_col])
        if p is not None:
            out[(m, s)] = p
    return out


def find_p1a_model(project_root: Path, need_ereg: bool, seed: int):
    tag_s = f"s{seed}"
    cands = []
    for p in (project_root / "models").rglob("*.model"):
        lp = str(p).lower()
        ln = p.name.lower()
        if "p1a" in lp and "n50" in ln and tag_s in ln and "sreg5e4" in ln:
            has_ereg = "ereg2e4" in ln
            if need_ereg and has_ereg:
                cands.append(p.resolve())
            elif (not need_ereg) and ("ereg" not in ln):
                cands.append(p.resolve())
    return sorted(cands)[0] if cands else None


def load_state_into_calc(calc, state_dict, device: str):
    model = calc.models[0]
    dtype = next(model.parameters()).dtype
    cast_sd = {
        k: (v.to(device=device, dtype=dtype) if v.is_floating_point() else v.to(device=device))
        for k, v in state_dict.items()
    }
    model.load_state_dict(cast_sd, strict=True)
    model.eval()
    calc.reset()


def build_supercell(cname: str, vel_seed: int = 42):
    cfg = CRYSTAL_CONFIGS[cname]
    atoms = bulk(cfg["formula"], cfg["crystalstructure"], a=cfg["a"], cubic=True).repeat((2, 2, 2))
    try:
        MaxwellBoltzmannDistribution(atoms, temperature_K=300.0, rng=np.random.default_rng(vel_seed))
    except TypeError:
        np.random.seed(vel_seed)
        MaxwellBoltzmannDistribution(atoms, temperature_K=300.0)
    Stationary(atoms)
    return atoms


def cubic_mic_distances(pos: np.ndarray, cell_lengths: np.ndarray):
    diff = pos[:, None, :] - pos[None, :, :]
    diff -= np.round(diff / cell_lengths[None, None, :]) * cell_lengths[None, None, :]
    dist = np.linalg.norm(diff, axis=-1)
    iu = np.triu_indices(len(pos), k=1)
    pair_dists = dist[iu]
    return pair_dists


def compute_rmsd_unwrapped(pos: np.ndarray, pos0: np.ndarray):
    disp = pos - pos0
    disp = disp - np.mean(disp, axis=0, keepdims=True)
    return float(np.sqrt(np.mean(np.sum(disp * disp, axis=1))))


def run_single_trajectory(
    calc,
    model_name: str,
    cname: str,
    nvt_steps: int,
    nve_steps: int,
    dt_fs: float,
    check_every: int,
    log_every: int,
    first_traj_flag: list,
):
    cfg = CRYSTAL_CONFIGS[cname]
    d0 = cfg["d0"]
    d_min_thresh = 0.65 * d0
    rmsd_thresh = 0.50 * d0
    temp_thresh = 1500.0
    fmax_thresh = 50.0  # eV/A = 50,000 meV/A

    atoms = build_supercell(cname, vel_seed=42)
    pos0 = atoms.get_positions().copy()
    cell_lengths = atoms.cell.lengths().copy()
    n_atoms = len(atoms)
    volume = float(atoms.get_volume())
    rho = n_atoms / volume

    atoms.calc = calc
    calc.reset()

    # RDF histogram setup
    r_edges = np.arange(0.50, cfg["rdf_rmax"] + 1e-9, 0.02)
    r_centers = 0.5 * (r_edges[:-1] + r_edges[1:])
    shell_vol = (4.0 / 3.0) * np.pi * (r_edges[1:] ** 3 - r_edges[:-1] ** 3)
    rdf_counts = np.zeros(len(r_centers), dtype=np.float64)
    rdf_frames = 0
    rdf_start_step = int(0.4 * nvt_steps)  # sample last 60% of NVT (2..5 ps for 5 ps NVT)

    logs = []
    collapsed = False
    collapse_stage = "none"
    collapse_ps = np.nan
    collapse_reason = "survived"
    min_d_seen = np.inf
    max_t_seen = 0.0
    max_f_seen = 0.0
    max_rmsd_seen = 0.0

    t0_wall = time.perf_counter()
    step_counter = [0]

    def inspect_state(stage: str, global_step: int, collect_rdf: bool):
        nonlocal collapsed, collapse_stage, collapse_ps, collapse_reason
        nonlocal min_d_seen, max_t_seen, max_f_seen, max_rmsd_seen, rdf_frames

        pos = atoms.get_positions()
        if not np.all(np.isfinite(pos)):
            collapsed = True
            collapse_stage = stage
            collapse_ps = global_step * dt_fs / 1000.0
            collapse_reason = "nan_positions"
            return False

        epot = float(atoms.get_potential_energy())
        forces = atoms.get_forces()
        ekin = float(atoms.get_kinetic_energy())
        if (not np.isfinite(epot)) or (not np.isfinite(ekin)) or (not np.all(np.isfinite(forces))):
            collapsed = True
            collapse_stage = stage
            collapse_ps = global_step * dt_fs / 1000.0
            collapse_reason = "nan_energy_or_forces"
            return False

        temp = float(atoms.get_temperature())
        fmax = float(np.max(np.linalg.norm(forces, axis=1)))
        pair_dists = cubic_mic_distances(pos, cell_lengths)
        dmin = float(np.min(pair_dists))
        rmsd = compute_rmsd_unwrapped(pos, pos0)

        min_d_seen = min(min_d_seen, dmin)
        max_t_seen = max(max_t_seen, temp)
        max_f_seen = max(max_f_seen, fmax)
        max_rmsd_seen = max(max_rmsd_seen, rmsd)

        t_ps = global_step * dt_fs / 1000.0
        if (global_step % log_every == 0) or (global_step <= 100 and global_step % check_every == 0):
            logs.append({
                "stage": stage,
                "step": global_step,
                "time_ps": t_ps,
                "temp_K": temp,
                "epot_eV_atom": epot / n_atoms,
                "ekin_eV_atom": ekin / n_atoms,
                "etot_eV_atom": (epot + ekin) / n_atoms,
                "d_min_A": dmin,
                "rmsd_A": rmsd,
                "fmax_eV_A": fmax,
            })

        if collect_rdf:
            hist, _ = np.histogram(pair_dists, bins=r_edges)
            rdf_counts[:] += hist
            rdf_frames += 1

        # Collapse criteria
        reason = None
        if dmin < d_min_thresh:
            reason = f"d_min<{d_min_thresh:.3f}A ({dmin:.3f}A)"
        elif temp > temp_thresh:
            reason = f"T>{temp_thresh:.0f}K ({temp:.1f}K)"
        elif fmax > fmax_thresh:
            reason = f"Fmax>{fmax_thresh:.0f}eV/A ({fmax:.1f}eV/A)"
        elif rmsd > rmsd_thresh:
            reason = f"RMSD>{rmsd_thresh:.3f}A ({rmsd:.3f}A)"

        if reason is not None:
            collapsed = True
            collapse_stage = stage
            collapse_ps = t_ps
            collapse_reason = reason
            return False
        return True

    # ---- Stage 1: NVT (300 K Langevin) ----
    try:
        dyn_nvt = Langevin(
            atoms,
            timestep=dt_fs * units.fs,
            temperature_K=300.0,
            friction=0.01 / units.fs,
            rng=np.random.default_rng(100),
        )
    except TypeError:
        np.random.seed(100)
        dyn_nvt = Langevin(
            atoms,
            timestep=dt_fs * units.fs,
            temperature_K=300.0,
            friction=0.01 / units.fs,
        )

    try:
        ok = inspect_state("NVT", 0, collect_rdf=False)
        for s in range(check_every, nvt_steps + 1, check_every):
            if not ok:
                break
            dyn_nvt.run(check_every)
            step_counter[0] = s
            collect_rdf = (s >= rdf_start_step) and (s % 40 == 0)
            ok = inspect_state("NVT", s, collect_rdf=collect_rdf)
            if first_traj_flag[0] and s == 200:
                dt_200 = time.perf_counter() - t0_wall
                ms_per_step = 1000.0 * dt_200 / 200.0
                est_one_min = ms_per_step * (nvt_steps + nve_steps) / 60000.0
                print(
                    f"  [Timing Probe] 64-atom {cname}: {ms_per_step:.2f} ms/step "
                    f"(~{est_one_min:.1f} min per surviving {(nvt_steps+nve_steps)*dt_fs/1000:.0f} ps trajectory)"
                )
                first_traj_flag[0] = False
    except Exception as e:
        collapsed = True
        collapse_stage = "NVT"
        collapse_ps = step_counter[0] * dt_fs / 1000.0
        collapse_reason = f"exception:{type(e).__name__}"

    # ---- Stage 2: NVE (VelocityVerlet, energy conservation) ----
    nve_survived = False
    if (not collapsed) and nve_steps > 0:
        Stationary(atoms)
        dyn_nve = VelocityVerlet(atoms, timestep=dt_fs * units.fs)
        try:
            ok = True
            for s_nve in range(check_every, nve_steps + 1, check_every):
                dyn_nve.run(check_every)
                gstep = nvt_steps + s_nve
                step_counter[0] = gstep
                ok = inspect_state("NVE", gstep, collect_rdf=False)
                if not ok:
                    break
            if not collapsed:
                nve_survived = True
        except Exception as e:
            collapsed = True
            collapse_stage = "NVE"
            collapse_ps = step_counter[0] * dt_fs / 1000.0
            collapse_reason = f"exception:{type(e).__name__}"

    elapsed_s = time.perf_counter() - t0_wall
    log_df = pd.DataFrame(logs)

    # Compute RDF
    if rdf_frames > 0:
        g_r = (2.0 * (rdf_counts / rdf_frames)) / (n_atoms * rho * shell_vol)
        # First peak position near d0
        peak_mask = (r_centers >= 0.75 * d0) & (r_centers <= 1.25 * d0)
        r_first_peak = float(r_centers[peak_mask][np.argmax(g_r[peak_mask])]) if np.any(peak_mask) else np.nan
    else:
        g_r = np.full_like(r_centers, np.nan)
        r_first_peak = np.nan

    rdf_df = pd.DataFrame({"r_A": r_centers, "g_r": g_r})

    # Compute NVT and NVE statistics
    nvt_late = log_df[(log_df["stage"] == "NVT") & (log_df["step"] >= rdf_start_step)]
    nvt_temp_mean = float(nvt_late["temp_K"].mean()) if len(nvt_late) > 0 else np.nan
    nvt_rmsd_mean = float(nvt_late["rmsd_A"].mean()) if len(nvt_late) > 0 else np.nan

    nve_df = log_df[log_df["stage"] == "NVE"]
    if len(nve_df) >= 10:
        t_nve = nve_df["time_ps"].to_numpy()
        e_mev = (nve_df["etot_eV_atom"].to_numpy() - nve_df["etot_eV_atom"].iloc[0]) * 1000.0
        nve_drift_slope = float(np.polyfit(t_nve, e_mev, 1)[0])  # meV/atom/ps
        nve_etot_std = float(np.std(e_mev))                      # meV/atom
        nve_temp_mean = float(nve_df["temp_K"].mean())
        nve_temp_std = float(nve_df["temp_K"].std())
    else:
        nve_drift_slope = np.nan
        nve_etot_std = np.nan
        nve_temp_mean = np.nan
        nve_temp_std = np.nan

    total_ps_completed = step_counter[0] * dt_fs / 1000.0 if collapsed else (nvt_steps + nve_steps) * dt_fs / 1000.0
    summary = {
        "crystal": cname,
        "model": model_name,
        "survived_full": (not collapsed),
        "survived_nvt": (collapse_stage != "NVT"),
        "survived_nve": nve_survived,
        "completed_ps": total_ps_completed,
        "collapse_stage": collapse_stage,
        "collapse_ps": collapse_ps,
        "collapse_reason": collapse_reason,
        "min_d_A": min_d_seen,
        "min_d_over_d0": min_d_seen / d0 if np.isfinite(min_d_seen) else np.nan,
        "max_temp_K": max_t_seen,
        "max_fmax_eV_A": max_f_seen,
        "max_rmsd_A": max_rmsd_seen,
        "nvt_late_temp_K": nvt_temp_mean,
        "nvt_late_rmsd_A": nvt_rmsd_mean,
        "rdf_first_peak_A": r_first_peak,
        "nve_drift_meV_atom_ps": nve_drift_slope,
        "nve_abs_drift_meV_atom_ps": abs(nve_drift_slope) if np.isfinite(nve_drift_slope) else np.nan,
        "nve_etot_std_meV_atom": nve_etot_std,
        "nve_temp_mean_K": nve_temp_mean,
        "nve_temp_std_K": nve_temp_std,
        "wall_sec": elapsed_s,
    }
    return summary, log_df, rdf_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--nvt_steps", type=int, default=5000, help="5000 steps = 5.0 ps at 1 fs")
    parser.add_argument("--nve_steps", type=int, default=5000, help="5000 steps = 5.0 ps at 1 fs")
    parser.add_argument("--dt_fs", type=float, default=1.0)
    parser.add_argument("--check_every", type=int, default=10)
    parser.add_argument("--log_every", type=int, default=20)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    project_root = Path(".").resolve()
    out_dir = project_root / "experiments" / "routeA_supplement" / "results" / "table_s13_md"
    out_dir.mkdir(parents=True, exist_ok=True)
    results_root = project_root / "experiments" / "routeA_supplement" / "results"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device} | Protocol: {args.nvt_steps*args.dt_fs/1000:.1f} ps NVT (300 K) + {args.nve_steps*args.dt_fs/1000:.1f} ps NVE | seed={args.seed}")

    # Load base MACE-MP-0-small calculator once
    calc = mace_mp(model="small", device=device, default_dtype="float32")
    base_sd = {k: v.detach().cpu().clone() for k, v in calc.models[0].state_dict().items()}

    s9_map = find_s9_paths(project_root)
    model_specs = [
        ("ZeroShot_small", None),
        (f"DirectMask_Shared_s{args.seed}", s9_map.get(("DirectMask_SharedAnchor", args.seed))),
        (f"Masked2D_LoRA_Shared_s{args.seed}", s9_map.get(("Masked2D_LoRA_Shared", args.seed))),
        (f"Tucker3D_Shared_s{args.seed}", find_p1a_model(project_root, need_ereg=False, seed=args.seed)),
        (f"Tucker3D_Dual_II_s{args.seed}", find_p1a_model(project_root, need_ereg=True, seed=args.seed)),
    ]

    for mname, mpath in model_specs:
        print(f"  Model [{mname}] -> {'ZeroShot base' if mpath is None else mpath.relative_to(project_root)}")
        if mname != "ZeroShot_small" and (mpath is None or not mpath.exists()):
            raise FileNotFoundError(f"Missing checkpoint for {mname}")

    summary_csv = results_root / "table_s13_md_stability_summary.csv"
    existing = {}
    if args.resume and summary_csv.exists():
        old_df = pd.read_csv(summary_csv)
        for _, r in old_df.iterrows():
            existing[(r["crystal"], r["model"])] = r.to_dict()

    all_rows = []
    first_traj_flag = [True]

    for cname in ("c-BN", "SiC"):
        print(f"\n================ Crystal: {cname} (64-atom 2x2x2 zincblende) ================")
        for mname, mpath in model_specs:
            key = (cname, mname)
            log_path = out_dir / f"md_{cname.replace('-', '')}_{mname}_timeseries.csv"
            rdf_path = out_dir / f"md_{cname.replace('-', '')}_{mname}_rdf.csv"

            if args.resume and key in existing and log_path.exists() and rdf_path.exists():
                print(f"  [Resume skip] {cname} | {mname} (completed={existing[key]['completed_ps']:.2f} ps)")
                all_rows.append(existing[key])
                continue

            if mpath is None:
                load_state_into_calc(calc, base_sd, device)
            else:
                ckpt_obj = torch.load(str(mpath), map_location="cpu", weights_only=False)
                ckpt_sd = {k: v.detach().cpu() for k, v in ckpt_obj.state_dict().items()}
                load_state_into_calc(calc, ckpt_sd, device)

            print(f"  Running {cname} | {mname} ...")
            srow, log_df, rdf_df = run_single_trajectory(
                calc=calc,
                model_name=mname,
                cname=cname,
                nvt_steps=args.nvt_steps,
                nve_steps=args.nve_steps,
                dt_fs=args.dt_fs,
                check_every=args.check_every,
                log_every=args.log_every,
                first_traj_flag=first_traj_flag,
            )
            log_df.to_csv(log_path, index=False)
            rdf_df.to_csv(rdf_path, index=False)
            all_rows.append(srow)

            # Flush incremental summary
            pd.DataFrame(all_rows).to_csv(summary_csv, index=False)
            status = "SURVIVED" if srow["survived_full"] else f"COLLAPSED@{srow['collapse_ps']:.2f}ps ({srow['collapse_reason']})"
            print(
                f"    -> {status} | min_d/d0={srow['min_d_over_d0']:.3f} | "
                f"NVE drift={srow['nve_drift_meV_atom_ps']:.3f} meV/atom/ps | "
                f"T_NVE={srow['nve_temp_mean_K']:.1f} K | wall={srow['wall_sec']:.1f}s"
            )

    # Compute RDF MAE against ZeroShot_small for each crystal
    res_df = pd.DataFrame(all_rows)
    rdf_maes = []
    for _, r in res_df.iterrows():
        cname, mname = r["crystal"], r["model"]
        base_rdf = pd.read_csv(out_dir / f"md_{cname.replace('-', '')}_ZeroShot_small_rdf.csv")["g_r"].to_numpy()
        mod_rdf = pd.read_csv(out_dir / f"md_{cname.replace('-', '')}_{mname}_rdf.csv")["g_r"].to_numpy()
        if np.all(np.isfinite(mod_rdf)) and np.all(np.isfinite(base_rdf)):
            rdf_maes.append(float(np.mean(np.abs(mod_rdf - base_rdf))))
        else:
            rdf_maes.append(np.nan)
    res_df["rdf_mae_vs_zeroshot"] = rdf_maes
    res_df.to_csv(summary_csv, index=False)

    # Write clean Markdown report
    md_lines = [
        "# Table S13 | 64-Atom Crystal MD Stability Audit (5 ps 300 K NVT + 5 ps NVE)\n",
        "| Crystal | Model | Status | Completed (ps) | min d / d0 | max T (K) | RDF 1st peak (Å) | RDF MAE vs Base | NVE drift (meV/atom/ps) | NVE E_tot std (meV/atom) | Wall (s) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in res_df.iterrows():
        st = "Survived" if r["survived_full"] else f"Collapsed ({r['collapse_stage']}: {r['collapse_reason']})"
        fmt = lambda v, s: f"{v:{s}}" if pd.notna(v) else "—"
        md_lines.append(
            f"| {r['crystal']} | {r['model']} | {st} | {r['completed_ps']:.2f} | "
            f"{fmt(r['min_d_over_d0'], '.3f')} | {fmt(r['max_temp_K'], '.1f')} | "
            f"{fmt(r['rdf_first_peak_A'], '.2f')} | {fmt(r['rdf_mae_vs_zeroshot'], '.3f')} | "
            f"{fmt(r['nve_drift_meV_atom_ps'], '+.3f')} | {fmt(r['nve_etot_std_meV_atom'], '.3f')} | {r['wall_sec']:.1f} |"
        )
    md_text = "\n".join(md_lines) + "\n"
    md_path = results_root / "TableS13_MD_Stability.md"
    md_path.write_text(md_text, encoding="utf-8")
    print("\n" + md_text)
    print(f"[DONE] Saved {summary_csv} and {md_path}")


if __name__ == "__main__":
    main()