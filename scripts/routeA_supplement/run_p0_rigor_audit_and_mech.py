import os
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

import sys
import time
import copy
import tempfile
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from ase import units
from ase.build import bulk
from ase.md.langevin import Langevin
from ase.md.verlet import VelocityVerlet
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary, ZeroRotation
from mace.calculators import mace_mp, MACECalculator

ELEM_KEY_TOKENS = ("node_embedding", "skip_tp", "symmetric_contractions")
E0_KEY_TOKENS = ("atomic_energies",)
ACTIVE_Z_3BPA = {1, 6, 7, 8}
ACTIVE_Z_ACAC = {1, 6, 8}
ACTIVE_Z_LIPS = {3, 15, 16}


def classify_param(name: str) -> str:
    lname = name.lower()
    if any(t in lname for t in E0_KEY_TOKENS):
        return "e0"
    if any(t in lname for t in ELEM_KEY_TOKENS):
        return "elem"
    return "shared"


def extract_module(obj):
    if isinstance(obj, torch.nn.Module):
        return obj
    if hasattr(obj, "models") and len(obj.models) > 0:
        return obj.models[0]
    return None


def get_z_list(model):
    if hasattr(model, "atomic_numbers"):
        return [int(z) for z in model.atomic_numbers.detach().cpu().tolist()]
    return list(range(1, 90))


def get_exact_checkpoints(project_root: Path):
    mroot = project_root / "models"
    return {
        "small_tucker_shared_s42": mroot / "p1a_multiseed" / "Tucker3D_SReg5e4_n50_s42.model",
        "small_tucker_shared_s43": mroot / "p1a_multiseed" / "Tucker3D_SReg5e4_n50_s43.model",
        "small_tucker_shared_s44": mroot / "p1a_multiseed" / "Tucker3D_SReg5e4_n50_s44.model",
        "small_tucker_dual2_s42": mroot / "p1a_multiseed" / "Tucker3D_SReg5e4_EReg2e4_n50_s42.model",
        "small_tucker_dual2_s43": mroot / "p1a_multiseed" / "Tucker3D_SReg5e4_EReg2e4_n50_s43.model",
        "small_tucker_dual2_s44": mroot / "p1a_multiseed" / "Tucker3D_SReg5e4_EReg2e4_n50_s44.model",
        "medium_tucker_shared_s43": mroot / "routeA_s10_mace_mp0_medium" / "Shared_anchor_n50_s43.model",
        "strictzero_acac": mroot / "p1b_acac" / "Tucker3D_StrictZero_n50_s42.model",
        "strictzero_lips": mroot / "p2a_lips" / "Tucker3D_StrictZero_n50_s42.model",
    }


def make_f64_calc_from_module(module_f64, tmp_dir: Path, tag: str, device="cpu"):
    tmp_path = tmp_dir / f"{tag}.model"
    torch.save(module_f64, str(tmp_path))
    return MACECalculator(model_paths=str(tmp_path), device=device, default_dtype="float64")


def get_ref_forces(atoms):
    for key in ("forces", "REF_forces", "force"):
        if key in atoms.arrays:
            return np.asarray(atoms.arrays[key], dtype=np.float64)
    return np.asarray(atoms.get_forces(), dtype=np.float64)


def df_to_md(df: pd.DataFrame) -> str:
    if df is None or len(df) == 0:
        return "_No records._"
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        vals = []
        for v in r:
            if isinstance(v, float):
                vals.append(f"{v:.6g}" if (abs(v) < 1e-2 and v != 0.0) else f"{v:.4f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# PART 1: Anomaly Checkpoint Zero-Mask Audit & Float64 Finite-Difference Forces
# ---------------------------------------------------------------------------
def run_part1_audits(ckpts, qe_bn_frames, tmp_dir: Path, out_dir: Path):
    print("\n=== [PART 1] Anomaly Checkpoint Mask Audit & Float64 Finite-Difference Force Verification ===")
    base_small_calc = mace_mp(model="small", device="cpu", default_dtype="float64")
    base_small_mod = extract_module(base_small_calc).eval()
    z_list_small = get_z_list(base_small_mod)

    base_med_calc = mace_mp(model="medium", device="cpu", default_dtype="float64")
    base_med_mod = extract_module(base_med_calc).eval()
    z_list_med = get_z_list(base_med_mod)

    audit_targets = [
        ("Small_Tucker_Shared_s42", ckpts["small_tucker_shared_s42"], base_small_mod, z_list_small, ACTIVE_Z_3BPA),
        ("Small_Tucker_Shared_s43", ckpts["small_tucker_shared_s43"], base_small_mod, z_list_small, ACTIVE_Z_3BPA),
        ("Small_Tucker_Shared_s44", ckpts["small_tucker_shared_s44"], base_small_mod, z_list_small, ACTIVE_Z_3BPA),
        ("Medium_Tucker_Shared_s43", ckpts["medium_tucker_shared_s43"], base_med_mod, z_list_med, ACTIVE_Z_3BPA),
        ("StrictZero_AcAc_s42", ckpts["strictzero_acac"], base_small_mod, z_list_small, ACTIVE_Z_ACAC),
        ("StrictZero_LiPS_s42", ckpts["strictzero_lips"], base_small_mod, z_list_small, ACTIVE_Z_LIPS),
    ]

    mask_rows = []
    for label, path, bmod, z_list, active_z in audit_targets:
        if path is None or not path.exists():
            print(f"  [Skip] {label} (missing {path})")
            continue
        amod = extract_module(torch.load(str(path), map_location="cpu", weights_only=False)).eval()
        bp = dict(bmod.named_parameters())
        ap = dict(amod.named_parameters())
        n_elem = len(z_list)
        inactive_idx = [i for i, z in enumerate(z_list) if z not in active_z]

        max_inactive = 0.0
        max_shared = 0.0
        max_elem_active = 0.0
        checked_layers = 0
        for k, w0 in bp.items():
            if k not in ap or ap[k].shape != w0.shape:
                continue
            cat = classify_param(k)
            # Align base parameter to checkpoint's native stored dtype (float32) to check exact storage invariance
            w0_aligned = w0.detach().cpu().to(ap[k].dtype)
            diff = torch.abs(ap[k].detach().cpu() - w0_aligned).to(torch.float64)
            if cat == "shared":
                max_shared = max(max_shared, float(diff.max().item()))
            elif cat == "elem":
                checked_layers += 1
                max_elem_active = max(max_elem_active, float(diff.max().item()))
                for axis, dim in enumerate(w0.shape):
                    if dim == n_elem:
                        sl = torch.index_select(diff, axis, torch.tensor(inactive_idx, dtype=torch.long))
                        max_inactive = max(max_inactive, float(sl.max().item()))
                        break

        mask_rows.append({
            "checkpoint": label,
            "path": str(path.name),
            "checked_elem_layers": checked_layers,
            "inactive_species_count": len(inactive_idx),
            "max_abs_dW_inactive": max_inactive,
            "max_abs_dW_shared": max_shared,
            "max_abs_dW_elem_active": max_elem_active,
        })
        print(
            f"  [Mask Audit] {label}: layers={checked_layers}, "
            f"max|dW_inactive|={max_inactive:.3e}, max|dW_shared|={max_shared:.3e}, max|dW_elem|={max_elem_active:.3e}"
        )

    mask_df = pd.DataFrame(mask_rows)
    mask_df.to_csv(out_dir / "p0_anomaly_mask_audit.csv", index=False)

    # Float64 central finite-difference force verification on c-BN frame 0 for Small Tucker Shared s43 & s42
    fd_rows = []
    test_frame = qe_bn_frames[0].copy()
    for label, key in (("Small_Tucker_Shared_s43", "small_tucker_shared_s43"), ("Small_Tucker_Shared_s42", "small_tucker_shared_s42")):
        p = ckpts[key]
        if not p.exists():
            continue
        amod = extract_module(torch.load(str(p), map_location="cpu", weights_only=False)).double().eval()
        calc64 = make_f64_calc_from_module(amod, tmp_dir, f"{label}_f64", device="cpu")

        at0 = test_frame.copy()
        at0.calc = calc64
        f_ad = np.asarray(at0.get_forces(), dtype=np.float64) * 1000.0  # meV/A

        for h in (1e-3, 5e-4, 1e-4):
            f_fd = np.zeros_like(f_ad)
            pos0 = test_frame.get_positions().copy()
            for i in range(len(test_frame)):
                for alpha in range(3):
                    ap_plus = test_frame.copy()
                    pos_p = pos0.copy()
                    pos_p[i, alpha] += h
                    ap_plus.set_positions(pos_p)
                    ap_plus.calc = calc64
                    ep = float(ap_plus.get_potential_energy())

                    ap_minus = test_frame.copy()
                    pos_m = pos0.copy()
                    pos_m[i, alpha] -= h
                    ap_minus.set_positions(pos_m)
                    ap_minus.calc = calc64
                    em = float(ap_minus.get_potential_energy())

                    f_fd[i, alpha] = -((ep - em) / (2.0 * h)) * 1000.0  # meV/A

            err = np.abs(f_ad - f_fd)
            max_err = float(err.max())
            mae_err = float(err.mean())
            rel_err = float(np.linalg.norm(f_ad - f_fd) / max(np.linalg.norm(f_ad), 1e-12))
            fd_rows.append({
                "checkpoint": label,
                "step_h_A": h,
                "max_AD_force_meV_A": float(np.abs(f_ad).max()),
                "max_abs_diff_meV_A": max_err,
                "mae_diff_meV_A": mae_err,
                "rel_L2_diff": rel_err,
            })
            print(
                f"  [FD Force Check] {label} h={h:.0e} A: max|F_AD|={np.abs(f_ad).max():.1f} meV/A | "
                f"max|F_AD-F_FD|={max_err:.3e} meV/A | rel_L2={rel_err:.3e}"
            )

    fd_df = pd.DataFrame(fd_rows)
    fd_df.to_csv(out_dir / "p0_float64_fd_force_check.csv", index=False)
    return mask_df, fd_df


# ---------------------------------------------------------------------------
# PART 2: 3-Seed Branch Interpolation W(t) & Directional Sensitivity S_e(t)
# ---------------------------------------------------------------------------
def run_part2_multiseed_interp(ckpts, qe_bn_frames, qe_sic_frames, tmp_dir: Path, out_dir: Path, device="cuda"):
    print("\n=== [PART 2] 3-Seed (42, 43, 44) Continuous Branch Interpolation W(t) & Directional Sensitivity S_e(t) ===")
    base_calc = mace_mp(model="small", device=device, default_dtype="float64")
    base_mod = extract_module(base_calc).double().eval()
    bp = {k: v.detach().cpu().to(torch.float64) for k, v in base_mod.named_parameters()}

    bn_base_f = []
    for at in qe_bn_frames:
        a = at.copy(); a.calc = base_calc
        bn_base_f.append(np.asarray(a.get_forces(), dtype=np.float64) * 1000.0)
    sic_base_f = []
    for at in qe_sic_frames:
        a = at.copy(); a.calc = base_calc
        sic_base_f.append(np.asarray(a.get_forces(), dtype=np.float64) * 1000.0)

    bn_pbe_f = [get_ref_forces(at) * 1000.0 for at in qe_bn_frames]

    t_grid = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    delta_t = 1e-3
    interp_rows = []

    for seed in (42, 43, 44):
        p = ckpts[f"small_tucker_shared_s{seed}"]
        if not p.exists():
            raise FileNotFoundError(f"Missing checkpoint: {p}")
        amod = extract_module(torch.load(str(p), map_location="cpu", weights_only=False)).double().eval()
        ap = {k: v.detach().cpu().to(torch.float64) for k, v in amod.named_parameters()}

        dW_e_norm = float(np.sqrt(sum(float(torch.sum((ap[k] - bp[k]) ** 2).item()) for k in bp if classify_param(k) == "elem")))
        dW_s_norm = float(np.sqrt(sum(float(torch.sum((ap[k] - bp[k]) ** 2).item()) for k in bp if classify_param(k) == "shared")))

        def build_calc_at_t(t_val: float, tag_suffix: str):
            m_copy = copy.deepcopy(base_mod).cpu().double()
            sd = m_copy.state_dict()
            for k in bp:
                cat = classify_param(k)
                if cat in ("e0", "shared"):
                    sd[k] = ap[k].clone()
                else:
                    sd[k] = bp[k] + t_val * (ap[k] - bp[k])
            m_copy.load_state_dict(sd)
            return make_f64_calc_from_module(m_copy, tmp_dir, f"interp_s{seed}_{tag_suffix}", device=device)

        for t_val in t_grid:
            calc_t = build_calc_at_t(t_val, f"t{int(round(t_val*10))}")
            calc_tp = build_calc_at_t(t_val + delta_t, f"tp{int(round(t_val*10))}")
            calc_tm = build_calc_at_t(t_val - delta_t, f"tm{int(round(t_val*10))}")

            bn_all_pbe_errs = []
            bn_frz_drifts = []
            bn_frz_sens_sq = []

            for idx, at in enumerate(qe_bn_frames):
                m_frz = (np.array(at.get_atomic_numbers()) == 5)
                a0 = at.copy(); a0.calc = calc_t
                f0 = np.asarray(a0.get_forces(), dtype=np.float64) * 1000.0

                ap_ = at.copy(); ap_.calc = calc_tp
                fp = np.asarray(ap_.get_forces(), dtype=np.float64) * 1000.0

                am_ = at.copy(); am_.calc = calc_tm
                fm = np.asarray(am_.get_forces(), dtype=np.float64) * 1000.0

                bn_all_pbe_errs.append(float(np.abs(f0 - bn_pbe_f[idx]).mean()))
                bn_frz_drifts.append(float(np.abs(f0[m_frz] - bn_base_f[idx][m_frz]).mean()))

                dF_dt_frz = (fp[m_frz] - fm[m_frz]) / (2.0 * delta_t)
                bn_frz_sens_sq.append(float(np.mean(dF_dt_frz ** 2)))

            sic_frz_drifts = []
            for idx, at in enumerate(qe_sic_frames):
                m_frz = (np.array(at.get_atomic_numbers()) == 14)
                a0 = at.copy(); a0.calc = calc_t
                f0 = np.asarray(a0.get_forces(), dtype=np.float64) * 1000.0
                sic_frz_drifts.append(float(np.abs(f0[m_frz] - sic_base_f[idx][m_frz]).mean()))

            sens_rms_t = float(np.sqrt(np.mean(bn_frz_sens_sq)))
            sens_per_unit_norm = sens_rms_t / max(dW_e_norm, 1e-12)

            interp_rows.append({
                "seed": seed,
                "dW_elem_F": dW_e_norm,
                "dW_shared_F": dW_s_norm,
                "t": t_val,
                "cBN_all_PBE_MAE": float(np.mean(bn_all_pbe_errs)),
                "cBN_frzB_drift": float(np.mean(bn_frz_drifts)),
                "SiC_frzSi_drift": float(np.mean(sic_frz_drifts)),
                "S_e_frzB_RMS_meV_A": sens_rms_t,
                "directional_gain_J_eff": sens_per_unit_norm,
            })
            print(
                f"  [Interp s={seed} t={t_val:.1f}] cBN_PBE={np.mean(bn_all_pbe_errs):7.1f} | "
                f"cBN_B_drift={np.mean(bn_frz_drifts):7.1f} | SiC_Si_drift={np.mean(sic_frz_drifts):6.1f} | "
                f"S_e={sens_rms_t:7.1f} (J_eff={sens_per_unit_norm:.2f})"
            )

    interp_df = pd.DataFrame(interp_rows)
    interp_df.to_csv(out_dir / "p0_multiseed_branch_interpolation.csv", index=False)

    sum_rows = []
    for t_val, g in interp_df.groupby("t"):
        sum_rows.append({
            "t": t_val,
            "cBN_all_PBE_mean": float(g["cBN_all_PBE_MAE"].mean()),
            "cBN_all_PBE_sd": float(g["cBN_all_PBE_MAE"].std(ddof=1)),
            "cBN_frzB_drift_mean": float(g["cBN_frzB_drift"].mean()),
            "cBN_frzB_drift_sd": float(g["cBN_frzB_drift"].std(ddof=1)),
            "SiC_frzSi_drift_mean": float(g["SiC_frzSi_drift"].mean()),
            "SiC_frzSi_drift_sd": float(g["SiC_frzSi_drift"].std(ddof=1)),
            "S_e_mean": float(g["S_e_frzB_RMS_meV_A"].mean()),
            "J_eff_mean": float(g["directional_gain_J_eff"].mean()),
        })
    sum_df = pd.DataFrame(sum_rows)
    sum_df.to_csv(out_dir / "p0_multiseed_branch_interpolation_summary.csv", index=False)
    return interp_df, sum_df


# ---------------------------------------------------------------------------
# PART 3: Crystal MD Timestep Sensitivity (0.25/0.5 fs) & Multi-Seed (42, 43, 44)
# ---------------------------------------------------------------------------
def build_cbn_supercell():
    a = 3.615
    d0 = a * np.sqrt(3.0) / 4.0
    cell = bulk("BN", "zincblende", a=a, cubic=True) * (2, 2, 2)
    return cell, d0


def min_nn_ratio(atoms, d0):
    dists = atoms.get_all_distances(mic=True)
    np.fill_diagonal(dists, np.inf)
    return float(dists.min() / d0)


def run_single_cbn_md(calc, label: str, dt_fs: float, nvt_ps=5.0, nve_ps=5.0, md_seed=2026):
    t0 = time.perf_counter()
    atoms, d0 = build_cbn_supercell()
    pos_init = atoms.get_positions().copy()
    atoms.calc = calc

    rng = np.random.default_rng(md_seed)
    MaxwellBoltzmannDistribution(atoms, temperature_K=300.0, rng=rng)
    Stationary(atoms)
    ZeroRotation(atoms)

    nvt_steps = int(round(nvt_ps * 1000.0 / dt_fs))
    nve_steps = int(round(nve_ps * 1000.0 / dt_fs))
    check_every = max(1, int(round(10.0 / dt_fs)))

    status = "Survived"
    completed_ps = 0.0
    min_ratio_seen = min_nn_ratio(atoms, d0)
    max_T_seen = float(atoms.get_temperature())
    nve_energies = []
    nve_times = []

    def check_health():
        nonlocal min_ratio_seen, max_T_seen, status
        T_now = float(atoms.get_temperature())
        r_now = min_nn_ratio(atoms, d0)
        f_now = atoms.get_forces()
        rmsd = float(np.sqrt(np.mean(np.sum((atoms.get_positions() - pos_init) ** 2, axis=1))))
        min_ratio_seen = min(min_ratio_seen, r_now)
        max_T_seen = max(max_T_seen, T_now)
        if not np.isfinite(T_now) or not np.all(np.isfinite(f_now)):
            status = "Collapsed (non-finite)"
            return False
        if T_now > 1500.0:
            status = f"Collapsed (NVT/NVE: T>1500K ({T_now:.1f}K))"
            return False
        if r_now < 0.65:
            status = f"Collapsed (d_min={r_now:.3f} d0)"
            return False
        if float(np.abs(f_now).max()) > 50.0:
            status = f"Collapsed (F_max={np.abs(f_now).max():.1f} eV/A)"
            return False
        if rmsd > 0.50 * d0:
            status = f"Collapsed (RMSD={rmsd/d0:.3f} d0)"
            return False
        return True

    try:
        dyn_nvt = Langevin(atoms, timestep=dt_fs * units.fs, temperature_K=300.0, friction=0.01 / units.fs, rng=rng)
        for st in range(1, nvt_steps + 1):
            dyn_nvt.run(1)
            completed_ps = st * dt_fs / 1000.0
            if st % check_every == 0 or st == nvt_steps:
                if not check_health():
                    break

        if status == "Survived":
            dyn_nve = VelocityVerlet(atoms, timestep=dt_fs * units.fs)
            for st in range(1, nve_steps + 1):
                dyn_nve.run(1)
                completed_ps = nvt_ps + st * dt_fs / 1000.0
                if st % check_every == 0 or st == nve_steps:
                    if not check_health():
                        break
                    etot_mev_atom = float(atoms.get_total_energy()) * 1000.0 / len(atoms)
                    nve_energies.append(etot_mev_atom)
                    nve_times.append(st * dt_fs / 1000.0)
    except Exception as exc:
        status = f"Collapsed (Exception: {type(exc).__name__})"

    nve_drift = np.nan
    nve_sd = np.nan
    if len(nve_energies) >= 5:
        slope, _ = np.polyfit(nve_times, nve_energies, 1)
        nve_drift = float(slope)
        nve_sd = float(np.std(nve_energies, ddof=1))

    wall = time.perf_counter() - t0
    print(
        f"  [MD c-BN] {label} (dt={dt_fs} fs): {status} | completed={completed_ps:.3f} ps | "
        f"min_d/d0={min_ratio_seen:.3f} | max_T={max_T_seen:.1f} K | wall={wall:.1f}s"
    )
    return {
        "crystal": "c-BN",
        "model": label,
        "dt_fs": dt_fs,
        "status": status,
        "completed_ps": completed_ps,
        "min_d_over_d0": min_ratio_seen,
        "max_T_K": max_T_seen,
        "nve_drift_meV_atom_ps": nve_drift,
        "nve_Etot_SD_meV_atom": nve_sd,
        "wall_sec": wall,
    }


def run_part3_md_checks(ckpts, out_dir: Path, device="cuda"):
    print("\n=== [PART 3] c-BN MD Timestep Sensitivity (0.25/0.5 fs) & Multi-Seed (42, 43, 44) Stability ===")
    md_rows = []

    p43 = ckpts["small_tucker_shared_s43"]
    if p43.exists():
        calc43 = MACECalculator(model_paths=str(p43), device=device, default_dtype="float32")
        for dt in (0.25, 0.50):
            md_rows.append(run_single_cbn_md(calc43, "Small_Tucker_Shared_s43", dt_fs=dt))

    for mtype, prefix in (("Shared", "small_tucker_shared_s"), ("Dual_II", "small_tucker_dual2_s")):
        for seed in (42, 43, 44):
            p = ckpts[f"{prefix}{seed}"]
            if not p.exists():
                continue
            calc = MACECalculator(model_paths=str(p), device=device, default_dtype="float32")
            md_rows.append(run_single_cbn_md(calc, f"Small_Tucker_{mtype}_s{seed}", dt_fs=1.0))

    md_df = pd.DataFrame(md_rows)
    md_df.to_csv(out_dir / "p0_cbn_md_timestep_and_multiseed.csv", index=False)
    return md_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip_md", action="store_true", help="Run Part 1 and Part 2 only (~30s)")
    args = parser.parse_args()

    project_root = Path(".").resolve()
    supp_dir = project_root / "experiments" / "routeA_supplement"
    out_dir = supp_dir / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    if str(supp_dir) not in sys.path:
        sys.path.insert(0, str(supp_dir))

    import run_table_s10_medium_backbone as s10

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpts = get_exact_checkpoints(project_root)
    print("[Resolved Checkpoints]:")
    for k, v in ckpts.items():
        print(f"  {k}: {v} (exists={v.exists()})")

    qe_bn_frames = s10.read(str(project_root / s10.QE_FILES["BN"][0]), index=":")
    qe_sic_frames = s10.read(str(project_root / s10.QE_FILES["SiC"][0]), index=":")

    with tempfile.TemporaryDirectory() as td:
        tmp_dir = Path(td)
        mask_df, fd_df = run_part1_audits(ckpts, qe_bn_frames, tmp_dir, out_dir)
        interp_df, interp_sum_df = run_part2_multiseed_interp(
            ckpts, qe_bn_frames, qe_sic_frames, tmp_dir, out_dir, device=device
        )

    md_df = None
    if not args.skip_md:
        md_df = run_part3_md_checks(ckpts, out_dir, device=device)

    md_lines = [
        "# P0+ Rigor Audit, Multi-Seed Interpolation & Crystal MD Verification\n",
        "## 1A. Anomaly Checkpoint Inactive-Species Zero-Mask Audit\n",
        df_to_md(mask_df),
        "\n## 1B. Float64 Central Finite-Difference Force Verification (c-BN Frame 0)\n",
        df_to_md(fd_df),
        "\n## 2A. 3-Seed (42, 43, 44) Continuous Branch Interpolation W(t) & Directional Sensitivity S_e(t)\n",
        df_to_md(interp_df),
        "\n## 2B. 3-Seed Interpolation Summary (Mean & Sample SD)\n",
        df_to_md(interp_sum_df),
    ]
    if md_df is not None:
        md_lines.append("\n## 3. c-BN 64-Atom MD Timestep Sensitivity (0.25/0.5 fs) & Multi-Seed (42, 43, 44) Check\n")
        md_lines.append(df_to_md(md_df))

    report_path = out_dir / "P0_Rigor_Audit_and_Mech.md"
    report_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\n[DONE] Full P0+ report saved to {report_path}")


if __name__ == "__main__":
    main()