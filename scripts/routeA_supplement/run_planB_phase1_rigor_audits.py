import os
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

import sys
import json
import hashlib
import platform
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import ase
import e3nn
import mace
from mace.calculators import mace_mp, MACECalculator

ELEM_KEY_TOKENS = ("node_embedding", "skip_tp", "symmetric_contractions")
E0_KEY_TOKENS = ("atomic_energies",)
ACTIVE_Z_3BPA = {1, 6, 7, 8}
ACTIVE_Z_ACAC = {1, 6, 8}
ACTIVE_Z_LIPS = {3, 15, 16}
TRAPZ = getattr(np, "trapezoid", np.trapz)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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


def classify_param(name: str) -> str:
    lname = name.lower()
    if any(t in lname for t in E0_KEY_TOKENS):
        return "e0"
    if any(t in lname for t in ELEM_KEY_TOKENS):
        return "elem"
    return "shared"


def df_to_md(df: pd.DataFrame) -> str:
    if df is None or len(df) == 0:
        return "_No records._"
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        vals = []
        for v in r:
            if isinstance(v, float):
                vals.append(f"{v:.4e}" if (abs(v) < 1e-2 and v != 0.0) else f"{v:.4f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# PART 1: Full Layer-Resolved (Explicit + Flattened Axes) Zero-Mask Audit
# ---------------------------------------------------------------------------
def audit_single_checkpoint_full_axes(amod, bmod, z_list, active_z):
    """
    Decodes BOTH explicit element axes (symmetric_contractions) AND flattened
    e3nn instruction axes (node_embedding.linear, interactions.*.skip_tp)
    so 100% of element-indexed tensors in Small (L=0) and Medium (L=1) are verified.
    """
    n_elem = len(z_list)
    inactive_idx = torch.tensor([i for i, z in enumerate(z_list) if z not in active_z], dtype=torch.long)
    active_idx = torch.tensor([i for i, z in enumerate(z_list) if z in active_z], dtype=torch.long)

    bmods = dict(bmod.named_modules())
    bp = dict(bmod.named_parameters())
    ap = dict(amod.named_parameters())

    accounted = set()
    decoded_layers = 0
    explicit_layers = 0
    flattened_layers = 0
    max_inactive = 0.0
    max_active_elem = 0.0
    max_shared = 0.0
    unclassified_changed = []

    # 1) Decode e3nn Linear (node_embedding) and TensorProduct (skip_tp) via instructions
    for mname, am in amod.named_modules():
        if not any(tok in mname.lower() for tok in ("node_embedding", "skip_tp")):
            continue
        if not hasattr(am, "weight") or not hasattr(am, "instructions"):
            continue
        pname = f"{mname}.weight"
        if pname not in ap or pname not in bp:
            continue

        w_a = ap[pname].detach().cpu()
        w_0 = bp[pname].detach().cpu().to(w_a.dtype)
        diff_flat = torch.abs(w_a - w_0).to(torch.float64).reshape(-1)

        # Determine expected species axis per instruction
        # node_embedding.linear: irreps_in = 89x0e -> path_shape = (89, out_mul) -> axis 0
        # skip_tp: irreps_in2 = 89x0e -> path_shape = (in1_mul, 89, out_mul) -> axis 1
        cursor = 0
        matched_paths = 0
        for ins in am.instructions:
            has_w = getattr(ins, "has_weight", True)
            if not has_w:
                continue
            pshape = tuple(ins.path_shape)
            numel = int(np.prod(pshape))
            block = diff_flat[cursor:cursor + numel].reshape(pshape)
            cursor += numel

            if "node_embedding" in mname.lower():
                sp_axis = 0
            else:
                sp_axis = 1
            if pshape[sp_axis] != n_elem:
                # Fallback: locate unique axis matching n_elem
                cand = [ax for ax, d in enumerate(pshape) if d == n_elem]
                if not cand:
                    raise RuntimeError(f"Could not find species axis (dim={n_elem}) in {pname} path_shape={pshape}")
                sp_axis = cand[0]

            sl_inact = torch.index_select(block, sp_axis, inactive_idx)
            sl_act = torch.index_select(block, sp_axis, active_idx)
            max_inactive = max(max_inactive, float(sl_inact.max().item()))
            max_active_elem = max(max_active_elem, float(sl_act.max().item()))
            matched_paths += 1

        if cursor != diff_flat.numel():
            raise RuntimeError(f"Weight size mismatch decoding {pname}: consumed {cursor} vs total {diff_flat.numel()}")

        accounted.add(pname)
        decoded_layers += 1
        flattened_layers += 1

    # 2) Decode remaining parameters: explicit-axis symmetric_contractions, shared, e0
    for pname, w_0_raw in bp.items():
        if pname in accounted or pname not in ap or ap[pname].shape != w_0_raw.shape:
            continue
        w_a = ap[pname].detach().cpu()
        w_0 = w_0_raw.detach().cpu().to(w_a.dtype)
        diff = torch.abs(w_a - w_0).to(torch.float64)
        cat = classify_param(pname)

        if cat == "e0":
            accounted.add(pname)
            continue
        elif cat == "elem":
            cand = [ax for ax, d in enumerate(w_a.shape) if d == n_elem]
            if not cand:
                raise RuntimeError(f"Unresolved element-like tensor: {pname} shape={tuple(w_a.shape)}")
            sp_axis = cand[0]
            sl_inact = torch.index_select(diff, sp_axis, inactive_idx)
            sl_act = torch.index_select(diff, sp_axis, active_idx)
            max_inactive = max(max_inactive, float(sl_inact.max().item()))
            max_active_elem = max(max_active_elem, float(sl_act.max().item()))
            accounted.add(pname)
            decoded_layers += 1
            explicit_layers += 1
        else:
            max_shared = max(max_shared, float(diff.max().item()))
            accounted.add(pname)
            # Sanity check: ensure no hidden species-indexed parameter outside ELEM_KEY_TOKENS
            if n_elem in w_a.shape and float(diff.max().item()) > 0.0:
                unclassified_changed.append(f"{pname}{tuple(w_a.shape)}")

    return {
        "total_elem_layers_decoded": decoded_layers,
        "explicit_axis_layers": explicit_layers,
        "flattened_axis_layers": flattened_layers,
        "inactive_species": len(inactive_idx),
        "max_abs_dW_inactive": max_inactive,
        "max_abs_dW_elem_active": max_active_elem,
        "max_abs_dW_shared": max_shared,
        "unclassified_elem_shaped_changed": ";".join(unclassified_changed) if unclassified_changed else "none",
    }


def run_part1_full_mask_audit(project_root: Path, out_dir: Path):
    print("\n=== [PART 1] Full Layer-Resolved (Explicit + Flattened Axes) Zero-Mask Audit ===")
    mroot = project_root / "models"

    base_small = extract_module(mace_mp(model="small", device="cpu", default_dtype="float64")).eval()
    z_small = get_z_list(base_small)
    base_med = extract_module(mace_mp(model="medium", device="cpu", default_dtype="float64")).eval()
    z_med = get_z_list(base_med)

    targets = [
        # Small failing & StrictZero checkpoints
        ("Small_Tucker_Shared_s42", mroot / "p1a_multiseed/Tucker3D_SReg5e4_n50_s42.model", base_small, z_small, ACTIVE_Z_3BPA),
        ("Small_Tucker_Shared_s43", mroot / "p1a_multiseed/Tucker3D_SReg5e4_n50_s43.model", base_small, z_small, ACTIVE_Z_3BPA),
        ("Small_Tucker_Shared_s44", mroot / "p1a_multiseed/Tucker3D_SReg5e4_n50_s44.model", base_small, z_small, ACTIVE_Z_3BPA),
        ("Small_StrictZero_AcAc_s42", mroot / "p1b_acac/Tucker3D_StrictZero_n50_s42.model", base_small, z_small, ACTIVE_Z_ACAC),
        ("Small_StrictZero_LiPS_s42", mroot / "p2a_lips/Tucker3D_StrictZero_n50_s42.model", base_small, z_small, ACTIVE_Z_LIPS),
        # Medium ALL methods x 3 seeds
        ("Medium_Unanchored_s42", mroot / "routeA_s10_mace_mp0_medium/Masked_Tucker_n50_s42.model", base_med, z_med, ACTIVE_Z_3BPA),
        ("Medium_Unanchored_s43", mroot / "routeA_s10_mace_mp0_medium/Masked_Tucker_n50_s43.model", base_med, z_med, ACTIVE_Z_3BPA),
        ("Medium_Unanchored_s44", mroot / "routeA_s10_mace_mp0_medium/Masked_Tucker_n50_s44.model", base_med, z_med, ACTIVE_Z_3BPA),
        ("Medium_Shared_s42", mroot / "routeA_s10_mace_mp0_medium/Shared_anchor_n50_s42.model", base_med, z_med, ACTIVE_Z_3BPA),
        ("Medium_Shared_s43", mroot / "routeA_s10_mace_mp0_medium/Shared_anchor_n50_s43.model", base_med, z_med, ACTIVE_Z_3BPA),
        ("Medium_Shared_s44", mroot / "routeA_s10_mace_mp0_medium/Shared_anchor_n50_s44.model", base_med, z_med, ACTIVE_Z_3BPA),
        ("Medium_Dual_II_s42", mroot / "routeA_s10_mace_mp0_medium/Dual_anchor_II_n50_s42.model", base_med, z_med, ACTIVE_Z_3BPA),
        ("Medium_Dual_II_s43", mroot / "routeA_s10_mace_mp0_medium/Dual_anchor_II_n50_s43.model", base_med, z_med, ACTIVE_Z_3BPA),
        ("Medium_Dual_II_s44", mroot / "routeA_s10_mace_mp0_medium/Dual_anchor_II_n50_s44.model", base_med, z_med, ACTIVE_Z_3BPA),
        ("Medium_Mild_2e5_s42", mroot / "routeA_s10b_medium_adaptive/Dual_anchor_mild_2e5_n50_s42.model", base_med, z_med, ACTIVE_Z_3BPA),
        ("Medium_Mild_2e5_s43", mroot / "routeA_s10b_medium_adaptive/Dual_anchor_mild_2e5_n50_s43.model", base_med, z_med, ACTIVE_Z_3BPA),
        ("Medium_Mild_2e5_s44", mroot / "routeA_s10b_medium_adaptive/Dual_anchor_mild_2e5_n50_s44.model", base_med, z_med, ACTIVE_Z_3BPA),
    ]

    rows = []
    for label, path, bmod, z_list, active_z in targets:
        if not path.exists():
            print(f"  [Missing] {label}: {path}")
            continue
        amod = extract_module(torch.load(str(path), map_location="cpu", weights_only=False)).eval()
        res = audit_single_checkpoint_full_axes(amod, bmod, z_list, active_z)
        rows.append({"checkpoint": label, **res})
        print(
            f"  [Full-Axis Audit] {label:26s}: decoded={res['total_elem_layers_decoded']:2d} "
            f"(explicit={res['explicit_axis_layers']}, flat={res['flattened_axis_layers']}) | "
            f"max|dW_inact|={res['max_abs_dW_inactive']:.1e} | max|dW_shared|={res['max_abs_dW_shared']:.4f}"
        )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "planB_full_axis_mask_audit.csv", index=False)
    return df, base_small, base_med


# ---------------------------------------------------------------------------
# PART 2: c-BN, SiC, ZrC Directional Sensitivity S_e(t), J_eff(t) & Path Integral
# ---------------------------------------------------------------------------
def run_part2_all_crystals_sensitivity(project_root: Path, qe_cache, out_dir: Path, device="cpu"):
    """
    Uses in-place float64 weight updates on a single MACECalculator (zero disk I/O),
    evaluating t = 0.0, 0.1, ..., 1.0 across c-BN (frozen B), SiC (frozen Si), and ZrC (frozen Zr).
    Computes path integral bound: ||F(1) - F(0)||_RMS <= ||dW_e||_F * int_0^1 J_eff(t) dt.
    """
    print("\n=== [PART 2] Multi-Crystal (c-BN, SiC, ZrC) Directional Sensitivity & Path Integral Bound ===")
    calc = mace_mp(model="small", device=device, default_dtype="float64")
    mod = extract_module(calc).double().eval()
    bp = {k: v.detach().clone().to(device=device, dtype=torch.float64) for k, v in mod.named_parameters()}
    param_refs = dict(mod.named_parameters())

    crystals = [("BN", 5, "B"), ("SiC", 14, "Si"), ("ZrC", 40, "Zr")]
    t_grid = np.round(np.linspace(0.0, 1.0, 11), 2)
    delta_t = 1e-3

    def set_weights_at_t(ap, t_val: float):
        with torch.no_grad():
            for k, p_ref in param_refs.items():
                cat = classify_param(k)
                if cat in ("e0", "shared"):
                    p_ref.copy_(ap[k])
                else:
                    p_ref.copy_(bp[k] + t_val * (ap[k] - bp[k]))
        calc.results = {}

    def eval_frozen_forces(frames, frz_z):
        f_list = []
        for at in frames:
            a = at.copy()
            a.calc = calc
            calc.results = {}
            f = np.asarray(a.get_forces(), dtype=np.float64) * 1000.0  # meV/A
            m = (np.array(at.get_atomic_numbers()) == frz_z)
            f_list.append(f[m].reshape(-1))
        return np.concatenate(f_list, axis=0)

    curve_rows = []
    summary_rows = []

    for seed in (42, 43, 44):
        ckpt = project_root / f"models/p1a_multiseed/Tucker3D_SReg5e4_n50_s{seed}.model"
        amod = extract_module(torch.load(str(ckpt), map_location="cpu", weights_only=False)).double().eval()
        ap = {k: v.detach().clone().to(device=device, dtype=torch.float64) for k, v in amod.named_parameters()}
        dW_e_norm = float(np.sqrt(sum(float(torch.sum((ap[k] - bp[k]) ** 2).item()) for k in bp if classify_param(k) == "elem")))

        # Collect forces along t for all 3 crystals
        f0_by_c = {}
        f1_by_c = {}
        se_by_c = {c[0]: [] for c in crystals}
        jeff_by_c = {c[0]: [] for c in crystals}

        for t_val in t_grid:
            set_weights_at_t(ap, t_val)
            f_now = {c[0]: eval_frozen_forces(qe_cache[c[0]][0], c[1]) for c in crystals}
            if t_val == 0.0:
                f0_by_c = f_now
            if t_val == 1.0:
                f1_by_c = f_now

            set_weights_at_t(ap, t_val + delta_t)
            f_plus = {c[0]: eval_frozen_forces(qe_cache[c[0]][0], c[1]) for c in crystals}

            set_weights_at_t(ap, t_val - delta_t)
            f_minus = {c[0]: eval_frozen_forces(qe_cache[c[0]][0], c[1]) for c in crystals}

            for cname, _, frz_sym in crystals:
                dF_dt = (f_plus[cname] - f_minus[cname]) / (2.0 * delta_t)
                s_e = float(np.sqrt(np.mean(dF_dt ** 2)))
                j_eff = s_e / max(dW_e_norm, 1e-12)
                se_by_c[cname].append(s_e)
                jeff_by_c[cname].append(j_eff)
                curve_rows.append({
                    "crystal": cname,
                    "frozen_species": frz_sym,
                    "seed": seed,
                    "dW_elem_F": dW_e_norm,
                    "t": float(t_val),
                    "S_e_RMS_meV_A": s_e,
                    "J_eff": j_eff,
                })

        for cname, _, frz_sym in crystals:
            diff_vec = f1_by_c[cname] - f0_by_c[cname]
            actual_rms = float(np.sqrt(np.mean(diff_vec ** 2)))
            actual_mae = float(np.mean(np.abs(diff_vec)))
            int_jeff = float(TRAPZ(jeff_by_c[cname], t_grid))
            bound_rms = dW_e_norm * int_jeff
            peak_jeff = float(np.max(jeff_by_c[cname]))
            tightness = actual_rms / max(bound_rms, 1e-12)
            summary_rows.append({
                "crystal": cname,
                "frozen_species": frz_sym,
                "seed": seed,
                "dW_elem_F": dW_e_norm,
                "actual_dF_0to1_MAE_meV_A": actual_mae,
                "actual_dF_0to1_RMS_meV_A": actual_rms,
                "peak_J_eff": peak_jeff,
                "integrated_J_eff": int_jeff,
                "path_integral_bound_RMS_meV_A": bound_rms,
                "ratio_actual_over_bound": tightness,
            })
            print(
                f"  [Sens {cname:3s} s={seed}] ||dW_e||={dW_e_norm:.2f} | actual_RMS={actual_rms:7.1f} | "
                f"bound={bound_rms:7.1f} (ratio={tightness:.3f}) | peak_J={peak_jeff:6.2f} | int_J={int_jeff:6.2f}"
            )

    curve_df = pd.DataFrame(curve_rows)
    sum_df = pd.DataFrame(summary_rows)
    curve_df.to_csv(out_dir / "planB_multicrystal_directional_sensitivity_curves.csv", index=False)
    sum_df.to_csv(out_dir / "planB_multicrystal_path_integral_summary.csv", index=False)
    return curve_df, sum_df


# ---------------------------------------------------------------------------
# PART 3: E(3) Equivariance (Rotation, Translation, Permutation) in Float64
# ---------------------------------------------------------------------------
def random_so3(rng):
    A = rng.normal(size=(3, 3))
    Q, R = np.linalg.qr(A)
    Q = Q @ np.diag(np.sign(np.diag(R)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1.0
    return Q


def run_part3_equivariance(project_root: Path, cbn_frame0, out_dir: Path):
    print("\n=== [PART 3] Float64 E(3) Rotation, Translation & Same-Species Permutation Check ===")
    rng = np.random.default_rng(2026)
    rows = []

    for seed in (42, 43):
        ckpt = project_root / f"models/p1a_multiseed/Tucker3D_SReg5e4_n50_s{seed}.model"
        calc = MACECalculator(model_paths=str(ckpt), device="cpu", default_dtype="float64")

        at0 = cbn_frame0.copy()
        at0.calc = calc
        e0 = float(at0.get_potential_energy()) * 1000.0  # meV
        f0 = np.asarray(at0.get_forces(), dtype=np.float64) * 1000.0  # meV/A
        pos0 = at0.get_positions().copy()
        cell0 = at0.get_cell().array.copy()
        z0 = np.array(at0.get_atomic_numbers())

        # 5 random SO(3) rotations
        rot_de, rot_df = [], []
        for _ in range(5):
            R = random_so3(rng)
            at_r = at0.copy()
            at_r.set_cell(cell0 @ R.T, scale_atoms=False)
            at_r.set_positions(pos0 @ R.T)
            at_r.calc = calc
            calc.results = {}
            er = float(at_r.get_potential_energy()) * 1000.0
            fr = np.asarray(at_r.get_forces(), dtype=np.float64) * 1000.0
            rot_de.append(abs(er - e0))
            rot_df.append(float(np.abs(fr - (f0 @ R.T)).max()))

        # 5 random translations
        tr_de, tr_df = [], []
        for _ in range(5):
            shift = rng.uniform(-5.0, 5.0, size=(1, 3))
            at_t = at0.copy()
            at_t.set_positions(pos0 + shift)
            at_t.calc = calc
            calc.results = {}
            et = float(at_t.get_potential_energy()) * 1000.0
            ft = np.asarray(at_t.get_forces(), dtype=np.float64) * 1000.0
            tr_de.append(abs(et - e0))
            tr_df.append(float(np.abs(ft - f0).max()))

        # 5 random same-species permutations
        perm_de, perm_df = [], []
        b_idx = np.where(z0 == 5)[0]
        n_idx = np.where(z0 == 7)[0]
        for _ in range(5):
            perm = np.arange(len(z0))
            perm[b_idx] = rng.permutation(b_idx)
            perm[n_idx] = rng.permutation(n_idx)
            at_p = at0[perm]
            at_p.calc = calc
            calc.results = {}
            ep = float(at_p.get_potential_energy()) * 1000.0
            fp = np.asarray(at_p.get_forces(), dtype=np.float64) * 1000.0
            perm_de.append(abs(ep - e0))
            perm_df.append(float(np.abs(fp - f0[perm]).max()))

        for sym_type, des, dfs in (
            ("SO(3) rotation (5 trials)", rot_de, rot_df),
            ("Translation (5 trials)", tr_de, tr_df),
            ("Same-species permutation (5 trials)", perm_de, perm_df),
        ):
            rows.append({
                "checkpoint": f"Small_Tucker_Shared_s{seed}",
                "symmetry_test": sym_type,
                "max_AD_force_meV_A": float(np.abs(f0).max()),
                "max_abs_dE_meV": float(np.max(des)),
                "max_abs_dF_meV_A": float(np.max(dfs)),
            })
            print(
                f"  [E(3) s={seed}] {sym_type:34s}: max|dE|={np.max(des):.3e} meV | "
                f"max|dF|={np.max(dfs):.3e} meV/A"
            )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "planB_e3_equivariance_audit.csv", index=False)
    return df


# ---------------------------------------------------------------------------
# PART 4: Provenance Manifest (Table S14), Unmerged Check & Training Script Scan
# ---------------------------------------------------------------------------
def run_part4_provenance_and_scan(project_root: Path, base_small, base_med, out_dir: Path):
    print("\n=== [PART 4] Reproducibility Manifest (Table S14) & Unmerged/Script Scan ===")
    mace_cache = Path.home() / ".cache" / "mace"
    base_hashes = {}
    if mace_cache.exists():
        for p in sorted(mace_cache.glob("*")):
            if p.is_file() and ("L0" in p.name or "L1" in p.name):
                base_hashes[p.name] = sha256_file(p)

    def count_params(mod):
        tot = sum(p.numel() for p in mod.parameters())
        elem = sum(p.numel() for n, p in mod.named_parameters() if classify_param(n) == "elem")
        e0 = sum(p.numel() for n, p in mod.named_parameters() if classify_param(n) == "e0")
        shared = tot - elem - e0
        return {"total": tot, "elem": elem, "shared": shared, "e0": e0}

    unmerged_candidates = []
    for ext in ("*.pt", "*.pth", "*.ckpt"):
        for p in (project_root / "models").rglob(ext):
            unmerged_candidates.append(str(p.relative_to(project_root)))
    for p in (project_root / "models").rglob("*unmerged*"):
        unmerged_candidates.append(str(p.relative_to(project_root)))

    py_scripts = [
        str(p.relative_to(project_root))
        for p in sorted(project_root.rglob("*.py"))
        if ".git" not in p.parts and "__pycache__" not in p.parts
    ]

    manifest = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "mace": getattr(mace, "__version__", "unknown"),
        "e3nn": getattr(e3nn, "__version__", "unknown"),
        "ase": ase.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "base_model_sha256": base_hashes,
        "small_param_counts": count_params(base_small),
        "medium_param_counts": count_params(base_med),
        "unmerged_files_in_models": sorted(set(unmerged_candidates)),
        "project_python_scripts": py_scripts,
    }
    (out_dir / "planB_reproducibility_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"  Env: Python={manifest['python']}, PyTorch={manifest['torch']}, CUDA={manifest['cuda_version']}, "
          f"MACE={manifest['mace']}, e3nn={manifest['e3nn']}, ASE={manifest['ase']}")
    print(f"  Base SHA256: {base_hashes}")
    print(f"  Small params : {manifest['small_param_counts']}")
    print(f"  Medium params: {manifest['medium_param_counts']}")
    print(f"  Unmerged checkpoint files found in models/: {manifest['unmerged_files_in_models']}")
    print("  Project Python scripts (for Phase 2 exact pipeline reuse):")
    for s in py_scripts:
        print(f"    - {s}")
    return manifest


def main():
    project_root = Path(".").resolve()
    supp_dir = project_root / "experiments" / "routeA_supplement"
    out_dir = supp_dir / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    if str(supp_dir) not in sys.path:
        sys.path.insert(0, str(supp_dir))

    import run_table_s10_medium_backbone as s10

    qe_cache = {
        k: (s10.read(str(project_root / p), index=":"), act, frz)
        for k, (p, act, frz) in s10.QE_FILES.items()
    }

    mask_df, base_small, base_med = run_part1_full_mask_audit(project_root, out_dir)
    _, sens_sum_df = run_part2_all_crystals_sensitivity(project_root, qe_cache, out_dir, device="cpu")
    e3_df = run_part3_equivariance(project_root, qe_cache["BN"][0][0], out_dir)
    manifest = run_part4_provenance_and_scan(project_root, base_small, base_med, out_dir)

    md = [
        "# Plan B — Phase 1 Zero-Training Rigor Audits & Reproducibility Report\n",
        "## 1. Full Layer-Resolved (Explicit + Flattened Axes) Zero-Mask Audit\n",
        df_to_md(mask_df),
        "\n## 2. Multi-Crystal (c-BN, SiC, ZrC) Directional Sensitivity & Path Integral Bound\n",
        df_to_md(sens_sum_df),
        "\n## 3. Float64 E(3) Rotation, Translation & Same-Species Permutation Audit\n",
        df_to_md(e3_df),
        "\n## 4. Environment, Base Model SHA256 & Unmerged Checkpoint Scan\n",
        "```json\n" + json.dumps(manifest, indent=2, ensure_ascii=False) + "\n```\n",
    ]
    report = out_dir / "PlanB_Phase1_Report.md"
    report.write_text("\n".join(md), encoding="utf-8")
    print(f"\n[DONE] Phase 1 report saved to {report}")


if __name__ == "__main__":
    main()