import os
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

import sys
import re
import glob
import json
import pickle
import inspect
import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from ase.io import read as ase_read
from mace.calculators import mace_mp, MACECalculator

ACTIVE_Z = {1, 6, 7, 8}  # H, C, N, O
CRYSTAL_SPECS = {
    "c-BN": {"active_z": 7, "frozen_z": 5, "active_sym": "N", "frozen_sym": "B", "ref_comp_mean": 1517.37},
    "SiC":  {"active_z": 6, "frozen_z": 14, "active_sym": "C", "frozen_sym": "Si", "ref_comp_mean": 1124.93},
    "ZrC":  {"active_z": 6, "frozen_z": 40, "active_sym": "C", "frozen_sym": "Zr", "ref_comp_mean": 513.83},
}
ELEM_KEY_TOKENS = ("node_embedding", "skip_tp", "symmetric_contractions")
E0_KEY_TOKENS = ("atomic_energies",)


def normalize_crystal_name(name: str):
    s = str(name).lower().replace("-", "").replace("_", "")
    if "cbn" in s or s == "bn" or s.startswith("bn"):
        return "c-BN"
    if "sic" in s:
        return "SiC"
    if "zrc" in s:
        return "ZrC"
    return None


def extract_frames_and_forces(obj):
    """Parse flexible QE cache item formats into (list[Atoms], list[np.ndarray in meV/A])."""
    frames, forces = [], []

    def _to_mev(arr):
        a = np.asarray(arr, dtype=np.float64)
        # Auto-detect eV/A vs meV/A using physical force scale
        if np.mean(np.abs(a)) < 50.0:
            a = a * 1000.0
        return a

    if isinstance(obj, dict):
        f_list = obj.get("frames") or obj.get("atoms") or obj.get("structures")
        r_list = obj.get("forces") or obj.get("ref_forces") or obj.get("pbe_forces") or obj.get("F_ref")
        if f_list is not None and r_list is not None:
            for a, f in zip(f_list, r_list):
                frames.append(a)
                forces.append(_to_mev(f))
            return frames, forces

    if isinstance(obj, (tuple, list)) and len(obj) == 2:
        if isinstance(obj[0], list) and len(obj[0]) > 0 and hasattr(obj[0][0], "get_atomic_numbers"):
            for a, f in zip(obj[0], obj[1]):
                frames.append(a)
                forces.append(_to_mev(f))
            return frames, forces

    if isinstance(obj, list) and len(obj) > 0:
        first = obj[0]
        if isinstance(first, (tuple, list)) and len(first) >= 2 and hasattr(first[0], "get_atomic_numbers"):
            for item in obj:
                frames.append(item[0])
                forces.append(_to_mev(item[1]))
            return frames, forces
        if hasattr(first, "get_atomic_numbers"):
            for a in obj:
                f = None
                for k in ("REF_forces", "pbe_forces", "dft_forces", "forces", "force"):
                    if k in a.arrays:
                        f = a.arrays[k]
                        break
                if f is None:
                    try:
                        f = a.get_forces()
                    except Exception:
                        pass
                if f is not None:
                    frames.append(a)
                    forces.append(_to_mev(f))
            return frames, forces

    return frames, forces


def validate_qe_dict(qe_dict):
    if set(qe_dict.keys()) != {"c-BN", "SiC", "ZrC"}:
        return False
    for cname, spec in CRYSTAL_SPECS.items():
        frames, forces = qe_dict[cname]
        if len(frames) != 8 or len(forces) != 8:
            return False
        mean_abs = float(np.mean([np.mean(np.abs(f)) for f in forces]))
        if abs(mean_abs - spec["ref_comp_mean"]) / spec["ref_comp_mean"] > 0.03:
            return False
    return True


def load_qe_24_frames(project_root: Path, qe_dir: str = None):
    supp_dir = project_root / "experiments" / "routeA_supplement"
    if str(supp_dir) not in sys.path:
        sys.path.insert(0, str(supp_dir))
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    # Strategy 1: Reuse exact QE loader from run_table_s9 / run_table_s11 if available
    for mod_name in ("run_table_s9_direct_mask_and_2d", "run_table_s11_audits", "run_table_s10_medium_backbone"):
        try:
            mod = __import__(mod_name)
        except Exception:
            continue
        for fname, fn in inspect.getmembers(mod, inspect.isfunction):
            lname = fname.lower()
            if any(tok in lname for tok in ("qe", "pbe", "dft")) and ("load" in lname or "build" in lname or "get" in lname):
                sig = inspect.signature(fn)
                req_params = [
                    p for p in sig.parameters.values()
                    if p.default is inspect.Parameter.empty
                    and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                ]
                if len(req_params) == 0:
                    try:
                        raw = fn()
                        if isinstance(raw, dict):
                            parsed = {}
                            for k, v in raw.items():
                                ck = normalize_crystal_name(k)
                                if ck:
                                    fr, fo = extract_frames_and_forces(v)
                                    if fr:
                                        parsed[ck] = (fr, fo)
                            if validate_qe_dict(parsed):
                                print(f"[OK] Loaded 24 QE-PBE frames via {mod_name}.{fname}() (verified against Table S11c).")
                                return parsed
                    except Exception:
                        pass

    # Strategy 2: Scan files on disk (.extxyz / .xyz / .pwo)
    search_roots = [Path(qe_dir)] if qe_dir else [project_root / "data", project_root / "experiments", project_root]
    candidates = defaultdict(list)
    seen = set()
    for root in search_roots:
        if not root.exists():
            continue
        for ext in ("*.extxyz", "*.xyz"):
            for p in root.rglob(ext):
                rp = str(p.resolve())
                if rp in seen:
                    continue
                seen.add(rp)
                ck = normalize_crystal_name(p.stem)
                if ck:
                    candidates[ck].append(p)

    parsed = {}
    for ck, paths in candidates.items():
        # Prefer paths containing qe/pbe/dft
        paths_sorted = sorted(paths, key=lambda x: (0 if any(t in str(x).lower() for t in ("qe", "pbe", "dft")) else 1, len(str(x))))
        for p in paths_sorted:
            try:
                atoms_list = ase_read(str(p), index=":")
                fr, fo = extract_frames_and_forces(atoms_list)
                if len(fr) == 8:
                    mean_abs = float(np.mean([np.mean(np.abs(f)) for f in fo]))
                    if abs(mean_abs - CRYSTAL_SPECS[ck]["ref_comp_mean"]) / CRYSTAL_SPECS[ck]["ref_comp_mean"] <= 0.03:
                        parsed[ck] = (fr, fo)
                        print(f"[OK] Found {ck} QE-PBE reference: {p}")
                        break
            except Exception:
                continue

    if validate_qe_dict(parsed):
        print("[OK] Verified all 24 QE-PBE frames against Table S11c reference forces.")
        return parsed

    raise RuntimeError(
        "Could not auto-locate the 24 QE-PBE reference frames. "
        "Please pass --qe_dir <folder_containing_cBN_SiC_ZrC_extxyz>."
    )


def classify_param(name: str) -> str:
    lname = name.lower()
    if any(tok in lname for tok in E0_KEY_TOKENS):
        return "e0"
    if any(tok in lname for tok in ELEM_KEY_TOKENS):
        return "elem"
    return "shared"


def get_base_model_and_calc(backbone: str, device: str):
    calc = mace_mp(model=backbone, device=device, default_dtype="float32")
    model = calc.models[0]
    base_params = {k: v.detach().cpu().to(torch.float64).clone() for k, v in model.named_parameters()}
    base_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return calc, base_params, base_state


def load_ckpt_params(ckpt_path: Path):
    obj = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if isinstance(obj, torch.nn.Module):
        params = {k: v.detach().cpu().to(torch.float64) for k, v in obj.named_parameters()}
        state = {k: v.detach().cpu() for k, v in obj.state_dict().items()}
        return params, state
    raise ValueError(f"Unsupported checkpoint object in {ckpt_path}: {type(obj)}")


def detect_backbone(ckpt_params, base_small_params, base_medium_params):
    def _matches(base_p):
        if set(ckpt_params.keys()) != set(base_p.keys()):
            return False
        return all(ckpt_params[k].shape == base_p[k].shape for k in base_p)

    if _matches(base_small_params):
        return "small"
    if _matches(base_medium_params):
        return "medium"
    return None


def compute_weight_norms(ckpt_params, base_params):
    elem_sq, shared_sq = 0.0, 0.0
    elem_base_sq, shared_base_sq = 0.0, 0.0
    n_elem, n_shared = 0, 0
    e0_active_shift = np.nan

    for k, w0 in base_params.items():
        w1 = ckpt_params[k]
        diff = w1 - w0
        cat = classify_param(k)
        if cat == "e0":
            # atomic_energies shape is (89,) ordered by Z=1..89
            if diff.numel() >= 8:
                e0_active_shift = float(torch.mean(diff[[0, 5, 6, 7]]).item())
            continue
        sq = float(torch.sum(diff * diff).item())
        b_sq = float(torch.sum(w0 * w0).item())
        if cat == "elem":
            elem_sq += sq
            elem_base_sq += b_sq
            n_elem += 1
        else:
            shared_sq += sq
            shared_base_sq += b_sq
            n_shared += 1

    d_elem = float(np.sqrt(elem_sq))
    d_shared = float(np.sqrt(shared_sq))
    rel_elem = d_elem / float(np.sqrt(elem_base_sq)) if elem_base_sq > 0 else np.nan
    rel_shared = d_shared / float(np.sqrt(shared_base_sq)) if shared_base_sq > 0 else np.nan
    ratio_abs = d_elem / d_shared if d_shared > 1e-12 else np.nan
    ratio_rel = rel_elem / rel_shared if rel_shared > 1e-12 else np.nan

    return {
        "n_elem_tensors": n_elem,
        "n_shared_tensors": n_shared,
        "dW_elem_F": d_elem,
        "dW_shared_F": d_shared,
        "rel_dW_elem": rel_elem,
        "rel_dW_shared": rel_shared,
        "ratio_elem_over_shared_abs": ratio_abs,
        "ratio_elem_over_shared_rel": ratio_rel,
        "e0_active_shift_eV": e0_active_shift,
    }


def predict_qe_forces(calc, state_dict, qe_data, device: str):
    """Load state_dict into cached MACECalculator and predict forces (meV/A) on all 24 frames."""
    model = calc.models[0]
    target_dtype = next(model.parameters()).dtype
    cast_sd = {}
    for k, v in state_dict.items():
        if v.is_floating_point():
            cast_sd[k] = v.to(device=device, dtype=target_dtype)
        else:
            cast_sd[k] = v.to(device=device)
    model.load_state_dict(cast_sd, strict=True)
    model.eval()
    calc.reset()

    preds = {}
    for cname, (frames, _) in qe_data.items():
        c_preds = []
        for a in frames:
            ac = a.copy()
            ac.calc = calc
            calc.reset()
            f_mev = np.asarray(ac.get_forces(), dtype=np.float64) * 1000.0
            c_preds.append(f_mev)
        preds[cname] = c_preds
    return preds


def eval_pbe_and_drift(preds, base_preds, qe_data):
    row = {}
    for cname, spec in CRYSTAL_SPECS.items():
        frames, ref_forces = qe_data[cname]
        all_pbe, act_pbe, frz_pbe = [], [], []
        all_drf, act_drf, frz_drf = [], [], []
        for a, fp, fb, fr in zip(frames, preds[cname], base_preds[cname], ref_forces):
            z = a.get_atomic_numbers()
            m_act = (z == spec["active_z"])
            m_frz = (z == spec["frozen_z"])
            err_pbe = np.abs(fp - fr)
            err_drf = np.abs(fp - fb)
            all_pbe.append(err_pbe)
            act_pbe.append(err_pbe[m_act])
            frz_pbe.append(err_pbe[m_frz])
            all_drf.append(err_drf)
            act_drf.append(err_drf[m_act])
            frz_drf.append(err_drf[m_frz])

        prefix = cname.replace("-", "")
        row[f"{prefix}_pbe_all"] = float(np.mean(all_pbe))
        row[f"{prefix}_pbe_active"] = float(np.mean(act_pbe))
        row[f"{prefix}_pbe_frozen"] = float(np.mean(frz_pbe))
        row[f"{prefix}_drift_all"] = float(np.mean(all_drf))
        row[f"{prefix}_drift_active"] = float(np.mean(act_drf))
        row[f"{prefix}_drift_frozen"] = float(np.mean(frz_drf))
    return row


def parse_method_and_seed(ckpt_path: Path):
    stem = ckpt_path.stem
    m = re.search(r"_s(\d+)$", stem)
    seed = int(m.group(1)) if m else -1
    method = re.sub(r"_n\d+_s\d+$", "", stem)
    method = re.sub(r"_s\d+$", "", method)
    return method, seed


def discover_checkpoints(project_root: Path, include_all_models: bool = False):
    models_root = project_root / "models"
    selected = []
    seen = set()

    def _add(p: Path, group: str):
        rp = str(p.resolve())
        if rp not in seen and p.is_file():
            seen.add(rp)
            selected.append((group, p))

    # 1. All Route A S9 models
    s9_dir = models_root / "routeA_s9"
    if s9_dir.exists():
        for p in sorted(s9_dir.glob("*.model")):
            _add(p, "S9_small")

    # 2. All Route A S10 medium models
    s10_dir = models_root / "routeA_s10_mace_mp0_medium"
    if s10_dir.exists():
        for p in sorted(s10_dir.glob("*.model")):
            _add(p, "S10_medium")

    # 3. Auto-discover existing main-text small 3D Tucker n50 models (s42-44)
    if models_root.exists():
        for p in sorted(models_root.rglob("*.model")):
            rp = str(p.resolve())
            if rp in seen:
                continue
            lname = p.name.lower()
            if include_all_models:
                _add(p, f"other_{p.parent.name}")
                continue
            is_n50 = ("n50" in lname or "50" in lname)
            is_seed = any(s in lname for s in ("s42", "s43", "s44"))
            is_tucker_family = any(t in lname for t in ("tucker", "shared", "dual", "anchor"))
            is_excluded = any(x in lname for x in ("elec", "ewc", "full", "2d", "direct", "100", "200"))
            if is_n50 and is_seed and is_tucker_family and not is_excluded:
                _add(p, f"MainSmall_{p.parent.name}")

    return selected


def build_interpolated_state(base_state, ckpt_state, t: float):
    """W(t) = W0 + dW_shared + t * dW_elem (strictly disjoint parameter sets)."""
    out = {}
    for k, w0 in base_state.items():
        w1 = ckpt_state[k]
        if not w0.is_floating_point():
            out[k] = w1.clone()
            continue
        cat = classify_param(k)
        if cat == "elem":
            out[k] = (w0.to(torch.float64) + t * (w1.to(torch.float64) - w0.to(torch.float64))).to(w0.dtype)
        elif cat == "e0":
            out[k] = w0.clone()  # E0 has zero effect on forces
        else:
            out[k] = w1.clone()  # Keep full dW_shared
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_root", type=str, default=".")
    parser.add_argument("--qe_dir", type=str, default=None)
    parser.add_argument("--all_models", action="store_true", help="Audit every .model file under models/")
    parser.add_argument("--interp_seed", type=int, default=43, help="Seed for W(t) branch interpolation")
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    out_dir = project_root / "experiments" / "routeA_supplement" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device} | Project root: {project_root}")

    # 1. Load & verify 24 QE-PBE frames
    qe_data = load_qe_24_frames(project_root, args.qe_dir)

    # 2. Load base models & compute Zero-Shot per-element PBE baselines
    print("\n=== Part 1: Zero-Shot Per-Element QE-PBE Baselines ===")
    calc_small, base_small_p, base_small_sd = get_base_model_and_calc("small", device)
    calc_medium, base_medium_p, base_medium_sd = get_base_model_and_calc("medium", device)

    # Print parameter classification check once
    small_elem_names = [k for k in base_small_p if classify_param(k) == "elem"]
    small_shared_names = [k for k in base_small_p if classify_param(k) == "shared"]
    print(f"[Param split check - small] elem={len(small_elem_names)} tensors, shared={len(small_shared_names)} tensors")
    print(f"  elem tensors: {small_elem_names}")

    base_preds_small = predict_qe_forces(calc_small, base_small_sd, qe_data, device)
    base_preds_medium = predict_qe_forces(calc_medium, base_medium_sd, qe_data, device)

    zs_rows = []
    for bname, bpreds in [("mace_mp0_small", base_preds_small), ("mace_mp0_medium", base_preds_medium)]:
        m = eval_pbe_and_drift(bpreds, bpreds, qe_data)
        m["backbone"] = bname
        zs_rows.append(m)
        print(
            f"  [ZeroShot {bname}] "
            f"c-BN: all={m['cBN_pbe_all']:.2f} (N={m['cBN_pbe_active']:.2f}, B={m['cBN_pbe_frozen']:.2f}) | "
            f"SiC: all={m['SiC_pbe_all']:.2f} (C={m['SiC_pbe_active']:.2f}, Si={m['SiC_pbe_frozen']:.2f}) | "
            f"ZrC: all={m['ZrC_pbe_all']:.2f} (C={m['ZrC_pbe_active']:.2f}, Zr={m['ZrC_pbe_frozen']:.2f})"
        )

    zs_df = pd.DataFrame(zs_rows)
    zs_df.to_csv(out_dir / "option2_zeroshot_pbe_baselines.csv", index=False)

    # 3. Audit all discovered checkpoints (Weight shift norms + 24-frame drift)
    print("\n=== Part 2: Weight-Shift Norm & 24-Frame Drift Audit ===")
    ckpts = discover_checkpoints(project_root, include_all_models=args.all_models)
    print(f"Discovered {len(ckpts)} checkpoints to audit.")

    raw_rows = []
    interp_candidates = {}  # key -> (backbone, state_dict, ckpt_path)

    for group, ckpt_path in ckpts:
        try:
            ckpt_p, ckpt_sd = load_ckpt_params(ckpt_path)
        except Exception as e:
            print(f"  [Skip unreadable] {ckpt_path.name}: {e}")
            continue

        bb = detect_backbone(ckpt_p, base_small_p, base_medium_p)
        if bb is None:
            print(f"  [Skip non-standard arch] {ckpt_path.name}")
            continue

        method, seed = parse_method_and_seed(ckpt_path)
        if bb == "small":
            w_stats = compute_weight_norms(ckpt_p, base_small_p)
            preds = predict_qe_forces(calc_small, ckpt_sd, qe_data, device)
            pbe_stats = eval_pbe_and_drift(preds, base_preds_small, qe_data)
            zs_ref = zs_rows[0]
        else:
            w_stats = compute_weight_norms(ckpt_p, base_medium_p)
            preds = predict_qe_forces(calc_medium, ckpt_sd, qe_data, device)
            pbe_stats = eval_pbe_and_drift(preds, base_preds_medium, qe_data)
            zs_ref = zs_rows[1]

        # Delta MAE vs ZeroShot base
        delta_stats = {}
        for prefix in ("cBN", "SiC", "ZrC"):
            for sub in ("all", "active", "frozen"):
                k = f"{prefix}_pbe_{sub}"
                delta_stats[f"d{k}_vs_base"] = pbe_stats[k] - zs_ref[k]

        row = {
            "group": group,
            "backbone": f"mace_mp0_{bb}",
            "method": method,
            "seed": seed,
            "checkpoint": str(ckpt_path.relative_to(project_root)),
            **w_stats,
            **pbe_stats,
            **delta_stats,
        }
        raw_rows.append(row)
        print(
            f"  [{group} | {method} s={seed}] "
            f"||dW_e||={w_stats['dW_elem_F']:.3f}, ||dW_s||={w_stats['dW_shared_F']:.3f}, "
            f"R_abs={w_stats['ratio_elem_over_shared_abs']:.2f} | "
            f"cBN_drift(N/B)={pbe_stats['cBN_drift_active']:.1f}/{pbe_stats['cBN_drift_frozen']:.1f} | "
            f"SiC_drift(C/Si)={pbe_stats['SiC_drift_active']:.1f}/{pbe_stats['SiC_drift_frozen']:.1f}"
        )

        # Register Shared-anchor models at target seed for Part 3 interpolation
        ml = method.lower()
        if seed == args.interp_seed and ("shared" in ml) and ("dual" not in ml):
            interp_candidates[f"{group}__{method}__s{seed}"] = (bb, ckpt_sd, ckpt_path)

    raw_df = pd.DataFrame(raw_rows)
    raw_df.to_csv(out_dir / "option2_weight_and_drift_raw.csv", index=False)

    # Aggregate summary by (group, backbone, method)
    agg_cols = [
        "dW_elem_F", "dW_shared_F", "rel_dW_elem", "rel_dW_shared",
        "ratio_elem_over_shared_abs", "ratio_elem_over_shared_rel",
        "cBN_pbe_all", "cBN_pbe_active", "cBN_pbe_frozen",
        "cBN_drift_active", "cBN_drift_frozen", "dcBN_pbe_frozen_vs_base",
        "SiC_pbe_all", "SiC_pbe_active", "SiC_pbe_frozen",
        "SiC_drift_active", "SiC_drift_frozen", "dSiC_pbe_frozen_vs_base",
        "ZrC_pbe_all", "ZrC_pbe_active", "ZrC_pbe_frozen",
        "ZrC_drift_active", "ZrC_drift_frozen", "dZrC_pbe_frozen_vs_base",
    ]
    summary_rows = []
    for (grp, bb, meth), g in raw_df.groupby(["group", "backbone", "method"], sort=False):
        srow = {"group": grp, "backbone": bb, "method": meth, "n": len(g)}
        for col in agg_cols:
            srow[f"{col}_mean"] = float(g[col].mean())
            srow[f"{col}_std"] = float(g[col].std(ddof=1)) if len(g) > 1 else 0.0
        summary_rows.append(srow)
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "option2_weight_and_drift_summary.csv", index=False)

    # 4. Part 3: Continuous branch interpolation W(t) = W0 + dW_shared + t * dW_elem
    print(f"\n=== Part 3: Branch Continuous Interpolation W(t) (seed={args.interp_seed}) ===")
    t_grid = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    interp_rows = []
    for label, (bb, ckpt_sd, ckpt_path) in interp_candidates.items():
        calc = calc_small if bb == "small" else calc_medium
        base_sd = base_small_sd if bb == "small" else base_medium_sd
        base_pr = base_preds_small if bb == "small" else base_preds_medium
        print(f"  Interpolating {label} ({bb})...")
        for t in t_grid:
            wt_sd = build_interpolated_state(base_sd, ckpt_sd, t)
            preds_t = predict_qe_forces(calc, wt_sd, qe_data, device)
            st = eval_pbe_and_drift(preds_t, base_pr, qe_data)
            interp_rows.append({"model_label": label, "backbone": f"mace_mp0_{bb}", "t": t, **st})
            print(
                f"    t={t:.1f} | cBN(all/N/B)={st['cBN_pbe_all']:.1f}/{st['cBN_pbe_active']:.1f}/{st['cBN_pbe_frozen']:.1f} "
                f"(B_drift={st['cBN_drift_frozen']:.1f}) | "
                f"SiC(all/Si)={st['SiC_pbe_all']:.1f}/{st['SiC_pbe_frozen']:.1f} (Si_drift={st['SiC_drift_frozen']:.1f})"
            )

    interp_df = pd.DataFrame(interp_rows)
    interp_df.to_csv(out_dir / "option2_branch_interpolation.csv", index=False)

    # 5. Write clean Markdown summary report
    md_lines = ["# Option 2 Mechanism Audit Summary (Zero-Training Read-Only)\n"]

    md_lines.append("## 1. Zero-Shot Per-Element QE-PBE Baselines (meV/Å)\n")
    md_lines.append("| Backbone | c-BN all | c-BN N (act) | c-BN B (frz) | SiC all | SiC C (act) | SiC Si (frz) | ZrC all | ZrC C (act) | ZrC Zr (frz) |")
    md_lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in zs_rows:
        md_lines.append(
            f"| {r['backbone']} | {r['cBN_pbe_all']:.2f} | {r['cBN_pbe_active']:.2f} | {r['cBN_pbe_frozen']:.2f} | "
            f"{r['SiC_pbe_all']:.2f} | {r['SiC_pbe_active']:.2f} | {r['SiC_pbe_frozen']:.2f} | "
            f"{r['ZrC_pbe_all']:.2f} | {r['ZrC_pbe_active']:.2f} | {r['ZrC_pbe_frozen']:.2f} |"
        )

    md_lines.append("\n## 2. Branch Weight-Shift Norms & Relative Allocation (Mean ± Std)\n")
    md_lines.append("| Group | Backbone | Method | n | ||dW_elem||_F | ||dW_shared||_F | rel_elem (%) | rel_shared (%) | R_abs (e/s) | R_rel (e/s) |")
    md_lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for _, r in summary_df.iterrows():
        md_lines.append(
            f"| {r['group']} | {r['backbone']} | {r['method']} | {int(r['n'])} | "
            f"{r['dW_elem_F_mean']:.3f} ± {r['dW_elem_F_std']:.3f} | "
            f"{r['dW_shared_F_mean']:.3f} ± {r['dW_shared_F_std']:.3f} | "
            f"{100*r['rel_dW_elem_mean']:.2f}% | {100*r['rel_dW_shared_mean']:.2f}% | "
            f"{r['ratio_elem_over_shared_abs_mean']:.2f} | {r['ratio_elem_over_shared_rel_mean']:.2f} |"
        )

    md_lines.append("\n## 3. 24-Frame Base-Relative Drift & Net Delta-MAE vs ZeroShot (Frozen Elements, meV/Å)\n")
    md_lines.append("| Group | Method | c-BN N drift | c-BN B drift | Δc-BN B vs base | SiC C drift | SiC Si drift | ΔSiC Si vs base | ZrC C drift | ZrC Zr drift | ΔZrC Zr vs base |")
    md_lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for _, r in summary_df.iterrows():
        md_lines.append(
            f"| {r['group']} | {r['method']} | "
            f"{r['cBN_drift_active_mean']:.2f} | {r['cBN_drift_frozen_mean']:.2f} | {r['dcBN_pbe_frozen_vs_base_mean']:+.2f} | "
            f"{r['SiC_drift_active_mean']:.2f} | {r['SiC_drift_frozen_mean']:.2f} | {r['dSiC_pbe_frozen_vs_base_mean']:+.2f} | "
            f"{r['ZrC_drift_active_mean']:.2f} | {r['ZrC_drift_frozen_mean']:.2f} | {r['dZrC_pbe_frozen_vs_base_mean']:+.2f} |"
        )

    if len(interp_df) > 0:
        md_lines.append(f"\n## 4. Branch Continuous Interpolation W(t) = W0 + dW_shared + t * dW_elem (seed={args.interp_seed})\n")
        md_lines.append("| Model | t | c-BN all | c-BN N | c-BN B | c-BN B drift | SiC all | SiC Si | SiC Si drift | ZrC all | ZrC Zr drift |")
        md_lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for _, r in interp_df.iterrows():
            md_lines.append(
                f"| {r['model_label']} | {r['t']:.1f} | "
                f"{r['cBN_pbe_all']:.2f} | {r['cBN_pbe_active']:.2f} | {r['cBN_pbe_frozen']:.2f} | {r['cBN_drift_frozen']:.2f} | "
                f"{r['SiC_pbe_all']:.2f} | {r['SiC_pbe_frozen']:.2f} | {r['SiC_drift_frozen']:.2f} | "
                f"{r['ZrC_pbe_all']:.2f} | {r['ZrC_drift_frozen']:.2f} |"
            )

    md_path = out_dir / "Option2_Mechanism_Audit.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\n[DONE] Saved report to: {md_path}")


if __name__ == "__main__":
    main()