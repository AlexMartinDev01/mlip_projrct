import os
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from mace.calculators import MACECalculator

ELEM_KEY_TOKENS = ("node_embedding", "skip_tp", "symmetric_contractions")
E0_KEY_TOKENS = ("atomic_energies",)


def classify_param(name: str) -> str:
    lname = name.lower()
    if any(t in lname for t in E0_KEY_TOKENS):
        return "e0"
    if any(t in lname for t in ELEM_KEY_TOKENS):
        return "elem"
    return "shared"


def extract_model_obj(obj):
    if isinstance(obj, torch.nn.Module):
        return obj
    if hasattr(obj, "models") and len(obj.models) > 0:
        return obj.models[0]
    return None


def compute_norms(base_model, adapted_model):
    bp = {k: v.detach().cpu().to(torch.float64) for k, v in base_model.named_parameters()}
    ap = {k: v.detach().cpu().to(torch.float64) for k, v in adapted_model.named_parameters()}
    e_sq, s_sq = 0.0, 0.0
    for k, w0 in bp.items():
        if k not in ap or ap[k].shape != w0.shape:
            continue
        cat = classify_param(k)
        if cat == "e0":
            continue
        sq = float(torch.sum((ap[k] - w0) ** 2).item())
        if cat == "elem":
            e_sq += sq
        else:
            s_sq += sq
    de, ds = float(np.sqrt(e_sq)), float(np.sqrt(s_sq))
    return {"dW_elem_F": de, "dW_shared_F": ds, "R_abs": de / ds if ds > 1e-12 else np.nan}


def get_ref_forces(atoms):
    for key in ("forces", "REF_forces", "force"):
        if key in atoms.arrays:
            return np.asarray(atoms.arrays[key], dtype=np.float64)
    return np.asarray(atoms.get_forces(), dtype=np.float64)


def species_mask(atoms, spec):
    if not isinstance(spec, (list, tuple, set)):
        spec = [spec]
    syms = np.array(atoms.get_chemical_symbols())
    nums = np.array(atoms.get_atomic_numbers())
    mask = np.zeros(len(atoms), dtype=bool)
    for item in spec:
        if isinstance(item, str):
            mask |= (syms == item)
        else:
            mask |= (nums == int(item))
    return mask


def eval_qe_per_frame(calc, qe_cache):
    """Returns dict[crystal -> list of per-frame all/act/frz MAE in meV/A]."""
    out = {}
    for cname, (frames, act, frz) in qe_cache.items():
        rows = []
        for idx, ref_at in enumerate(frames):
            f_ref = get_ref_forces(ref_at)
            at = ref_at.copy()
            at.calc = calc
            f_pred = np.asarray(at.get_forces(), dtype=np.float64)
            abs_err = np.abs(f_pred - f_ref) * 1000.0  # eV/A -> meV/A
            m_act = species_mask(ref_at, act)
            m_frz = species_mask(ref_at, frz)
            rows.append({
                "frame_idx": idx,
                "all_mae": float(abs_err.mean()),
                "act_mae": float(abs_err[m_act].mean()) if np.any(m_act) else np.nan,
                "frz_mae": float(abs_err[m_frz].mean()) if np.any(m_frz) else np.nan,
            })
        out[cname] = rows
    return out


def df_to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "|" + "|".join(["---"] * len(cols)) + "|"
    lines = [header, sep]
    for _, row in df.iterrows():
        vals = []
        for v in row:
            if isinstance(v, float):
                vals.append(f"{v:.2f}" if abs(v) >= 10 else f"{v:.3f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main():
    project_root = Path(".").resolve()
    supp_dir = project_root / "experiments" / "routeA_supplement"
    out_dir = supp_dir / "results"
    mild_dir = project_root / "models" / "routeA_s10b_medium_adaptive"
    s10_dir = project_root / "models" / "routeA_s10_mace_mp0_medium"

    for p in (str(supp_dir), str(project_root)):
        if p not in sys.path:
            sys.path.insert(0, p)

    import run_table_s10_medium_backbone as s10

    device = "cuda" if torch.cuda.is_available() else "cpu"
    seeds = [42, 43, 44]

    f300_frames = s10.read(str(project_root / "data/3bpa/test_300K.xyz"), index=":")
    inorg_frames = s10.build_inorganic_testset(n_per_crystal=8, seed=42)
    base_calc = s10.load_base_calculator("medium", None, device=device)
    base_model = extract_model_obj(base_calc)

    inorg_ref_f = []
    for at in inorg_frames:
        a = at.copy()
        a.calc = base_calc
        inorg_ref_f.append(a.get_forces())

    qe_cache = {
        k: (s10.read(str(project_root / p), index=":"), act, frz)
        for k, (p, act, frz) in s10.QE_FILES.items()
    }

    raw_rows = []
    pf_mild_all = []
    mild_pf_by_seed = {}

    for seed in seeds:
        ckpt = mild_dir / f"Dual_anchor_mild_2e5_n50_s{seed}.model"
        if not ckpt.exists():
            raise FileNotFoundError(f"Missing checkpoint: {ckpt}")
        calc = MACECalculator(model_paths=str(ckpt), device=device, default_dtype="float32")
        norms = compute_norms(base_model, extract_model_obj(calc))
        metrics, pf_rows = s10.evaluate_calc_full(calc, f300_frames, inorg_frames, inorg_ref_f, qe_cache)
        mild_pf_by_seed[seed] = eval_qe_per_frame(calc, qe_cache)

        row = {
            "backbone": "mace_mp0_medium",
            "method": "Dual_anchor_mild",
            "lambda_s": 5e-4,
            "lambda_e": 2e-5,
            "seed": seed,
            **norms,
            **metrics,
        }
        raw_rows.append(row)
        for r in pf_rows:
            pf_mild_all.append({"backbone": "mace_mp0_medium", "method": "Dual_anchor_mild", "seed": seed, **r})
        print(
            f"[Mild s={seed}] 3BPA={metrics.get('f300_meV_A', np.nan):.2f} | "
            f"Inorg8={metrics.get('inorg8_drift_meV_A', np.nan):.2f} | "
            f"BN_all={metrics.get('BN_pbe_all', np.nan):.2f} | "
            f"SiC_all={metrics.get('SiC_pbe_all', np.nan):.2f} | "
            f"ZrC_all={metrics.get('ZrC_pbe_all', np.nan):.2f}"
        )

    raw_df = pd.DataFrame(raw_rows)
    raw_df.to_csv(out_dir / "table_s10b_medium_mild_raw.csv", index=False)
    if pf_mild_all:
        pd.DataFrame(pf_mild_all).to_csv(out_dir / "table_s10b_medium_mild_per_frame.csv", index=False)

    num_cols = [c for c in raw_df.columns if c not in ("backbone", "method", "seed") and pd.api.types.is_numeric_dtype(raw_df[c])]
    sum_row = {"backbone": "mace_mp0_medium", "method": "Dual_anchor_mild", "lambda_s": 5e-4, "lambda_e": 2e-5, "n": len(raw_df)}
    for c in num_cols:
        sum_row[f"{c}_mean"] = float(raw_df[c].mean())
        sum_row[f"{c}_std"] = float(raw_df[c].std(ddof=1))
    sum_df = pd.DataFrame([sum_row])
    sum_df.to_csv(out_dir / "table_s10b_medium_mild_summary.csv", index=False)

    # Seed-averaged paired frame wins vs Shared_anchor and Dual_anchor_II on 24 QE frames
    paired_summary = []
    for comp_name in ("Shared_anchor", "Dual_anchor_II"):
        comp_pf_by_seed = {}
        ok = True
        for seed in seeds:
            c_ckpt = s10_dir / f"{comp_name}_n50_s{seed}.model"
            if not c_ckpt.exists():
                ok = False
                break
            c_calc = MACECalculator(model_paths=str(c_ckpt), device=device, default_dtype="float32")
            comp_pf_by_seed[seed] = eval_qe_per_frame(c_calc, qe_cache)
        if not ok:
            print(f"[Info] Skipping paired comparison vs {comp_name} (checkpoints not found in {s10_dir})")
            continue

        for cname in qe_cache.keys():
            mild_frame_means = np.mean([[r["all_mae"] for r in mild_pf_by_seed[s][cname]] for s in seeds], axis=0)
            comp_frame_means = np.mean([[r["all_mae"] for r in comp_pf_by_seed[s][cname]] for s in seeds], axis=0)
            wins_all = int(np.sum(mild_frame_means < comp_frame_means))

            mild_frz_means = np.mean([[r["frz_mae"] for r in mild_pf_by_seed[s][cname]] for s in seeds], axis=0)
            comp_frz_means = np.mean([[r["frz_mae"] for r in comp_pf_by_seed[s][cname]] for s in seeds], axis=0)
            wins_frz = int(np.sum(mild_frz_means < comp_frz_means))

            paired_summary.append({
                "comparator": comp_name,
                "crystal": cname,
                "seed_avg_all_wins": f"{wins_all}/{len(mild_frame_means)}",
                "seed_avg_frz_wins": f"{wins_frz}/{len(mild_frz_means)}",
                "mild_all_mean": float(mild_frame_means.mean()),
                "comp_all_mean": float(comp_frame_means.mean()),
                "mild_frz_mean": float(mild_frz_means.mean()),
                "comp_frz_mean": float(comp_frz_means.mean()),
            })

    paired_df = pd.DataFrame(paired_summary)
    if len(paired_df) > 0:
        paired_df.to_csv(out_dir / "table_s10b_medium_mild_paired.csv", index=False)

    # Write clean pure-Python Markdown report
    md_parts = [
        "# Table S10b | Medium Backbone Mild Element Regularization (lam_s = 5e-4, lam_e = 2e-5) — Full Evaluation\n",
        "## Per-Seed Raw Metrics\n",
        df_to_markdown(raw_df),
        "\n## Summary (Mean ± SD, n = 3)\n",
    ]
    compact_rows = []
    for c in num_cols:
        if c in ("lambda_s", "lambda_e"):
            continue
        compact_rows.append({"metric": c, "mean_pm_sd": f"{raw_df[c].mean():.2f} ± {raw_df[c].std(ddof=1):.2f}"})
    md_parts.append(df_to_markdown(pd.DataFrame(compact_rows)))
    if len(paired_df) > 0:
        md_parts.append("\n## Seed-Averaged Paired Frame Wins (8 frames/crystal)\n")
        md_parts.append(df_to_markdown(paired_df))

    md_text = "\n".join(md_parts) + "\n"
    (out_dir / "TableS10b_Medium_Mild.md").write_text(md_text, encoding="utf-8")
    print("\n" + md_text)
    print(f"[DONE] Updated CSVs and TableS10b_Medium_Mild.md in {out_dir}")


if __name__ == "__main__":
    main()