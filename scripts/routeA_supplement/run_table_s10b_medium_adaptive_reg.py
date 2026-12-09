import os
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

import sys
import time
import argparse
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
    if isinstance(obj, tuple):
        for item in obj:
            if isinstance(item, torch.nn.Module):
                return item
            if hasattr(item, "models") and len(item.models) > 0:
                return item.models[0]
    return None


def compute_norms_from_models(base_model, adapted_model):
    bp = {k: v.detach().cpu().to(torch.float64) for k, v in base_model.named_parameters()}
    ap = {k: v.detach().cpu().to(torch.float64) for k, v in adapted_model.named_parameters()}
    e_sq, s_sq, eb_sq, sb_sq = 0.0, 0.0, 0.0, 0.0
    for k, w0 in bp.items():
        if k not in ap or ap[k].shape != w0.shape:
            continue
        cat = classify_param(k)
        if cat == "e0":
            continue
        diff = ap[k] - w0
        sq = float(torch.sum(diff * diff).item())
        bsq = float(torch.sum(w0 * w0).item())
        if cat == "elem":
            e_sq += sq
            eb_sq += bsq
        else:
            s_sq += sq
            sb_sq += bsq
    de, ds = float(np.sqrt(e_sq)), float(np.sqrt(s_sq))
    re = de / float(np.sqrt(eb_sq)) if eb_sq > 0 else np.nan
    rs = ds / float(np.sqrt(sb_sq)) if sb_sq > 0 else np.nan
    return {
        "dW_elem_F": de,
        "dW_shared_F": ds,
        "rel_dW_elem": re,
        "rel_dW_shared": rs,
        "R_abs": de / ds if ds > 1e-12 else np.nan,
    }


def main():
    parser = argparse.ArgumentParser(description="Route A Table S10b: Medium Backbone Adaptive Mild Element Regularization")
    parser.add_argument("--backbone", default="medium")
    parser.add_argument("--model_path", default=None)
    parser.add_argument("--train_file", default="data/3bpa/train_fps_centroid_50.xyz")
    parser.add_argument("--val_file", default="data/3bpa/val_10.xyz")
    parser.add_argument("--test_300k", default="data/3bpa/test_300K.xyz")
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--lambda_s", type=float, default=5e-4)
    parser.add_argument("--lambda_e", type=float, default=2e-5)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    project_root = Path(".").resolve()
    supp_dir = project_root / "experiments" / "routeA_supplement"
    out_dir = supp_dir / "results"
    ckpt_dir = project_root / "models" / "routeA_s10b_medium_adaptive"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if str(supp_dir) not in sys.path:
        sys.path.insert(0, str(supp_dir))
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    import run_table_s10_medium_backbone as s10

    seeds = [int(x.strip()) for x in str(args.seeds).split(",") if x.strip()]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tag = Path(args.model_path).stem if args.model_path else f"mace_mp0_{args.backbone}"
    method_name = "Dual_anchor_mild"

    print(
        f"[S10b] Device={device} | backbone={tag} | {method_name} "
        f"(lam_s={args.lambda_s}, lam_e={args.lambda_e}) | seeds={seeds} | epochs={args.epochs}"
    )

    f300_frames = s10.read(str(project_root / args.test_300k), index=":")
    inorg_frames = s10.build_inorganic_testset(n_per_crystal=8, seed=42)
    base_calc = s10.load_base_calculator(args.backbone, args.model_path, device=device)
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

    s10_paired_path = out_dir / "table_s10_per_frame_paired.csv"
    s10_paired_df = pd.read_csv(s10_paired_path) if s10_paired_path.exists() else None

    raw_rows = []
    pf_all = []
    paired_rows = []

    for seed in seeds:
        t0 = time.perf_counter()
        ckpt = ckpt_dir / f"{method_name}_2e5_n50_s{seed}.model"
        if not (args.resume and ckpt.exists()):
            s10.train_tucker_backbone(
                args.backbone,
                args.model_path,
                str(project_root / args.train_file),
                str(project_root / args.val_file),
                str(ckpt),
                shared_reg=args.lambda_s,
                elem_reg=args.lambda_e,
                seed=seed,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                device=device,
            )
        else:
            print(f"  [Resume skip] {ckpt}")

        elapsed = time.perf_counter() - t0
        calc = MACECalculator(model_paths=str(ckpt), device=device, default_dtype="float32")
        adapted_model = extract_model_obj(calc)
        if adapted_model is None and ckpt.exists():
            adapted_model = extract_model_obj(torch.load(str(ckpt), map_location="cpu", weights_only=False))

        norms = (
            compute_norms_from_models(base_model, adapted_model)
            if (base_model is not None and adapted_model is not None)
            else {"dW_elem_F": np.nan, "dW_shared_F": np.nan, "rel_dW_elem": np.nan, "rel_dW_shared": np.nan, "R_abs": np.nan}
        )

        metrics, pf_rows = s10.evaluate_calc_full(calc, f300_frames, inorg_frames, inorg_ref_f, qe_cache)
        row = {
            "backbone": tag,
            "method": method_name,
            "lambda_s": args.lambda_s,
            "lambda_e": args.lambda_e,
            "seed": seed,
            "wall_sec": elapsed,
            **norms,
            **metrics,
        }
        raw_rows.append(row)
        for r in pf_rows:
            pf_all.append({"backbone": tag, "method": method_name, "seed": seed, **r})

        print(
            f"  [S10b seed={seed}] {elapsed:.1f}s | ||dW_e||={norms['dW_elem_F']:.3f}, "
            f"||dW_s||={norms['dW_shared_F']:.3f}, R_abs={norms['R_abs']:.2f} | "
            f"3BPA={metrics.get('f300_meV_A', np.nan):.2f} | Inorg8={metrics.get('inorg8_drift_meV_A', np.nan):.2f}"
        )

        if s10_paired_df is not None and len(pf_rows) > 0 and "method" in s10_paired_df.columns:
            p_df = pd.DataFrame(pf_rows)
            ref_df = s10_paired_df[s10_paired_df["method"] == "Shared_anchor"]
            if "seed" in ref_df.columns:
                ref_df = ref_df[ref_df["seed"] == seed]
            join_keys = [c for c in ("crystal", "frame_idx") if c in p_df.columns and c in ref_df.columns]
            err_col = next((c for c in ("mae_meV_A", "force_mae_meV_A", "mae") if c in p_df.columns and c in ref_df.columns), None)
            if join_keys and err_col and len(ref_df) > 0:
                merged = p_df.merge(ref_df, on=join_keys, suffixes=("_mild", "_shared"))
                for cname, cg in merged.groupby("crystal"):
                    wins = int((cg[f"{err_col}_mild"] < cg[f"{err_col}_shared"]).sum())
                    paired_rows.append({
                        "seed": seed,
                        "crystal": cname,
                        "wins_vs_shared": wins,
                        "total_frames": len(cg),
                        "mean_mild": float(cg[f"{err_col}_mild"].mean()),
                        "mean_shared": float(cg[f"{err_col}_shared"].mean()),
                    })

    raw_df = pd.DataFrame(raw_rows)
    raw_df.to_csv(out_dir / "table_s10b_medium_mild_raw.csv", index=False)
    if pf_all:
        pd.DataFrame(pf_all).to_csv(out_dir / "table_s10b_medium_mild_per_frame.csv", index=False)

    num_cols = [c for c in raw_df.columns if c not in ("backbone", "method", "seed") and pd.api.types.is_numeric_dtype(raw_df[c])]
    sum_row = {"backbone": tag, "method": method_name, "lambda_s": args.lambda_s, "lambda_e": args.lambda_e, "n": len(raw_df)}
    for c in num_cols:
        sum_row[f"{c}_mean"] = float(raw_df[c].mean())
        sum_row[f"{c}_std"] = float(raw_df[c].std(ddof=1)) if len(raw_df) > 1 else 0.0
    sum_df = pd.DataFrame([sum_row])
    sum_df.to_csv(out_dir / "table_s10b_medium_mild_summary.csv", index=False)

    if paired_rows:
        paired_df = pd.DataFrame(paired_rows)
        paired_df.to_csv(out_dir / "table_s10b_medium_mild_paired.csv", index=False)
        print("\n[S10b Paired wins vs Shared_anchor]:")
        print(paired_df.groupby("crystal")[["wins_vs_shared", "total_frames"]].sum())

    md_lines = [
        "# Table S10b | Medium Backbone Adaptive Mild Element Regularization (lam_e = 2e-5)\n",
        "## Dual_anchor_mild Summary (n = 3)\n",
        sum_df.to_markdown(index=False),
    ]
    if paired_rows:
        md_lines.append("\n## Frame-by-Frame Wins vs Shared_anchor\n")
        md_lines.append(pd.DataFrame(paired_rows).to_markdown(index=False))

    md_path = out_dir / "TableS10b_Medium_Mild.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\n[DONE] Saved to {out_dir}")


if __name__ == "__main__":
    main()