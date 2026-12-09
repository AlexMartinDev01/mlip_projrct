import os
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

import gc
import sys
import time
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from ase.io import read
from mace.calculators import mace_mp, MACECalculator
from mace.tools import AtomicNumberTable

ROOT = Path(__file__).resolve().parents[2]
SUPP_DIR = ROOT / "experiments" / "routeA_supplement"
for p in (str(ROOT), str(SUPP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)
os.chdir(ROOT)

import train_lora_fair as tlf
import run_table_s10_medium_backbone as s10
import run_table_s11_audits as s11
from run_planB_phase1_rigor_audits import (
    ACTIVE_Z_3BPA,
    audit_single_checkpoint_full_axes,
    classify_param,
    extract_module,
    get_z_list,
)

TRAIN_FILE = "data/3bpa/train_fps_centroid_50.xyz"
VAL_FILE = "data/3bpa/val_10.xyz"
NEW_MODEL_DIR = ROOT / "models" / "planB_10seed"
OUT_DIR = SUPP_DIR / "results"
RAW_CSV = OUT_DIR / "planB_10seed_raw.csv"
MERGE_CSV = OUT_DIR / "planB_10seed_merge_audit.csv"
SUMMARY_CSV = OUT_DIR / "planB_10seed_summary.csv"
REPORT_MD = OUT_DIR / "PlanB_Phase2_10Seed_Report.md"

EXISTING_CKPTS = {
    ("Shared_anchor", 42): ROOT / "models/p1a_multiseed/Tucker3D_SReg5e4_n50_s42.model",
    ("Shared_anchor", 43): ROOT / "models/p1a_multiseed/Tucker3D_SReg5e4_n50_s43.model",
    ("Shared_anchor", 44): ROOT / "models/p1a_multiseed/Tucker3D_SReg5e4_n50_s44.model",
    ("Dual_anchor_II", 42): ROOT / "models/p1a_multiseed/Tucker3D_SReg5e4_EReg2e4_n50_s42.model",
    ("Dual_anchor_II", 43): ROOT / "models/p1a_multiseed/Tucker3D_SReg5e4_EReg2e4_n50_s43.model",
    ("Dual_anchor_II", 44): ROOT / "models/p1a_multiseed/Tucker3D_SReg5e4_EReg2e4_n50_s44.model",
}


def df_to_md(df: pd.DataFrame) -> str:
    if df is None or len(df) == 0:
        return "_No records._"
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        vals = []
        for v in r:
            if isinstance(v, float):
                if np.isnan(v):
                    vals.append("—")
                elif abs(v) < 1e-2 and v != 0.0:
                    vals.append(f"{v:.3e}")
                else:
                    vals.append(f"{v:.2f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def compute_branch_norms(base_mod, adapted_mod):
    bp = {k: v.detach().cpu().to(torch.float64) for k, v in base_mod.named_parameters()}
    ap = {k: v.detach().cpu().to(torch.float64) for k, v in adapted_mod.named_parameters()}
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


def build_34frame_eval_bundle(z_table, r_max):
    val_frames = list(read(VAL_FILE, index=":"))
    bn_frames = list(read(s10.QE_FILES["BN"][0], index=":"))
    sic_frames = list(read(s10.QE_FILES["SiC"][0], index=":"))
    zrc_frames = list(read(s10.QE_FILES["ZrC"][0], index=":"))
    all_frames = val_frames + bn_frames + sic_frames + zrc_frames

    # Track exact frame and atom slices for c-BN inside the 34-frame concatenation
    n_val_f = len(val_frames)
    n_bn_f = len(bn_frames)
    n_val_atoms = sum(len(a) for a in val_frames)
    n_bn_atoms = sum(len(a) for a in bn_frames)

    loader = s11.build_eval_loader(all_frames, z_table, r_max, batch_size=4)
    return {
        "loader": loader,
        "n_frames": len(all_frames),
        "cbn_frame_slice": slice(n_val_f, n_val_f + n_bn_f),
        "cbn_atom_slice": slice(n_val_atoms, n_val_atoms + n_bn_atoms),
    }


def train_one_with_merge_audit(method: str, seed: int, save_path: Path, eval_bundle, base_small_cpu, z_small, epochs=200):
    elem_reg = "0.0" if method == "Shared_anchor" else "2e-4"
    capture = {}
    orig_merge = tlf.merge_and_verify_exact

    def wrapped_merge(model, sp, val_loader, device):
        # 1) Pre-merge forward on all 34 frames (unmerged parametrized adapter graph)
        pre_e, pre_f = s11.eval_forces_energies_loader(model, eval_bundle["loader"], device)

        # 2) Execute original exact merge + save
        ret = orig_merge(model, sp, val_loader, device)

        # 3) Post-merge forward on identical 34 frames (native merged MACE weights)
        model.to(device)
        post_e, post_f = s11.eval_forces_energies_loader(model, eval_bundle["loader"], device)

        de_all = np.abs(post_e - pre_e) * 1000.0  # meV
        df_all = np.abs(post_f - pre_f) * 1000.0  # meV/A
        de_cbn = de_all[eval_bundle["cbn_frame_slice"]]
        df_cbn = df_all[eval_bundle["cbn_atom_slice"]]

        # 4) Full-axis (explicit + flattened) inactive zero-mask check on merged checkpoint
        merged_cpu = extract_module(torch.load(str(sp), map_location="cpu", weights_only=False)).eval()
        mask_res = audit_single_checkpoint_full_axes(merged_cpu, base_small_cpu, z_small, ACTIVE_Z_3BPA)

        capture.update({
            "method": method,
            "seed": seed,
            "eval_frames": eval_bundle["n_frames"],
            "max_dE_merge_34f_meV": float(de_all.max()),
            "max_dF_merge_34f_meV_A": float(df_all.max()),
            "max_dE_merge_cBN_meV": float(de_cbn.max()),
            "max_dF_merge_cBN_meV_A": float(df_cbn.max()),
            "max_abs_cBN_F_post_meV_A": float(np.abs(post_f[eval_bundle["cbn_atom_slice"]]).max() * 1000.0),
            "decoded_elem_layers": mask_res["total_elem_layers_decoded"],
            "max_abs_dW_inactive": mask_res["max_abs_dW_inactive"],
        })
        print(
            f"  [Live Merge Audit] {method} s={seed}: "
            f"max|dE_34f|={capture['max_dE_merge_34f_meV']:.6f} meV | "
            f"max|dF_34f|={capture['max_dF_merge_34f_meV_A']:.6f} meV/A | "
            f"max|dF_cBN|={capture['max_dF_merge_cBN_meV_A']:.6f} meV/A | "
            f"max|dW_inact|={capture['max_abs_dW_inactive']:.1e}"
        )
        return ret

    tlf.merge_and_verify_exact = wrapped_merge
    old_argv = sys.argv[:]
    t0 = time.perf_counter()
    try:
        sys.argv = [
            "train_lora_fair.py",
            "--train_file", TRAIN_FILE,
            "--val_file", VAL_FILE,
            "--save_path", str(save_path),
            "--mode", "3d_tucker",
            "--rank", "16",
            "--tucker_ranks", "8,32,32",
            "--mask_elements",
            "--alpha", "32.0",
            "--shared_alpha", "32.0",
            "--shared_reg", "5e-4",
            "--elem_reg", elem_reg,
            "--epochs", str(epochs),
            "--batch_size", "4",
            "--lr", "3e-3",
            "--seed", str(seed),
        ]
        tlf.main()
    finally:
        sys.argv = old_argv
        tlf.merge_and_verify_exact = orig_merge
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    capture["train_wall_sec"] = round(time.perf_counter() - t0, 1)
    return capture


def evaluate_checkpoint(method: str, seed: int, ckpt_path: Path, source_tag: str,
                        base_small_cpu, f300_frames, inorg_frames, inorg_ref_f, qe_cache, device):
    calc = MACECalculator(model_paths=str(ckpt_path), device=device, default_dtype="float32")
    amod_cpu = extract_module(torch.load(str(ckpt_path), map_location="cpu", weights_only=False)).eval()
    norms = compute_branch_norms(base_small_cpu, amod_cpu)
    metrics, _ = s10.evaluate_calc_full(calc, f300_frames, inorg_frames, inorg_ref_f, qe_cache)
    del calc, amod_cpu
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    row = {
        "method": method,
        "seed": seed,
        "source": source_tag,
        "model_path": str(ckpt_path.relative_to(ROOT)),
        **norms,
        **metrics,
    }
    print(
        f"  [Eval] {method:14s} s={seed}: 3BPA={row['f300_meV_A']:.2f} | Inorg8={row['inorg8_drift_meV_A']:.2f} | "
        f"||dW_e||={row['dW_elem_F']:.2f} | cBN_all={row['BN_pbe_all']:.1f} | "
        f"SiC_all={row['SiC_pbe_all']:.1f} | ZrC_all={row['ZrC_pbe_all']:.1f}"
    )
    return row


def load_csv_if_exists(path: Path):
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def upsert_row(df: pd.DataFrame, row: dict, key_cols=("method", "seed")):
    new_df = pd.DataFrame([row])
    if len(df) == 0:
        return new_df
    mask = np.ones(len(df), dtype=bool)
    for k in key_cols:
        mask &= (df[k].astype(str) == str(row[k]))
    df = df.loc[~mask].copy()
    return pd.concat([df, new_df], ignore_index=True)


def build_n10_summary(raw_df: pd.DataFrame, merge_df: pd.DataFrame):
    raw_df = raw_df.sort_values(["method", "seed"]).reset_index(drop=True)
    sum_rows = []
    metrics = [
        "dW_elem_F", "dW_shared_F", "R_abs",
        "f300_meV_A", "inorg8_drift_meV_A",
        "BN_pbe_all", "BN_pbe_active", "BN_pbe_frozen",
        "SiC_pbe_all", "SiC_pbe_frozen",
        "ZrC_pbe_all", "ZrC_pbe_frozen",
    ]
    for method in ("Shared_anchor", "Dual_anchor_II"):
        sub = raw_df[raw_df["method"] == method]
        if len(sub) == 0:
            continue
        for m in metrics:
            vals = sub[m].dropna().to_numpy(dtype=np.float64)
            q25, med, q75 = np.percentile(vals, [25, 50, 75])
            sum_rows.append({
                "method": method,
                "metric": m,
                "n": len(vals),
                "mean": float(vals.mean()),
                "sd": float(vals.std(ddof=1)) if len(vals) > 1 else np.nan,
                "median": float(med),
                "iqr": float(q75 - q25),
                "min": float(vals.min()),
                "max": float(vals.max()),
            })
    sum_df = pd.DataFrame(sum_rows)
    sum_df.to_csv(SUMMARY_CSV, index=False)

    # Paired diagnostics across common seeds
    sh = raw_df[raw_df["method"] == "Shared_anchor"].set_index("seed")
    du = raw_df[raw_df["method"] == "Dual_anchor_II"].set_index("seed")
    common = sorted(set(sh.index).intersection(set(du.index)))

    diag_lines = []
    if common:
        sh_c = sh.loc[common]
        du_c = du.loc[common]
        n_c = len(common)
        sh_fail_1k = int((sh_c["BN_pbe_all"] > 1000.0).sum())
        du_fail_1k = int((du_c["BN_pbe_all"] > 1000.0).sum())
        bn_wins = int((du_c["BN_pbe_all"] < sh_c["BN_pbe_all"]).sum())
        sic_wins = int((du_c["SiC_pbe_all"] < sh_c["SiC_pbe_all"]).sum())
        zrc_wins = int((du_c["ZrC_pbe_all"] < sh_c["ZrC_pbe_all"]).sum())

        # Spearman rank correlation between ||dW_elem||_F and c-BN error across Shared seeds
        r_pearson = float(np.corrcoef(sh_c["dW_elem_F"], sh_c["BN_pbe_all"])[0, 1]) if n_c > 2 else np.nan
        rx = pd.Series(sh_c["dW_elem_F"]).rank().to_numpy()
        ry = pd.Series(sh_c["BN_pbe_all"]).rank().to_numpy()
        r_spearman = float(np.corrcoef(rx, ry)[0, 1]) if n_c > 2 else np.nan

        diag_lines = [
            f"- Paired seeds evaluated (n = {n_c}): {common}",
            f"- Prespecified severe-failure count (c-BN all-atom PBE MAE > 1,000 meV/Å): **Shared anchor = {sh_fail_1k}/{n_c}** vs **Dual anchor II = {du_fail_1k}/{n_c}**",
            f"- Paired seed wins (Dual anchor II < Shared anchor): **c-BN = {bn_wins}/{n_c}**, **SiC = {sic_wins}/{n_c}**, **ZrC = {zrc_wins}/{n_c}**",
            f"- Shared anchor c-BN all-atom PBE MAE: median = **{np.median(sh_c['BN_pbe_all']):.2f}** (IQR = **{np.percentile(sh_c['BN_pbe_all'],75)-np.percentile(sh_c['BN_pbe_all'],25):.2f}**, max = **{sh_c['BN_pbe_all'].max():.2f}**) meV/Å",
            f"- Dual anchor II c-BN all-atom PBE MAE: median = **{np.median(du_c['BN_pbe_all']):.2f}** (IQR = **{np.percentile(du_c['BN_pbe_all'],75)-np.percentile(du_c['BN_pbe_all'],25):.2f}**, max = **{du_c['BN_pbe_all'].max():.2f}**) meV/Å",
            f"- Within Shared anchor (n = {n_c}), correlation between ‖ΔW_elem‖_F and c-BN PBE MAE: Pearson r = {r_pearson:.3f}, Spearman ρ = {r_spearman:.3f}",
        ]

        # Annotate merge table with each checkpoint's c-BN PBE MAE so collapsing checkpoints are clearly flagged
        if len(merge_df) > 0:
            bn_map = {(r["method"], int(r["seed"])): float(r["BN_pbe_all"]) for _, r in raw_df.iterrows()}
            merge_df["cBN_all_PBE_MAE_meV_A"] = [
                bn_map.get((r["method"], int(r["seed"])), np.nan) for _, r in merge_df.iterrows()
            ]
            merge_df.to_csv(MERGE_CSV, index=False)

    md_parts = [
        "# Plan B — Phase 2: 10-Seed Statistical Robustness & Live Pre/Post-Merge Equivalence Audit\n",
        "## 1. Key Paired Statistics (Prespecified Failure Threshold > 1,000 meV/Å on c-BN)\n",
        "\n".join(diag_lines) + "\n",
        "## 2. Live Pre-Merge vs. Post-Merge Equivalence Audit (All New 200-Epoch Checkpoints, 34 Frames)\n",
        df_to_md(merge_df.sort_values(["method", "seed"]) if len(merge_df) > 0 else merge_df),
        "\n## 3. Summary Statistics (Mean, SD, Median, IQR, Min, Max)\n",
        df_to_md(sum_df),
        "\n## 4. Per-Seed Raw Metrics (All Evaluated Seeds)\n",
        df_to_md(raw_df[[
            "method", "seed", "source", "dW_elem_F", "dW_shared_F", "R_abs",
            "f300_meV_A", "inorg8_drift_meV_A", "BN_pbe_all", "BN_pbe_frozen",
            "SiC_pbe_all", "SiC_pbe_frozen", "ZrC_pbe_all", "ZrC_pbe_frozen"
        ]]),
    ]
    REPORT_MD.write_text("\n".join(md_parts) + "\n", encoding="utf-8")
    print(f"\n[SAVED] Updated {REPORT_MD}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--new_seeds", nargs="+", type=int, default=[45, 46, 47, 48, 49, 50, 51])
    parser.add_argument("--epochs", type=int, default=200)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    NEW_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Preload fixed reference datasets and pretrained small backbone
    base_calc = mace_mp(model="small", device=device, default_dtype="float32")
    base_small_cpu = extract_module(mace_mp(model="small", device="cpu", default_dtype="float64")).eval()
    z_small = get_z_list(base_small_cpu)
    z_table = AtomicNumberTable(z_small)
    r_max = float(base_small_cpu.r_max)

    f300_frames = read("data/3bpa/test_300K.xyz", index=":")
    inorg_frames = s10.build_inorganic_testset(n_per_crystal=8, seed=42)
    inorg_ref_f = []
    for at in inorg_frames:
        a = at.copy(); a.calc = base_calc
        inorg_ref_f.append(a.get_forces())
    del base_calc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    qe_cache = {
        k: (read(p, index=":"), act, frz)
        for k, (p, act, frz) in s10.QE_FILES.items()
    }
    eval_bundle = build_34frame_eval_bundle(z_table, r_max)

    raw_df = load_csv_if_exists(RAW_CSV)
    merge_df = load_csv_if_exists(MERGE_CSV)

    # Step A: Evaluate existing seeds 42-44 under the exact same evaluator for unified n=10 table
    print("\n=== [STEP A] Evaluating Existing Paired Seeds 42-44 (p1a_multiseed) ===")
    for (method, seed), ckpt in sorted(EXISTING_CKPTS.items()):
        already = (
            len(raw_df) > 0
            and ((raw_df["method"] == method) & (raw_df["seed"] == seed)).any()
        )
        if already:
            print(f"  [Skip Eval] {method} s={seed} already in {RAW_CSV.name}")
            continue
        row = evaluate_checkpoint(
            method, seed, ckpt, "existing_p1a",
            base_small_cpu, f300_frames, inorg_frames, inorg_ref_f, qe_cache, device
        )
        raw_df = upsert_row(raw_df, row)
        raw_df.to_csv(RAW_CSV, index=False)

    # Step B: Train & live-merge-audit 7 new paired seeds (45-51) -> 14 models
    print(f"\n=== [STEP B] Training & Live Merge-Auditing New Paired Seeds {args.new_seeds} ===")
    tasks = [(m, s) for s in args.new_seeds for m in ("Shared_anchor", "Dual_anchor_II")]
    t_start = time.perf_counter()

    for idx, (method, seed) in enumerate(tasks, 1):
        fname = f"Tucker3D_SReg5e4_n50_s{seed}.model" if method == "Shared_anchor" else f"Tucker3D_SReg5e4_EReg2e4_n50_s{seed}.model"
        save_path = NEW_MODEL_DIR / fname
        has_raw = len(raw_df) > 0 and ((raw_df["method"] == method) & (raw_df["seed"] == seed)).any()
        has_merge = len(merge_df) > 0 and ((merge_df["method"] == method) & (merge_df["seed"] == seed)).any()

        print("\n" + "=" * 86)
        print(f"[Progress {idx}/{len(tasks)}] {method} | seed={seed} | elapsed={(time.perf_counter()-t_start)/60:.1f} min")

        if save_path.exists() and has_raw and has_merge:
            print(f"  [Resume Skip] Already trained, merge-audited, and evaluated: {save_path.name}")
            continue

        if not (save_path.exists() and has_merge):
            merge_rec = train_one_with_merge_audit(
                method, seed, save_path, eval_bundle, base_small_cpu, z_small, epochs=args.epochs
            )
            merge_df = upsert_row(merge_df, merge_rec)
            merge_df.to_csv(MERGE_CSV, index=False)

        row = evaluate_checkpoint(
            method, seed, save_path, "planB_new",
            base_small_cpu, f300_frames, inorg_frames, inorg_ref_f, qe_cache, device
        )
        raw_df = upsert_row(raw_df, row)
        raw_df.to_csv(RAW_CSV, index=False)

        # Update summary report incrementally after every model
        build_n10_summary(raw_df, merge_df)

    build_n10_summary(raw_df, merge_df)
    print(f"\n[ALL DONE] Plan B Phase 2 finished in {(time.perf_counter()-t_start)/60:.1f} min!")


if __name__ == "__main__":
    main()