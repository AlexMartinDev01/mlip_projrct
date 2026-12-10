import os
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

import gc
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from ase.io import read
from mace.calculators import mace_mp, MACECalculator

ROOT = Path(__file__).resolve().parents[2]
SUPP_DIR = ROOT / "experiments" / "routeA_supplement"
OUT_DIR = SUPP_DIR / "results"
for p in (str(ROOT), str(SUPP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)
os.chdir(ROOT)

import run_table_s10_medium_backbone as s10
from run_planB_phase1_rigor_audits import classify_param, extract_module, TRAPZ


def bootstrap_ci(diffs, n_boot=10000, seed=2026):
    rng = np.random.default_rng(seed)
    diffs = np.asarray(diffs, dtype=np.float64)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    means = diffs[idx].mean(axis=1)
    meds = np.median(diffs[idx], axis=1)
    return (
        float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)),
        float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5)),
    )


def part1_unify_table_s2(device):
    print("\n=== [PART 1] Unifying Table S2 Disjoint 8-Crystal Drift on Canonical Panel (seed=42) ===")
    base_calc = mace_mp(model="small", device=device, default_dtype="float32")
    inorg_frames = s10.build_inorganic_testset(n_per_crystal=8, seed=42)
    ref_f = []
    for at in inorg_frames:
        a = at.copy(); a.calc = base_calc
        ref_f.append(a.get_forces())
    del base_calc; gc.collect()

    f300_frames = read("data/3bpa/test_300K.xyz", index=":")
    sic_frames = read(s10.QE_FILES["SiC"][0], index=":")

    # Evaluate base SiC forces for base-relative SiC drift
    base_calc = mace_mp(model="small", device=device, default_dtype="float32")
    sic_ref_f = []
    for at in sic_frames:
        a = at.copy(); a.calc = base_calc
        sic_ref_f.append(a.get_forces())
    del base_calc; gc.collect()

    methods = [
        ("Anchored_2D_LoRA", "models/p5_fair_ablation/Masked2D_r2_SReg5e4_n50_s{s}.model"),
        ("Shared_anchor",    "models/p1a_multiseed/Tucker3D_SReg5e4_n50_s{s}.model"),
        ("Dual_anchor_I",    "models/p6_elem_reg/Tucker3D_SReg5e4_EReg5e5_n50_s{s}.model"),
        ("Dual_anchor_II",   "models/p1a_multiseed/Tucker3D_SReg5e4_EReg2e4_n50_s{s}.model"),
    ]

    rows = []
    for mname, pat in methods:
        f300_list, inorg_list, sic_list = [], [], []
        for s in (42, 43, 44):
            ckpt = ROOT / pat.format(s=s)
            calc = MACECalculator(model_paths=str(ckpt), device=device, default_dtype="float32")

            e300 = []
            for at in f300_frames:
                ref_300 = at.arrays["forces"] if "forces" in at.arrays else (at.arrays["REF_forces"] if "REF_forces" in at.arrays else at.get_forces())
                a = at.copy(); a.calc = calc
                e300.append(np.abs(a.get_forces() - ref_300).ravel())
            f300_list.append(float(np.mean(np.concatenate(e300)) * 1000.0))

            ein = []
            for at, rf in zip(inorg_frames, ref_f):
                a = at.copy(); a.calc = calc
                ein.append(np.abs(a.get_forces() - rf).ravel())
            inorg_list.append(float(np.mean(np.concatenate(ein)) * 1000.0))

            esic = []
            for at, rf in zip(sic_frames, sic_ref_f):
                a = at.copy(); a.calc = calc
                esic.append(np.abs(a.get_forces() - rf).ravel())
            sic_list.append(float(np.mean(np.concatenate(esic)) * 1000.0))

            del calc; gc.collect()

        rows.append({
            "method": mname,
            "n": 3,
            "f300_mean": np.mean(f300_list), "f300_sd": np.std(f300_list, ddof=1),
            "inorg8_canonical_mean": np.mean(inorg_list), "inorg8_canonical_sd": np.std(inorg_list, ddof=1),
            "sic_base_drift_mean": np.mean(sic_list), "sic_base_drift_sd": np.std(sic_list, ddof=1),
        })
        print(f"  {mname:18s}: 3BPA={rows[-1]['f300_mean']:.2f}±{rows[-1]['f300_sd']:.2f} | "
              f"Inorg8={rows[-1]['inorg8_canonical_mean']:.2f}±{rows[-1]['inorg8_canonical_sd']:.2f} | "
              f"SiC_drift={rows[-1]['sic_base_drift_mean']:.1f}±{rows[-1]['sic_base_drift_sd']:.1f}")

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "final_reconciled_table_s2.csv", index=False)
    return df


def part2_paired_ci():
    print("\n=== [PART 2] Computing 10-Seed Paired Differences & 95% Bootstrap CIs ===")
    raw = pd.read_csv(OUT_DIR / "planB_10seed_raw.csv")
    sh = raw[raw["method"] == "Shared_anchor"].set_index("seed").sort_index()
    du = raw[raw["method"] == "Dual_anchor_II"].set_index("seed").sort_index()

    metrics = [
        ("BN_pbe_all", "c-BN all-atom PBE MAE"),
        ("BN_pbe_frozen", "c-BN frozen-B PBE MAE"),
        ("SiC_pbe_all", "SiC all-atom PBE MAE"),
        ("SiC_pbe_frozen", "SiC frozen-Si PBE MAE"),
        ("ZrC_pbe_all", "ZrC all-atom PBE MAE"),
        ("ZrC_pbe_frozen", "ZrC frozen-Zr PBE MAE"),
        ("f300_meV_A", "3BPA 300 K target MAE"),
        ("inorg8_drift_meV_A", "Disjoint 8-crystal drift"),
    ]
    rows = []
    for col, label in metrics:
        diff = (du[col] - sh[col]).to_numpy(dtype=np.float64)  # negative means Dual II has lower error
        m_lo, m_hi, med_lo, med_hi = bootstrap_ci(diff)
        rows.append({
            "metric": col,
            "label": label,
            "n_pairs": len(diff),
            "mean_diff_Dual_minus_Shared": float(diff.mean()),
            "mean_diff_95CI_low": m_lo,
            "mean_diff_95CI_high": m_hi,
            "median_diff_Dual_minus_Shared": float(np.median(diff)),
            "median_diff_95CI_low": med_lo,
            "median_diff_95CI_high": med_hi,
            "dual_wins": int((diff < 0).sum()),
        })
        print(f"  {label:26s}: mean_diff={diff.mean():+8.2f} [{m_lo:+8.2f}, {m_hi:+8.2f}] | "
              f"med_diff={np.median(diff):+8.2f} [{med_lo:+8.2f}, {med_hi:+8.2f}] | wins={int((diff<0).sum())}/10")

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "final_10seed_paired_ci.csv", index=False)
    return df


def part3_10seed_directional_sensitivity():
    print("\n=== [PART 3] Computing Directional Sensitivity & Path Integral Across All 10 Shared Seeds ===")
    calc = mace_mp(model="small", device="cpu", default_dtype="float64")
    mod = extract_module(calc).double().eval()
    bp = {k: v.detach().clone().to(dtype=torch.float64) for k, v in mod.named_parameters()}
    param_refs = dict(mod.named_parameters())

    qe_cache = {k: read(p, index=":") for k, (p, _, _) in s10.QE_FILES.items()}
    crystals = [("BN", 5, "B"), ("SiC", 14, "Si"), ("ZrC", 40, "Zr")]
    t_grid = np.round(np.linspace(0.0, 1.0, 11), 2)
    delta_t = 1e-3

    def set_weights_at_t(ap, t_val):
        with torch.no_grad():
            for k, p_ref in param_refs.items():
                cat = classify_param(k)
                if cat in ("e0", "shared"):
                    p_ref.copy_(ap[k])
                else:
                    p_ref.copy_(bp[k] + t_val * (ap[k] - bp[k]))
        calc.results = {}

    def eval_frozen(frames, frz_z):
        out = []
        for at in frames:
            a = at.copy(); a.calc = calc
            calc.results = {}
            f = np.asarray(a.get_forces(), dtype=np.float64) * 1000.0
            m = (np.array(at.get_atomic_numbers()) == frz_z)
            out.append(f[m].reshape(-1))
        return np.concatenate(out, axis=0)

    raw_10 = pd.read_csv(OUT_DIR / "planB_10seed_raw.csv")
    sh_raw = raw_10[raw_10["method"] == "Shared_anchor"].set_index("seed")

    rows = []
    for seed in range(42, 52):
        ckpt = ROOT / (f"models/p1a_multiseed/Tucker3D_SReg5e4_n50_s{seed}.model" if seed <= 44
                       else f"models/planB_10seed/Tucker3D_SReg5e4_n50_s{seed}.model")
        amod = extract_module(torch.load(str(ckpt), map_location="cpu", weights_only=False)).double().eval()
        ap = {k: v.detach().clone().to(dtype=torch.float64) for k, v in amod.named_parameters()}
        dW_e = float(np.sqrt(sum(float(torch.sum((ap[k] - bp[k]) ** 2).item()) for k in bp if classify_param(k) == "elem")))

        f0_c, f1_c = {}, {}
        jeff_c = {c[0]: [] for c in crystals}

        for t_val in t_grid:
            set_weights_at_t(ap, t_val)
            f_now = {c[0]: eval_frozen(qe_cache[c[0]], c[1]) for c in crystals}
            if t_val == 0.0:
                f0_c = f_now
            if t_val == 1.0:
                f1_c = f_now

            set_weights_at_t(ap, t_val + delta_t)
            fp = {c[0]: eval_frozen(qe_cache[c[0]], c[1]) for c in crystals}
            set_weights_at_t(ap, t_val - delta_t)
            fm = {c[0]: eval_frozen(qe_cache[c[0]], c[1]) for c in crystals}

            for cname, _, _ in crystals:
                se = float(np.sqrt(np.mean(((fp[cname] - fm[cname]) / (2.0 * delta_t)) ** 2)))
                jeff_c[cname].append(se / max(dW_e, 1e-12))

        for cname, _, frz_sym in crystals:
            actual_rms = float(np.sqrt(np.mean((f1_c[cname] - f0_c[cname]) ** 2)))
            int_j = float(TRAPZ(jeff_c[cname], t_grid))
            peak_j = float(np.max(jeff_c[cname]))
            pbe_all = float(sh_raw.loc[seed, f"{cname}_pbe_all"])
            rows.append({
                "crystal": cname,
                "frozen_species": frz_sym,
                "seed": seed,
                "dW_elem_F": dW_e,
                "peak_J_eff": peak_j,
                "integrated_J_eff": int_j,
                "path_bound_RMS": dW_e * int_j,
                "actual_dF_RMS": actual_rms,
                "pbe_all_MAE": pbe_all,
            })
        print(f"  [10-Seed Sens s={seed}] ||dW_e||={dW_e:.2f} | cBN int_J={rows[-3]['integrated_J_eff']:6.2f} (PBE={rows[-3]['pbe_all_MAE']:7.1f}) | "
              f"SiC int_J={rows[-2]['integrated_J_eff']:5.2f} (PBE={rows[-2]['pbe_all_MAE']:6.1f})")

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "final_10seed_directional_sensitivity.csv", index=False)

    print("\n  --- 10-Seed Correlations with PBE All-Atom Error ---")
    for cname in ("BN", "SiC", "ZrC"):
        sub = df[df["crystal"] == cname]
        r_dw = np.corrcoef(sub["dW_elem_F"], sub["pbe_all_MAE"])[0, 1]
        r_ij = np.corrcoef(sub["integrated_J_eff"], sub["pbe_all_MAE"])[0, 1]
        rho_ij = np.corrcoef(sub["integrated_J_eff"].rank(), sub["pbe_all_MAE"].rank())[0, 1]
        print(f"  {cname:3s}: Pearson(||dW_e||, PBE)={r_dw:+.3f} | Pearson(int_J, PBE)={r_ij:+.3f} | Spearman(int_J, PBE)={rho_ij:+.3f}")
    return df


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    part1_unify_table_s2(device)
    part2_paired_ci()
    part3_10seed_directional_sensitivity()
    print("\n[DONE] Final reconciliation & 10-seed sensitivity files saved to results/.")


if __name__ == "__main__":
    main()
