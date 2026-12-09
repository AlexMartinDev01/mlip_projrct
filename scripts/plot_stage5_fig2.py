import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "font.size": 7.8,
    "axes.titlesize": 8.3,
    "axes.labelsize": 7.8,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 6.4,
    "axes.linewidth": 0.75,
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    "xtick.major.size": 2.6,
    "ytick.major.size": 2.6,
    "axes.facecolor": "white",
    "figure.facecolor": "white",
    "mathtext.default": "regular",
})

C_ANCH2D = "#4E79A7"
C_M2D    = "#9DB4CE"
C_MTUCK  = "#568F80"
C_SHARED = "#C48B3B"
C_DUAL   = "#AE4036"
C_L2SP   = "#7F7F7F"
C_EWC    = "#6B5B95"
C_ZERO   = "#222222"


def clean_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)


def main(output="figures/Fig2_mechanism_prediction_dft"):
    # --- Load ONLY Step 5.1 whitelisted raw files ---
    p5 = pd.read_csv("results/p5_fair_ablation_summary.csv")
    p6b = pd.read_csv("results/p6b_multiseed_dual_reg_detail.csv")
    cl = pd.read_csv("experiments/cl_fair_v2/results/cl_fair_v2_raw.csv")
    oos_raw = pd.read_csv("experiments/oos_npj_v2/results/oos_force_drift_raw_v2.csv")
    r2_sum = pd.read_csv("experiments/oos_npj_v2/results/round2_force_drift_summary.csv")
    ewc_oos = pd.read_csv("experiments/stage5_evidence_freeze/diagewc_oos_drift_vs_mace0_raw.csv")
    dft_raw = pd.read_csv("experiments/oos_npj_v2/results_audit_fixes/qe_dft_vs_models_raw.csv")
    sc = pd.read_csv("experiments/oos_npj_v2/results/preregistered_scorecard_v2.csv")

    fig = plt.figure(figsize=(7.2, 6.2))
    gs = fig.add_gridspec(2, 2, left=0.085, right=0.985, top=0.93, bottom=0.11, wspace=0.28, hspace=0.38)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    for ax, letter in [(ax_a, "a"), (ax_b, "b"), (ax_c, "c"), (ax_d, "d")]:
        clean_ax(ax)
        ax.text(-0.14, 1.07, letter, transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="bottom", ha="left")

    # ==================== Panel a: 50-frame 3BPA Disjoint Retention vs Accuracy ====================
    def stats_df(df, col):
        return float(df[col].mean()), float(df[col].std(ddof=1))

    pts_a = [
        ("Masked 2D",      p5[p5["method"] == "Masked2D_r2_SReg0"],               "f300_meV_A", "inorg8_f_meV_A", C_M2D,    "s", (4, 4)),
        ("Anchored 2D",    p5[p5["method"] == "Masked2D_r2_SReg5e4"],             "f300_meV_A", "inorg8_f_meV_A", C_ANCH2D, "s", (4, 5)),
        ("Masked Tucker",  p5[p5["method"] == "Tucker3D_SReg0"],                  "f300_meV_A", "inorg8_f_meV_A", C_MTUCK,  "^", (4, 4)),
        ("Shared anchor",  p5[p5["method"] == "Tucker3D_SReg5e4"],                "f300_meV_A", "inorg8_f_meV_A", C_SHARED, "v", (-32, -14)),
        ("Dual anchor II", p6b[p6b["method"] == "Tucker3D_SReg5e4_EReg2e4"],      "f300_meV_A", "inorg8_f_meV_A", C_DUAL,   "o", (5, -9)),
        ("L2-SP (5e-4)",   cl[cl["method"] == "L2SP_lam5e-04_lr3e-03"],           "f300_meV_A", "inorg8_f_meV_A", C_L2SP,   "D", (4, -3)),
        ("L2-SP (5e-2)",   cl[cl["method"] == "L2SP_lam5e-02_lr3e-03"],           "f300_meV_A", "inorg8_f_meV_A", C_L2SP,   "d", (-55, 5)),
        ("Proxy EWC*",   cl[cl["method"] == "DiagEWC_iso_lam5e-02_lr3e-03"],    "f300_meV_A", "inorg8_f_meV_A", C_EWC,    "P", (5, -2)),
    ]
    for lbl, sub, cx, cy, col, mk, offs in pts_a:
        xm, xs = stats_df(sub, cx)
        ym, ys = stats_df(sub, cy)
        ax_a.errorbar(xm, ym, xerr=xs, yerr=ys, fmt=mk, color=col, ecolor=col, markersize=5.5,
                      elinewidth=0.9, capsize=2.0, markeredgecolor="white", markeredgewidth=0.4, zorder=4)
        ax_a.annotate(lbl, (xm, ym), xytext=offs, textcoords="offset points", fontsize=6.2, color=col, fontweight="bold" if lbl in ("Dual anchor II", "Proxy EWC*") else "normal")

    # Arrow showing primary disjoint retention comes from unanchored -> Shared anchor
    mt_x, _ = stats_df(p5[p5["method"] == "Tucker3D_SReg0"], "f300_meV_A")
    mt_y, _ = stats_df(p5[p5["method"] == "Tucker3D_SReg0"], "inorg8_f_meV_A")
    sh_x, _ = stats_df(p5[p5["method"] == "Tucker3D_SReg5e4"], "f300_meV_A")
    sh_y, _ = stats_df(p5[p5["method"] == "Tucker3D_SReg5e4"], "inorg8_f_meV_A")
    ax_a.annotate("", xy=(sh_x, sh_y + 2.0), xytext=(mt_x, mt_y - 2.0),
                  arrowprops=dict(arrowstyle="->", color="#666666", lw=0.85, ls="--"))
    ax_a.text(42.8, 39.0, "Anchor I\n(disjoint gain)", fontsize=5.8, color="#555555", ha="left")

    ax_a.set_xlim(39.0, 67.5)
    ax_a.set_ylim(2.0, 75.0)
    ax_a.set_xlabel("3BPA 300 K force MAE (meV/Å)")
    ax_a.set_ylabel("Disjoint 8-crystal drift vs. MACE-MP-0 (meV/Å)")
    ax_a.set_title("Disjoint retention vs. accuracy (50 frames, n = 3)")
    ax_a.text(0.98, 0.96, "*Proxy EWC: 100% params + 48\nconfigurations from 6 proxy crystals", transform=ax_a.transAxes,
              fontsize=5.6, color=C_EWC, ha="right", va="top")

    # ==================== Panel b: Pre-registered Prediction vs. Observed Outcome ====================
    # Round-1 pre-registered (TiC, ZrC, c-BN, ZnO, LiH) + Round-2 (beta-Si3N4, alpha-SiO2)
    crys_order = [
        ("TiC",        "Pred: High\n(MISS)",  False, "R1"),
        ("ZrC",        "Pred: High\n(MISS)",  False, "R1"),
        ("BN",         "Pred: Low\n(MISS*)",  False, "R1"),
        ("ZnO",        "Pred: Low\n(HIT)",    True,  "R1"),
        ("LiH",        "Exploratory",     False, "R1"),
        ("beta-Si3N4", "R2: Mod/Hi",          None,  "R2"),
        ("alpha-SiO2", "R2: Decouple",        None,  "R2"),
    ]
    # Full-model bars contextualize, but do not define, the preregistered endpoints.
    verdict = {str(r.formula): str(r.passed_prereg).lower() == "true" for r in sc.itertuples()}
    crys_order = [(sym, (tag.split("\n")[0] + "\n(" + ("HIT" if verdict[sym] else "MISS") + ")") if rnd=="R1" and sym!="LiH" else ("Exploratory" if sym=="LiH" else tag), verdict.get(sym) if sym!="LiH" else None, rnd) for sym,tag,hit,rnd in crys_order]
    xb = np.arange(len(crys_order))
    w_b = 0.34
    sh_means, sh_stds, du_means, du_stds = [], [], [], []
    for sym, _, _, rnd in crys_order:
        if rnd == "R1":
            s_sh = oos_raw[(oos_raw["formula"] == sym) & (oos_raw["method"] == "Shared_anchor")]["drift_frozen_meV_A"]
            s_du = oos_raw[(oos_raw["formula"] == sym) & (oos_raw["method"] == "Dual_anchor_II")]["drift_frozen_meV_A"]
            sh_means.append(s_sh.mean()); sh_stds.append(s_sh.std(ddof=1))
            du_means.append(s_du.mean()); du_stds.append(s_du.std(ddof=1))
        else:
            r_sh = r2_sum[(r2_sum["formula"] == sym) & (r2_sum["method"] == "Shared_anchor")].iloc[0]
            r_du = r2_sum[(r2_sum["formula"] == sym) & (r2_sum["method"] == "Dual_anchor_II")].iloc[0]
            sh_means.append(r_sh["drift_frozen_mean"]); sh_stds.append(r_sh["drift_frozen_std"])
            du_means.append(r_du["drift_frozen_mean"]); du_stds.append(r_du["drift_frozen_std"])

    ax_b.bar(xb - w_b / 2, sh_means, width=w_b, color=C_SHARED, edgecolor="white", lw=0.4, label="Shared anchor")
    ax_b.bar(xb + w_b / 2, du_means, width=w_b, color=C_DUAL, edgecolor="white", lw=0.4, label="Dual anchor II")
    ax_b.errorbar(xb - w_b / 2, sh_means, yerr=sh_stds, fmt="none", ecolor="#5C4015", elinewidth=0.8, capsize=1.8)
    ax_b.errorbar(xb + w_b / 2, du_means, yerr=du_stds, fmt="none", ecolor="#6E1E17", elinewidth=0.8, capsize=1.8)

    ax_b.set_yscale("log")
    ax_b.set_ylim(5, 22000)
    ax_b.axvline(4.5, color="#AAAAAA", ls=":", lw=0.8)
    for i, (sym, tag, hit, rnd) in enumerate(crys_order):
        top_y = max(sh_means[i] + sh_stds[i], du_means[i] + du_stds[i]) * 1.25
        c_tag = "#2A7B5F" if hit is True else ("#AE4036" if sym == "BN" else "#555555")
        ax_b.text(i, min(top_y, 13000), tag, ha="center", va="bottom", fontsize=5.3, color=c_tag,
                  fontweight="bold" if sym == "BN" else "normal")

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(["TiC", "ZrC", "c-BN", "ZnO", "LiH", r"$\beta$-Si$_3$N$_4$", r"$\alpha$-SiO$_2$"], fontsize=6.5)
    ax_b.set_ylabel("Frozen-species drift vs. MACE-MP-0 (meV/Å)")
    ax_b.set_title("Prespecified predictions and observed drift")
    ax_b.legend(frameon=False, loc="upper right", fontsize=6.0)

    # ==================== Panel c: Force Drift vs. Pretrained MACE-MP-0 (All-atom) ====================
    c_syms = ["BN", "SiC", "ZrC", "AlN"]
    c_labels = ["c-BN", "SiC", "ZrC", "AlN"]
    m_list_c = [
        ("Anchored_2D_LoRA", "Anchored 2D",    C_ANCH2D),
        ("Masked_Tucker",    "Masked Tucker",  C_MTUCK),
        ("Shared_anchor",    "Shared anchor",  C_SHARED),
        ("Dual_anchor_II",   "Dual anchor II", C_DUAL),
        ("DiagEWC_iso_5e2",  "Proxy EWC*",   C_EWC),
    ]
    xc = np.arange(len(c_syms))
    wc = 0.155
    for mi, (m_key, m_lbl, col) in enumerate(m_list_c):
        means, stds = [], []
        for sym in c_syms:
            if m_key == "DiagEWC_iso_5e2":
                vals = ewc_oos[ewc_oos["formula"] == sym]["drift_all_meV_A"]
            else:
                vals = oos_raw[(oos_raw["formula"] == sym) & (oos_raw["method"] == m_key)]["drift_all_meV_A"]
            means.append(vals.mean()); stds.append(vals.std(ddof=1))
        pos = xc + (mi - 2) * wc
        ax_c.bar(pos, means, width=wc, color=col, edgecolor="white", lw=0.35, label=m_lbl)
        ax_c.errorbar(pos, means, yerr=stds, fmt="none", ecolor="#222222", elinewidth=0.75, capsize=1.5)

    ax_c.set_yscale("log")
    ax_c.set_ylim(15, 16000)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(c_labels)
    ax_c.set_ylabel("All-atom force drift vs. MACE-MP-0 (meV/Å)")
    ax_c.set_title("Reference A: Drift relative to pretrained MACE-MP-0")

    # ==================== Panel d: Force MAE vs. Independent QE-PBE DFT (All-atom) ====================
    d_syms = ["BN", "SiC", "ZrC"]
    d_labels = ["c-BN\n(OOS)", "SiC\n(Ref.)", "ZrC\n(Disc.)"]
    xd = np.arange(len(d_syms))
    wd = 0.155
    for mi, (m_key, m_lbl, col) in enumerate(m_list_c):
        means, stds = [], []
        for sym in d_syms:
            vals = dft_raw[(dft_raw["formula"] == sym) & (dft_raw["method"] == m_key)]["dft_f_mae_all_meV_A"]
            means.append(vals.mean()); stds.append(vals.std(ddof=1))
        pos = xd + (mi - 2) * wd
        ax_d.bar(pos, means, width=wd, color=col, edgecolor="white", lw=0.35, label=m_lbl)
        ax_d.errorbar(pos, means, yerr=stds, fmt="none", ecolor="#222222", elinewidth=0.75, capsize=1.5)

    # Zero-shot MACE (n=1 deterministic baseline: dashed segment per crystal, NO fake error bar!)
    for i, sym in enumerate(d_syms):
        zs_val = float(dft_raw[(dft_raw["formula"] == sym) & (dft_raw["method"] == "ZeroShot")]["dft_f_mae_all_meV_A"].iloc[0])
        ax_d.plot([i - 0.42, i + 0.42], [zs_val, zs_val], color=C_ZERO, ls="--", lw=1.1,
                  label="Zero-shot MACE (n = 1)" if i == 0 else None, zorder=6)

    ax_d.set_yscale("log")
    ax_d.set_ylim(40, 16000)
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(d_labels)
    ax_d.set_ylabel("All-atom force MAE vs. QE-PBE DFT (meV/Å)")
    ax_d.set_title("Reference B: Error relative to independent QE-PBE DFT")
    ax_d.text(0.02, 0.96, "c-BN Dual II: B 387 vs. 496 (base)\nN 401 vs. 259 (base); 8/8 frames < Shared",
              transform=ax_d.transAxes, fontsize=5.5, color="#333333", va="top", ha="left")
    ax_d.text(0.98, 0.96, "ZrC: proxy EWC lowest (89.1)\nQE conv. sens.: 7.4 meV/Å",
              transform=ax_d.transAxes, fontsize=5.5, color=C_EWC, va="top", ha="right")

    # Shared bottom legend for panels c & d
    handles, labels = ax_d.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, fontsize=6.4, bbox_to_anchor=(0.52, 0.005), columnspacing=1.0, handletextpad=0.4)

    os.makedirs("figures", exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        kw = {"dpi": 600} if ext == "png" else {}
        fig.savefig(f"{output}.{ext}", **kw)
    plt.close(fig)
    print("Saved figures/Fig2_mechanism_prediction_dft.{pdf,svg,png}")


if __name__ == "__main__":
    main()
