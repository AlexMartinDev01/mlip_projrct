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
    "axes.facecolor": "white",
    "figure.facecolor": "white",
    "mathtext.default": "regular",
})

COLORS = {
    "ZeroShot":                 "#A5ADB5",
    "FullFT":                   "#444444",
    "EqLoRA_r4":                "#80868B",
    "Tucker3D_SReg0":           "#568F80",
    "Tucker3D_SReg5e4":         "#C48B3B",
    "Tucker3D_SReg5e4_EReg2e4": "#AE4036",
}


def clean_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)


def main(output="figures/Fig5_md_dynamics"):
    df_3bpa = pd.read_csv("results/p4_md_3bpa/p4_3bpa_md_30ps_summary.csv")
    df_lips_raw = pd.read_csv("results/p4_md_lips/p4_lips_md_50ps_multiseed_raw.csv")

    fig = plt.figure(figsize=(7.2, 5.5))
    gs = fig.add_gridspec(2, 2, left=0.095, right=0.985, top=0.92, bottom=0.10, wspace=0.28, hspace=0.42)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    for ax, lt in [(ax_a, "a"), (ax_b, "b"), (ax_c, "c"), (ax_d, "d")]:
        clean_ax(ax)
        ax.text(-0.14, 1.07, lt, transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="bottom", ha="left")

    # ==================== Panel a: 3BPA 1200 K Dihedral Overlap (one checkpoint, three pooled runs) ====================
    m_3bpa = [
        ("FullFT",           "FullFT",        "X"),
        ("EqLoRA_r4",        "2D EqLoRA",     "s"),
        ("Tucker3D_SReg0",   "Masked Tucker", "^"),
        ("Tucker3D_SReg5e4", "Shared anchor", "v"),
    ]
    ang_cols = [("alpha_overlap_pct", r"$\alpha$"), ("beta_overlap_pct", r"$\beta$"),
                ("gamma_overlap_pct", r"$\gamma$"), ("mean_dih_overlap_pct", "Mean")]
    xa = np.arange(len(ang_cols))
    offs = np.linspace(-0.22, 0.22, len(m_3bpa))
    for i, (m_key, m_lbl, mk) in enumerate(m_3bpa):
        row = df_3bpa[df_3bpa["model"] == m_key].iloc[0]
        ys = [float(row[c]) for c, _ in ang_cols]
        ax_a.scatter(xa + offs[i], ys, s=30, marker=mk, color=COLORS[m_key], edgecolors="white", lw=0.4, label=m_lbl, zorder=4)
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels([lbl for _, lbl in ang_cols])
    ax_a.set_ylim(63.5, 92)
    ax_a.set_ylabel("Dihedral distribution overlap (%)")
    ax_a.set_title("3BPA 1200 K MD (3 pooled runs x 10 ps)")
    ax_a.legend(frameon=False, loc="lower left", ncol=2, fontsize=5.8)

    # ==================== Panel b: 3BPA 1200 K Stability (Max bond length, n = 1) ====================
    xb = np.arange(len(m_3bpa))
    bvals = [float(df_3bpa[df_3bpa["model"] == k].iloc[0]["max_bond_A"]) for k, _, _ in m_3bpa]
    ax_b.bar(xb, bvals, width=0.52, color=[COLORS[k] for k, _, _ in m_3bpa], edgecolor="white", lw=0.4)
    ax_b.axhline(2.0, color="#AE4036", ls="--", lw=0.9)
    ax_b.text(3.45, 2.02, "Dissociation threshold (2.0 Å)", fontsize=5.8, color="#AE4036", ha="right", va="bottom")
    for i, v in enumerate(bvals):
        ax_b.text(i, v + 0.025, f"{v:.3f}", ha="center", va="bottom", fontsize=6.4)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(["FullFT", "2D EqLoRA", "Masked\nTucker", "Shared\nanchor"], fontsize=6.6)
    ax_b.set_ylim(1.4, 2.15)
    ax_b.set_ylabel("Max covalent bond length (Å)")
    ax_b.set_title("3BPA 1200 K maximum bond length (pooled runs)")

    # ==================== Panel c: Li27P12S44 520 K 50 ps D_Li (3 MD seeds of s=42) ====================
    m_lips = [
        ("ZeroShot",                 "Zero-shot"),
        ("EqLoRA_r4",                "2D EqLoRA"),
        ("Tucker3D_SReg0",           "Masked\nTucker"),
        ("Tucker3D_SReg5e4",         "Shared\nanchor"),
        ("Tucker3D_SReg5e4_EReg2e4", "Dual\nanchor II"),
    ]
    aimd_row = df_lips_raw[df_lips_raw["model"] == "AIMD_Ref_50ps"].iloc[0]
    aimd_d = float(aimd_row["D_Li_1e5_cm2_s"])
    aimd_h1, aimd_h2 = float(aimd_row["D_first25ps"]), float(aimd_row["D_last25ps"])

    xc = np.arange(len(m_lips))
    ax_c.axhspan(aimd_h1, aimd_h2, color="#E8EEF3", alpha=0.75, zorder=1, label="AIMD half-window [0.94, 1.69]")
    ax_c.axhline(aimd_d, color="#222222", ls="--", lw=1.0, zorder=2, label=f"AIMD 50 ps ({aimd_d:.3f}, n=1)")

    for i, (m_key, _) in enumerate(m_lips):
        vals = df_lips_raw[df_lips_raw["model"] == m_key]["D_Li_1e5_cm2_s"].astype(float).values
        mu, sd = float(np.mean(vals)), float(np.std(vals, ddof=1))
        ax_c.bar(i, mu, width=0.52, color=COLORS[m_key], alpha=0.88, edgecolor="white", lw=0.4, zorder=3)
        ax_c.errorbar(i, mu, yerr=sd, fmt="none", ecolor="#222222", elinewidth=0.85, capsize=2.2, zorder=4)
        ax_c.scatter(np.full(len(vals), i) + np.linspace(-0.08, 0.08, len(vals)), vals, s=11, color="#1E293B", zorder=5)

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([lbl for _, lbl in m_lips], fontsize=6.4)
    ax_c.set_ylim(0, 2.25)
    ax_c.set_ylabel(r"$D_{\mathrm{Li}}$ ($10^{-5}\ \mathrm{cm^2\ s^{-1}}$)")
    ax_c.set_title(r"$\mathrm{Li_{27}P_{12}S_{44}}$ 520 K MD (3 MD seeds of s=42)")
    ax_c.legend(frameon=False, loc="upper right", fontsize=5.6)

    # ==================== Panel d: Unified Radial-Integral RDF L1 (50 ps, 0-6 A, dr=0.05 A) ====================
    for i, (m_key, _) in enumerate(m_lips):
        vals = df_lips_raw[df_lips_raw["model"] == m_key]["rdf_mean_L1"].astype(float).values
        mu, sd = float(np.mean(vals)), float(np.std(vals, ddof=1))
        ax_d.bar(i, mu, width=0.52, color=COLORS[m_key], alpha=0.88, edgecolor="white", lw=0.4, zorder=3)
        ax_d.errorbar(i, mu, yerr=sd, fmt="none", ecolor="#222222", elinewidth=0.85, capsize=2.2, zorder=4)
        ax_d.scatter(np.full(len(vals), i) + np.linspace(-0.08, 0.08, len(vals)), vals, s=11, color="#1E293B", zorder=5)
        ax_d.text(i, mu + sd + 0.012, f"{mu:.3f}", ha="center", va="bottom", fontsize=6.1)

    ax_d.set_xticks(xc)
    ax_d.set_xticklabels([lbl for _, lbl in m_lips], fontsize=6.4)
    ax_d.set_ylim(0, 0.36)
    ax_d.set_ylabel(r"Partial RDF L1 integral $\int_0^6 |g-g_{\mathrm{ref}}|\,dr$ (Å)")
    ax_d.set_title(r"Partial RDF discrepancy vs held-out structures")

    for ext in ("pdf", "svg", "png"):
        kw = {"dpi": 600} if ext == "png" else {}
        fig.savefig(f"{output}.{ext}", **kw)
    plt.close(fig)
    print("Saved figures/Fig5_md_dynamics.{pdf,svg,png}")


if __name__ == "__main__":
    main()
