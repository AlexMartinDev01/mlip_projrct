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
    "legend.fontsize": 6.5,
    "axes.linewidth": 0.75,
    "axes.facecolor": "white",
    "figure.facecolor": "white",
    "mathtext.default": "regular",
})

METHODS = [
    ("EqLoRA_r4",                "2D EqLoRA",      "#80868B", "s", "--"),
    ("Tucker3D_SReg0",           "Masked Tucker",  "#568F80", "^", "-."),
    ("Tucker3D_SReg5e4",         "Shared anchor",  "#C48B3B", "v", "-"),
    ("Tucker3D_SReg5e4_EReg2e4", "Dual anchor II", "#AE4036", "o", "-"),
]


def clean_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)


def main(output="figures/Fig3_3bpa_nested_scaling", letters="abcd"):
    # Strictly nested 10/25/50 from p1a_unified_full_raw.csv + clean nested100_v2 from experiments/nested100_v2/
    df_10_50 = pd.read_csv("results/p1a_unified_full_raw.csv")
    df_10_50 = df_10_50[df_10_50["train_frames"].isin([10, 25, 50])].copy()
    df_100 = pd.read_csv("experiments/nested100_v2/results/3bpa_nested100_v2_raw.csv")
    cols = ["method", "train_frames", "seed", "f300_mae_meV_A", "f1200_mae_meV_A", "inorg_f_meV_A"]
    df = pd.concat([df_10_50[cols], df_100[cols]], ignore_index=True)

    p7 = pd.read_csv("results/p7_3bpa_full_raw.csv")

    fig = plt.figure(figsize=(7.2, 5.5))
    gs = fig.add_gridspec(2, 2, left=0.09, right=0.985, top=0.93, bottom=0.12, wspace=0.27, hspace=0.38)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    for ax, lt in zip((ax_a, ax_b, ax_c, ax_d), letters):
        clean_ax(ax)
        ax.text(-0.14, 1.07, lt, transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="bottom", ha="left")

    frames_x = [10, 25, 50, 100]
    for ax, col, ylab, title in [
        (ax_a, "f300_mae_meV_A",  "3BPA 300 K force MAE (meV/Å)",           "In-domain 300 K scaling (nested 10–100)"),
        (ax_b, "f1200_mae_meV_A", "3BPA 1200 K force MAE (meV/Å)",          "Out-of-distribution 1200 K scaling"),
        (ax_c, "inorg_f_meV_A",   "Disjoint 8-crystal drift vs. MACE (meV/Å)", "Unseen disjoint crystal retention"),
    ]:
        for m_key, m_lbl, color, mk, ls in METHODS:
            means, stds = [], []
            for nf in frames_x:
                sub = df[(df["method"] == m_key) & (df["train_frames"] == nf)][col]
                means.append(sub.mean()); stds.append(sub.std(ddof=1))
            ax.errorbar(frames_x, means, yerr=stds, color=color, marker=mk, linestyle=ls,
                        linewidth=1.35, markersize=4.8, capsize=2.0, elinewidth=0.85,
                        markeredgecolor="white", markeredgewidth=0.4, label=m_lbl)
        ax.set_xticks(frames_x)
        ax.set_xlabel("Nested training frames (zero val/test overlap)")
        ax.set_ylabel(ylab)
        ax.set_title(title)

    # Panel d: 50-frame 3BPA full 4-split testbench (300K, 600K, 1200K, Dihedral)
    splits = [("f_300K_mae", "300 K"), ("f_600K_mae", "600 K"), ("f_1200K_mae", "1200 K"), ("f_dih_mae", "Dihedral")]
    xd = np.arange(len(splits))
    m_d = [
        ("ZeroShot",                 "Zero-shot (n=1)",  "#A5ADB5", False),
        ("FullFT_e200",              "FullFT (s=42, n=1)", "#444444", False),
        ("EqLoRA_r4",                "2D EqLoRA",        "#80868B", True),
        ("Tucker3D_SReg0",           "Masked Tucker",    "#568F80", True),
        ("Tucker3D_SReg5e4_EReg0",   "Shared anchor",    "#C48B3B", True),
        ("Tucker3D_SReg5e4_EReg2e4", "Dual anchor II",   "#AE4036", True),
    ]
    wd = 0.13
    for mi, (mk, mlbl, col, has_sd) in enumerate(m_d):
        means, stds = [], []
        sub = p7[p7["method"] == mk]
        if mk == "FullFT_e200":
            sub = sub[sub["seed"] == 42]
        for sc, _ in splits:
            vals = sub[sc].astype(float)
            means.append(vals.mean())
            stds.append(vals.std(ddof=1) if (has_sd and len(vals) > 1) else 0.0)
        pos = xd + (mi - 2.5) * wd
        ax_d.bar(pos, means, width=wd, color=col, edgecolor="white", lw=0.35, label=mlbl if not has_sd else None)
        if has_sd:
            ax_d.errorbar(pos, means, yerr=stds, fmt="none", ecolor="#222222", elinewidth=0.7, capsize=1.3)

    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([s[1] for s in splits])
    ax_d.set_ylabel("3BPA force MAE (meV/Å)")
    ax_d.set_title("50-frame 3BPA full testbench (n = 3; baselines n = 1)")

    h1, l1 = ax_a.get_legend_handles_labels()
    h2, l2 = ax_d.get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="lower center", ncol=6, frameon=False, fontsize=6.4, bbox_to_anchor=(0.52, 0.008), columnspacing=0.9)

    for ext in ("pdf", "svg", "png"):
        kw = {"dpi": 600} if ext == "png" else {}
        fig.savefig(f"{output}.{ext}", **kw)
    plt.close(fig)
    print("Saved figures/Fig3_3bpa_nested_scaling.{pdf,svg,png}")


if __name__ == "__main__":
    main()
