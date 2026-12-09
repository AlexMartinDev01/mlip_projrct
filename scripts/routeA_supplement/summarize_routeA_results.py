"""
Route A Summary Aggregator:
Reads table_s9_raw.csv, table_s10_raw.csv, table_s10_per_frame_paired.csv, and table_s11{a,b,c}_*.csv
and generates:
  1. experiments/routeA_supplement/results/RouteA_Summary_Report.md (clean Markdown tables ready to share)
  2. experiments/routeA_supplement/results/RouteA_Source_Data.xlsx (Excel workbook with all sheets)
"""
from pathlib import Path
import pandas as pd

RES = Path(__file__).resolve().parent / "results"


def fmt_ms(series, dec=2):
    s = pd.Series(series).dropna().astype(float)
    f = f",.{dec}f"
    if len(s) <= 1:
        return format(s.iloc[0], f) if len(s) == 1 else "N/A"
    return f"{format(s.mean(), f)} ± {format(s.std(ddof=1), f)}"


def md_table(headers, rows, aligns=None):
    if aligns is None:
        aligns = ["---"] * len(headers)
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(aligns) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def main():
    sections = ["# Route A Supplementary Experiments Summary (Tables S9–S11)"]
    sheets = {}

    # Table S9
    p9 = RES / "table_s9_raw.csv"
    if p9.exists():
        df9 = pd.read_csv(p9)
        sheets["TableS9_Raw"] = df9
        rows9 = []
        for m, g in df9.groupby("method", sort=False):
            rows9.append([
                m, len(g),
                fmt_ms(g["f300_meV_A"]), fmt_ms(g["inorg8_drift_meV_A"]),
                fmt_ms(g["BN_pbe_all"]), fmt_ms(g["BN_pbe_frozen"]),
                fmt_ms(g["SiC_pbe_all"]), fmt_ms(g["SiC_pbe_frozen"]),
                fmt_ms(g["ZrC_pbe_all"]), fmt_ms(g["ZrC_pbe_frozen"]),
            ])
        sections.append(
            "## Table S9 | Non-Tucker direct element-masked FT & complete 2D LoRA ablation (50-frame 3BPA, n = 3)\n\n"
            + md_table(
                ["Method", "n", "3BPA 300 K", "Inorg-8 drift", "c-BN all", "c-BN B", "SiC all", "SiC Si", "ZrC all", "ZrC Zr"],
                rows9,
                ["---"] + ["---:"] * 9,
            )
        )

    # Table S10
    p10 = RES / "table_s10_raw.csv"
    if p10.exists():
        df10 = pd.read_csv(p10)
        sheets["TableS10_Raw"] = df10
        bb = df10["backbone"].iloc[0]
        rows10 = []
        for m, g in df10.groupby("method", sort=False):
            rows10.append([
                m, len(g),
                fmt_ms(g["f300_meV_A"]), fmt_ms(g["inorg8_drift_meV_A"]),
                fmt_ms(g["BN_pbe_all"]), fmt_ms(g["BN_pbe_frozen"]),
                fmt_ms(g["SiC_pbe_all"]), fmt_ms(g["SiC_pbe_frozen"]),
                fmt_ms(g["ZrC_pbe_all"]), fmt_ms(g["ZrC_pbe_frozen"]),
            ])
        sec10 = (
            f"## Table S10 | Second foundation backbone replication ({bb}, 50-frame 3BPA)\n\n"
            + md_table(
                ["Method", "n", "3BPA 300 K", "Inorg-8 drift", "c-BN all", "c-BN B", "SiC all", "SiC Si", "ZrC all", "ZrC Zr"],
                rows10,
                ["---"] + ["---:"] * 9,
            )
        )
        p10pf = RES / "table_s10_per_frame_paired.csv"
        if p10pf.exists():
            pf = pd.read_csv(p10pf)
            sheets["TableS10_PerFrame"] = pf
            pv = pf.pivot(index=["formula", "frame_idx"], columns="method", values="dft_mae_all")
            wins = []
            for sym in ["BN", "SiC", "ZrC"]:
                if sym in pv.index.get_level_values(0):
                    t = pv.loc[sym]
                    w = int((t["Dual_anchor_II"] < t["Shared_anchor"]).sum())
                    wins.append(f"{'c-BN' if sym=='BN' else sym}: {w}/{len(t)}")
            sec10 += "\n\nPaired frame-by-frame wins (Dual anchor II < Shared anchor): " + ", ".join(wins) + "."
        sections.append(sec10)

    # Table S11 A, B, C
    for tag, title in [
        ("table_s11a_equivalence_and_mask.csv", "Table S11a | Merge numerical equivalence & zero-mask verification"),
        ("table_s11b_efficiency.csv",           "Table S11b | Single-GPU computational efficiency benchmark"),
        ("table_s11c_dft_geometry_audit.csv",   "Table S11c | 24-frame QE-PBE geometry & force health check"),
    ]:
        pt = RES / tag
        if pt.exists():
            dft = pd.read_csv(pt)
            sheets[tag.replace(".csv", "")[:31]] = dft
            sections.append(f"## {title}\n\n" + md_table(list(dft.columns), dft.values.tolist()))

    report = "\n\n".join(sections) + "\n"
    out_md = RES / "RouteA_Summary_Report.md"
    out_md.write_text(report, encoding="utf8")

    if sheets:
        out_xlsx = RES / "RouteA_Source_Data.xlsx"
        with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
            for sname, sdf in sheets.items():
                sdf.to_excel(writer, sheet_name=sname, index=False)
        print(f"Saved {out_md} and {out_xlsx}")
    print("\n" + report)


if __name__ == "__main__":
    main()
