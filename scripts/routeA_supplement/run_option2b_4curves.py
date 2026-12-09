import os
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

import re
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from ase.io import read as ase_read
from mace.calculators import mace_mp

CRYSTAL_SPECS = {
    "c-BN": {"file": "BN_qe_pbe_dft_8frames.xyz",  "active_z": 7, "frozen_z": 5},
    "SiC":  {"file": "SiC_qe_pbe_dft_8frames.xyz", "active_z": 6, "frozen_z": 14},
    "ZrC":  {"file": "ZrC_qe_pbe_dft_8frames.xyz", "active_z": 6, "frozen_z": 40},
}
ELEM_KEY_TOKENS = ("node_embedding", "skip_tp", "symmetric_contractions")
E0_KEY_TOKENS = ("atomic_energies",)


def classify_param(name: str) -> str:
    lname = name.lower()
    if any(t in lname for t in E0_KEY_TOKENS):
        return "e0"
    if any(t in lname for t in ELEM_KEY_TOKENS):
        return "elem"
    return "shared"


def load_qe_frames(project_root: Path):
    qe_dir = project_root / "experiments" / "oos_npj_v2" / "qe_dft"
    out = {}
    for cname, spec in CRYSTAL_SPECS.items():
        p = qe_dir / spec["file"]
        if not p.exists():
            matches = list(project_root.rglob(spec["file"]))
            if not matches:
                raise FileNotFoundError(f"Cannot find {spec['file']}")
            p = matches[0]
        atoms_list = ase_read(str(p), index=":")
        forces = []
        for a in atoms_list:
            f = None
            for k in ("REF_forces", "pbe_forces", "dft_forces", "forces", "force"):
                if k in a.arrays:
                    f = a.arrays[k]
                    break
            if f is None:
                f = a.get_forces()
            f = np.asarray(f, dtype=np.float64)
            if np.mean(np.abs(f)) < 50.0:
                f = f * 1000.0
            forces.append(f)
        out[cname] = (atoms_list, forces)
    return out


def get_base(backbone: str, device: str):
    calc = mace_mp(model=backbone, device=device, default_dtype="float32")
    model = calc.models[0]
    base_p = {k: v.detach().cpu().to(torch.float64).clone() for k, v in model.named_parameters()}
    base_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return calc, base_p, base_sd


def load_ckpt(path: Path):
    obj = torch.load(str(path), map_location="cpu", weights_only=False)
    params = {k: v.detach().cpu().to(torch.float64) for k, v in obj.named_parameters()}
    sd = {k: v.detach().cpu() for k, v in obj.state_dict().items()}
    return params, sd


def compute_norms(ckpt_p, base_p):
    e_sq, s_sq, eb_sq, sb_sq = 0.0, 0.0, 0.0, 0.0
    for k, w0 in base_p.items():
        cat = classify_param(k)
        if cat == "e0":
            continue
        diff = ckpt_p[k] - w0
        sq = float(torch.sum(diff * diff).item())
        bsq = float(torch.sum(w0 * w0).item())
        if cat == "elem":
            e_sq += sq
            eb_sq += bsq
        else:
            s_sq += sq
            sb_sq += bsq
    de, ds = float(np.sqrt(e_sq)), float(np.sqrt(s_sq))
    re_rel = de / float(np.sqrt(eb_sq))
    rs_rel = ds / float(np.sqrt(sb_sq))
    return {
        "dW_elem_F": de,
        "dW_shared_F": ds,
        "rel_dW_elem": re_rel,
        "rel_dW_shared": rs_rel,
        "R_abs": de / ds if ds > 1e-12 else np.nan,
        "R_rel": re_rel / rs_rel if rs_rel > 1e-12 else np.nan,
    }


def predict_forces(calc, sd, qe_data, device: str):
    model = calc.models[0]
    dtype = next(model.parameters()).dtype
    cast_sd = {
        k: (v.to(device=device, dtype=dtype) if v.is_floating_point() else v.to(device=device))
        for k, v in sd.items()
    }
    model.load_state_dict(cast_sd, strict=True)
    model.eval()
    calc.reset()
    preds = {}
    for cname, (frames, _) in qe_data.items():
        lst = []
        for a in frames:
            ac = a.copy()
            ac.calc = calc
            calc.reset()
            lst.append(np.asarray(ac.get_forces(), dtype=np.float64) * 1000.0)
        preds[cname] = lst
    return preds


def eval_metrics(preds, base_preds, qe_data):
    row = {}
    for cname, spec in CRYSTAL_SPECS.items():
        frames, refs = qe_data[cname]
        ap, np_, fp, ad, nd, fd = [], [], [], [], [], []
        for a, pr, bp, rf in zip(frames, preds[cname], base_preds[cname], refs):
            z = a.get_atomic_numbers()
            ma = (z == spec["active_z"])
            mf = (z == spec["frozen_z"])
            ep = np.abs(pr - rf)
            ed = np.abs(pr - bp)
            ap.append(ep); np_.append(ep[ma]); fp.append(ep[mf])
            ad.append(ed); nd.append(ed[ma]); fd.append(ed[mf])
        pfx = cname.replace("-", "")
        row[f"{pfx}_pbe_all"] = float(np.mean(ap))
        row[f"{pfx}_pbe_act"] = float(np.mean(np_))
        row[f"{pfx}_pbe_frz"] = float(np.mean(fp))
        row[f"{pfx}_drf_act"] = float(np.mean(nd))
        row[f"{pfx}_drf_frz"] = float(np.mean(fd))
    return row


def interp_state(base_sd, ckpt_sd, t: float):
    out = {}
    for k, w0 in base_sd.items():
        w1 = ckpt_sd[k]
        if not w0.is_floating_point():
            out[k] = w1.clone()
            continue
        cat = classify_param(k)
        if cat == "elem":
            out[k] = (w0.to(torch.float64) + t * (w1.to(torch.float64) - w0.to(torch.float64))).to(w0.dtype)
        elif cat == "e0":
            out[k] = w0.clone()
        else:
            out[k] = w1.clone()
    return out


def resolve_path(project_root: Path, raw_p: str):
    p = Path(str(raw_p))
    if p.exists():
        return p
    p2 = project_root / p
    return p2 if p2.exists() else None


def find_s9_model_paths(project_root: Path):
    s9_csv = project_root / "experiments" / "routeA_supplement" / "results" / "table_s9_raw.csv"
    df = pd.read_csv(s9_csv)
    path_col = None
    for c in df.columns:
        sample = str(df[c].iloc[0])
        if ".model" in sample.lower():
            path_col = c
            break
    method_col = "method" if "method" in df.columns else df.columns[0]
    seed_col = "seed" if "seed" in df.columns else None

    mapping = {}  # (method, seed) -> Path
    if path_col is not None:
        for _, r in df.iterrows():
            m = str(r[method_col])
            s = int(r[seed_col]) if seed_col else int(re.search(r"s(\d+)", str(r[path_col])).group(1))
            p = resolve_path(project_root, r[path_col])
            if p is not None:
                mapping[(m, s)] = p
    return mapping


def find_small_tucker_shared_s43(project_root: Path):
    cands = [
        p for p in (project_root / "models").rglob("*.model")
        if "p1a" in str(p).lower()
        and "sreg5e4" in p.name.lower()
        and "ereg" not in p.name.lower()
        and "n50" in p.name.lower() and "s43" in p.name.lower()
    ]
    if not cands:
        cands = [
            p for p in (project_root / "models").rglob("*.model")
            if "tucker" in p.name.lower()
            and "sreg5e4" in p.name.lower()
            and "ereg" not in p.name.lower()
            and "n50" in p.name.lower() and "s43" in p.name.lower()
            and "acac" not in str(p).lower()
            and "lips" not in str(p).lower()
        ]
    return cands[0] if cands else None


def main():
    project_root = Path(".").resolve()
    out_dir = project_root / "experiments" / "routeA_supplement" / "results"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    qe_data = load_qe_frames(project_root)
    calc_s, base_s_p, base_s_sd = get_base("small", device)
    calc_m, base_m_p, base_m_sd = get_base("medium", device)
    base_pr_s = predict_forces(calc_s, base_s_sd, qe_data, device)
    base_pr_m = predict_forces(calc_m, base_m_sd, qe_data, device)

    s9_map = find_s9_model_paths(project_root)

    # Part A: Complete 2D LoRA weight-shift norms & 24-frame drift (all 3 variants x 3 seeds)
    lora_rows = []
    for method in ("Masked2D_LoRA_Unanchored", "Masked2D_LoRA_Shared", "Masked2D_LoRA_Dual_II"):
        for seed in (42, 43, 44):
            p = s9_map.get((method, seed))
            if p is None:
                print(f"[WARN] Missing S9 path for {method} s={seed}")
                continue
            ckpt_p, ckpt_sd = load_ckpt(p)
            norms = compute_norms(ckpt_p, base_s_p)
            preds = predict_forces(calc_s, ckpt_sd, qe_data, device)
            met = eval_metrics(preds, base_pr_s, qe_data)
            lora_rows.append({"method": method, "seed": seed, "checkpoint": str(p.resolve().relative_to(project_root)), **norms, **met})

    lora_df = pd.DataFrame(lora_rows)
    lora_df.to_csv(out_dir / "option2b_2d_lora_norms_raw.csv", index=False)

    # Part B: 4-way continuous branch interpolation W(t) at seed=43
    targets = [
        ("Small_DirectMask_Shared_s43", "small", s9_map.get(("DirectMask_SharedAnchor", 43))),
        ("Small_2DLoRA_Shared_s43",     "small", s9_map.get(("Masked2D_LoRA_Shared", 43))),
        ("Small_3DTucker_Shared_s43",   "small", find_small_tucker_shared_s43(project_root)),
        ("Medium_3DTucker_Shared_s43",  "medium", project_root / "models" / "routeA_s10_mace_mp0_medium" / "Shared_anchor_n50_s43.model"),
    ]

    t_grid = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    interp_rows = []
    for label, bb, p in targets:
        if p is None or not p.exists():
            print(f"[WARN] Missing target for interpolation: {label} ({p})")
            continue
        _, ckpt_sd = load_ckpt(p)
        calc = calc_s if bb == "small" else calc_m
        base_sd = base_s_sd if bb == "small" else base_m_sd
        base_pr = base_pr_s if bb == "small" else base_pr_m
        for t in t_grid:
            sd_t = interp_state(base_sd, ckpt_sd, t)
            pr_t = predict_forces(calc, sd_t, qe_data, device)
            met = eval_metrics(pr_t, base_pr, qe_data)
            interp_rows.append({"model": label, "backbone": bb, "t": t, **met})

    interp_df = pd.DataFrame(interp_rows)
    interp_df.to_csv(out_dir / "option2b_4curves_interpolation.csv", index=False)

    # Build Markdown output
    lines = ["# Option 2b Patch: Complete 2D LoRA Norms & 4-Curve W(t) Interpolation (seed=43)\n"]

    lines.append("## 1. Masked 2D LoRA Weight-Shift Norms & 24-Frame Drift (small, n = 3)\n")
    lines.append("| Method | n | ||dW_elem||_F | ||dW_shared||_F | R_abs (e/s) | c-BN drift (N / B) | SiC drift (C / Si) | ZrC drift (C / Zr) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for meth, g in lora_df.groupby("method", sort=False):
        lines.append(
            f"| {meth} | {len(g)} | "
            f"{g['dW_elem_F'].mean():.3f} ± {g['dW_elem_F'].std(ddof=1):.3f} | "
            f"{g['dW_shared_F'].mean():.3f} ± {g['dW_shared_F'].std(ddof=1):.3f} | "
            f"{g['R_abs'].mean():.2f} ± {g['R_abs'].std(ddof=1):.2f} | "
            f"{g['cBN_drf_act'].mean():.1f} / {g['cBN_drf_frz'].mean():.1f} | "
            f"{g['SiC_drf_act'].mean():.1f} / {g['SiC_drf_frz'].mean():.1f} | "
            f"{g['ZrC_drf_act'].mean():.1f} / {g['ZrC_drf_frz'].mean():.1f} |"
        )

    lines.append("\n### Per-seed 2D LoRA Details\n")
    lines.append("| Method | Seed | ||dW_e||_F | ||dW_s||_F | R_abs | c-BN PBE (N / B) | c-BN drift (N / B) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for _, r in lora_df.iterrows():
        lines.append(
            f"| {r['method']} | {int(r['seed'])} | {r['dW_elem_F']:.3f} | {r['dW_shared_F']:.3f} | "
            f"{r['R_abs']:.2f} | {r['cBN_pbe_act']:.1f} / {r['cBN_pbe_frz']:.1f} | "
            f"{r['cBN_drf_act']:.1f} / {r['cBN_drf_frz']:.1f} |"
        )

    lines.append("\n## 2. Four-Way Branch Continuous Interpolation W(t) = W0 + dW_shared + t * dW_elem (seed=43)\n")
    lines.append("| Model | t | c-BN all | c-BN N | c-BN B | c-BN B drift | SiC all | SiC Si | SiC Si drift | ZrC all | ZrC Zr drift |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for _, r in interp_df.iterrows():
        lines.append(
            f"| {r['model']} | {r['t']:.1f} | "
            f"{r['cBN_pbe_all']:.1f} | {r['cBN_pbe_act']:.1f} | {r['cBN_pbe_frz']:.1f} | {r['cBN_drf_frz']:.1f} | "
            f"{r['SiC_pbe_all']:.1f} | {r['SiC_pbe_frz']:.1f} | {r['SiC_drf_frz']:.1f} | "
            f"{r['ZrC_pbe_all']:.1f} | {r['ZrC_drf_frz']:.1f} |"
        )

    md_text = "\n".join(lines) + "\n"
    out_md = out_dir / "Option2b_4Curves_Patch.md"
    out_md.write_text(md_text, encoding="utf-8")
    print("\n" + md_text)
    print(f"[DONE] Saved to {out_md}")


if __name__ == "__main__":
    main()