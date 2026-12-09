import os
import gc
import csv
import numpy as np
import torch
from ase.io import read
from mace.calculators import mace_mp, MACECalculator

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
H_XYZ = "data/acac/test_H_transfer.xyz"
D_XYZ = "data/acac/test_dihedral.xyz"
OUT_CSV = "results/p4_acac_float64_check.csv"

SEEDS = (42, 43, 44)
METHODS = [
    ("ZeroShot", None),
    ("EqLoRA_r4", "models/p1b_acac/EqLoRA_r4_n50_s{seed}.model"),
    ("Tucker3D_SReg0", "models/p1b_acac/Tucker3D_SReg0_n50_s{seed}.model"),
    ("Tucker3D_SReg5e4", "models/p1b_acac/Tucker3D_SReg5e4_n50_s{seed}.model"),
    ("Tucker3D_SReg5e4_EReg2e4", "models/p1b_acac/Tucker3D_SReg5e4_EReg2e4_n50_s{seed}.model"),
]


def eval_path_f64(calc, frames):
    preds = []
    for a in frames:
        x = a.copy()
        x.calc = calc
        preds.append(float(x.get_potential_energy()) * 1000.0)  # meV
    arr = np.array(preds, dtype=np.float64)
    return arr - arr.min()


def main():
    fh = read(H_XYZ, index=":")
    fd = read(D_XYZ, index=":")
    dft_h = np.array([float(a.get_potential_energy()) * 1000.0 for a in fh], dtype=np.float64)
    dft_h -= dft_h.min()
    dft_d = np.array([float(a.get_potential_energy()) * 1000.0 for a in fd], dtype=np.float64)
    dft_d -= dft_d.min()

    rows = []
    for m_name, tmpl in METHODS:
        h_curves, d_curves = [], []
        seeds = [42] if tmpl is None else SEEDS
        for s in seeds:
            if tmpl is None:
                calc = mace_mp(model="small", device=DEVICE, default_dtype="float64")
            else:
                mp = tmpl.format(seed=s)
                calc = MACECalculator(model_paths=mp, device=DEVICE, default_dtype="float64")
            h_curves.append(eval_path_f64(calc, fh))
            d_curves.append(eval_path_f64(calc, fd))
            del calc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        h_arr = np.array(h_curves)
        d_arr = np.array(d_curves)
        h_mean = h_arr.mean(axis=0)
        d_mean = d_arr.mean(axis=0)
        h_pk = float(h_mean.max())
        h_rmse = float(np.sqrt(np.mean((h_mean - dft_h) ** 2)))
        d_pk = float(d_mean.max())
        d_rmse = float(np.sqrt(np.mean((d_mean - dft_d) ** 2)))
        rows.append({
            "method": m_name,
            "n_seeds": len(seeds),
            "dtype": "float64",
            "h_peak_meV": round(h_pk, 3),
            "h_dft_peak_meV": round(float(dft_h.max()), 3),
            "h_rmse_meV": round(h_rmse, 3),
            "d_peak_meV": round(d_pk, 2),
            "d_dft_peak_meV": round(float(dft_d.max()), 2),
            "d_rmse_meV": round(d_rmse, 2),
        })
        print(f"[float64] {m_name:18s} | H peak={h_pk:5.2f} (RMSE={h_rmse:4.2f}) | Dih peak={d_pk:7.2f} (RMSE={d_rmse:6.2f})")

    os.makedirs("results", exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"已保存 -> {OUT_CSV}")


if __name__ == "__main__":
    main()
