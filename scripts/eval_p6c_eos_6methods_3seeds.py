import os
import gc
import csv
import numpy as np
import torch
from ase.build import bulk
from ase.eos import EquationOfState
from mace.calculators import mace_mp, MACECalculator

from eval_p2b_eos_and_oxides import PURE_INORGANIC_SPECS, build_eos_frames, fit_eos_properties

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUT_CSV = "results/p6c_eos_6methods_3seeds.csv"

MODEL_GROUPS = [
    ("Masked2D_r2_SReg0",        [(s, f"models/p5_fair_ablation/Masked2D_r2_SReg0_n50_s{s}.model") for s in (42, 43, 44)]),
    ("Masked2D_r2_SReg5e4",      [(s, f"models/p5_fair_ablation/Masked2D_r2_SReg5e4_n50_s{s}.model") for s in (42, 43, 44)]),
    ("Tucker3D_SReg0",           [(s, f"models/p1a_multiseed/Tucker3D_SReg0_n50_s{s}.model") for s in (42, 43, 44)]),
    ("Tucker3D_SReg5e4_EReg0",   [(s, f"models/p1a_multiseed/Tucker3D_SReg5e4_n50_s{s}.model") for s in (42, 43, 44)]),
    ("Tucker3D_SReg5e4_EReg5e5", [(s, f"models/p6_elem_reg/Tucker3D_SReg5e4_EReg5e5_n50_s{s}.model") for s in (42, 43, 44)]),
    ("Tucker3D_SReg5e4_EReg2e4", [(s, f"models/p6_elem_reg/Tucker3D_SReg5e4_EReg2e4_n50_s{s}.model") for s in (42, 43, 44)]),
]


def main():
    scales = np.linspace(0.96, 1.04, 9)
    eos_bank = {f: build_eos_frames(f, cs, a0, scales) for f, cs, a0 in PURE_INORGANIC_SPECS}

    print("计算原厂 MACE-MP-0-small 8 晶参考 EOS...")
    c0 = mace_mp(model="small", device=DEVICE, default_dtype="float32")
    ref_eos = {f: fit_eos_properties(c0, frs) for f, frs in eos_bank.items()}
    del c0
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    rows = []
    for method, items in MODEL_GROUPS:
        for seed, mp in items:
            if not os.path.exists(mp):
                print(f"[跳过] {mp}")
                continue
            calc = MACECalculator(model_paths=mp, device=DEVICE, default_dtype="float32")
            for crystal, frs in eos_bank.items():
                a0_ref, B0_ref, _ = ref_eos[crystal]
                a0, B0, _ = fit_eos_properties(calc, frs)
                da0_pct = abs(a0 - a0_ref) / a0_ref * 100.0
                dB0_pct = abs(B0 - B0_ref) / B0_ref * 100.0
                rows.append({
                    "method": method, "seed": seed, "crystal": crystal,
                    "a0_err_pct": round(da0_pct, 4), "B0_err_pct": round(dB0_pct, 3),
                })
            print(f"  完成: {method} s={seed}")
            del calc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    os.makedirs("results", exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["method", "seed", "crystal", "a0_err_pct", "B0_err_pct"])
        w.writeheader()
        w.writerows(rows)
    print(f"已保存 6 方法 × 3 种子逐晶体 EOS 明细 -> {OUT_CSV}")


if __name__ == "__main__":
    main()
