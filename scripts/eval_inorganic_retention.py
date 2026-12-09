import os
import csv
import numpy as np
from ase.build import bulk
from mace.calculators import mace_mp, MACECalculator


def build_inorganic_testset(n_per_crystal=8, seed=42):
    """构建严格不含 H/C/N/O 的 8 类纯无机晶体微扰测试集 (共 64 帧)"""
    rng = np.random.default_rng(seed)
    prototypes = [
        ("Si",   bulk("Si",   "diamond",    a=5.43).repeat((2, 2, 2))),
        ("Fe",   bulk("Fe",   "bcc",        a=2.87).repeat((2, 2, 2))),
        ("Cu",   bulk("Cu",   "fcc",        a=3.61).repeat((2, 2, 2))),
        ("Al",   bulk("Al",   "fcc",        a=4.05).repeat((2, 2, 2))),
        ("Mg",   bulk("Mg",   "hcp",        a=3.21, c=5.21).repeat((2, 2, 2))),
        ("NaCl", bulk("NaCl", "rocksalt",   a=5.64).repeat((2, 2, 2))),
        ("KCl",  bulk("KCl",  "rocksalt",   a=6.29).repeat((2, 2, 2))),
        ("ZnS",  bulk("ZnS",  "zincblende", a=5.41).repeat((2, 2, 2))),
    ]
    forbidden = {1, 6, 7, 8}  # H, C, N, O
    frames = []
    for name, proto in prototypes:
        assert forbidden.isdisjoint(set(proto.get_atomic_numbers())), f"{name} 包含有机元素！"
        for _ in range(n_per_crystal):
            atoms = proto.copy()
            atoms.rattle(stdev=0.05, seed=int(rng.integers(0, 100000)))
            atoms.info["crystal"] = name
            frames.append(atoms)
    return frames


def main():
    frames = build_inorganic_testset(n_per_crystal=8, seed=42)
    print(f"已构建纯无机晶体保真度测试集：共 {len(frames)} 帧 (Si/Fe/Cu/Al/Mg/NaCl/KCl/ZnS，严格零 H/C/N/O)")

    base_calc = mace_mp(model="small", device="cuda", default_dtype="float32")
    ref_e, ref_f = [], []
    for atoms in frames:
        a = atoms.copy()
        a.calc = base_calc
        ref_e.append(a.get_potential_energy() / len(a))
        ref_f.append(a.get_forces())
    ref_e = np.array(ref_e)
    crystals = np.array([a.info["crystal"] for a in frames])

    models = [
        ("FullFT (100%)",                 "models/mace_fps_centroid50_e200.model"),
        ("2D EqLoRA r=4 (3.23%)",         "models/mace_fps_eqlora_r4.model"),
        ("2D EqLoRA r=16 (11.66%)",       "models/mace_fps_eqlora_r16.model"),
        ("3D Tucker3D (Unmasked)",        "models/mace_fps_tucker_8_32_32.model"),
        ("3D Tucker3D + Spring 0.0",      "models/mace_fps_tucker_sreg0.model"),
        ("3D Tucker3D + Spring 0.01",     "models/mace_fps_tucker_sreg1e2.model"),
        ("3D Tucker3D + Spring 0.1",      "models/mace_fps_tucker_sreg1e1.model"),
        ("3D Tucker3D StrictZero (inf)",  "models/mace_fps_tucker_8_32_32_masked.model"),
    ]

    rows = []
    print("\n=== 纯无机晶体知识保真度评测 (相对原始 MACE-MP-0-small) ===")
    print(f"{'Method':32s} | {'Raw E (meV/at)':>14s} | {'Rel E (meV/at)':>14s} | {'Force (meV/Å)':>13s}")
    print("-" * 82)

    for label, path in models:
        if not os.path.exists(path):
            print(f"[跳过] 未找到 {path}")
            continue
        try:
            calc = MACECalculator(model_paths=path, device="cuda", default_dtype="float32")
            pred_e, f_diffs = [], []
            for atoms, rf in zip(frames, ref_f):
                a = atoms.copy()
                a.calc = calc
                pred_e.append(a.get_potential_energy() / len(a))
                f_diffs.append(np.abs(a.get_forces() - rf) * 1000.0)
            pred_e = np.array(pred_e)

            raw_e_mae = float(np.mean(np.abs(pred_e - ref_e)) * 1000.0)
            rel_errs = []
            for c_name in np.unique(crystals):
                mask = (crystals == c_name)
                diff_c = pred_e[mask] - ref_e[mask]
                rel_errs.append(np.abs(diff_c - np.mean(diff_c)) * 1000.0)
            rel_e_mae = float(np.mean(np.concatenate(rel_errs)))
            f_mae = float(np.mean(np.concatenate([x.ravel() for x in f_diffs])))

            print(f"{label:32s} | {raw_e_mae:14.2f} | {rel_e_mae:14.2f} | {f_mae:13.2f}")
            rows.append({
                "method": label, "status": "OK",
                "raw_energy_drift_meV_atom": round(raw_e_mae, 3),
                "rel_energy_drift_meV_atom": round(rel_e_mae, 3),
                "force_drift_meV_A": round(f_mae, 3),
            })
        except Exception as exc:
            print(f"{label:32s} | {'FAILED (Pruned)':>47s} ({type(exc).__name__})")
            rows.append({
                "method": label, "status": "FAILED_PRUNED",
                "raw_energy_drift_meV_atom": "N/A",
                "rel_energy_drift_meV_atom": "N/A",
                "force_drift_meV_A": "N/A",
            })

    os.makedirs("results", exist_ok=True)
    out_csv = "results/inorganic_retention.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "method", "status", "raw_energy_drift_meV_atom",
            "rel_energy_drift_meV_atom", "force_drift_meV_A"
        ])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n已保存无机保真度评测结果 -> {out_csv}")


if __name__ == "__main__":
    main()