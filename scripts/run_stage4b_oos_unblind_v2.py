import os
import gc
import csv
import copy
import json
from datetime import datetime
import numpy as np
import torch
from ase.build import bulk
from ase.io import write
from ase.eos import EquationOfState
from ase import units
from mace.calculators import mace_mp

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEEDS = (42, 43, 44)
ELEM_KEYS = ("symmetric_contractions", "skip_tp", "node_embedding")

OUT_ROOT = os.path.join("experiments", "oos_npj_v2")
RES_DIR = os.path.join(OUT_ROOT, "results")
DFT_DIR = os.path.join(OUT_ROOT, "dft_export")

CRYSTAL_PANEL = [
    {
        "formula": "SiC", "role": "in_sample_ref", "crystal": "zincblende", "a0": 4.360, "c0": None,
        "active_sym": "C", "active_z": 6, "frozen_sym": "Si", "frozen_z": 14,
        "a0_exp_A": 4.360, "c0_exp_A": None, "B0_exp_GPa": 224.0,
    },
    {
        "formula": "AlN", "role": "in_sample_ref", "crystal": "wurtzite", "a0": 3.112, "c0": 4.982,
        "active_sym": "N", "active_z": 7, "frozen_sym": "Al", "frozen_z": 13,
        "a0_exp_A": 3.112, "c0_exp_A": 4.982, "B0_exp_GPa": 208.0,
    },
    {
        "formula": "TiC", "role": "out_of_sample", "crystal": "rocksalt", "a0": 4.328, "c0": None,
        "active_sym": "C", "active_z": 6, "frozen_sym": "Ti", "frozen_z": 22,
        "a0_exp_A": 4.328, "c0_exp_A": None, "B0_exp_GPa": 242.0,
    },
    {
        "formula": "ZrC", "role": "out_of_sample", "crystal": "rocksalt", "a0": 4.698, "c0": None,
        "active_sym": "C", "active_z": 6, "frozen_sym": "Zr", "frozen_z": 40,
        "a0_exp_A": 4.698, "c0_exp_A": None, "B0_exp_GPa": 223.0,
    },
    {
        "formula": "BN", "role": "out_of_sample", "crystal": "zincblende", "a0": 3.615, "c0": None,
        "active_sym": "N", "active_z": 7, "frozen_sym": "B", "frozen_z": 5,
        "a0_exp_A": 3.615, "c0_exp_A": None, "B0_exp_GPa": 382.0,
    },
    {
        "formula": "ZnO", "role": "out_of_sample", "crystal": "wurtzite", "a0": 3.250, "c0": 5.207,
        "active_sym": "O", "active_z": 8, "frozen_sym": "Zn", "frozen_z": 30,
        "a0_exp_A": 3.250, "c0_exp_A": 5.207, "B0_exp_GPa": 143.0,
    },
    {
        "formula": "LiH", "role": "out_of_sample", "crystal": "rocksalt", "a0": 4.083, "c0": None,
        "active_sym": "H", "active_z": 1, "frozen_sym": "Li", "frozen_z": 3,
        "a0_exp_A": 4.083, "c0_exp_A": None, "B0_exp_GPa": 32.3,
    },
]


def is_elem_param(name):
    return any(k in name for k in ELEM_KEYS)


def build_unit_and_perturbed(spec, n_frames=8, sigma=0.05, seed=42):
    rng = np.random.default_rng(seed)
    if spec["crystal"] == "wurtzite":
        # 六方纤锌矿：严禁使用 cubic=True；保持精确实验 a, c 与内坐标 u
        unit = bulk(spec["formula"], "wurtzite", a=spec["a0"], c=spec["c0"])
        supercell = unit.repeat((2, 2, 2))
    else:
        unit = bulk(spec["formula"], spec["crystal"], a=spec["a0"], cubic=True)
        supercell = unit.repeat((2, 2, 2)) if len(unit) < 8 else unit.copy()

    frames = []
    for _ in range(n_frames):
        x = supercell.copy()
        x.positions += rng.normal(0.0, sigma, size=x.positions.shape)
        frames.append(x)
    return unit, frames


def get_forces_array(model_obj, frames):
    calc = mace_mp(model="small", device=DEVICE, default_dtype="float32")
    calc.models = [model_obj.to(DEVICE).float()]
    calc.models[0].eval()
    out = []
    for a in frames:
        x = a.copy()
        x.calc = calc
        out.append(x.get_forces().copy())
    del calc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.array(out)


def compute_eos_metrics_rigorous(model_obj, unit_atoms, spec, strains=np.linspace(0.95, 1.05, 9)):
    """
    严格体积-能量 EOS 拟合：
    - 立方晶体：等比例晶胞缩放；
    - 六方纤锌矿：保持实验 c/a 比与内坐标 u 的静水体积缩放 (scale_atoms=True)，
      直接以 E(V) 拟合 V0 与 B0，不用 V0^(1/3) 代替六方晶格常数。
    """
    calc = mace_mp(model="small", device=DEVICE, default_dtype="float64")
    calc.models = [model_obj.to(DEVICE).double()]
    calc.models[0].eval()

    vols, engs = [], []
    cell0 = unit_atoms.get_cell().copy()
    v_init = float(unit_atoms.get_volume())
    for s in strains:
        x = unit_atoms.copy()
        x.set_cell(cell0 * s, scale_atoms=True)
        x.calc = calc
        vols.append(float(x.get_volume()))
        engs.append(float(x.get_potential_energy()))

    del calc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    vols = np.array(vols)
    engs = np.array(engs)
    try:
        eos = EquationOfState(vols, engs, eos="birchmurnaghan")
        v0, e0, b = eos.fit()
        b_gpa = float(b / units.kJ * 1.0e24)
        scale_eq = float((v0 / v_init) ** (1.0 / 3.0))
        status = "birchmurnaghan_ok"
    except Exception:
        coeffs = np.polyfit(vols, engs, 2)
        d2e = 2.0 * coeffs[0]
        v0 = float(-coeffs[1] / (2.0 * coeffs[0])) if abs(coeffs[0]) > 1e-12 else v_init
        b_gpa = float(v_init * d2e / units.kJ * 1.0e24)
        scale_eq = float(np.clip(v0 / v_init, 0.5, 1.5) ** (1.0 / 3.0))
        status = "poly2_fallback"

    a_eq = float(spec["a0"] * scale_eq)
    c_eq = float(spec["c0"] * scale_eq) if spec["c0"] is not None else None
    return v0, a_eq, c_eq, b_gpa, status


def main():
    print("\n" + "=" * 88)
    print("[Stage 4B] 样本外 5 种重叠元素晶体揭盲评测 + 分支因果干预 + 规范 EOS 物理验证")
    print("=" * 88, flush=True)
    os.makedirs(RES_DIR, exist_ok=True)
    os.makedirs(DFT_DIR, exist_ok=True)

    c0 = mace_mp(model="small", device="cpu", default_dtype="float32")
    m0_cpu = c0.models[0].float()

    method_templates = [
        ("Anchored_2D_LoRA", "models/p5_fair_ablation/Masked2D_r2_SReg5e4_n50_s{seed}.model", False),
        ("Masked_Tucker", "models/p1a_multiseed/Tucker3D_SReg0_n50_s{seed}.model", False),
        ("Shared_anchor", "models/p1a_multiseed/Tucker3D_SReg5e4_n50_s{seed}.model", True),
        ("Dual_anchor_II", "models/p6_elem_reg/Tucker3D_SReg5e4_EReg2e4_n50_s{seed}.model", True),
    ]

    raw_force_rows = []
    sum_force_rows = []
    interv_rows = []
    eos_rows = []
    eos_sum_rows = []

    for spec in CRYSTAL_PANEL:
        sym = spec["formula"]
        unit_atoms, frames = build_unit_and_perturbed(spec, n_frames=8, sigma=0.05, seed=42)
        if sym in ("SiC", "TiC", "ZrC", "BN"):
            write(os.path.join(DFT_DIR, f"{sym}_perturbed_8frames.xyz"), frames)

        z_arr = frames[0].get_atomic_numbers()
        act_mask = (z_arr == spec["active_z"])
        frz_mask = (z_arr == spec["frozen_z"])

        f0 = get_forces_array(copy.deepcopy(m0_cpu), frames)
        v0_mace, a0_mace, c0_mace, b0_mace, st0 = compute_eos_metrics_rigorous(copy.deepcopy(m0_cpu), unit_atoms, spec)
        eos_mode = "hex_fixed_c_over_a_and_u" if spec["crystal"] == "wurtzite" else "cubic_hydrostatic"
        print(
            f"\n--- [{sym:3s} | {spec['role']:13s} | {eos_mode}] ZeroShot MACE: "
            f"V0={v0_mace:.2f} A^3, a0={a0_mace:.3f} A (exp {spec['a0_exp_A']:.3f}), "
            f"B0={b0_mace:.1f} GPa (exp {spec['B0_exp_GPa']:.1f}, {st0}) ---",
            flush=True,
        )

        for m_lbl, tmpl, do_interv in method_templates:
            p_all, p_act, p_frz = [], [], []
            p_v0, p_a0, p_b0, p_db0_mace, p_db0_exp = [], [], [], [], []
            for seed in SEEDS:
                mp = tmpl.format(seed=seed)
                m_ft = torch.load(mp, map_location="cpu", weights_only=False).float()
                f_ft = get_forces_array(copy.deepcopy(m_ft), frames)
                diff = np.abs(f_ft - f0) * 1000.0
                all_m = float(np.mean(diff))
                act_m = float(np.mean(diff[:, act_mask, :]))
                frz_m = float(np.mean(diff[:, frz_mask, :]))
                p_all.append(all_m); p_act.append(act_m); p_frz.append(frz_m)

                raw_force_rows.append({
                    "formula": sym, "role": spec["role"], "crystal": spec["crystal"],
                    "active_elem": spec["active_sym"], "frozen_elem": spec["frozen_sym"],
                    "method": m_lbl, "seed": seed,
                    "drift_all_meV_A": round(all_m, 2),
                    "drift_active_meV_A": round(act_m, 2),
                    "drift_frozen_meV_A": round(frz_m, 2),
                })

                v_ft, a_ft, c_ft, b_ft, st_ft = compute_eos_metrics_rigorous(copy.deepcopy(m_ft), unit_atoms, spec)
                db0_mace = abs(b_ft - b0_mace) / max(abs(b0_mace), 1e-6) * 100.0
                db0_exp = abs(b_ft - spec["B0_exp_GPa"]) / spec["B0_exp_GPa"] * 100.0
                p_v0.append(v_ft); p_a0.append(a_ft); p_b0.append(b_ft)
                p_db0_mace.append(db0_mace); p_db0_exp.append(db0_exp)

                eos_rows.append({
                    "formula": sym, "role": spec["role"], "eos_mode": eos_mode,
                    "method": m_lbl, "seed": seed,
                    "V0_pred_A3": round(v_ft, 3), "V0_mace0_A3": round(v0_mace, 3),
                    "a0_pred_A": round(a_ft, 4), "a0_exp_A": spec["a0_exp_A"],
                    "c0_pred_A": round(c_ft, 4) if c_ft is not None else "",
                    "B0_pred_GPa": round(b_ft, 2), "B0_mace0_GPa": round(b0_mace, 2), "B0_exp_GPa": spec["B0_exp_GPa"],
                    "dB0_vs_mace0_pct": round(db0_mace, 2), "dB0_vs_exp_pct": round(db0_exp, 2),
                    "fit_status": st_ft,
                })

                if do_interv:
                    sd_ft = {n: p.detach().clone() for n, p in m_ft.named_parameters()}
                    m_s = copy.deepcopy(m0_cpu)
                    m_e = copy.deepcopy(m0_cpu)
                    for n, p in m_s.named_parameters():
                        if n in sd_ft and not is_elem_param(n):
                            p.data.copy_(sd_ft[n])
                    for n, p in m_e.named_parameters():
                        if n in sd_ft and is_elem_param(n):
                            p.data.copy_(sd_ft[n])
                    fs = get_forces_array(m_s, frames)
                    fe = get_forces_array(m_e, frames)
                    f_int = f_ft - fs - fe + f0
                    for cond, arr in [
                        ("Shared_only", fs - f0),
                        ("Element_only", fe - f0),
                        ("Full_merged", f_ft - f0),
                        ("Interaction_term", f_int),
                    ]:
                        d_c = np.abs(arr) * 1000.0
                        interv_rows.append({
                            "formula": sym, "role": spec["role"],
                            "active_elem": spec["active_sym"], "frozen_elem": spec["frozen_sym"],
                            "method": m_lbl, "seed": seed, "condition": cond,
                            "drift_all_meV_A": round(float(np.mean(d_c)), 2),
                            "drift_active_meV_A": round(float(np.mean(d_c[:, act_mask, :])), 2),
                            "drift_frozen_meV_A": round(float(np.mean(d_c[:, frz_mask, :])), 2),
                        })
                    del m_s, m_e
                del m_ft

            sum_force_rows.append({
                "formula": sym, "role": spec["role"],
                "active_elem": spec["active_sym"], "frozen_elem": spec["frozen_sym"],
                "method": m_lbl, "n_seeds": 3,
                "drift_all_mean": round(float(np.mean(p_all)), 2),
                "drift_all_std": round(float(np.std(p_all, ddof=1)), 2),
                "drift_active_mean": round(float(np.mean(p_act)), 2),
                "drift_active_std": round(float(np.std(p_act, ddof=1)), 2),
                "drift_frozen_mean": round(float(np.mean(p_frz)), 2),
                "drift_frozen_std": round(float(np.std(p_frz, ddof=1)), 2),
            })
            eos_sum_rows.append({
                "formula": sym, "role": spec["role"], "eos_mode": eos_mode,
                "method": m_lbl, "n_seeds": 3,
                "B0_mace0_GPa": round(b0_mace, 2), "B0_exp_GPa": spec["B0_exp_GPa"],
                "B0_pred_mean_GPa": round(float(np.mean(p_b0)), 2),
                "B0_pred_std_GPa": round(float(np.std(p_b0, ddof=1)), 2),
                "dB0_vs_mace0_mean_pct": round(float(np.mean(p_db0_mace)), 2),
                "dB0_vs_exp_mean_pct": round(float(np.mean(p_db0_exp)), 2),
            })
            print(
                f"  [{sym:3s} | {m_lbl:16s}] Drift(all/act/frz) = "
                f"{np.mean(p_all):6.1f}±{np.std(p_all,ddof=1):5.1f} / "
                f"{np.mean(p_act):6.1f}±{np.std(p_act,ddof=1):5.1f} / "
                f"{np.mean(p_frz):6.1f}±{np.std(p_frz,ddof=1):5.1f} | "
                f"B0={np.mean(p_b0):6.1f}±{np.std(p_b0,ddof=1):5.1f} GPa (vs_MACE={np.mean(p_db0_mace):.1f}%, vs_exp={np.mean(p_db0_exp):.1f}%)",
                flush=True,
            )

    for fn, rows_list in [
        ("oos_force_drift_raw_v2.csv", raw_force_rows),
        ("oos_force_drift_summary_v2.csv", sum_force_rows),
        ("oos_branch_intervention_v2.csv", interv_rows),
        ("oos_eos_raw_v2.csv", eos_rows),
        ("oos_eos_summary_v2.csv", eos_sum_rows),
    ]:
        with open(os.path.join(RES_DIR, fn), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_list[0].keys()))
            w.writeheader()
            w.writerows(rows_list)

    # === 按冻结预注册表逐条打分（零事后改阈值） ===
    def get_frz_mean(sym, method):
        for r in sum_force_rows:
            if r["formula"] == sym and r["method"] == method:
                return r["drift_frozen_mean"]
        return None

    def get_interv_frz_mean(sym, method, cond):
        vals = [r["drift_frozen_meV_A"] for r in interv_rows if r["formula"] == sym and r["method"] == method and r["condition"] == cond]
        return float(np.mean(vals)) if vals else None

    scorecard = []
    for sym in ("TiC", "ZrC", "BN", "ZnO", "LiH"):
        sh_frz = get_frz_mean(sym, "Shared_anchor")
        du_frz = get_frz_mean(sym, "Dual_anchor_II")
        a2d_frz = get_frz_mean(sym, "Anchored_2D_LoRA")
        red_pct = (sh_frz - du_frz) / max(sh_frz, 1e-9) * 100.0
        sh_only = get_interv_frz_mean(sym, "Shared_anchor", "Shared_only")
        el_only = get_interv_frz_mean(sym, "Shared_anchor", "Element_only")
        du_el_only = get_interv_frz_mean(sym, "Dual_anchor_II", "Element_only")

        if sym in ("TiC", "ZrC"):
            passed = (sh_frz > 200.0) and (el_only > sh_only) and (red_pct > 60.0)
            rule = "frozen_drift(Shared)>200 AND Elem_only>Shared_only AND Dual_II_red>60%"
        elif sym == "BN":
            passed = (el_only < 350.0)
            rule = "Elem_only_frozen_B(Shared) < 350 meV/A (<1/3 of SiC)"
        elif sym == "ZnO":
            passed = (el_only < 150.0)
            rule = "Elem_only_frozen_Zn(Shared) < 150 meV/A"
        else:  # LiH
            passed = (du_frz < sh_frz)
            rule = "Exploratory H-overlap: directional improvement Dual_II < Shared"

        scorecard.append({
            "formula": sym,
            "rule": rule,
            "passed_prereg": bool(passed),
            "Shared_anchor_frozen_mean": round(sh_frz, 2),
            "Dual_anchor_II_frozen_mean": round(du_frz, 2),
            "Anchored_2D_LoRA_frozen_mean": round(a2d_frz, 2),
            "Dual_II_reduction_vs_Shared_pct": round(red_pct, 2),
            "Shared_anchor_Elem_only_frozen": round(el_only, 2),
            "Shared_anchor_Shared_only_frozen": round(sh_only, 2),
            "Dual_II_Elem_only_frozen": round(du_el_only, 2),
        })

    sc_csv = os.path.join(RES_DIR, "preregistered_scorecard_v2.csv")
    with open(sc_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(scorecard[0].keys()))
        w.writeheader()
        w.writerows(scorecard)

    sc_json = os.path.join(RES_DIR, "preregistered_scorecard_v2.json")
    with open(sc_json, "w", encoding="utf-8") as f:
        json.dump({
            "unblinded_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "n_passed": sum(1 for x in scorecard if x["passed_prereg"]),
            "n_total": len(scorecard),
            "scorecard": scorecard,
        }, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 88)
    print("=== 阶段 4B 预注册盲测原样打分表 (零事后改阈值) ===")
    print("=" * 88, flush=True)
    for x in scorecard:
        tag = "PASS" if x["passed_prereg"] else "FAIL"
        print(
            f"  [{tag}] {x['formula']:3s} | Shared={x['Shared_anchor_frozen_mean']:7.1f} | "
            f"Dual_II={x['Dual_anchor_II_frozen_mean']:6.1f} (red={x['Dual_II_reduction_vs_Shared_pct']:+6.1f}%) | "
            f"Anch2D={x['Anchored_2D_LoRA_frozen_mean']:6.1f} | "
            f"Elem_only={x['Shared_anchor_Elem_only_frozen']:6.1f} vs Shared_only={x['Shared_anchor_Shared_only_frozen']:5.1f}",
            flush=True,
        )
    print("\n[Stage 4B 揭盲评测全部完成！已停机等待门禁 G4B 验收。]", flush=True)


if __name__ == "__main__":
    main()
