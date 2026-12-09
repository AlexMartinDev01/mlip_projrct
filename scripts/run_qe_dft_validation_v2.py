import os
import re
import gc
import csv
import json
import time
import subprocess
import numpy as np
from ase.io import read, write
from ase.calculators.singlepoint import SinglePointCalculator

# Exact CODATA 2018 unit conversion: 1 Ry/Bohr -> eV/Angstrom
RY_BOHR_TO_EV_ANG = 13.605693122994 / 0.529177210903

QE_ROOT_WIN = os.path.abspath("experiments/oos_npj_v2/qe_dft")
SSSP_DIR_WIN = os.path.join(QE_ROOT_WIN, "sssp_1.3.0")
DFT_EXPORT_DIR = os.path.abspath("experiments/oos_npj_v2/dft_export")
RES_DIR = os.path.abspath("experiments/oos_npj_v2/results")

ATOM_MASS = {"B": 10.81, "N": 14.007, "C": 12.011, "Si": 28.085, "Zr": 91.224}

# SSSP v1.3.0 PBE Efficiency official cutoffs & settings
SYSTEM_SPECS = [
    {
        "formula": "BN", "xyz": "BN_perturbed_8frames.xyz", "is_metal": False,
        "ecutwfc": 60.0, "ecutrho": 480.0, "kpts": (6, 6, 6),
        "conv_ecutwfc": 75.0, "conv_ecutrho": 600.0, "conv_kpts": (8, 8, 8),
        "active_z": 7, "frozen_z": 5, "active_sym": "N", "frozen_sym": "B",
    },
    {
        "formula": "ZrC", "xyz": "ZrC_perturbed_8frames.xyz", "is_metal": True,
        "ecutwfc": 45.0, "ecutrho": 360.0, "kpts": (8, 8, 8),
        "conv_ecutwfc": 60.0, "conv_ecutrho": 480.0, "conv_kpts": (10, 10, 10),
        "active_z": 6, "frozen_z": 40, "active_sym": "C", "frozen_sym": "Zr",
    },
    {
        "formula": "SiC", "xyz": "SiC_perturbed_8frames.xyz", "is_metal": False,
        "ecutwfc": 45.0, "ecutrho": 360.0, "kpts": (6, 6, 6),
        "conv_ecutwfc": 60.0, "conv_ecutrho": 480.0, "conv_kpts": (8, 8, 8),
        "active_z": 6, "frozen_z": 14, "active_sym": "C", "frozen_sym": "Si",
    },
]


def win_to_wsl(path):
    p = os.path.abspath(path).replace("\\", "/")
    drive = p[0].lower()
    return f"/mnt/{drive}{p[2:]}"


def write_qe_input(atoms, pwi_path, pseudo_dir_wsl, sssp_meta, ecutwfc, ecutrho, kpts, is_metal, prefix="scf"):
    syms = atoms.get_chemical_symbols()
    uniq_syms = sorted(set(syms))
    cell = atoms.get_cell()
    pos = atoms.get_positions()

    lines = [
        "&CONTROL",
        "  calculation = 'scf',",
        f"  prefix = '{prefix}',",
        "  outdir = './tmp_qe',",
        f"  pseudo_dir = '{pseudo_dir_wsl}',",
        "  tprnfor = .true.,",
        "  tstress = .false.,",
        "  disk_io = 'none',",
        "/",
        "&SYSTEM",
        "  ibrav = 0,",
        f"  nat = {len(atoms)},",
        f"  ntyp = {len(uniq_syms)},",
        f"  ecutwfc = {ecutwfc:.1f},",
        f"  ecutrho = {ecutrho:.1f},",
    ]
    if is_metal:
        lines += [
            "  occupations = 'smearing',",
            "  smearing = 'mv',",
            "  degauss = 0.02,",
        ]
    else:
        lines += ["  occupations = 'fixed',"]
    lines += [
        "/",
        "&ELECTRONS",
        "  conv_thr = 1.0d-8,",
        "  mixing_beta = 0.7,",
        "  electron_maxstep = 150,",
        "/",
        "ATOMIC_SPECIES",
    ]
    for s in uniq_syms:
        lines.append(f"  {s:2s} {ATOM_MASS[s]:8.4f} {sssp_meta[s]['filename']}")
    lines.append("CELL_PARAMETERS (angstrom)")
    for v in cell:
        lines.append(f"  {v[0]:16.10f} {v[1]:16.10f} {v[2]:16.10f}")
    lines.append("ATOMIC_POSITIONS (angstrom)")
    for s, p in zip(syms, pos):
        lines.append(f"  {s:2s} {p[0]:16.10f} {p[1]:16.10f} {p[2]:16.10f}")
    lines.append("K_POINTS (automatic)")
    lines.append(f"  {kpts[0]} {kpts[1]} {kpts[2]} 0 0 0")

    with open(pwi_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def parse_qe_output(pwo_path, n_atoms):
    txt = open(pwo_path, "r", encoding="utf-8", errors="ignore").read()
    converged = ("convergence has been achieved" in txt) and ("JOB DONE." in txt)
    em = re.findall(r"!\s+total energy\s+=\s+([-\d.]+)\s+Ry", txt)
    energy_eV = float(em[-1]) * 13.605693122994 if em else None

    f_matches = re.findall(
        r"atom\s+\d+\s+type\s+\d+\s+force\s+=\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)",
        txt,
    )
    forces = None
    if len(f_matches) >= n_atoms:
        arr = np.array([[float(a), float(b), float(c)] for a, b, c in f_matches[-n_atoms:]], dtype=np.float64)
        forces = arr * RY_BOHR_TO_EV_ANG
    return converged, energy_eV, forces


def run_qe_singlepoint(run_dir_win, pwi_name, pwo_name, n_procs=8):
    run_dir_wsl = win_to_wsl(run_dir_win)
    cmd_wsl = (
        f"cd '{run_dir_wsl}' && mkdir -p tmp_qe && "
        f"OMP_NUM_THREADS=1 ~/qe_env/bin/mpirun --oversubscribe -np {n_procs} "
        f"~/qe_env/bin/pw.x -in '{pwi_name}' > '{pwo_name}' 2>&1"
    )
    subprocess.run(["wsl", "-d", "Ubuntu-24.04", "--", "bash", "-c", cmd_wsl], check=True)


def run_all_dft(n_procs=8):
    sssp_meta = json.load(open(os.path.join(SSSP_DIR_WIN, "SSSP_1.3.0_PBE_efficiency.json"), encoding="utf-8"))
    pseudo_dir_wsl = win_to_wsl(SSSP_DIR_WIN)
    os.makedirs(RES_DIR, exist_ok=True)

    conv_rows = []
    for spec in SYSTEM_SPECS:
        sym = spec["formula"]
        frames = read(os.path.join(DFT_EXPORT_DIR, spec["xyz"]), index=":")
        sys_dir = os.path.join(QE_ROOT_WIN, f"runs_{sym}")
        os.makedirs(sys_dir, exist_ok=True)

        print(f"\n================ [QE PBE Static DFT] {sym} ({len(frames)} frames, {len(frames[0])} atoms) ================", flush=True)
        labeled_frames = []
        f0_std = None

        for i, atoms in enumerate(frames):
            fdir = os.path.join(sys_dir, f"frame_{i:02d}")
            os.makedirs(fdir, exist_ok=True)
            pwi = os.path.join(fdir, "scf.in")
            pwo = os.path.join(fdir, "scf.out")

            done = False
            if os.path.exists(pwo):
                conv, eng, frc = parse_qe_output(pwo, len(atoms))
                if conv and frc is not None:
                    done = True

            if not done:
                write_qe_input(
                    atoms, pwi, pseudo_dir_wsl, sssp_meta,
                    spec["ecutwfc"], spec["ecutrho"], spec["kpts"], spec["is_metal"], prefix=f"{sym}_{i}",
                )
                t0 = time.time()
                run_qe_singlepoint(fdir, "scf.in", "scf.out", n_procs=n_procs)
                dt = time.time() - t0
                conv, eng, frc = parse_qe_output(pwo, len(atoms))
                assert conv and frc is not None, f"{sym} frame {i} SCF did not converge! Check {pwo}"
                print(f"  [{sym} frame {i:02d}] SCF converged in {dt:.1f}s | max|F|={np.max(np.abs(frc)):.4f} eV/A", flush=True)
            else:
                print(f"  [{sym} frame {i:02d}] reused converged SCF | max|F|={np.max(np.abs(frc)):.4f} eV/A", flush=True)

            if i == 0:
                f0_std = frc.copy()

            out_a = atoms.copy()
            out_a.calc = SinglePointCalculator(out_a, energy=eng, forces=frc)
            labeled_frames.append(out_a)

        out_xyz = os.path.join(QE_ROOT_WIN, f"{sym}_qe_pbe_dft_8frames.xyz")
        write(out_xyz, labeled_frames)

        # Frame 0 convergence check (+15 Ry & denser k-grid)
        cdir = os.path.join(sys_dir, "conv_check_frame00")
        os.makedirs(cdir, exist_ok=True)
        cpwi = os.path.join(cdir, "scf_conv.in")
        cpwo = os.path.join(cdir, "scf_conv.out")
        cdone = False
        if os.path.exists(cpwo):
            cconv, ceng, cfrc = parse_qe_output(cpwo, len(frames[0]))
            if cconv and cfrc is not None:
                cdone = True
        if not cdone:
            write_qe_input(
                frames[0], cpwi, pseudo_dir_wsl, sssp_meta,
                spec["conv_ecutwfc"], spec["conv_ecutrho"], spec["conv_kpts"], spec["is_metal"], prefix=f"{sym}_conv",
            )
            t0 = time.time()
            run_qe_singlepoint(cdir, "scf_conv.in", "scf_conv.out", n_procs=n_procs)
            dt = time.time() - t0
            cconv, ceng, cfrc = parse_qe_output(cpwo, len(frames[0]))
            assert cconv and cfrc is not None, f"{sym} convergence check failed!"
            print(f"  [{sym} CONV CHECK] converged in {dt:.1f}s", flush=True)

        diff_meV = np.abs(cfrc - f0_std) * 1000.0
        mae_conv = float(np.mean(diff_meV))
        max_conv = float(np.max(diff_meV))
        conv_rows.append({
            "formula": sym,
            "std_ecutwfc_Ry": spec["ecutwfc"], "std_ecutrho_Ry": spec["ecutrho"], "std_kpts": str(spec["kpts"]),
            "hi_ecutwfc_Ry": spec["conv_ecutwfc"], "hi_ecutrho_Ry": spec["conv_ecutrho"], "hi_kpts": str(spec["conv_kpts"]),
            "force_diff_MAE_meV_A": round(mae_conv, 3),
            "force_diff_MAX_meV_A": round(max_conv, 3),
        })
        print(f"  [{sym} 收敛验证] MAE={mae_conv:.3f} meV/A | MAX={max_conv:.3f} meV/A", flush=True)

    with open(os.path.join(RES_DIR, "qe_dft_convergence_check.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(conv_rows[0].keys()))
        w.writeheader()
        w.writerows(conv_rows)
    print("\n[QE PBE 静态 DFT 24 帧 + 3 组收敛验证全部完成！]", flush=True)


if __name__ == "__main__":
    run_all_dft(n_procs=8)
