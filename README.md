# When Protecting Element Parameters Fails to Preserve Atomic Forces in a Foundation Interatomic Potential

Code, Quantum ESPRESSO 7.6 PBE reference inputs/outputs, fixed training/validation splits, 64-atom MD initial supercells, and full Source Data accompanying the manuscript:

> **When protecting element parameters fails to preserve atomic forces in a foundation interatomic potential**

## Repository Layout

- `scripts/` — Core adaptation, intervention, evaluation, plotting, Source Data export, and independent numerical audit scripts:
  - `train_lora.py`, `train_lora_fair.py`: Masked 3D Tucker, masked 2D LoRA, and direct element-masked fine-tuning implementations on MACE-MP-0.
  - `run_p1a_multiseed.py`, `run_p1b_acac.py`, `run_p2a_lips.py`, `run_p5_fair_ablation.py`, `run_p6_elem_reg_sweep.py`, `run_p6b_multiseed_dual_reg.py`: Multi-seed 3BPA, AcAc, and LiPS benchmarks and branch-anchoring ablations.
  - `run_stage2b_nested100_v2_bulk.py`, `run_stage3_fair_cl_v2.py`, `run_stage4b_oos_unblind_v2.py`, `run_qe_dft_validation_v2.py`: Nested 100-frame scaling, full-parameter continual-learning comparators (L2-SP / proxy-calibrated diagonal EWC), mixed-crystal risk tests, and QE 7.6 PBE validation.
  - `scripts/routeA_supplement/`: Direct masking (`Table S9`), MACE-MP-0-medium replication & mild calibration (`Tables S10, S10b`), full native-axis mask & live merge audits (`Table S11a`), float64 finite-difference & `SO(3)`/translation/permutation symmetry audits (`Tables S11d, S11e`), 3-seed & 10-seed directional sensitivity path integrals (`Table S12c`), 10-seed paired robustness & 95% bootstrap CIs (`Table S12d`), and 64-atom crystal MD stability audits (`Tables S13a, S13b`).
  - `plot_p0_closeout.py`, `export_p0_source_data.py`, `audit_stage5_independent.py`: Publication figure generation, consolidated workbook builder, and 96-check independent numerical audit.
- `source_data/` — Consolidated 88-sheet `Source_Data.xlsx` workbook and `SOURCE_DATA_INDEX.csv` (mapping each worksheet to its source file and SHA-256 digest).
- `data/` — All authoritative raw CSV/JSON records (frozen Stage 5 results, Plan B Phase 1 & Phase 2 rigor audits, 20 crystal MD timeseries/RDF trajectories, and final closeout CSVs).
- `qe_dft/` — All 24 standard Quantum ESPRESSO 7.6 PBE `scf.in` / `scf.out` files (plus 3 tightened cutoff/k-mesh convergence checks) and the 3 force-labeled 8-frame `.xyz` crystal sets (`c-BN`, `SiC`, `ZrC`).
- `splits/` — Exact fixed 50-frame 3BPA training split (`train_fps_centroid_50.xyz`, SHA-256 `8204efdd...`), 10-frame validation split (`val_10.xyz`, SHA-256 `a0deb3d9...`), and 64-atom zincblende initial supercells (`cBN_64atom_init.xyz`, `SiC_64atom_init.xyz`).
- `audit/` — Latest 96/96 PASS `INDEPENDENT_AUDIT_REPORT.md`.

## Tested Software Environment (Table S14)

- Python `3.10.22`
- PyTorch `2.11.0+cu128` (CUDA `12.8`, NVIDIA GeForce RTX 5060)
- `mace-torch==0.3.16`, `e3nn==0.4.4`, `ase==3.29.0`, `numpy==2.2.6`, `pandas==2.3.3`
- Quantum ESPRESSO `7.6` with SSSP Efficiency `1.3.0` PBE pseudopotentials

### Pretrained Foundation Model Checkpoints (SHA-256)

- **MACE-MP-0-small** (`2023-12-10-mace-128-L0_energy_epoch-249.model`):  
  `2ddb079cee0e131eaaf6912ba581b394551ead283e95c99cfe78c605d10b5736`
- **MACE-MP-0-medium** (`2023-12-03-mace-128-L1_epoch-199.model`):  
  `01bfe22100139f424713cf921144e5509cbe353d67aa9fa1be9c6e1e0ed35845`

## Notes on Large Binary Files

Trained `.model` checkpoints and full public benchmark pools (`3BPA`, `AcAc`, `LiPS` from their original upstream releases) are excluded from this repository to keep the archive lightweight (~3 MB). All fixed frame splits, QE 7.6 PBE coordinates/forces, MD initial structures, and per-seed/per-frame raw outputs required to reproduce every table, statistic, and figure are included directly.

## License

Code is released under the MIT License (see `LICENSE`).
