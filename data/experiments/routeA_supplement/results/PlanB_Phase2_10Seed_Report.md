# Plan B — Phase 2: 10-Seed Statistical Robustness & Live Pre/Post-Merge Equivalence Audit

## 1. Key Paired Statistics (Prespecified Failure Threshold > 1,000 meV/Å on c-BN)

- Paired seeds evaluated (n = 10): [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]
- Prespecified severe-failure count (c-BN all-atom PBE MAE > 1,000 meV/Å): **Shared anchor = 9/10** vs **Dual anchor II = 0/10**
- Paired seed wins (Dual anchor II < Shared anchor): **c-BN = 10/10**, **SiC = 7/10**, **ZrC = 10/10**
- Shared anchor c-BN all-atom PBE MAE: median = **4690.83** (IQR = **3869.09**, max = **7501.93**) meV/Å
- Dual anchor II c-BN all-atom PBE MAE: median = **411.01** (IQR = **34.80**, max = **512.75**) meV/Å
- Within Shared anchor (n = 10), correlation between ‖ΔW_elem‖_F and c-BN PBE MAE: Pearson r = 0.140, Spearman ρ = 0.055

## 2. Live Pre-Merge vs. Post-Merge Equivalence Audit (All New 200-Epoch Checkpoints, 34 Frames)

| method | seed | eval_frames | max_dE_merge_34f_meV | max_dF_merge_34f_meV_A | max_dE_merge_cBN_meV | max_dF_merge_cBN_meV_A | max_abs_cBN_F_post_meV_A | decoded_elem_layers | max_abs_dW_inactive | train_wall_sec | cBN_all_PBE_MAE_meV_A |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Dual_anchor_II | 45 | 34 | 1.95 | 2.384e-03 | 0.00 | 2.384e-03 | 6234.17 | 9 | 0.00 | 314.30 | 382.94 |
| Dual_anchor_II | 46 | 34 | 0.00 | 2.861e-03 | 0.00 | 2.861e-03 | 7009.55 | 9 | 0.00 | 316.00 | 512.75 |
| Dual_anchor_II | 47 | 34 | 1.95 | 2.384e-03 | 0.24 | 2.384e-03 | 6441.44 | 9 | 0.00 | 315.50 | 422.99 |
| Dual_anchor_II | 48 | 34 | 1.95 | 2.027e-03 | 0.00 | 1.907e-03 | 6108.88 | 9 | 0.00 | 315.50 | 411.35 |
| Dual_anchor_II | 49 | 34 | 1.95 | 2.146e-03 | 0.00 | 2.146e-03 | 6644.64 | 9 | 0.00 | 306.30 | 450.66 |
| Dual_anchor_II | 50 | 34 | 1.95 | 1.922e-03 | 0.00 | 1.907e-03 | 6938.61 | 9 | 0.00 | 309.60 | 442.13 |
| Dual_anchor_II | 51 | 34 | 1.95 | 2.146e-03 | 0.00 | 2.146e-03 | 6413.96 | 9 | 0.00 | 146.50 | 409.36 |
| Shared_anchor | 45 | 34 | 1.95 | 0.03 | 0.24 | 0.03 | 20667.26 | 9 | 0.00 | 297.60 | 6849.44 |
| Shared_anchor | 46 | 34 | 1.95 | 0.02 | 0.00 | 0.02 | 13941.23 | 9 | 0.00 | 291.70 | 2865.33 |
| Shared_anchor | 47 | 34 | 1.95 | 0.01 | 0.00 | 0.01 | 5450.28 | 9 | 0.00 | 291.90 | 2562.05 |
| Shared_anchor | 48 | 34 | 0.00 | 9.775e-03 | 0.00 | 9.775e-03 | 7804.43 | 9 | 0.00 | 290.70 | 1472.13 |
| Shared_anchor | 49 | 34 | 1.95 | 0.03 | 0.00 | 0.03 | 12343.93 | 9 | 0.00 | 186.60 | 5265.60 |
| Shared_anchor | 50 | 34 | 1.95 | 0.02 | 0.00 | 0.02 | 21360.53 | 9 | 0.00 | 195.40 | 7500.20 |
| Shared_anchor | 51 | 34 | 1.95 | 0.03 | 0.00 | 0.03 | 16450.14 | 9 | 0.00 | 168.40 | 5479.53 |

## 3. Summary Statistics (Mean, SD, Median, IQR, Min, Max)

| method | metric | n | mean | sd | median | iqr | min | max |
|---|---|---|---|---|---|---|---|---|
| Shared_anchor | dW_elem_F | 10 | 47.06 | 5.23 | 48.28 | 6.45 | 38.60 | 53.59 |
| Shared_anchor | dW_shared_F | 10 | 9.66 | 0.12 | 9.63 | 0.15 | 9.50 | 9.83 |
| Shared_anchor | R_abs | 10 | 4.88 | 0.57 | 5.05 | 0.69 | 3.93 | 5.63 |
| Shared_anchor | f300_meV_A | 10 | 44.01 | 0.34 | 44.05 | 0.48 | 43.42 | 44.50 |
| Shared_anchor | inorg8_drift_meV_A | 10 | 20.49 | 4.05 | 21.73 | 2.95 | 12.85 | 25.21 |
| Shared_anchor | BN_pbe_all | 10 | 4412.34 | 2508.99 | 4690.83 | 3869.09 | 511.19 | 7501.93 |
| Shared_anchor | BN_pbe_active | 10 | 4063.39 | 2079.99 | 4276.60 | 3229.55 | 671.24 | 6750.30 |
| Shared_anchor | BN_pbe_frozen | 10 | 4761.30 | 3057.24 | 5315.01 | 4868.76 | 351.13 | 8690.23 |
| Shared_anchor | SiC_pbe_all | 10 | 808.37 | 580.09 | 672.51 | 786.82 | 269.54 | 1807.97 |
| Shared_anchor | SiC_pbe_frozen | 10 | 728.97 | 506.60 | 469.62 | 588.44 | 226.55 | 1640.38 |
| Shared_anchor | ZrC_pbe_all | 10 | 124.65 | 12.53 | 124.68 | 19.39 | 108.95 | 144.03 |
| Shared_anchor | ZrC_pbe_frozen | 10 | 126.86 | 13.77 | 125.58 | 18.99 | 104.02 | 143.96 |
| Dual_anchor_II | dW_elem_F | 10 | 7.77 | 0.25 | 7.76 | 0.41 | 7.41 | 8.12 |
| Dual_anchor_II | dW_shared_F | 10 | 10.56 | 0.08 | 10.56 | 0.09 | 10.42 | 10.71 |
| Dual_anchor_II | R_abs | 10 | 0.74 | 0.03 | 0.74 | 0.04 | 0.69 | 0.77 |
| Dual_anchor_II | f300_meV_A | 10 | 44.76 | 0.33 | 44.72 | 0.28 | 44.19 | 45.27 |
| Dual_anchor_II | inorg8_drift_meV_A | 10 | 22.10 | 5.10 | 23.52 | 5.74 | 12.45 | 28.93 |
| Dual_anchor_II | BN_pbe_all | 10 | 421.38 | 40.13 | 411.01 | 34.80 | 370.67 | 512.75 |
| Dual_anchor_II | BN_pbe_active | 10 | 435.94 | 112.89 | 420.04 | 115.63 | 320.01 | 693.30 |
| Dual_anchor_II | BN_pbe_frozen | 10 | 406.83 | 55.88 | 408.61 | 74.77 | 332.21 | 502.69 |
| Dual_anchor_II | SiC_pbe_all | 10 | 277.07 | 25.71 | 277.05 | 38.42 | 241.11 | 320.46 |
| Dual_anchor_II | SiC_pbe_frozen | 10 | 406.57 | 19.69 | 407.84 | 26.66 | 384.73 | 437.43 |
| Dual_anchor_II | ZrC_pbe_all | 10 | 107.85 | 11.37 | 107.29 | 10.68 | 90.88 | 127.08 |
| Dual_anchor_II | ZrC_pbe_frozen | 10 | 128.71 | 14.20 | 125.92 | 17.33 | 109.36 | 150.81 |

## 4. Per-Seed Raw Metrics (All Evaluated Seeds)

| method | seed | source | dW_elem_F | dW_shared_F | R_abs | f300_meV_A | inorg8_drift_meV_A | BN_pbe_all | BN_pbe_frozen | SiC_pbe_all | SiC_pbe_frozen | ZrC_pbe_all | ZrC_pbe_frozen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Dual_anchor_II | 42 | existing_p1a | 7.95 | 10.55 | 0.75 | 45.26 | 22.75 | 410.68 | 412.92 | 249.75 | 387.77 | 108.90 | 126.18 |
| Dual_anchor_II | 43 | existing_p1a | 7.74 | 10.42 | 0.74 | 44.86 | 25.37 | 400.28 | 344.09 | 241.11 | 384.73 | 92.67 | 118.34 |
| Dual_anchor_II | 44 | existing_p1a | 8.12 | 10.57 | 0.77 | 44.84 | 24.60 | 370.67 | 404.30 | 295.93 | 402.02 | 105.67 | 120.40 |
| Dual_anchor_II | 45 | planB_new | 7.55 | 10.63 | 0.71 | 44.67 | 15.88 | 382.94 | 426.55 | 292.80 | 413.66 | 127.08 | 150.81 |
| Dual_anchor_II | 46 | planB_new | 7.77 | 10.47 | 0.74 | 44.67 | 28.93 | 512.75 | 332.21 | 284.08 | 390.44 | 90.88 | 109.36 |
| Dual_anchor_II | 47 | planB_new | 8.05 | 10.50 | 0.77 | 44.55 | 12.45 | 422.99 | 473.42 | 301.00 | 437.43 | 102.26 | 125.65 |
| Dual_anchor_II | 48 | planB_new | 7.66 | 10.59 | 0.72 | 44.52 | 24.28 | 411.35 | 502.69 | 320.46 | 434.59 | 111.09 | 136.70 |
| Dual_anchor_II | 49 | planB_new | 7.41 | 10.71 | 0.69 | 44.19 | 26.77 | 450.66 | 435.77 | 255.69 | 385.31 | 114.32 | 134.63 |
| Dual_anchor_II | 50 | planB_new | 7.49 | 10.61 | 0.71 | 44.76 | 21.10 | 442.13 | 349.23 | 270.02 | 415.33 | 104.54 | 114.78 |
| Dual_anchor_II | 51 | planB_new | 8.00 | 10.55 | 0.76 | 45.27 | 18.88 | 409.36 | 387.08 | 259.85 | 414.40 | 121.08 | 150.28 |
| Shared_anchor | 42 | existing_p1a | 47.80 | 9.62 | 4.97 | 43.99 | 21.92 | 7501.93 | 8657.41 | 961.86 | 479.70 | 141.00 | 134.74 |
| Shared_anchor | 43 | existing_p1a | 48.77 | 9.50 | 5.14 | 44.33 | 21.54 | 4116.06 | 4585.15 | 1093.99 | 796.17 | 112.61 | 143.96 |
| Shared_anchor | 44 | existing_p1a | 42.89 | 9.63 | 4.45 | 44.18 | 21.47 | 511.19 | 351.13 | 1807.97 | 1640.38 | 108.95 | 108.40 |
| Shared_anchor | 45 | planB_new | 49.90 | 9.63 | 5.18 | 43.42 | 14.12 | 6849.44 | 6948.58 | 275.01 | 402.47 | 133.90 | 125.29 |
| Shared_anchor | 46 | planB_new | 53.55 | 9.51 | 5.63 | 44.11 | 25.21 | 2865.33 | 1663.79 | 1082.28 | 1047.32 | 121.18 | 141.76 |
| Shared_anchor | 47 | planB_new | 50.01 | 9.58 | 5.22 | 43.76 | 12.85 | 2562.05 | 2834.29 | 269.54 | 393.97 | 129.24 | 118.55 |
| Shared_anchor | 48 | planB_new | 38.60 | 9.82 | 3.93 | 43.88 | 22.72 | 1472.13 | 1382.63 | 295.64 | 459.54 | 115.55 | 125.86 |
| Shared_anchor | 49 | planB_new | 53.59 | 9.83 | 5.45 | 43.60 | 24.03 | 5265.60 | 6044.87 | 1584.21 | 1510.41 | 144.03 | 140.71 |
| Shared_anchor | 50 | planB_new | 40.05 | 9.78 | 4.10 | 44.30 | 22.08 | 7500.20 | 8690.23 | 330.07 | 226.55 | 111.86 | 104.02 |
| Shared_anchor | 51 | planB_new | 45.47 | 9.65 | 4.71 | 44.50 | 19.00 | 5479.53 | 6454.96 | 383.17 | 333.18 | 128.18 | 125.30 |
