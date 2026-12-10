# Stage 5 Independent Numerical & Packaging Audit Report

- **Total checks**: `105`
- **Passed**: `105` / `105`

| Status | Check | Detail |
|---|---|---|
| PASS | Frozen source hashes (36 unique files) | mismatch=[] |
| PASS | PBE MAE mean from seed rows (all) | max_abs_diff=0.0067 |
| PASS | PBE MAE SD from seed rows (all) | max_abs_diff=0.0094 |
| PASS | PBE MAE mean from seed rows (active) | max_abs_diff=0.0033 |
| PASS | PBE MAE mean from seed rows (frozen) | max_abs_diff=0.0033 |
| PASS | PBE MAE SD from seed rows (frozen) | max_abs_diff=0.0086 |
| PASS | BN paired Dual II < Shared (8/8) | wins=8/8 |
| PASS | SiC paired Dual II < Shared (8/8) | wins=8/8 |
| PASS | ZrC paired Dual II < Shared (7/8) | wins=7/8 |
| PASS | SiC paired Dual II < DiagEWC_iso (8/8) | wins=8/8 |
| PASS | ZrC frozen-Zr opposite direction (drift up, PBE MAE down) | drift: 51.85->67.72; PBE: 129.03->121.64 |
| PASS | 3bpa nested-100 12 unique method/seed rows | rows=12 |
| PASS | lips nested-100 12 unique method/seed rows | rows=12 |
| PASS | LiPS 100-frame 3 metrics (Shared < Dual II on all 3) |  |
| PASS | AcAc 15-frame raw/clean energy invariance |  |
| PASS | AcAc H-transfer DFT range (14.069 meV) & Dual II peak (9.276 meV) |  |
| PASS | Integrated RDF L1 Dual II seed-level mean (0.1536) & SD (0.0225) | mean=0.1536, sd=0.0225 |
| PASS | Parameter ratios (3.27% base, 3.17% unmerged, 92.67% elem-indexed) |  |
| PASS | Manuscript cites all Figs (1-5, S1-S6) and Tables (1-2, S1-S14) |  |
| PASS | Manuscript has 35 sequential references (1..35) | count=35 |
| PASS | Route A Table S9: 6 methods x 3 seeds = 18 rows |  |
| PASS | Route A Table S10: medium paired wins (c-BN 4/8, SiC 0/8, ZrC 0/8) |  |
| PASS | Route A Table S11a: max&#124;dW_inactive&#124; == 0.0 across all 3 methods (9 elem layers) |  |
| PASS | Option 2/2b &#124;&#124;dW&#124;&#124;_F^2 exact closure with Table S1 |  |
| PASS | Fig. 3a 4-curve W(t=1) endpoints match seed-43 raw c-BN PBE MAE |  |
| PASS | Route A Table S10b: medium mild full PBE (BN 429.18, B 526.61, SiC 418.71, ZrC 90.29) |  |
| PASS | Route A Table S10b paired wins (vs Dual II: BN 5/8, SiC 8/8, ZrC 8/8; vs Shared: BN 6/8) |  |
| PASS | Route A Table S13: c-BN Shared collapse (0.01 ps, 3381.1 K) vs Dual II survival (10 ps) & SiC RDF MAE (0.294 vs 0.026) |  |
| PASS | Zero banned strings, typos, backticks, or internal filenames in manuscript files | hits=[] |
| PASS | Exact 0.00 cell-by-cell identity: Table 1 == Table S8 (18 rows) |  |
| PASS | Exact 0.00 cell-by-cell identity: Table 2 == Table S7 (4 rows) |  |
| PASS | article_final.docx native OMML equations (3 oMath, 3 ∑, 2 frac) |  |
| PASS | Zero machine-specific paths in text, CSV, JSON, SVG, XLSX and DOCX XML | issues=[] |
| PASS | Zero CJK/Chinese characters in all submission MD, BIB, and DOCX files | hits=[] |
| PASS | Balanced <sub> tags in MD and zero raw <sub> in DOCX XML | hits=[] |
| PASS | Archived native mask audit: six records; StrictZero shared maxima zero |  |
| PASS | All five small checkpoints: native-axis layer coverage, including flattened weights | 45 layer records, 17,107,328 inactive entries |
| PASS | Six archived mask checks reconciled with complete decoded-axis measurements |  |
| PASS | Float64 force discrepancies converge quadratically for both checkpoints | observed orders [2.00015, 1.99999, 1.99937, 1.99999] |
| PASS | Three-seed interpolation means and sample SDs at all six weights |  |
| PASS | Float64 endpoint summaries vs direct float32: absolute tolerance 0.01 meV/A | maximum difference 0.00554434 |
| PASS | Directional gain equals frozen-B RMS derivative divided by element displacement |  |
| PASS | S13b three s43 steps; Shared 1/3 and Dual II 3/3 at 1 fs |  |
| PASS | S13a/b retain distinct s43 temperatures and all run rows |  |
| PASS | Five P0+ CSVs match workbook headers, dimensions, and values |  |
| PASS | Five main legends inline in manuscript and six supplementary legends in SI match figure_captions.md |  |
| PASS | Eleven publication figures have PDF, SVG and PNG versions |  |
| PASS | SI DOCX contains all new table headings |  |
| PASS | Cover letter 350-450 words including salutation and signature | 431 whitespace tokens |
| PASS | Author-only placeholders isolated; no editorial TODOs |  |
| PASS | Discussion paragraph 4: tested inference cost and backbone calibration |  |
| PASS | Results section 4: one s43 PBE result; both failed EOS controls retained |  |
| PASS | ZrC and 3BPA comparisons cite the matching figure panels |  |
| PASS | Fig 5c lower panel: all four LiPS series equal eight-crystal inorganic drift |  |
| PASS | Cover letter: timestep qualifier and editorial focus |  |
| PASS | References 15-19: journal identifiers, preprint and ref17 journal abbreviation |  |
| PASS | Final editorial changes are present in Word and package copies match the sources |  |
| PASS | S11a native species axes and all printed displacement entries | 5 small and 12 medium checkpoints, 3 flattened axes per checkpoint |
| PASS | S11a live merges match all PBE endpoints, frame counts and printed entries |  |
| PASS | S11a maxima and same-checkpoint relative c-BN component discrepancies | Shared relative range 1.0045479e-06 to 2.3840621e-06 |
| PASS | S11e transformation coverage and all printed force, energy and relative errors |  |
| PASS | S12c quadrature, endpoint bounds, peak gains and all nine published path rows | tightness 0.74690833 to 0.99771245 |
| PASS | S12c c-BN sensitivity and gain at all eleven weights |  |
| PASS | S12c SiC sensitivity and gain at all eleven weights |  |
| PASS | S12c ZrC sensitivity and gain at all eleven weights |  |
| PASS | S12d all 24 summary rows recomputed from 10 paired seeds and matched to print |  |
| PASS | S12d Per-seed displacements table, all 20 records |  |
| PASS | S12d Per-seed crystal table, all 20 records |  |
| PASS | S12d paired wins, severe-failure frequencies, SiC reversals and Shared correlations | c-BN/SiC/ZrC wins [10, 7, 10], r=0.140235, rho=0.054545 |
| PASS | S14 run environment, both base SHA-256 digests and exact parameter partitions |  |
| PASS | S14 ordered 50 training and 10 validation geometries, disjoint indices and split digests |  |
| PASS | S14 pseudopotentials, cutoffs, k meshes and SCF threshold in all 24 actual inputs |  |
| PASS | S14 training, CUDA timing and MD settings are traceable to the run code |  |
| PASS | Source Data matches full CSV: S11a_full_axes | 17 rows |
| PASS | Source Data matches full CSV: S11a_live_merge | 14 rows |
| PASS | Source Data matches full CSV: S11e_symmetry | 6 rows |
| PASS | Source Data matches full CSV: S12c_crystal_curves | 99 rows |
| PASS | Source Data matches full CSV: S12c_path_integrals | 9 rows |
| PASS | Source Data matches full CSV: S12d_ten_seeds | 20 rows |
| PASS | Source Data matches full CSV: S12d_statistics | 24 rows |
| PASS | S14 workbook includes complete JSON inventory and printed protocol |  |
| PASS | All ten Plan B inputs preserved byte-for-byte in the package |  |
| PASS | Source Data matches full CSV: S2_canonical | 4 rows |
| PASS | Source Data matches full CSV: S12c_10seed_sens | 30 rows |
| PASS | Source Data matches full CSV: S12d_paired_ci | 8 rows |
| PASS | All three final closeout CSVs preserved byte-for-byte in the package |  |
| PASS | Table S2 reconciled on canonical 64-frame panel (final_reconciled_table_s2.csv) |  |
| PASS | Table S12c ten-seed path-integral sensitivity (30 rows + BN/SiC/ZrC correlations) |  |
| PASS | Table S12d ten-seed paired differences and 95% bootstrap CIs (8 rows) |  |
| PASS | article_final.docx embeds all five high-resolution main figures (Figures 1-5) | media=5 |
| PASS | supplementary_information.docx embeds all six supplementary figures (Figures S1-S6) | media=6 |
| PASS | Merged PDFs (article_final.pdf & supplementary_information.pdf) exported and synced |  |
| PASS | SI legends match Fig S4 (b: P-S, c: Li-S) and Fig S2c (a0 = 4.35 A, 3 penalty levels) |  |
| PASS | Results §1, Fig. 1c and Methods synchronized with canonical Table S2, Table S9 and GiB units |  |
| PASS | Table S2 and Table S9 agree identically on Anchored masked 2D LoRA (46.10 ± 0.56 and 25.64 ± 4.32) |  |
| PASS | Abstract word count <= 150 words (npj Comput. Mater. guideline) | 137 words |
| PASS | Discussion and Table S12c report verified 10-seed endpoint RMS correlations (+0.988, +0.930, +0.327) |  |
| PASS | Main DOCX formatting: A4, TNR 12pt 1.5x, native H1(11)/H2(5), line numbers, footer PAGE, Table kwn, Ref hanging indent | H1=11, H2=5, refs=35 |
| PASS | All five main figure legends <= 350 words (Fig 2 <= 310 words) | words=[283, 298, 280, 155, 147] |
| PASS | Consecutive citations compressed (1-4, 5-8, 9-11, 12-14, 17-19, 26-28, 29-31) |  |
| PASS | PDF layout gate: 0 split Figs 1-5, Table 1 single page, 0 split Table 2, 0 split Figs S1-S6, 0 raw <sub> | main=28p figs=[5, 9, 12, 14, 19] tbl1=p[7], SI=40p sfigs=[1, 2, 3, 4, 5, 6] |
| PASS | Main figures first cited in strict sequential order (1 -> 2 -> 3 -> 4 -> 5) | order=[1, 2, 3, 4, 5] |
| PASS | Original three-seed Tables 1, 2, S1 and S3-S10b retain frozen contents (S2 reconciled) |  |
| PASS | SI Word native path-integral equation and current audit tables |  |
| PASS | Abstract, Results, same-backbone references, cover letter and ref18 match final edition |  |
