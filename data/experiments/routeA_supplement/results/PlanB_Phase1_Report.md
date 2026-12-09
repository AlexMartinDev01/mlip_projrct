# Plan B — Phase 1 Zero-Training Rigor Audits & Reproducibility Report

## 1. Full Layer-Resolved (Explicit + Flattened Axes) Zero-Mask Audit

| checkpoint | total_elem_layers_decoded | explicit_axis_layers | flattened_axis_layers | inactive_species | max_abs_dW_inactive | max_abs_dW_elem_active | max_abs_dW_shared | unclassified_elem_shaped_changed |
|---|---|---|---|---|---|---|---|---|
| Small_Tucker_Shared_s42 | 9 | 6 | 3 | 85 | 0.0000 | 7.3992 | 0.6418 | none |
| Small_Tucker_Shared_s43 | 9 | 6 | 3 | 85 | 0.0000 | 6.5349 | 0.6284 | none |
| Small_Tucker_Shared_s44 | 9 | 6 | 3 | 85 | 0.0000 | 8.3389 | 0.6016 | none |
| Small_StrictZero_AcAc_s42 | 9 | 6 | 3 | 86 | 0.0000 | 5.9665 | 0.0000 | none |
| Small_StrictZero_LiPS_s42 | 9 | 6 | 3 | 86 | 0.0000 | 31.8765 | 0.0000 | none |
| Medium_Unanchored_s42 | 12 | 9 | 3 | 85 | 0.0000 | 2.2341 | 3.0311 | none |
| Medium_Unanchored_s43 | 12 | 9 | 3 | 85 | 0.0000 | 2.2439 | 3.0524 | none |
| Medium_Unanchored_s44 | 12 | 9 | 3 | 85 | 0.0000 | 2.4127 | 3.0848 | none |
| Medium_Shared_s42 | 12 | 9 | 3 | 85 | 0.0000 | 1.5359 | 0.4909 | none |
| Medium_Shared_s43 | 12 | 9 | 3 | 85 | 0.0000 | 1.2018 | 0.6266 | none |
| Medium_Shared_s44 | 12 | 9 | 3 | 85 | 0.0000 | 1.3648 | 0.5681 | none |
| Medium_Dual_II_s42 | 12 | 9 | 3 | 85 | 0.0000 | 0.6043 | 0.4959 | none |
| Medium_Dual_II_s43 | 12 | 9 | 3 | 85 | 0.0000 | 0.5661 | 0.6333 | none |
| Medium_Dual_II_s44 | 12 | 9 | 3 | 85 | 0.0000 | 0.6932 | 0.5581 | none |
| Medium_Mild_2e5_s42 | 12 | 9 | 3 | 85 | 0.0000 | 1.3324 | 0.4911 | none |
| Medium_Mild_2e5_s43 | 12 | 9 | 3 | 85 | 0.0000 | 0.9861 | 0.6267 | none |
| Medium_Mild_2e5_s44 | 12 | 9 | 3 | 85 | 0.0000 | 1.2383 | 0.5664 | none |

## 2. Multi-Crystal (c-BN, SiC, ZrC) Directional Sensitivity & Path Integral Bound

| crystal | frozen_species | seed | dW_elem_F | actual_dF_0to1_MAE_meV_A | actual_dF_0to1_RMS_meV_A | peak_J_eff | integrated_J_eff | path_integral_bound_RMS_meV_A | ratio_actual_over_bound |
|---|---|---|---|---|---|---|---|---|---|
| BN | B | 42 | 47.7982 | 8116.1616 | 9987.8370 | 433.9821 | 216.8365 | 10364.3872 | 0.9637 |
| SiC | Si | 42 | 47.7982 | 724.8439 | 897.7237 | 81.4966 | 25.1457 | 1201.9196 | 0.7469 |
| ZrC | Zr | 42 | 47.7982 | 37.0812 | 44.9005 | 1.0651 | 0.9441 | 45.1254 | 0.9950 |
| BN | B | 43 | 48.7705 | 4222.8941 | 5160.2330 | 343.8627 | 107.0200 | 5219.4178 | 0.9887 |
| SiC | Si | 43 | 48.7705 | 1187.4805 | 1462.8991 | 83.2407 | 32.5928 | 1589.5656 | 0.9203 |
| ZrC | Zr | 43 | 48.7705 | 17.0142 | 21.8279 | 0.6540 | 0.5001 | 24.3881 | 0.8950 |
| BN | B | 44 | 42.8927 | 370.8867 | 474.3142 | 14.6607 | 11.1337 | 477.5527 | 0.9932 |
| SiC | Si | 44 | 42.8927 | 1445.7542 | 1818.0958 | 164.6023 | 54.7814 | 2349.7209 | 0.7737 |
| ZrC | Zr | 44 | 42.8927 | 87.8159 | 104.3120 | 3.1989 | 2.4375 | 104.5511 | 0.9977 |

## 3. Float64 E(3) Rotation, Translation & Same-Species Permutation Audit

| checkpoint | symmetry_test | max_AD_force_meV_A | max_abs_dE_meV | max_abs_dF_meV_A |
|---|---|---|---|---|
| Small_Tucker_Shared_s42 | SO(3) rotation (5 trials) | 12949.4471 | 3.3645e-05 | 2.1972e-04 |
| Small_Tucker_Shared_s42 | Translation (5 trials) | 12949.4471 | 0.0000 | 8.0036e-11 |
| Small_Tucker_Shared_s42 | Same-species permutation (5 trials) | 12949.4471 | 0.0000 | 4.5247e-11 |
| Small_Tucker_Shared_s43 | SO(3) rotation (5 trials) | 8984.3714 | 1.4768e-05 | 1.1884e-04 |
| Small_Tucker_Shared_s43 | Translation (5 trials) | 8984.3714 | 0.0000 | 1.2346e-10 |
| Small_Tucker_Shared_s43 | Same-species permutation (5 trials) | 8984.3714 | 0.0000 | 8.1741e-11 |

## 4. Environment, Base Model SHA256 & Unmerged Checkpoint Scan

```json
{
  "python": "3.10.22",
  "platform": "Windows-10-10.0.26300-SP0",
  "torch": "2.11.0+cu128",
  "cuda_version": "12.8",
  "gpu_name": "NVIDIA GeForce RTX 5060",
  "mace": "0.3.16",
  "e3nn": "0.4.4",
  "ase": "3.29.0",
  "numpy": "2.2.6",
  "pandas": "2.3.3",
  "base_model_sha256": {
    "20231203mace128L1_epoch199model": "01bfe22100139f424713cf921144e5509cbe353d67aa9fa1be9c6e1e0ed35845",
    "20231210mace128L0_energy_epoch249model": "2ddb079cee0e131eaaf6912ba581b394551ead283e95c99cfe78c605d10b5736"
  },
  "small_param_counts": {
    "total": 3847696,
    "elem": 3565696,
    "shared": 282000,
    "e0": 0
  },
  "medium_param_counts": {
    "total": 4688656,
    "elem": 4226432,
    "shared": 462224,
    "e0": 0
  },
  "unmerged_files_in_models": [],
  "project_python_scripts": [
    "all_samplings.py",
    "article_final\\fetch.py",
    "article_v6\\assemble.py",
    "article_v6\\retry.py",
    "article_v6\\verify_refs.py",
    "audit_lips_traj.py",
    "audit_stage5_independent.py",
    "backups\\before_closeout_1796730518\\build_stage5_evidence_manifest.py",
    "backups\\before_closeout_1796730518\\export_stage5_source_data.py",
    "backups\\before_closeout_1796730518\\plot_figS4_lips_msd_rdf_npj.py",
    "backups\\before_closeout_1796730518\\plot_stage5_fig2.py",
    "backups\\before_closeout_1796730518\\plot_stage5_fig5.py",
    "baseline_zeroshot.py",
    "build_stage5_evidence_manifest.py",
    "check_p2a_zeroshot.py",
    "eval_3bpa_full.py",
    "eval_acac_float64.py",
    "eval_inorganic_retention.py",
    "eval_md.py",
    "eval_md_physics.py",
    "eval_model.py",
    "eval_p2b_eos_and_oxides.py",
    "eval_p6c_eos_6methods_3seeds.py",
    "experiments\\routeA_supplement\\eval_table_s10b_full_pbe.py",
    "experiments\\routeA_supplement\\run_option2_mechanism_audit.py",
    "experiments\\routeA_supplement\\run_option2b_4curves.py",
    "experiments\\routeA_supplement\\run_p0_rigor_audit_and_mech.py",
    "experiments\\routeA_supplement\\run_planB_phase1_rigor_audits.py",
    "experiments\\routeA_supplement\\run_table_s10_medium_backbone.py",
    "experiments\\routeA_supplement\\run_table_s10b_medium_adaptive_reg.py",
    "experiments\\routeA_supplement\\run_table_s11_audits.py",
    "experiments\\routeA_supplement\\run_table_s13_md_stability.py",
    "experiments\\routeA_supplement\\run_table_s9_direct_mask_and_2d.py",
    "experiments\\routeA_supplement\\summarize_routeA_results.py",
    "export_acac_barriers.py",
    "export_acac_barriers_fp64.py",
    "export_all_source_data.py",
    "export_stage5_source_data.py",
    "fps_sampling.py",
    "make_pub_figures.py",
    "plot_data_efficiency.py",
    "plot_element_drift.py",
    "plot_fig0_method_overview_npj.py",
    "plot_fig1_concept.py",
    "plot_fig2_3bpa.py",
    "plot_fig2_v2_npj.py",
    "plot_fig3_ablation_eos.py",
    "plot_fig3_v2_npj.py",
    "plot_fig3_v3_npj.py",
    "plot_fig4_acac_lips_npj.py",
    "plot_fig5_md_npj.py",
    "plot_figS1_acac_barriers_npj.py",
    "plot_figS2_grad_flow_ereg_npj.py",
    "plot_figS3_element_overlap_npj.py",
    "plot_figS4_lips_msd_rdf_npj.py",
    "plot_md.py",
    "plot_stage5_fig2.py",
    "plot_stage5_fig3.py",
    "plot_stage5_fig4.py",
    "plot_stage5_fig5.py",
    "plot_stage5_supp_figs.py",
    "prepare_acac_data.py",
    "prepare_lips_data.py",
    "prepare_random_data.py",
    "run_audit_diagnostics.py",
    "run_cat1_extensions.py",
    "run_cat2_mechanism_checks.py",
    "run_gate2b_acceptance_and_fixes.py",
    "run_md_with_traj.py",
    "run_p1a_multiseed.py",
    "run_p1b_acac.py",
    "run_p2a_lips.py",
    "run_p4_3bpa_md_30ps.py",
    "run_p4_lips_md_diffusion.py",
    "run_p4_lips_multiseed_md.py",
    "run_p5_fair_ablation.py",
    "run_p5_pre_review_checks.py",
    "run_p6_elem_reg_sweep.py",
    "run_p6b_multiseed_dual_reg.py",
    "run_phase2_dual_anchor2.py",
    "run_phase3_completeness.py",
    "run_qe_dft_validation_v2.py",
    "run_qe_pilot_2frames.py",
    "run_stage1_offline_fixes.py",
    "run_stage2_nested_100frames.py",
    "run_stage2a_nested100_v2_pilot.py",
    "run_stage2b_nested100_v2_bulk.py",
    "run_stage3_fair_cl_baselines.py",
    "run_stage3_fair_cl_v2.py",
    "run_stage4_oos_crystals_npj.py",
    "run_stage4b_oos_unblind_v2.py",
    "run_stage4c_2crystal_confirm.py",
    "summarize_p1a.py",
    "train_lora.py",
    "train_lora_fair.py",
    "update_fig1_stage5.py"
  ]
}
```
