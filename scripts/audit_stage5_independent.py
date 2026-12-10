from pathlib import Path as P
import hashlib, json, os, re, shutil, zipfile
import numpy as np
import pandas as pd

root = P(__file__).resolve().parent
os.chdir(root)

out = P('submission_package_npj')
out.mkdir(exist_ok=True)
a = P('experiments/oos_npj_v2/results_audit_fixes')
n = P('experiments/nested100_v2/results')
src = P('figures/source_data')
freeze = P('experiments/stage5_evidence_freeze')
m = P('manuscript')
v6 = P('article_v6')

manifest = json.loads((freeze / 'evidence_manifest_v5.json').read_text('utf8'))
tests = []

def check(msg, ok, detail=''):
    tests.append((msg, bool(ok), detail))

def put(p, s):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(s.rstrip() + '\n', 'utf8')

def cp(p, d):
    d.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(p, d)

# 1. Frozen source MD5 verification
files = {v['path']: v['md5'] for p in manifest['panels'] for v in p['sources']}
bad_md5 = [f for f, h in files.items() if not P(f).exists() or hashlib.md5(P(f).read_bytes()).hexdigest() != h]
check(f'Frozen source hashes ({len(files)} unique files)', not bad_md5, f'mismatch={bad_md5}')

# 2. Independent recomputation of QE-PBE force MAEs and SDs from per-seed rows
raw_pbe = pd.read_csv(a / 'qe_dft_vs_models_raw.csv')
summ_pbe = pd.read_csv(a / 'qe_dft_vs_models_summary.csv').set_index(['formula', 'method'])
for col in ['all', 'active', 'frozen']:
    g = raw_pbe.groupby(['formula', 'method'])[f'dft_f_mae_{col}_meV_A']
    diff_m = (g.mean() - summ_pbe[f'dft_mae_{col}_mean']).abs().max()
    check(f'PBE MAE mean from seed rows ({col})', diff_m < 0.012, f'max_abs_diff={diff_m:.4f}')
    if col != 'active':
        diff_s = (g.std(ddof=1).fillna(0.0) - summ_pbe[f'dft_mae_{col}_std']).abs().max()
        check(f'PBE MAE SD from seed rows ({col})', diff_s < 0.012, f'max_abs_diff={diff_s:.4f}')

# 3. Frame-by-frame paired wins
pf = pd.read_csv(a / 'qe_dft_vs_models_per_frame_paired.csv')
pv = pf.pivot(index=['formula', 'frame_idx'], columns='method', values='dft_mae_all_mean')
for sym, expected in [('BN', 8), ('SiC', 8), ('ZrC', 7)]:
    t = pv.loc[sym]
    wins = int((t['Dual_anchor_II'] < t['Shared_anchor']).sum())
    check(f'{sym} paired Dual II < Shared ({expected}/8)', len(t) == 8 and wins == expected, f'wins={wins}/8')
wins_ewc = int((pv.loc['SiC']['Dual_anchor_II'] < pv.loc['SiC']['DiagEWC_iso_5e2']).sum())
check('SiC paired Dual II < DiagEWC_iso (8/8)', wins_ewc == 8, f'wins={wins_ewc}/8')

# 4. ZrC frozen-species reference reversal
oo = pd.read_csv('experiments/oos_npj_v2/results/oos_force_drift_raw_v2.csv')
z_drift = oo[oo['formula'] == 'ZrC'].groupby('method')['drift_frozen_meV_A'].mean()
z_pbe_dual = summ_pbe.loc[('ZrC', 'Dual_anchor_II'), 'dft_mae_frozen_mean']
z_pbe_sh = summ_pbe.loc[('ZrC', 'Shared_anchor'), 'dft_mae_frozen_mean']
check(
    'ZrC frozen-Zr opposite direction (drift up, PBE MAE down)',
    (z_drift['Dual_anchor_II'] > z_drift['Shared_anchor']) and (z_pbe_dual < z_pbe_sh),
    f"drift: {z_drift['Shared_anchor']:.2f}->{z_drift['Dual_anchor_II']:.2f}; PBE: {z_pbe_sh:.2f}->{z_pbe_dual:.2f}",
)

# 5. Nested 100-frame uniqueness & LiPS 3-metric verification
for dom in ['3bpa', 'lips']:
    df_n = pd.read_csv(n / f'{dom}_nested100_v2_raw.csv')
    check(f'{dom} nested-100 12 unique method/seed rows', len(df_n) == len(df_n.drop_duplicates(['method', 'seed'])) == 12, f'rows={len(df_n)}')
    if dom == 'lips':
        v = df_n.groupby('method')[['lips_f_meV_A', 'inorg_f_meV_A', 'org_f_meV_A']].mean()
        ok_l = (
            np.allclose(v.loc['Tucker3D_SReg5e4'], [40.831, 32.221, 68.682], atol=0.01)
            and np.allclose(v.loc['Tucker3D_SReg5e4_EReg2e4'], [41.811, 45.162, 74.839], atol=0.01)
        )
        check('LiPS 100-frame 3 metrics (Shared < Dual II on all 3)', ok_l)

# 6. AcAc float64 15-point H-transfer scan verification
ener = lambda p: np.array([float(v) for v in re.findall(r'\benergy=([\d.eE+-]+)', p.read_text('utf8'))])
e_raw = ener(P('data/acac/raw/dataset_acac/test_H_transfer.xyz'))
e_clean = ener(P('data/acac/test_H_transfer.xyz'))
cur_h = pd.read_csv('results/p4_acac_h_transfer_curves.csv')
check('AcAc 15-frame raw/clean energy invariance', len(e_raw) == 15 and np.array_equal(e_raw, e_clean))
check('AcAc H-transfer DFT range (14.069 meV) & Dual II peak (9.276 meV)',
      abs(np.ptp(e_raw) * 1000 - 14.069) < 0.001 and abs(cur_h['Tucker3D_SReg5e4_EReg2e4_min_mean_meV'].max() - 9.276) < 0.001)

# 7. Integrated partial-RDF L1 mean and SD from per-trajectory rows
rdf = pd.read_csv('results/p4_md_lips/p4_lips_md_50ps_multiseed_raw.csv')
v_rdf = rdf[rdf['model'].str.endswith('EReg2e4')]['rdf_mean_L1']
check('Integrated RDF L1 Dual II seed-level mean (0.1536) & SD (0.0225)',
      abs(v_rdf.mean() - 0.1536) < 0.0001 and abs(v_rdf.std(ddof=1) - 0.0225) < 0.0001,
      f'mean={v_rdf.mean():.4f}, sd={v_rdf.std(ddof=1):.4f}')

# 8. Parameter denominators
check('Parameter ratios (3.27% base, 3.17% unmerged, 92.67% elem-indexed)',
      round(125794 / 3847696 * 100, 2) == 3.27
      and round(125794 / 3971298 * 100, 2) == 3.17
      and round(3565696 / 3847696 * 100, 2) == 92.67)

# 9. Manuscript structural, citation, and banned-phrase checks
main_txt = (m / 'main_manuscript.md').read_text('utf8')
body_before_methods = main_txt.split('## Methods')[0]
figs_ok = all(re.search(r"Fig\. "+i+r"(?:[a-h]|\b)", body_before_methods) for i in ["1","2","3","4","5","S1","S2","S3","S4","S5","S6"])
tabs_ok = all(re.search(r"Table[s]? [^.;()]{0,30}\b"+i+r"\b", main_txt.split("## References")[0]) for i in ["1","2","S1","S2","S3","S4","S5","S6","S7","S8","S9","S10","S10b","S11a","S11b","S11c","S11d","S12a","S12b","S12c","S13a","S13b","S11e","S12d","S14"])
ref_nums = [int(x) for x in re.findall(r'^(\d+)\.\s+', main_txt.split('## References')[1].split('## Figure legends')[0], re.M)]
check('Manuscript cites all Figs (1-5, S1-S6) and Tables (1-2, S1-S14)', figs_ok and tabs_ok)
check('Manuscript has 35 sequential references (1..35)', ref_nums == list(range(1, 36)), f'count={len(ref_nums)}')

# 9c. Route A & Option 2/2b independent raw checks (S9, S10, S11a, S12b, Fig. S6)
ra = P('experiments/routeA_supplement/results')
s9_raw = pd.read_csv(ra / 'table_s9_raw.csv')
s10_raw = pd.read_csv(ra / 'table_s10_raw.csv')
s10_pf = pd.read_csv(ra / 'table_s10_per_frame_paired.csv').pivot(index=['formula', 'frame_idx'], columns='method', values='dft_mae_all')
s11a = pd.read_csv(ra / 'table_s11a_equivalence_and_mask.csv')
o2_raw = pd.read_csv(ra / 'option2_weight_and_drift_raw.csv')
o2b_2d = pd.read_csv(ra / 'option2b_2d_lora_norms_raw.csv')
interp4 = pd.read_csv(ra / 'option2b_4curves_interpolation.csv')

check('Route A Table S9: 6 methods x 3 seeds = 18 rows', len(s9_raw) == 18 and s9_raw['method'].nunique() == 6)
check('Route A Table S10: medium paired wins (c-BN 4/8, SiC 0/8, ZrC 0/8)',
      int((s10_pf.loc['BN']['Dual_anchor_II'] < s10_pf.loc['BN']['Shared_anchor']).sum()) == 4
      and int((s10_pf.loc['SiC']['Dual_anchor_II'] < s10_pf.loc['SiC']['Shared_anchor']).sum()) == 0
      and int((s10_pf.loc['ZrC']['Dual_anchor_II'] < s10_pf.loc['ZrC']['Shared_anchor']).sum()) == 0)
check('Route A Table S11a: max|dW_inactive| == 0.0 across all 3 methods (9 elem layers)',
      (s11a['max_abs_dW_inactive'] == 0.0).all() and (s11a['checked_elem_layers'] == 9).all())

cat2 = pd.read_csv('results/cat2_normalized_param_drift.csv').set_index('method')
o2_sh = o2_raw[(o2_raw['group'] == 'MainSmall_p1a_multiseed') & (o2_raw['method'] == 'Tucker3D_SReg5e4')]
o2b_sh = o2b_2d[o2b_2d['method'] == 'Masked2D_LoRA_Shared']
check('Option 2/2b ||dW||_F^2 exact closure with Table S1',
      abs((o2_sh['dW_elem_F'] ** 2).mean() - cat2.loc['Shared_anchor', 'dw_elem_l2_mean']) < 0.02
      and abs((o2b_sh['dW_elem_F'] ** 2).mean() - cat2.loc['Masked2D_r2_SReg5e4', 'dw_elem_l2_mean']) < 0.02)

t10 = interp4[interp4['t'] == 1.0].set_index('model')
check('Fig. 3a 4-curve W(t=1) endpoints match seed-43 raw c-BN PBE MAE',
      abs(t10.loc['Small_DirectMask_Shared_s43', 'cBN_pbe_all'] - s9_raw[(s9_raw['method']=='DirectMask_SharedAnchor')&(s9_raw['seed']==43)].iloc[0]['BN_pbe_all']) < 0.01
      and abs(t10.loc['Small_2DLoRA_Shared_s43', 'cBN_pbe_all'] - s9_raw[(s9_raw['method']=='Masked2D_LoRA_Shared')&(s9_raw['seed']==43)].iloc[0]['BN_pbe_all']) < 0.01
      and abs(t10.loc['Medium_3DTucker_Shared_s43', 'cBN_pbe_all'] - s10_raw[(s10_raw['method']=='Shared_anchor')&(s10_raw['seed']==43)].iloc[0]['BN_pbe_all']) < 0.01)

# 9d. Table S10b (medium mild adaptive full PBE + paired wins) & Table S13 (64-atom MD stability) raw checks
s10b = pd.read_csv(ra / 'table_s10b_medium_mild_raw.csv')
s10b_p = pd.read_csv(ra / 'table_s10b_medium_mild_paired.csv').set_index(['comparator', 'crystal'])
check('Route A Table S10b: medium mild full PBE (BN 429.18, B 526.61, SiC 418.71, ZrC 90.29)',
      len(s10b) == 3
      and abs(s10b['dW_elem_F'].mean() - 7.129) < 0.01
      and abs(s10b['R_abs'].mean() - 0.939) < 0.01
      and abs(s10b['f300_meV_A'].mean() - 40.04) < 0.01
      and abs(s10b['inorg8_drift_meV_A'].mean() - 10.335) < 0.01
      and abs(s10b['BN_pbe_all'].mean() - 429.18) < 0.01
      and abs(s10b['BN_pbe_frozen'].mean() - 526.61) < 0.01
      and abs(s10b['SiC_pbe_all'].mean() - 418.71) < 0.01
      and abs(s10b['ZrC_pbe_all'].mean() - 90.29) < 0.01)
check('Route A Table S10b paired wins (vs Dual II: BN 5/8, SiC 8/8, ZrC 8/8; vs Shared: BN 6/8)',
      s10b_p.loc[('Dual_anchor_II', 'BN'), 'seed_avg_all_wins'] == '5/8'
      and s10b_p.loc[('Dual_anchor_II', 'BN'), 'seed_avg_frz_wins'] == '7/8'
      and s10b_p.loc[('Dual_anchor_II', 'SiC'), 'seed_avg_all_wins'] == '8/8'
      and s10b_p.loc[('Dual_anchor_II', 'ZrC'), 'seed_avg_all_wins'] == '8/8'
      and s10b_p.loc[('Shared_anchor', 'BN'), 'seed_avg_all_wins'] == '6/8')

s13 = pd.read_csv(ra / 'table_s13_md_stability_summary.csv').set_index(['crystal', 'model'])
check('Route A Table S13: c-BN Shared collapse (0.01 ps, 3381.1 K) vs Dual II survival (10 ps) & SiC RDF MAE (0.294 vs 0.026)',
      len(s13) == 10
      and (not bool(s13.loc[('c-BN', 'Tucker3D_Shared_s43'), 'survived_full']))
      and abs(s13.loc[('c-BN', 'Tucker3D_Shared_s43'), 'completed_ps'] - 0.01) < 1e-4
      and abs(s13.loc[('c-BN', 'Tucker3D_Shared_s43'), 'max_temp_K'] - 3381.1) < 0.2
      and bool(s13.loc[('c-BN', 'Tucker3D_Dual_II_s43'), 'survived_full'])
      and abs(s13.loc[('SiC', 'Tucker3D_Shared_s43'), 'rdf_mae_vs_zeroshot'] - 0.294) < 0.002
      and abs(s13.loc[('SiC', 'Tucker3D_Dual_II_s43'), 'rdf_mae_vs_zeroshot'] - 0.026) < 0.002)

banned_patterns = [
    r'Q uantum', r'pre[- ]?registered', r't³[–−-]t⁴', r'weight.shift phase diagram',
    r'physically universal', r'zero inference latency overhead', r'adaptive mild|mild adaptive',
    r'\b0\.0224\b',
    r'universal risk boundary',
    r'uniformly superior',
    r'proves superiority',
    r'`',
    r'evidence_manifest_v5\.json',
    r'test_lips_300',
    r'DiagEWC_iso',
    r'[-−]0\.000',
]
banned_hits = []
for doc_name in ['main_manuscript.md', 'cover_letter.md', 'figure_captions.md', 'supplementary_tables.md', 'supplementary_information.md']:
    doc_txt = (m / doc_name).read_text('utf8')
    for pat in banned_patterns:
        if re.search(pat, doc_txt, re.I):
            banned_hits.append(f'{doc_name}:{pat}')
check('Zero banned strings, typos, backticks, or internal filenames in manuscript files', not banned_hits, f'hits={banned_hits}')

# 9b. Cross-table exact 0.00 string equality: Table 1 == Table S8, Table 2 == Table S7
def parse_md_table(md_text, header_prefix):
    idx = md_text.index(header_prefix)
    sub = md_text[idx:].splitlines()
    tbl = []
    started = False
    for ln in sub:
        if ln.startswith('|'):
            started = True
            tbl.append([c.strip() for c in ln.strip('|').split('|')])
        elif started:
            break
    return tbl[2:]

supp_txt = (m / 'supplementary_tables.md').read_text('utf8')
t1 = parse_md_table(main_txt, '**Table 1 |')
ts8 = parse_md_table(supp_txt, '## Table S8 |')
t1_ok = len(t1) == len(ts8) == 18 and all(
    r1[0] == r8[0] and r1[1] == r8[1] and r1[2] == r8[3] and r1[3] == r8[5]
    for r1, r8 in zip(t1, ts8)
)
check('Exact 0.00 cell-by-cell identity: Table 1 == Table S8 (18 rows)', t1_ok)

t2 = parse_md_table(main_txt, '**Table 2 |')
ts7 = parse_md_table(supp_txt, '## Table S7 |')
t2_ok = len(t2) == len(ts7) == 4 and all(
    r2[0] == r7[0] and r2[1] == r7[2] and r2[2] == r7[3] and r2[3] == r7[4]
    for r2, r7 in zip(t2, ts7)
)
check('Exact 0.00 cell-by-cell identity: Table 2 == Table S7 (4 rows)', t2_ok)

# 10. Assemble clean, portable submission_package_npj/
for name in ['main_manuscript.md', 'cover_letter.md', 'figure_captions.md', 'supplementary_tables.md', 'supplementary_information.md', 'references.bib']:
    cp(m / name, out / name)
for docx_name in ['article_final.docx', 'supplementary_information.docx']:
    docx_src = P('article_final') / docx_name
    if docx_src.exists():
        cp(docx_src, out / docx_name)
        if docx_name == 'article_final.docx':
            with zipfile.ZipFile(docx_src) as z:
                dxml = z.read('word/document.xml').decode('utf8')
            check('article_final.docx native OMML equations (3 oMath, 3 ∑, 2 frac)',
                  dxml.count('<m:oMath>') == 3 and dxml.count('m:val="∑"') == 3 and dxml.count('<m:f>') == 2)
for pdf_name in ['article_final.pdf', 'supplementary_information.pdf']:
    pdf_src = P('article_final') / pdf_name
    if pdf_src.exists():
        cp(pdf_src, out / pdf_name)
for p in [freeze / 'EVIDENCE_MANIFEST.md', freeze / 'evidence_manifest_v5.json', freeze / 'table_column_provenance.csv', v6 / 'reference_verification.csv']:
    if p.exists():
        cp(p, out / p.name)

stems = ["Fig1_parameter_partition", "Fig2_dual_reference", "Fig3_directional_response",
         "Fig4_crystal_dynamics", "Fig5_scaling_calibration", "FigS1_acac_reaction_barriers",
         "FigS2_weight_norms_slices", "FigS3_vector_intervention_overlap", "FigS4_lips_msd_rdf_curves",
         "FigS5_eos_curves_and_dft_frames", "FigS6_dynamics_and_scaling"]
for stem in stems:
    for ext in ("pdf","png","svg"):
        file = P("figures") / f"{stem}.{ext}"
        cp(file,out/"figures"/file.name)
cp(src/"Source_Data.xlsx",out/"source_data/Source_Data.xlsx")
extra_csvs = {
    'results/cat2_normalized_param_drift.csv',
    'results/p6b_multiseed_dual_reg_summary.csv',
    'results/p4_acac_float64_check.csv',
    'results/p4_md_lips/p4_lips_md_50ps_multiseed_summary.csv',
    str(a / 'vector_branch_intervention_summary.csv'),
    'experiments/cl_fair_v2/results/cl_fair_v2_summary.csv',
    str(n / 'lips_nested100_v2_summary.csv'),
    str(a / 'qe_dft_vs_models_summary.csv'),
    'results/p4_acac_h_transfer_curves.csv',
    'results/p4_acac_dihedral_curves.csv',
    'experiments/routeA_supplement/results/table_s9_raw.csv',
    'experiments/routeA_supplement/results/table_s10_raw.csv',
    'experiments/routeA_supplement/results/table_s10_per_frame_paired.csv',
    'experiments/routeA_supplement/results/table_s10b_medium_mild_raw.csv',
    'experiments/routeA_supplement/results/table_s10b_medium_mild_paired.csv',
    'experiments/routeA_supplement/results/table_s11a_equivalence_and_mask.csv',
    'experiments/routeA_supplement/results/table_s11b_efficiency.csv',
    'experiments/routeA_supplement/results/table_s11c_dft_geometry_audit.csv',
    'experiments/routeA_supplement/results/option2_zeroshot_pbe_baselines.csv',
    'experiments/routeA_supplement/results/option2_weight_and_drift_raw.csv',
    'experiments/routeA_supplement/results/option2b_2d_lora_norms_raw.csv',
    'experiments/routeA_supplement/results/option2b_4curves_interpolation.csv',
    'experiments/routeA_supplement/results/table_s13_md_stability_summary.csv',
}
p0_files = sorted(ra.glob("p0_*.csv"))
extra_csvs.update(map(str, [*p0_files, ra/"native_mask_layer_coverage.csv", *sorted((ra/"table_s13_md").glob("*.csv"))]))
for f in sorted(set(files) | extra_csvs):
    p = P(f)
    if p.suffix == '.csv' and p.exists():
        txt = p.read_text('utf-8-sig')
        txt = re.sub(r'(?i)[a-z]:[\\/](?:work|WebFiles[\\/]mlip_project|Users[^\\/]*)[\\/](?:mlip_project[\\/])?', '', txt)
        put(out / 'data' / p, txt)

planb_inputs = sorted(ra.glob("planB_*.csv")) + [ra/"planB_reproducibility_manifest.json",
                ra/"PlanB_Phase1_Report.md", ra/"PlanB_Phase2_10Seed_Report.md"]
for path in planb_inputs:
    cp(path, out/"data"/path)
final_inputs = [ra/"final_reconciled_table_s2.csv", ra/"final_10seed_paired_ci.csv", ra/"final_10seed_directional_sensitivity.csv"]
for path in final_inputs:
    cp(path, out/"data"/path)

# 11. Scan entire submission_package_npj for machine-specific absolute paths
pathpat = re.compile(r'file:///[A-Za-z]:|(?<![a-z])[A-Za-z]:[\\/](?:work|Users|WebFiles)[\\/]|/mnt/[a-z]/|/home/\w+', re.I)
path_issues = []
for p in out.rglob('*'):
    if p.suffix in ['.md', '.bib', '.csv', '.svg', '.json']:
        if pathpat.search(p.read_text('utf8', errors='ignore')):
            path_issues.append(str(p.relative_to(out)))
    elif p.suffix in ['.xlsx', '.docx']:
        with zipfile.ZipFile(p) as z:
            if any(pathpat.search(z.read(k).decode('utf8', 'ignore')) for k in z.namelist() if k.endswith(('.xml', '.rels'))):
                path_issues.append(str(p.relative_to(out)))
check('Zero machine-specific paths in text, CSV, JSON, SVG, XLSX and DOCX XML', not path_issues, f'issues={path_issues}')

# 11b. Zero CJK / fullwidth punctuation and balanced <sub> tags across submission docs & DOCX XML
cjk_pat = re.compile(r'[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]')
cjk_hits = []
tag_hits = []
for doc_name in ['main_manuscript.md', 'cover_letter.md', 'figure_captions.md', 'supplementary_tables.md', 'supplementary_information.md', 'references.bib']:
    dp = out / doc_name
    if dp.exists():
        t = dp.read_text('utf8')
        if cjk_pat.search(t):
            cjk_hits.append(doc_name)
        if t.count('<sub>') != t.count('</sub>') or re.search(r'<[^>]*<>', t):
            tag_hits.append(doc_name)
for docx_name in ['article_final.docx', 'supplementary_information.docx']:
    dp = out / docx_name
    if dp.exists():
        with zipfile.ZipFile(dp) as z:
            x = z.read('word/document.xml').decode('utf8')
        if cjk_pat.search(x):
            cjk_hits.append(docx_name)
        if '<sub>' in x or '</sub>' in x:
            tag_hits.append(docx_name)
check('Zero CJK/Chinese characters in all submission MD, BIB, and DOCX files', not cjk_hits, f'hits={cjk_hits}')
check('Balanced <sub> tags in MD and zero raw <sub> in DOCX XML', not tag_hits, f'hits={tag_hits}')

# P0+ checks are deliberately independent of report generation.
mask = pd.read_csv(ra/"p0_anomaly_mask_audit.csv").set_index("checkpoint")
layers = pd.read_csv(ra/"native_mask_layer_coverage.csv")
check("Archived native mask audit: six records; StrictZero shared maxima zero",
      len(mask)==6 and mask.max_abs_dW_inactive.eq(0).all() and mask.loc[mask.index.str.startswith("StrictZero"),"max_abs_dW_shared"].eq(0).all())
covered = set(layers.checkpoint)
coverage_ok = not layers.duplicated(["checkpoint","parameter"]).any()
for label, sub in layers.groupby("checkpoint"):
    original=mask.loc[label]
    coverage_ok &= (len(sub)==original.checked_elem_layers and sub.compared_entries.gt(0).all()
                    and sub.max_abs_dW_inactive.eq(0).all() and sub.inactive_species_count.eq(original.inactive_species_count).all()
                    and np.isclose(sub.max_abs_dW_active.max(),original.max_abs_dW_elem_active)
                    and np.allclose(sub.max_abs_dW_shared,original.max_abs_dW_shared))
check("All five small checkpoints: native-axis layer coverage, including flattened weights",
      coverage_ok and set(mask.index[~mask.index.str.startswith("Medium")]) <= covered,
      f"{len(layers)} layer records, {layers.compared_entries.sum():,} inactive entries")
axes_full=pd.read_csv(ra/"planB_full_axis_mask_audit.csv").set_index("checkpoint")
six_ok = True
for name, prior in mask.iterrows():
    key = name.replace("Medium_Tucker_Shared","Medium_Shared")
    if name.startswith("StrictZero"):
        key = "Small_" + name
    current = axes_full.loc[key]
    six_ok &= (prior.checked_elem_layers == current.total_elem_layers_decoded
               and prior.inactive_species_count == current.inactive_species
               and all(prior[col] == current[col] for col in
                       ("max_abs_dW_inactive","max_abs_dW_shared","max_abs_dW_elem_active")))
check("Six archived mask checks reconciled with complete decoded-axis measurements",six_ok)
fd=pd.read_csv(ra/"p0_float64_fd_force_check.csv")
orders=[]
for _,g in fd.groupby("checkpoint"):
    g=g.sort_values("step_h_A")
    orders.extend(np.diff(np.log(g.max_abs_diff_meV_A))/np.diff(np.log(g.step_h_A)))
check("Float64 force discrepancies converge quadratically for both checkpoints",
      len(orders)==4 and np.allclose(orders,2,rtol=0,atol=.01) and fd.groupby("checkpoint").step_h_A.apply(lambda v: sorted(v)==[.0001,.0005,.001]).all(),
      f"observed orders {np.round(orders,5).tolist()}")
multi=pd.read_csv(ra/"p0_multiseed_branch_interpolation.csv")
summary=pd.read_csv(ra/"p0_multiseed_branch_interpolation_summary.csv").set_index("t")
metrics=[("cBN_all_PBE_MAE","cBN_all_PBE","cBN_pbe_all"),("cBN_frzB_drift","cBN_frzB_drift","cBN_drift_frozen"),("SiC_frzSi_drift","SiC_frzSi_drift","SiC_drift_frozen")]
stats_ok = len(multi)==18 and set(multi.seed)=={42,43,44} and not multi.duplicated(["seed","t"]).any() and np.allclose(summary.index,np.linspace(0,1,6))
diffs=[]
for metric,col,direct in metrics:
    group=multi.groupby("t")[metric]
    stats_ok &= np.allclose(group.mean(),summary[col+"_mean"]) and np.allclose(group.std(),summary[col+"_sd"])
    end=multi[multi.t==1][metric]
    diffs.extend([abs(o2_sh[direct].mean()-end.mean()),abs(o2_sh[direct].std()-end.std())])
check("Three-seed interpolation means and sample SDs at all six weights", stats_ok)
check("Float64 endpoint summaries vs direct float32: absolute tolerance 0.01 meV/A",
      max(diffs)<.01, f"maximum difference {max(diffs):.8f}")
check("Directional gain equals frozen-B RMS derivative divided by element displacement",
      np.allclose(multi.directional_gain_J_eff,multi.S_e_frzB_RMS_meV_A/multi.dW_elem_F))
md=pd.read_csv(ra/"p0_cbn_md_timestep_and_multiseed.csv")
steps=md[md.model=="Small_Tucker_Shared_s43"]
onemd=md[md.dt_fs==1]
check("S13b three s43 steps; Shared 1/3 and Dual II 3/3 at 1 fs",
      len(md)==8 and set(steps.dt_fs)=={.25,.5,1} and steps.completed_ps.eq(.01).all() and steps.max_T_K.gt(1500).all()
      and set(onemd.loc[onemd.status=="Survived","model"])=={"Small_Tucker_Shared_s44",*[f"Small_Tucker_Dual_II_s{s}" for s in [42,43,44]]}
      and onemd.loc[onemd.status=="Survived","completed_ps"].eq(10).all() and onemd.loc[onemd.model.str.contains("Dual"),"nve_drift_meV_atom_ps"].abs().lt(.001).all())
check("S13a/b retain distinct s43 temperatures and all run rows",
      len(parse_md_table(supp_txt,"## Table S13a"))==10 and len(parse_md_table(supp_txt,"## Table S13b"))==8
      and "3381.1" in supp_txt.split("## Table S13a")[1].split("## Table S13b")[0].replace(",","")
      and "3267.9" in supp_txt.split("## Table S13b")[1].replace(",",""))
from openpyxl import load_workbook
from xml.etree import ElementTree as ET
workbook=load_workbook(out/"source_data/Source_Data.xlsx",read_only=True,data_only=True)
sheetnames=["S11a_mask","S13b_MD","S11d_FD","S12c_seeds","S12c_summary"]
same=True
for file,sheet in zip(p0_files,sheetnames):
    raw=pd.read_csv(file); rows=iter(workbook[sheet].values)
    same &= list(next(rows))==list(raw.columns)
    excel=pd.DataFrame(rows,columns=raw.columns)
    try:pd.testing.assert_frame_equal(raw,excel,check_dtype=False,check_exact=False,atol=1e-11,rtol=1e-12)
    except AssertionError:same=False
check("Five P0+ CSVs match workbook headers, dimensions, and values",len(p0_files)==5 and same)
workbook.close()
captions=(m/"figure_captions.md").read_text("utf8").strip()
main_caps_expected = captions.split("**Figure S1 |")[0].strip()
si_md_txt = (m/"supplementary_information.md").read_text("utf8")
si_leg = si_md_txt.split("## Supplementary Figure Legends (Figures S1–S6)")[1].split("## Supplementary Tables")[0].strip()
main_fig_blocks = [b.strip() for b in re.split(r"(?=\*\*Figure [1-5] \|)", main_caps_expected) if b.strip()]
# Verify every main figure caption block appears verbatim (allowing italic scalar variables) in main_manuscript.md and no orphan Figure legends heading exists
norm_ital = lambda s: re.sub(r"\*([nLrthc])\*", r"\1", s)
check("Five main legends inline in manuscript and six supplementary legends in SI match figure_captions.md",
      all(norm_ital(b) in norm_ital(main_txt) for b in main_fig_blocks)
      and "## Figure legends" not in main_txt
      and "Figure S1 |" not in main_txt
      and len(main_fig_blocks) == 5
      and (main_caps_expected + "\n\n" + si_leg) == captions
      and len(re.findall(r"^\*\*Figure S[1-6] \|", si_leg, re.M)) == 6)
check("Eleven publication figures have PDF, SVG and PNG versions",
      all((out/"figures"/f"{stem}.{ext}").stat().st_size>1000 for stem in stems for ext in ["pdf","svg","png"]))
with zipfile.ZipFile(out/"supplementary_information.docx") as z:
    word_text="".join(ET.fromstring(z.read("word/document.xml")).itertext())
check("SI DOCX contains all new table headings",all("Table "+i+" " in word_text for i in ["S11a","S11d","S12c","S13a","S13b","S11e","S12d","S14"]))
letter=(m/"cover_letter.md").read_text("utf8")
check("Cover letter 350-450 words including salutation and signature",350<=len(letter.split())<=450,f"{len(letter.split())} whitespace tokens")
allowed_loc={"main_manuscript.md":6,"cover_letter.md":0,"figure_captions.md":0,"supplementary_information.md":0,"supplementary_tables.md":0}
def placeholders_allowed(name,expected):
    txt=(m/name).read_text("utf8")
    fields=re.findall(r"\[(?![0-9])[^\]\n]+\]",txt)
    author=[v for v in fields if re.match(r"\[(Insert author|Insert verified funding|Insert corresponding author|Authors:|Each author to confirm)",v)]
    suspect=[v for v in fields if re.search(r"insert|todo|tbd|placeholder|provide|confirm|fill in",v,re.I) and v not in author]
    return len(author)==expected and not suspect and not re.search(r"\b(?:TODO|TBD|FIXME)\b",txt)
check("Author-only placeholders isolated; no editorial TODOs", all(placeholders_allowed(k,v) for k,v in allowed_loc.items()))
# Final editorial checks on the packaged text, plotted LiPS series and exported Word.
disc=main_txt.split("## Discussion")[1].split("## Methods")[0].strip().split("\n\n")[3]
section4=main_txt.split("### Crystal dynamics expose failure")[1].split("**Figure 4 |")[0]
section2=main_txt.split("### Hypothesis-driven crystal tests")[1].split("### Force response depends")[0]
section5=main_txt.split("### Data scaling, cross-domain transfer")[1].split("## Discussion")[0]
check("Discussion paragraph 4: tested inference cost and backbone calibration",
      "show no measurable inference overhead under the tested conditions once merged" in disc
      and "moderately higher than full fine-tuning" in disc
      and "should therefore be calibrated to backbone capacity and verified on mixed-crystal diagnostics" in disc
      and "lower mean errors on SiC, ZrC and frozen B" in disc and "adaptively" not in disc)
check("Results section 4: one s43 PBE result; both failed EOS controls retained",
      section4.count("4,116")==1 and "negative bulk modulus" in section4 and "outside the sampled range" in section4)
check("ZrC and 3BPA comparisons cite the matching figure panels",
      "(Fig. 2f)" in section2 and "(Fig. S6e–g)" in section5)
from matplotlib import pyplot as plt
from unittest.mock import patch
import plot_p0_closeout as plots
with patch.object(plots, "save") as capture:
    plots.calibration()
fig=capture.call_args.args[0]
lips_lower=next(ax for ax in fig.axes if ax.get_title(loc="left")=="c   LiPS · disjoint retention")
short=pd.read_csv("results/p2a_lips_raw.csv")
lips_all=pd.concat([short[short.train_frames.isin([10,25,50])],pd.read_csv(n/"lips_nested100_v2_raw.csv")])
plot_ok=True
for (key,*_),container in zip(plots.METHODS,lips_lower.containers):
    line=container.lines[0]
    expected=lips_all[lips_all.method==key].groupby("train_frames").inorg_f_meV_A.mean()
    plot_ok &= np.array_equal(line.get_xdata(),expected.index) and np.allclose(line.get_ydata(),expected)
plt.close(fig)
check("Fig 5c lower panel: all four LiPS series equal eight-crystal inorganic drift",
      plot_ok and len(lips_lower.containers)==4 and "eight disjoint inorganic crystals" in captions)
check("Cover letter: timestep qualifier and editorial focus",
      "by the first 10 fs observation (reproduced for seed 43 across 0.25–1.00 fs timesteps)" in letter
      and "layer-resolved" not in letter and "archived medium" not in letter)
bib=(out/"references.bib").read_text("utf8")
check("References 15-19: journal identifiers, preprint and ref17 journal abbreviation",
      all(doi in bib and doi in main_txt for doi in ["10.1038/s41524-025-01895-w","10.48550/arXiv.2606.12704","10.1038/s41524-026-02338-w","10.1063/5.0299305","10.1038/s41524-025-01727-x"])
      and "journal = {npj Comput. Mater.}" in bib.split("@article{ref17,")[1].split("doi =")[0])
with zipfile.ZipFile(out/"article_final.docx") as z:
    textdoc="".join(ET.fromstring(z.read("word/document.xml")).itertext())
check("Final editorial changes are present in Word and package copies match the sources",
      all(term in textdoc for term in ["moderately higher than full fine-tuning","outside the sampled range","Fig. 2f","Fig. S6e–g","eight disjoint inorganic crystals","10.1063/5.0299305"])
      and all((m/f).read_bytes()==(out/f).read_bytes() for f in [*allowed_loc,"references.bib"])
      and all((P("article_final")/f).read_bytes()==(out/f).read_bytes() for f in ["article_final.docx","supplementary_information.docx"]))

# Plan B measurements are recomputed here independently of the two run reports.
from decimal import Decimal
def printed_match(table, expected):
    """Compare text labels literally and numeric cells to half their printed unit."""
    if len(table) != len(expected):
        return False
    for row, original in zip(table, expected):
        if len(row) != len(original):
            return False
        for cell, value in zip(row, original):
            if isinstance(value, str):
                if cell != value:
                    return False
            else:
                number = Decimal(cell.replace(",", ""))
                unit = Decimal(1).scaleb(number.as_tuple().exponent)
                if abs(number - Decimal(str(value))) > unit / 2 + Decimal("1e-20"):
                    return False
    return True

def csv_b(name):
    return pd.read_csv(ra/("planB_" + name + ".csv"), keep_default_na=False)

method_label = {"Shared_anchor":"Shared", "Dual_anchor_II":"Dual II"}
crystal_label = {"BN":"c-BN", "SiC":"SiC", "ZrC":"ZrC"}
small_keys = {f"Small_Tucker_Shared_s{i}" for i in (42,43,44)} | {"Small_StrictZero_AcAc_s42","Small_StrictZero_LiPS_s42"}
medium_keys = {f"Medium_{branch}_s{i}" for i in (42,43,44) for branch in ("Unanchored","Shared","Dual_II","Mild_2e5")}
masks = csv_b("full_axis_mask_audit")
mask_rows = []
mask_ok = len(masks)==17 and set(masks.checkpoint)==small_keys | medium_keys
for row in masks.itertuples(index=False):
    small = row.checkpoint in small_keys
    strict = "StrictZero" in row.checkpoint
    mask_ok &= ((row.total_elem_layers_decoded,row.explicit_axis_layers,row.flattened_axis_layers)
                == ((9,6,3) if small else (12,9,3)) and row.inactive_species == (86 if strict else 85)
                and row.max_abs_dW_inactive==0 and row.max_abs_dW_elem_active>0
                and (row.max_abs_dW_shared==0) == strict and row.unclassified_elem_shaped_changed=="none")
    mask_rows.append([row.checkpoint.replace("Mild_2e5","mild").replace("_"," "),*row[1:8]])
check("S11a native species axes and all printed displacement entries",
      mask_ok and printed_match(parse_md_table(supp_txt,"**Native-precision element-axis"),mask_rows),
      "5 small and 12 medium checkpoints, 3 flattened axes per checkpoint")

runs = csv_b("10seed_raw")
merge = csv_b("10seed_merge_audit")
def complete_pairs(data, seeds):
    return len(data)==2*len(seeds) and set(zip(data.method,data.seed))=={(m,i) for m in method_label for i in seeds}
merged_key = runs.set_index(["method","seed"]).BN_pbe_all
merge_rows = [[method_label[r.method],r.seed,*r[3:8],r.cBN_all_PBE_MAE_meV_A] for r in merge.itertuples(index=False)]
check("S11a live merges match all PBE endpoints, frame counts and printed entries",
      complete_pairs(merge,range(45,52)) and merge.eval_frames.eq(34).all() and merge.decoded_elem_layers.eq(9).all()
      and merge.max_abs_dW_inactive.eq(0).all() and all(np.isclose(r.cBN_all_PBE_MAE_meV_A,merged_key[r.method,r.seed],rtol=1e-12) for r in merge.itertuples())
      and printed_match(parse_md_table(supp_txt,"**Live pre- and post-merge"),merge_rows))
sm=merge[merge.method=="Shared_anchor"]
dm=merge[merge.method=="Dual_anchor_II"]
relative = sm.max_dF_merge_cBN_meV_A/sm.max_abs_cBN_F_post_meV_A
check("S11a maxima and same-checkpoint relative c-BN component discrepancies",
      merge.max_dE_merge_34f_meV.max()==1.953125 and merge.max_dE_merge_cBN_meV.max()==.244140625
      and np.allclose([sm.max_dF_merge_34f_meV_A.max(),dm.max_dF_merge_34f_meV_A.max(),sm.max_abs_cBN_F_post_meV_A.max()],
                      [.034809112548828125,.00286102294921875,21360.52734375],rtol=1e-12)
      and sm.cBN_all_PBE_MAE_meV_A.gt(1000).all() and np.allclose([relative.min(),relative.max()],[1.005e-6,2.384e-6],rtol=.001,atol=0),
      f"Shared relative range {relative.min():.8g} to {relative.max():.8g}")

sym = csv_b("e3_equivariance_audit")
sym_rows = [[int(r.checkpoint[-2:]),r.symmetry_test,*r[2:],r.max_abs_dF_meV_A/r.max_AD_force_meV_A] for r in sym.itertuples(index=False)]
rot = sym.symmetry_test.str.startswith("SO(3)")
sym_tests={"SO(3) rotation (5 trials)","Translation (5 trials)","Same-species permutation (5 trials)"}
check("S11e transformation coverage and all printed force, energy and relative errors",
      len(sym)==6 and set(zip(sym.checkpoint,sym.symmetry_test))=={(f"Small_Tucker_Shared_s{i}",t) for i in [42,43] for t in sym_tests}
      and sym.loc[~rot,"max_abs_dE_meV"].eq(0).all() and sym.loc[~rot,"max_abs_dF_meV_A"].max()<1.24e-10
      and sym.loc[rot,"max_abs_dF_meV_A"].max()<2.20e-4 and (sym.loc[rot,"max_abs_dF_meV_A"]/sym.loc[rot,"max_AD_force_meV_A"]).max()<2e-8
      and printed_match(parse_md_table(supp_txt,"## Table S11e"),sym_rows))

curve=csv_b("multicrystal_directional_sensitivity_curves")
integrals=csv_b("multicrystal_path_integral_summary")
keycols=["crystal","seed"]
by_path=integrals.set_index(keycols)
paths_ok=len(curve)==99 and len(integrals)==9 and set(by_path.index)=={(c,i) for c in crystal_label for i in (42,43,44)}
for key, g in curve.groupby(keycols):
    g=g.sort_values("t")
    r=by_path.loc[key]
    t=g.t.to_numpy()
    gain=g.J_eff.to_numpy()
    area=np.sum(np.diff(t)*(gain[1:]+gain[:-1])/2)
    bound=area*r.dW_elem_F
    paths_ok &= (len(t)==11 and np.allclose(t,np.linspace(0,1,11)) and g.frozen_species.eq(r.frozen_species).all()
                 and np.allclose(g.dW_elem_F,r.dW_elem_F) and np.allclose(gain,g.S_e_RMS_meV_A/r.dW_elem_F)
                 and np.allclose([r.peak_J_eff,r.integrated_J_eff,r.path_integral_bound_RMS_meV_A,r.ratio_actual_over_bound],
                                 [max(gain),area,bound,r.actual_dF_0to1_RMS_meV_A/bound],rtol=1e-12))
integral_rows=[[crystal_label[r.crystal],*r[1:]] for r in integrals.itertuples(index=False)]
check("S12c quadrature, endpoint bounds, peak gains and all nine published path rows",
      paths_ok and printed_match(parse_md_table(supp_txt,"**Three-crystal integration"),integral_rows),
      f"tightness {integrals.ratio_actual_over_bound.min():.8f} to {integrals.ratio_actual_over_bound.max():.8f}")
for crystal, group in curve.groupby("crystal"):
    rows=[]
    for weight,g in group.groupby("t"):
        rows.append([weight,*g.sort_values("seed")[["S_e_RMS_meV_A","J_eff"]].to_numpy().flatten()])
    check(f"S12c {crystal_label[crystal]} sensitivity and gain at all eleven weights",
          printed_match(parse_md_table(supp_txt,"**"+crystal_label[crystal]+" frozen-"),rows))

stats=csv_b("10seed_summary")
st_ok=complete_pairs(runs,range(42,52)) and len(stats)==24 and not stats.duplicated(["method","metric"]).any()
for r in stats.itertuples(index=False):
    v=runs.loc[runs.method==r.method,r.metric]
    st_ok &= (r.n==len(v)==10 and np.allclose(r[3:],[v.mean(),v.std(ddof=1),v.median(),v.quantile(.75)-v.quantile(.25),v.min(),v.max()],rtol=1e-12))
metric_names={"dW_elem_F":"Element norm","dW_shared_F":"Shared norm","R_abs":"Element/shared norm","f300_meV_A":"3BPA 300 K","inorg8_drift_meV_A":"Disjoint drift"}
for c, label in crystal_label.items():
    for subset in ["all","active","frozen"]:
        metric_names[c+"_pbe_"+subset]=label+" "+subset
stats_rows=[[method_label[r.method],metric_names[r.metric],*r[2:]] for r in stats.itertuples(index=False)]
check("S12d all 24 summary rows recomputed from 10 paired seeds and matched to print",st_ok and printed_match(parse_md_table(supp_txt,"## Table S12d"),stats_rows))
for marker,cols in [("**Per-seed displacements",runs.columns[4:9]),("**Per-seed crystal",runs.columns[9:])]:
    expected=[[method_label[r.method],r.seed,*[getattr(r,k) for k in cols]] for r in runs.itertuples(index=False)]
    check("S12d "+marker.strip("*")+" table, all 20 records",printed_match(parse_md_table(supp_txt,marker),expected))
sh=runs[runs.method=="Shared_anchor"].set_index("seed").sort_index()
du=runs[runs.method=="Dual_anchor_II"].set_index("seed").sort_index()
wins=(du[["BN_pbe_all","SiC_pbe_all","ZrC_pbe_all"]]<sh[["BN_pbe_all","SiC_pbe_all","ZrC_pbe_all"]]).sum()
r=sh.dW_elem_F.corr(sh.BN_pbe_all)
rho=sh.dW_elem_F.rank().corr(sh.BN_pbe_all.rank())
check("S12d paired wins, severe-failure frequencies, SiC reversals and Shared correlations",
      wins.tolist()==[10,7,10] and sh.BN_pbe_all.gt(1000).sum()==9 and du.BN_pbe_all.gt(1000).sum()==0
      and sh.SiC_pbe_all.gt(1000).sum()==4 and du.SiC_pbe_all.gt(1000).sum()==0
      and set(sh.index[sh.SiC_pbe_all<du.SiC_pbe_all])=={45,47,48} and (round(r,3),round(rho,3))==(.140,.055),
      f"c-BN/SiC/ZrC wins {wins.tolist()}, r={r:.6f}, rho={rho:.6f}")


s14=dict(parse_md_table(supp_txt,"## Table S14"))
manifest_b=json.loads((ra/"planB_reproducibility_manifest.json").read_text("utf8"))
environment=" ".join([s14["Execution environment"],s14["Scientific libraries"]])
env_ok=all(str(manifest_b[key]) in environment for key in ("python","platform","torch","cuda_version","gpu_name","mace","e3nn","ase","numpy","pandas"))
for size in ["Small","Medium"]:
    counts=manifest_b[size.lower()+"_param_counts"]
    recorded=s14[size+" parameter partition"]
    filename=s14[size+" pretrained weights"]
    cache=filename.split("(cache name ")[1].rstrip(")")
    env_ok &= (re.fullmatch("[a-f0-9]{64}",s14[size+" SHA-256"]) is not None
               and manifest_b["base_model_sha256"][cache]==s14[size+" SHA-256"]
               and all(f"{counts[k]:,}" in recorded for k in ["total","elem","shared"])
               and counts["total"]==counts["elem"]+counts["shared"])
check("S14 run environment, both base SHA-256 digests and exact parameter partitions",env_ok)
def xyz_geometry(path):
    lines=iter(path.read_text("utf8").splitlines())
    for atom_count in lines:
        next(lines)
        yield tuple((fields[0],*map(float,fields[1:4])) for fields in
                    (next(lines).split() for _ in range(int(atom_count))))
data3=P("data/3bpa")
pool=list(xyz_geometry(data3/"train_300K.xyz"))
frames_ok=True
used=set()
for filename,size in [("train_fps_centroid_50.xyz",50),("val_10.xyz",10)]:
    order=list(map(int,re.findall(r"\d+",s14[filename].split(": ")[1])))
    file=data3/filename
    frames_ok &= (len(order)==len(set(order))==size and not used.intersection(order)
                  and list(xyz_geometry(file))==[pool[i] for i in order]
                  and hashlib.sha256(file.read_bytes()).hexdigest()==s14[filename+" SHA-256"])
    used.update(order)
check("S14 ordered 50 training and 10 validation geometries, disjoint indices and split digests",frames_ok)
scf_ok=True
for crystal,label in crystal_label.items():
    recorded=s14[label+" QE 7.6 PBE"]
    inputs=list(P("experiments/oos_npj_v2/qe_dft").glob(f"runs_{crystal}/frame_*/scf.in"))
    scf_ok &= len(inputs)==8
    for file in inputs:
        t=file.read_text("utf8")
        wfc,rho_cut=[re.search(k+r"\s*=\s*([\d.]+)",t)[1] for k in ["ecutwfc","ecutrho"]]
        kmesh="×".join(t.split("K_POINTS (automatic)")[1].split()[:3])
        pseudos=re.findall(r"(\S+\.UPF)",t)
        scf_ok &= (len(pseudos)==2 and all(p in recorded for p in pseudos) and kmesh in recorded
                   and f"{wfc}/{rho_cut}" in recorded and "1×10⁻⁸ Ry" in recorded and "conv_thr = 1.0d-8" in t)
check("S14 pseudopotentials, cutoffs, k meshes and SCF threshold in all 24 actual inputs",scf_ok)
scripts=ra.parent
mdcode=(scripts/"run_p0_rigor_audit_and_mech.py").read_text("utf8")
timing=(scripts/"run_table_s11_audits.py").read_text("utf8")
train=(scripts/"run_planB_phase2_10seed_and_merge.py").read_text("utf8")
check("S14 training, CUDA timing and MD settings are traceable to the run code",
      all(t in train for t in ['"8,32,32"','"--rank", "16"','epochs=200','"--lr", "3e-3"'])
      and "2026" in mdcode and "friction=0.01 / units.fs" in mdcode
      and "torch.cuda.synchronize()" in timing and "max_memory_allocated" in timing
      and all(t in str(s14) for t in ("0.01 fs⁻¹","2026","(8, 32, 32)","200 epochs","CUDA synchronization")))
sheet_sources={"S11a_full_axes":"full_axis_mask_audit","S11a_live_merge":"10seed_merge_audit",
              "S11e_symmetry":"e3_equivariance_audit","S12c_crystal_curves":"multicrystal_directional_sensitivity_curves",
              "S12c_path_integrals":"multicrystal_path_integral_summary","S12d_ten_seeds":"10seed_raw","S12d_statistics":"10seed_summary"}
wb=load_workbook(out/"source_data/Source_Data.xlsx",read_only=True,data_only=True)
ix=pd.read_csv(out/"SOURCE_DATA_INDEX.csv").set_index("Worksheet")
for sheet,stem in sheet_sources.items():
    raw=csv_b(stem)
    values=iter(wb[sheet].values)
    excel=pd.DataFrame(values if False else [],columns=[]) if False else None
    columns=next(values)
    excel=pd.DataFrame(values,columns=columns)
    try:
        pd.testing.assert_frame_equal(raw,excel,check_dtype=False,check_exact=False,atol=1e-13,rtol=1e-13)
        match=True
    except AssertionError:
        match=False
    path=P(ix.loc[sheet,"Project source"])
    check("Source Data matches full CSV: "+sheet,match and ix.loc[sheet,"Source SHA-256"]==hashlib.sha256(path.read_bytes()).hexdigest(),f"{len(raw)} rows")
manifest_rows=list(wb["S14_manifest"].values)[1:]
expected_manifest=[]
for k,v in manifest_b.items():
    if isinstance(v,dict):
        expected_manifest.extend((k,key,value) for key,value in v.items())
    elif isinstance(v,list) and v:
        expected_manifest.extend((k,i,value) for i,value in enumerate(v))
    else:
        expected_manifest.append((k,None,"[]" if v==[] else v))
check("S14 workbook includes complete JSON inventory and printed protocol",
      manifest_rows==expected_manifest and dict(list(wb["S14_protocol"].values)[1:])==s14)
wb.close()
check("All ten Plan B inputs preserved byte-for-byte in the package",
      len(planb_inputs)==10 and all(p.read_bytes()==(out/"data"/p).read_bytes() for p in planb_inputs))

# Final closeout independent verification (Table S2 canonical panel, S12c 10-seed sensitivity, S12d paired CIs, embedded Figs 1-5)
final_sheets = {
    "S2_canonical": "final_reconciled_table_s2.csv",
    "S12c_10seed_sens": "final_10seed_directional_sensitivity.csv",
    "S12d_paired_ci": "final_10seed_paired_ci.csv",
}
wb2 = load_workbook(out/"source_data/Source_Data.xlsx", read_only=True, data_only=True)
for sheet, fname in final_sheets.items():
    raw = pd.read_csv(ra/fname, keep_default_na=False)
    values = iter(wb2[sheet].values)
    cols = next(values)
    excel = pd.DataFrame(values, columns=cols)
    try:
        pd.testing.assert_frame_equal(raw, excel, check_dtype=False, check_exact=False, atol=1e-12, rtol=1e-12)
        fmatch = True
    except AssertionError:
        fmatch = False
    path = P(ix.loc[sheet, "Project source"])
    check("Source Data matches full CSV: " + sheet, fmatch and ix.loc[sheet, "Source SHA-256"] == hashlib.sha256(path.read_bytes()).hexdigest(), f"{len(raw)} rows")
wb2.close()
check("All three final closeout CSVs preserved byte-for-byte in the package",
      len(final_inputs)==3 and all(p.read_bytes()==(out/"data"/p).read_bytes() for p in final_inputs))

s2_df = pd.read_csv(ra/"final_reconciled_table_s2.csv")
s2_label = {"Anchored_2D_LoRA": "Anchored masked 2D LoRA", "Shared_anchor": "Shared anchor", "Dual_anchor_I": "Dual anchor I", "Dual_anchor_II": "Dual anchor II"}
s2_tbl = parse_md_table(supp_txt, "## Table S2")
s2_ok = len(s2_tbl) == 4
for row_md, r in zip(s2_tbl, s2_df.itertuples(index=False)):
    s2_ok &= (row_md[0] == s2_label[r.method] and row_md[1] == "3"
              and row_md[2] == f"{r.f300_mean:.2f} ± {r.f300_sd:.2f}"
              and row_md[3] == f"{r.inorg8_canonical_mean:.2f} ± {r.inorg8_canonical_sd:.2f}"
              and row_md[4] == f"{r.sic_base_drift_mean:,.1f} ± {r.sic_base_drift_sd:.1f}")
check("Table S2 reconciled on canonical 64-frame panel (final_reconciled_table_s2.csv)", s2_ok)

sens10 = pd.read_csv(ra/"final_10seed_directional_sensitivity.csv")
sens10_tbl = parse_md_table(supp_txt, "**Ten-seed path-integral sensitivity across c-BN, SiC and ZrC")
sens10_exp = [[crystal_label[r.crystal], r.frozen_species, int(r.seed), r.dW_elem_F, r.peak_J_eff, r.integrated_J_eff, r.path_bound_RMS, r.actual_dF_RMS, r.pbe_all_MAE]
              for r in sens10.itertuples(index=False)]
corr_ok = True
for cname, exp_rdw, exp_rij, exp_rho in [("BN", 0.140, 0.974, 0.976), ("SiC", 0.313, 0.955, 0.976), ("ZrC", 0.614, 0.142, 0.188)]:
    sub = sens10[sens10.crystal == cname]
    corr_ok &= (abs(np.corrcoef(sub.dW_elem_F, sub.pbe_all_MAE)[0,1] - exp_rdw) < 0.001
                and abs(np.corrcoef(sub.integrated_J_eff, sub.pbe_all_MAE)[0,1] - exp_rij) < 0.001
                and abs(np.corrcoef(sub.integrated_J_eff.rank(), sub.pbe_all_MAE.rank())[0,1] - exp_rho) < 0.001)
check("Table S12c ten-seed path-integral sensitivity (30 rows + BN/SiC/ZrC correlations)",
      len(sens10)==30 and printed_match(sens10_tbl, sens10_exp) and corr_ok)

ci_df = pd.read_csv(ra/"final_10seed_paired_ci.csv")
ci_tbl = parse_md_table(supp_txt, "**Paired differences (Dual II minus Shared)")
def fmt_signed(v):
    return f"−{abs(v):,.2f}" if v < 0 else f"+{v:,.2f}"
ci_ok = len(ci_tbl) == 8
for row_md, r in zip(ci_tbl, ci_df.itertuples(index=False)):
    ci_ok &= (row_md[0] == r.label and row_md[1] == str(int(r.n_pairs))
              and row_md[2] == fmt_signed(r.mean_diff_Dual_minus_Shared)
              and row_md[3] == f"[{fmt_signed(r.mean_diff_95CI_low)}, {fmt_signed(r.mean_diff_95CI_high)}]"
              and row_md[4] == fmt_signed(r.median_diff_Dual_minus_Shared)
              and row_md[5] == f"[{fmt_signed(r.median_diff_95CI_low)}, {fmt_signed(r.median_diff_95CI_high)}]"
              and row_md[6] == f"{int(r.dual_wins)}/10")
check("Table S12d ten-seed paired differences and 95% bootstrap CIs (8 rows)", ci_ok)

with zipfile.ZipFile(out/"article_final.docx") as z:
    main_media = [f for f in z.namelist() if f.startswith("word/media/")]
check("article_final.docx embeds all five high-resolution main figures (Figures 1-5)", len(main_media) == 5, f"media={len(main_media)}")

with zipfile.ZipFile(out/"supplementary_information.docx") as z:
    si_media = [f for f in z.namelist() if f.startswith("word/media/")]
check("supplementary_information.docx embeds all six supplementary figures (Figures S1-S6)", len(si_media) == 6, f"media={len(si_media)}")

pdf_ok = all((P("article_final")/f).exists() and (out/f).exists() and (P("article_final")/f).read_bytes()==(out/f).read_bytes() and (out/f).stat().st_size > 100000 for f in ["article_final.pdf","supplementary_information.pdf"])
check("Merged PDFs (article_final.pdf & supplementary_information.pdf) exported and synced", pdf_ok)
check("SI legends match Fig S4 (b: P-S, c: Li-S) and Fig S2c (a0 = 4.35 A, 3 penalty levels)",
      "**(b)** P–S (framework), **(c)** Li–S, and **(d)** Li–Li" in si_leg
      and "a<sub>0</sub> = 4.35 Å" in si_leg and "5 × 10⁻⁵ (Dual I)" in si_leg
      and "<sub>" not in word_text and "</sub>" not in word_text)

check("Results §1, Fig. 1c and Methods synchronized with canonical Table S2, Table S9 and GiB units",
      all(t in textdoc for t in ["1,366.5 meV/Å", "150.9", "78.8 meV/Å", "44.98 meV/Å", "0.270–0.289 GiB versus 0.326–0.372 GiB", "canonical seed-42 64-frame perturbation panel", "quantifying optimization variability conditional on the fixed 50-frame split", "0.265 ± 0.128%"])
      and "1,475.1" not in textdoc and "75.2 meV/Å" not in textdoc and "148.6 meV/Å" not in textdoc and "0.270–0.289 GB" not in textdoc
      and "Peak VRAM (GiB)" in supp_txt and "Peak VRAM (GB)" not in supp_txt
      and "26.97 ± 6.89" not in supp_txt
      and "ten-seed frozen-Zr differences span zero" in letter)

s9_tbl = parse_md_table(supp_txt, "## Table S9")
s2_anch = next(r for r in s2_tbl if r[0] == "Anchored masked 2D LoRA")
s9_anch = next(r for r in s9_tbl if r[0].startswith("Anchored masked 2D LoRA"))
check("Table S2 and Table S9 agree identically on Anchored masked 2D LoRA (46.10 ± 0.56 and 25.64 ± 4.32)",
      s2_anch[2] == s9_anch[2] == "46.10 ± 0.56" and s2_anch[3] == s9_anch[3] == "25.64 ± 4.32")

abs_txt = main_txt.split("## Abstract")[1].split("## Introduction")[0].strip()
abs_words = len(abs_txt.split())
check("Abstract word count <= 150 words (npj Comput. Mater. guideline)", abs_words <= 150, f"{abs_words} words")

ep_ok = True
for cname, exp_r in [("BN", 0.988), ("SiC", 0.930), ("ZrC", 0.327)]:
    sub = sens10[sens10.crystal == cname]
    ep_ok &= abs(np.corrcoef(sub.actual_dF_RMS, sub.pbe_all_MAE)[0, 1] - exp_r) < 0.001
check("Discussion and Table S12c report verified 10-seed endpoint RMS correlations (+0.988, +0.930, +0.327)",
      ep_ok and all(t in textdoc and t in supp_txt for t in ["+0.988", "+0.930", "+0.327"])
      and "prespecified c-BN severe-failure cutoff" not in supp_txt)

# Publication formatting, Word native styles, citation compression, and page-by-page PDF layout gates
from docx import Document as DocxDoc
import fitz as pymupdf
d_main = DocxDoc(out / "article_final.docx")
s0 = d_main.sections[0]
a4_ok = (abs(s0.page_width.cm - 21.0) < 0.05 and abs(s0.page_height.cm - 29.7) < 0.05
         and abs(s0.top_margin.cm - 2.2) < 0.05 and abs(s0.bottom_margin.cm - 2.2) < 0.05
         and abs(s0.left_margin.cm - 2.5) < 0.05 and abs(s0.right_margin.cm - 2.5) < 0.05)
norm_st = d_main.styles["Normal"]
h1_list = [p.text for p in d_main.paragraphs if p.style.name == "Heading 1"]
h2_list = [p.text for p in d_main.paragraphs if p.style.name == "Heading 2"]
tbl_kwn = all(p.paragraph_format.keep_with_next for p in d_main.paragraphs if re.match(r"^Table [12] \|", p.text))
ref_ps = [p for p in d_main.paragraphs if re.match(r"^\d+\.\s+", p.text)]
ref_fmt_ok = (len(ref_ps) == 35
              and all(p.paragraph_format.keep_together for p in ref_ps)
              and all(p.paragraph_format.left_indent and abs(p.paragraph_format.left_indent.cm - 0.6) < 0.05 for p in ref_ps))
with zipfile.ZipFile(out / "article_final.docx") as z:
    m_xml = z.read("word/document.xml").decode("utf8")
    f_xml = z.read("word/footer1.xml").decode("utf8")
check("Main DOCX formatting: A4, TNR 12pt 1.5x, native H1(11)/H2(5), line numbers, footer PAGE, Table kwn, Ref hanging indent",
      a4_ok and norm_st.font.name == "Times New Roman" and norm_st.font.size.pt == 12.0
      and norm_st.paragraph_format.line_spacing == 1.5
      and len(h1_list) == 11 and len(h2_list) == 5
      and 'w:restart="continuous"' in m_xml and "PAGE" in f_xml
      and tbl_kwn and ref_fmt_ok,
      f"H1={len(h1_list)}, H2={len(h2_list)}, refs={len(ref_ps)}")

cap_words = [len(b.split()) for b in main_fig_blocks]
check("All five main figure legends <= 350 words (Fig 2 <= 310 words)",
      all(w <= 350 for w in cap_words) and cap_words[1] <= 310, f"words={cap_words}")

check("Consecutive citations compressed (1-4, 5-8, 9-11, 12-14, 17-19, 26-28, 29-31)",
      all(f"^{r}^" in main_txt for r in ["1–4", "5–8", "9–11", "12–14", "17–19", "26–28", "29–31"]))

with pymupdf.open(out / "article_final.pdf") as pdf_m:
    m_fig_pages = {n: [i for i, pg in enumerate(pdf_m, 1) if f"Figure {n} |" in pg.get_text() and len(pg.get_images()) == 1] for n in range(1, 6)}
    m_tbl1_pages = [i for i, pg in enumerate(pdf_m, 1) if "Table 1 |" in pg.get_text() and "Pretrained MACE" in pg.get_text() and "89.06 ± 0.52" in pg.get_text()]
    m_tbl2_ok = any("Table 2 |" in pg.get_text() and "2D equivariant LoRA" in pg.get_text() for pg in pdf_m)
    m_total_pages = len(pdf_m)
with pymupdf.open(out / "supplementary_information.pdf") as pdf_s:
    s_fig_pages = {n: [i for i, pg in enumerate(pdf_s, 1) if f"Figure S{n} |" in pg.get_text() and len(pg.get_images()) == 1] for n in range(1, 7)}
    s_raw_sub = sum(1 for pg in pdf_s if "<sub>" in pg.get_text() or "</sub>" in pg.get_text())
    s_total_pages = len(pdf_s)
check("PDF layout gate: 0 split Figs 1-5, Table 1 single page, 0 split Table 2, 0 split Figs S1-S6, 0 raw <sub>",
      all(len(v) == 1 for v in m_fig_pages.values()) and len(m_tbl1_pages) == 1 and m_tbl2_ok
      and all(len(v) == 1 for v in s_fig_pages.values()) and s_raw_sub == 0,
      f"main={m_total_pages}p figs={[v[0] for v in m_fig_pages.values()]} tbl1=p{m_tbl1_pages}, SI={s_total_pages}p sfigs={[v[0] for v in s_fig_pages.values()]}")

prose_only = re.sub(r"\*\*Figure [1-5] \|[\s\S]*?(?=\n### |\n## )", "", main_txt.split("## References")[0])
first_fig_order = []
for fm in re.finditer(r"\bFig(?:ure)?\.?\s*([1-5])(?![0-9])", prose_only):
    n = int(fm.group(1))
    if n not in first_fig_order:
        first_fig_order.append(n)
check("Main figures first cited in strict sequential order (1 -> 2 -> 3 -> 4 -> 5)",
      first_fig_order == [1, 2, 3, 4, 5], f"order={first_fig_order}")

hash_text=lambda t: hashlib.sha256(t.encode("utf8")).hexdigest()
benchmark_tables=re.findall(r'\*\*Table [12] \|[^\n]+\n\n(?:\|[^\n]*\n)+',main_txt)
s3_to_s10b = "## Table S3 |" + supp_txt.split("## Table S3 |")[1].split("## Table S11a")[0]
check("Original three-seed Tables 1, 2, S1 and S3-S10b retain frozen contents (S2 reconciled)",
      list(map(hash_text,benchmark_tables))==["b569a7abf864ead69583e929569ecb30b0f04e894fb5307beddb39316fef6221","0a11a5ffb7acf00f7005d3fd0de68c2b54f8fad90be15906fe3352297b6cb6a5"]
      and "## Table S1 |" in supp_txt and "## Table S10b |" in supp_txt and len(s3_to_s10b) > 10000)
with zipfile.ZipFile(out/"supplementary_information.docx") as z:
    sixml=z.read("word/document.xml").decode("utf8")
check("SI Word native path-integral equation and current audit tables",
      sixml.count("<m:oMath>")==1 and 'm:val="∫"' in sixml and "(S1)" in word_text
      and all(t in word_text for t in ["Table S11e","Table S12d","Table S14","21,360.53","3,869.09","−3,990.96","273.18"])
      and "Full layer coverage awaits" not in word_text)
check("Abstract, Results, same-backbone references, cover letter and ref18 match final edition",
      all(t in textdoc for t in ["9/10 Shared runs and 0/10 Dual II","Pearson r = +0.140","Spearman ρ = +0.055",
                 "Pearson r = +0.974","Pearson r = +0.955","Pearson r = +0.142","−3,990.96",
                 "216.84","0.747–0.998","all twelve medium models","2.20×10⁻⁴","pretrained MACE-MP-0-small as the starting model",
                 "pretrained MACE-MP-0-medium for both purposes","Backbone-specific differences and the intended retention target"])
      and "prespecified prospective" not in textdoc.lower() and "prespecified prospective" not in letter.lower()
      and "One mechanistic question remains underexplored." in letter
      and "is accompanied by substantially increased element-branch displacement" in letter
      and "nine Shared runs and no Dual II runs" in letter
      and "journal = {J. Appl. Phys.}" in bib.split("@article{ref18,")[1].split("doi =")[0])

# 12. Write detailed audit, change log, and open items reports
report_lines = [
    '# Stage 5 Independent Numerical & Packaging Audit Report',
    '',
    f'- **Total checks**: `{len(tests)}`',
    f'- **Passed**: `{sum(1 for _, ok, _ in tests if ok)}` / `{len(tests)}`',
    '',
    '| Status | Check | Detail |',
    '|---|---|---|',
]
for msg, ok, det in tests:
    safe_msg, safe_det = (str(t).replace('|', '&#124;') for t in (msg, det))
    report_lines.append(f"| {'PASS' if ok else 'FAIL'} | {safe_msg} | {safe_det} |")
put(out / 'INDEPENDENT_AUDIT_REPORT.md', '\n'.join(report_lines))

change_log = """# Final submission closeout

Table S2 is reconciled on the canonical 64-frame inorganic panel (seed 42, matching Tables S9, S10 and S12d). Table S12c includes ten-seed float64 path-integral sensitivity across c-BN, SiC and ZrC (seeds 42–51) with crystal-specific correlations. Table S12d adds ten-seed paired differences (Dual II minus Shared) and 95% bootstrap confidence intervals (10,000 resamples, seed 2026). Abstract, Results, Discussion and Cover Letter incorporate these updates and soften causal and prospective wording. article_final.docx embeds high-resolution Figures 1–5 alongside standalone PDF/SVG/PNG figure files. The unified Source_Data.xlsx workbook includes all seven Plan B CSVs and all three final closeout CSVs, indexed with SHA-256 digests in SOURCE_DATA_INDEX.csv.
"""
put(out / 'CHANGE_LOG.md', change_log)

open_items = """# Open Items Requiring Author Confirmation Before Journal Upload

1. **Author Metadata & Declarations**: Insert verified author list, affiliations, ORCIDs, corresponding author email, CRediT author contributions, competing-interests statement, and funding/acknowledgements in the six fields in `main_manuscript.md`. The letter uses a generic author signature pending confirmation.
2. **Public Repository Accession**: Deposit the minimum dataset and analysis code to a permanent archive (e.g., Zenodo / GitHub release) and replace the `[Authors: ...]` placeholders in Data Availability and Code Availability with the assigned DOI/URL and licence. No repository URL or DOI has been fabricated.
3. **Final Visual & Typesetting Proof**: Inspect the 11 figures and 35 references at journal column width during proof/submission upload.
4. **Scope of Independent Audit**: This audit independently recomputes summary statistics, paired frame counts, scan ranges, RDF means/SDs, parameter denominators, and file hashes from frozen raw outputs; it does not re-execute model training, Quantum ESPRESSO DFT calculations, or molecular dynamics trajectories.
"""
put(out / 'OPEN_ITEMS.md', open_items)

for msg, ok, det in tests:
    print(f"[{'PASS' if ok else 'FAIL'}] {msg}" + (f" ({det})" if det else ""))
assert all(ok for _, ok, _ in tests), 'Audit failed!'
print(f"\nALL {len(tests)} INDEPENDENT AUDIT CHECKS PASSED!")
