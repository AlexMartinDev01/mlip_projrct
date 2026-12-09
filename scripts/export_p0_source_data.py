"""Prepare the consolidated workbook input and the public worksheet/source index."""
from pathlib import Path
import csv
import hashlib
import json
import re
import sys

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT/"figures/source_data"
RESULT = ROOT/"experiments/routeA_supplement/results"
sheets = {}
index = []


def add(name, rows, figure, source, tab=""):
    if name in sheets or len(name)>31:
        raise ValueError(name)
    sheets[name] = list(rows)
    index.append([name, figure, source.relative_to(ROOT).as_posix(), tab, len(sheets[name])-1,
                  hashlib.sha256(source.read_bytes()).hexdigest()])


def scalar(text):
    if not text:
        return None
    if re.fullmatch(r"[-+]?[0-9]+",text):
        return int(text)
    try:
        return float(text)
    except ValueError:
        return text


def add_csv(name, path, figure):
    with path.open(encoding="utf-8-sig",newline="") as f:
        add(name, ([scalar(x) for x in row] for row in csv.reader(f)), figure, path)


# Carry the underlying data used by the previous edition into the new panel order.
legacy = {"Fig1": "Fig 1", "Fig2":"Fig 2", "Fig3":"Fig 5 and Fig S6", "Fig4":"Fig 5",
          "Fig5":"Fig S6", "FigS1_to_S5":"Figs S1-S5", "FigS6_and_TablesS9_to_S13":"Figs 2-5 and Tables S9-S13a"}
for group,figure in legacy.items():
    path = SOURCE/(group+"_source_data.xlsx")
    book=load_workbook(path,read_only=True,data_only=True)
    for i,ws in enumerate(book):
        if ws.title=="Provenance":
            continue
        name=ws.title.replace("Fig3abc","Nested").replace("Fig3d","S6h").replace("Fig4ab","AcAc").replace("Fig4cd","LiPS").replace("Fig5ab","S6ab").replace("Fig5cd","S6cd").replace("FigS6_4Curves","F3_4Curves")
        add(name,ws.values,figure,path,ws.title)
    book.close()

for name,file,figure in [
    ("S11a_mask","p0_anomaly_mask_audit","S11a (archived)"),
    ("S11a_layers","native_mask_layer_coverage","S11a (layer-resolved repeat)"),
    ("S11d_FD","p0_float64_fd_force_check","S11d"),
    ("S12c_seeds","p0_multiseed_branch_interpolation","Fig 3 and S12c"),
    ("S12c_summary","p0_multiseed_branch_interpolation_summary","Fig 3 and S12c"),
    ("S13b_MD","p0_cbn_md_timestep_and_multiseed","Fig 4 and S13b"),
    ("DirectMask_and_Tucker","option2_weight_and_drift_raw","Figs 2e-f and 3"),
    ("LoRA_norms","option2b_2d_lora_norms_raw","Fig 3f"),
    ("Medium_mild","table_s10b_medium_mild_raw","Fig 5d"),
    ("Medium_base","option2_zeroshot_pbe_baselines","Fig 5d"),
    ("RTX_5060","table_s11b_efficiency","Fig 5e")]:
    if file in ("option2_weight_and_drift_raw","option2b_2d_lora_norms_raw"):
        # Checkpoint path fields can be absolute in archived CSVs. Publish the filename.
        path=RESULT/(file+".csv")
        with path.open(encoding="utf-8-sig") as f:
            reader=csv.DictReader(f)
            add(name,[list(reader.fieldnames)]+[[Path(v.replace(chr(92),"/")).name if k=="checkpoint" else scalar(v) for k,v in r.items()] for r in reader],figure,path)
    else:
        add_csv(name,RESULT/(file+".csv"),figure)
for i,path in enumerate(sorted((RESULT/"table_s13_md").glob("*.csv")),1):
    add_csv(f"Crystal_MD_{i:02d}",path,"Fig 4 and S13a")

for name, stem, site in [
    ("S11a_full_axes", "full_axis_mask_audit", "S11a"),
    ("S11a_live_merge", "10seed_merge_audit", "S11a"),
    ("S11e_symmetry", "e3_equivariance_audit", "S11e"),
    ("S12c_crystal_curves", "multicrystal_directional_sensitivity_curves", "Fig 3g-i and S12c"),
    ("S12c_path_integrals", "multicrystal_path_integral_summary", "S12c"),
    ("S12d_ten_seeds", "10seed_raw", "Fig 2g-i and S12d"),
    ("S12d_statistics", "10seed_summary", "S12d")]:
    add_csv(name, RESULT / ("planB_" + stem + ".csv"), site)

for name, fname, site in [
    ("S2_canonical", "final_reconciled_table_s2.csv", "S2"),
    ("S12c_10seed_sens", "final_10seed_directional_sensitivity.csv", "S12c"),
    ("S12d_paired_ci", "final_10seed_paired_ci.csv", "S12d")]:
    add_csv(name, RESULT / fname, site)

manifest_file = RESULT / "planB_reproducibility_manifest.json"
manifest = json.loads(manifest_file.read_text("utf8"))
records = [["Manifest field", "Member", "Value"]]
for key, value in manifest.items():
    if isinstance(value, dict):
        records.extend([key, subkey, val] for subkey, val in value.items())
    elif isinstance(value, list) and value:
        records.extend([key, i, val] for i, val in enumerate(value))
    else:
        records.append([key, None, "[]" if value == [] else value])
add("S14_manifest", records, "S14", manifest_file)
protocol = ROOT / "manuscript/supplementary_tables.md"
section = protocol.read_text("utf8").split("## Table S14 |")[1]
rows = [[cell.strip() for cell in line.strip("|").split("|")]
        for line in section.splitlines() if line.startswith("|") and not line.startswith("|---")]
add("S14_protocol", rows, "S14", protocol)

headers=["Worksheet","Figure or table","Project source","Original sheet","Data rows","Source SHA-256"]
out=ROOT/"submission_package_npj/SOURCE_DATA_INDEX.csv"
with out.open("w",newline="",encoding="utf8") as f:
    writer=csv.writer(f);writer.writerow(headers);writer.writerows(index)
target = Path(sys.argv[1])
if target.suffix.lower() == ".xlsx":
    from openpyxl import Workbook
    wb = Workbook(write_only=True)
    for sheet_name, sheet_rows in [("Index", [headers, *index]), *sheets.items()]:
        ws = wb.create_sheet(title=sheet_name)
        for row in sheet_rows:
            ws.append(list(row))
    target.parent.mkdir(parents=True, exist_ok=True)
    wb.save(target)
    print(f"Saved {target} ({len(sheets)+1} sheets)")
else:
    target.write_text(json.dumps({"Index":[headers,*index],**sheets},allow_nan=False,default=str),"utf8")

