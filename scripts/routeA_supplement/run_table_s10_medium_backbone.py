"""
Route A — Table S10: Second MACE Foundation Backbone Replication (MACE-MP-0-medium).
- Backbone: MACE-MP-0-medium (default; supports --backbone large or --model_path <local.model>)
- Training set: 50-frame 3BPA (data/3bpa/train_fps_centroid_50.xyz, val: data/3bpa/val_10.xyz)
- Methods: ZeroShot (n=1), Masked_Tucker (λ_s=0, λ_e=0), Shared_anchor (λ_s=5e-4, λ_e=0), Dual_anchor_II (λ_s=5e-4, λ_e=2e-4)
- Seeds: 42, 43, 44 (n = 3)
- Zero new DFT: evaluates against existing 24 QE-PBE frames (BN, SiC, ZrC) + 3BPA 300 K + 8 disjoint crystals.
"""
import argparse
import copy
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.utils.parametrize as parametrize
from ase.io import read
from mace.calculators import MACECalculator, mace_mp
from mace.tools import AtomicNumberTable

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from eval_inorganic_retention import build_inorganic_testset
from train_lora_fair import (
    LoRAParametrization,
    TuckerLoRAParametrization,
    align_atomic_energy_offset,
    build_dataloader,
    evaluate_val_predictions,
    merge_and_verify_exact,
)

QE_FILES = {
    "BN":  ("experiments/oos_npj_v2/qe_dft/BN_qe_pbe_dft_8frames.xyz",  "N", "B"),
    "SiC": ("experiments/oos_npj_v2/qe_dft/SiC_qe_pbe_dft_8frames.xyz", "C", "Si"),
    "ZrC": ("experiments/oos_npj_v2/qe_dft/ZrC_qe_pbe_dft_8frames.xyz", "C", "Zr"),
}


def load_base_calculator(backbone="medium", model_path=None, device="cuda"):
    if model_path:
        return MACECalculator(model_paths=str(model_path), device=str(device), default_dtype="float32")
    return mace_mp(model=backbone, device=str(device), default_dtype="float32")


def infer_skip_tp_3d_shape(numel, num_elements, channels):
    """Infer e3nn skip_tp 3D shape (c_in, num_elements, c_out) for any MACE-MP backbone."""
    assert numel % num_elements == 0, f"skip_tp numel={numel} not divisible by num_elements={num_elements}"
    rem = numel // num_elements
    if rem % channels == 0:
        c_out = rem // channels
        return (channels, num_elements, c_out)
    side = int(round(np.sqrt(rem)))
    assert side * side == rem, f"Cannot factor skip_tp rem={rem} into 2D channel dims"
    return (side, num_elements, side)


def inject_tucker_backbone_agnostic(
    model, rank=16, tucker_ranks=(8, 32, 32), alpha=32.0, shared_alpha=32.0,
    elem_mask=None, device="cuda", dtype=torch.float32
):
    """Backbone-agnostic 3D masked Tucker injection supporting MACE-MP-0 small/medium/large."""
    for p in model.parameters():
        p.requires_grad = False

    num_elements = len(model.atomic_numbers)
    r_elem, r_c1, r_c2 = tucker_ranks

    # Auto-detect channel width from node_embedding
    channels = 128
    for n, p in model.named_parameters():
        if "node_embedding" in n and p.ndim == 1 and p.numel() % num_elements == 0:
            channels = p.numel() // num_elements
            break

    lora_pairs = []
    elem_3d_count = 0
    masked_count = 0
    shared_count = 0

    for name, module in list(model.named_modules()):
        if "readouts" in name or isinstance(module, nn.ParameterList):
            continue
        for attr_name, param in list(module.named_parameters(recurse=False)):
            if param.numel() < 1024:
                continue
            if param.ndim == 2 and min(param.shape) < rank:
                continue
            if param.ndim > 3:
                continue

            is_node_emb = ("node_embedding" in name and param.ndim == 1 and param.numel() == num_elements * channels)
            is_skip_tp = ("skip_tp" in name and param.ndim == 1 and param.numel() % num_elements == 0 and param.numel() >= num_elements * channels)
            is_sym_3d = (param.ndim == 3 and param.shape[0] == num_elements)
            is_elem_layer = (is_node_emb or is_skip_tp or is_sym_3d)

            if param.ndim == 1 and not is_elem_layer and (param.numel() % channels != 0):
                continue

            if is_sym_3d or is_skip_tp:
                if is_sym_3d:
                    tensor_shape_3d = tuple(param.shape)
                    elem_axis = 0
                    layer_ranks = (r_elem, r_c1, r_c2)
                else:
                    tensor_shape_3d = infer_skip_tp_3d_shape(param.numel(), num_elements, channels)
                    elem_axis = 1
                    layer_ranks = (r_c1, r_elem, r_c2)
                lora_p = TuckerLoRAParametrization(
                    param.shape, tensor_shape_3d, ranks=layer_ranks, elem_axis=elem_axis,
                    alpha=alpha, elem_mask=elem_mask, is_shared=False, device=device, dtype=dtype
                )
                elem_3d_count += 1
            else:
                rmask = elem_mask.clone() if (is_node_emb and elem_mask is not None) else None
                lora_p = LoRAParametrization(
                    param.shape, rank=rank, alpha=shared_alpha,
                    row_mask=rmask, is_shared=(not is_elem_layer), device=device, dtype=dtype
                )

            if elem_mask is not None and is_elem_layer:
                assert lora_p.elem_mask is not None, f"Element layer {name}.{attr_name} missing mask!"
            if lora_p.elem_mask is not None:
                masked_count += 1
            if lora_p.is_shared:
                shared_count += 1

            parametrize.register_parametrization(module, attr_name, lora_p)
            lora_pairs.append((f"{name}.{attr_name}", lora_p))

    for n, p in model.named_parameters():
        if "readouts" in n:
            p.requires_grad = True

    base_params = sum(p.numel() for p in model.parameters()) - sum(p.numel() for p in model.parameters() if p.requires_grad)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"[Backbone-agnostic Tucker] channels={channels} | elem3d={elem_3d_count}, masked={masked_count}, shared={shared_count} | "
        f"trainable={trainable:,} ({100.0 * trainable / max(base_params, 1):.2f}% of base)"
    )
    return lora_pairs, base_params, trainable


def train_tucker_backbone(
    backbone, model_path, train_file, val_file, save_path,
    shared_reg, elem_reg, seed=42, epochs=200, batch_size=4, lr=3e-3, device="cuda"
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    calc = load_base_calculator(backbone=backbone, model_path=model_path, device=device)
    model = calc.models[0].to(device).float()
    model_z = [int(z) for z in model.atomic_numbers]
    z_table = AtomicNumberTable(model_z)
    r_max = float(model.r_max)

    train_loader, active_z = build_dataloader(train_file, z_table, r_max, batch_size, shuffle=True)
    val_loader, _ = build_dataloader(val_file, z_table, r_max, batch_size, shuffle=False)

    elem_mask = torch.zeros((len(model_z), 1), device=device, dtype=torch.float32)
    for z in active_z:
        elem_mask[model_z.index(z), 0] = 1.0

    align_atomic_energy_offset(model, train_loader, device, active_z=active_z, model_z=model_z)
    lora_pairs, _, _ = inject_tucker_backbone_agnostic(model, elem_mask=elem_mask, device=device)

    elem_lora = [m for _, m in lora_pairs if not m.is_shared]
    shared_lora = [m for _, m in lora_pairs if m.is_shared]
    readout_anchors = [(p, p.detach().clone()) for n, p in model.named_parameters() if ("readouts" in n and p.requires_grad)]

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)

    best_val_f = float("inf")
    best_state = None
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            out = model(batch.to_dict(), training=True, compute_force=True)
            loss = 1.0 * torch.mean((out["energy"] - batch.energy) ** 2) + 100.0 * torch.mean((out["forces"] - batch.forces) ** 2)
            if shared_reg > 0.0:
                sh_l2 = torch.tensor(0.0, device=device)
                if shared_lora:
                    sh_l2 = sh_l2 + sum(m.delta_w_l2() for m in shared_lora)
                if readout_anchors:
                    sh_l2 = sh_l2 + sum(torch.sum((p - p0) ** 2) for p, p0 in readout_anchors)
                loss = loss + shared_reg * sh_l2
            if elem_reg > 0.0 and elem_lora:
                loss = loss + elem_reg * sum(m.delta_w_l2() for m in elem_lora)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=10.0)
            optimizer.step()
        scheduler.step()
        if epoch % 5 == 0 or epoch == 1 or epoch == epochs:
            _, val_f, _, _ = evaluate_val_predictions(model, val_loader, device)
            if val_f < best_val_f:
                best_val_f = val_f
                best_state = copy.deepcopy(model.state_dict())
            if epoch % 50 == 0 or epoch == 1 or epoch == epochs:
                print(f"  [{backbone} s={seed} λ_s={shared_reg:.0e} λ_e={elem_reg:.0e}] Ep {epoch:3d}/{epochs} | Val F={val_f:.2f} (best={best_val_f:.2f})")

    if best_state is not None:
        model.load_state_dict(best_state)
    merge_and_verify_exact(model, save_path, val_loader, device)
    print(f"  Saved {save_path} | elapsed={time.time() - t0:.1f}s")
    return save_path


def evaluate_calc_full(calc, f300_frames, inorg_frames, inorg_ref_f, qe_cache):
    diffs_300 = []
    for at in f300_frames:
        a = at.copy(); a.calc = calc
        diffs_300.append(np.abs(a.get_forces() - at.get_forces()).ravel() * 1000.0)
    f300_mae = float(np.mean(np.concatenate(diffs_300)))

    diffs_inorg = []
    for at, rf in zip(inorg_frames, inorg_ref_f):
        a = at.copy(); a.calc = calc
        diffs_inorg.append(np.abs(a.get_forces() - rf).ravel() * 1000.0)
    inorg8_drift = float(np.mean(np.concatenate(diffs_inorg)))

    pbe_summary = {"f300_meV_A": f300_mae, "inorg8_drift_meV_A": inorg8_drift}
    per_frame_rows = []
    for formula, (frames, act_sym, frz_sym) in qe_cache.items():
        all_d, act_d, frz_d = [], [], []
        for f_idx, at in enumerate(frames):
            a = at.copy(); a.calc = calc
            ae = np.abs(a.get_forces() - at.get_forces()) * 1000.0
            syms = np.array(at.get_chemical_symbols())
            all_d.append(ae.ravel())
            act_d.append(ae[syms == act_sym].ravel())
            frz_d.append(ae[syms == frz_sym].ravel())
            per_frame_rows.append({
                "formula": formula,
                "frame_idx": f_idx,
                "dft_mae_all": float(np.mean(ae)),
                "dft_mae_active": float(np.mean(ae[syms == act_sym])),
                "dft_mae_frozen": float(np.mean(ae[syms == frz_sym])),
            })
        pbe_summary[f"{formula}_pbe_all"] = float(np.mean(np.concatenate(all_d)))
        pbe_summary[f"{formula}_pbe_active"] = float(np.mean(np.concatenate(act_d)))
        pbe_summary[f"{formula}_pbe_frozen"] = float(np.mean(np.concatenate(frz_d)))
    return pbe_summary, per_frame_rows


def main():
    parser = argparse.ArgumentParser(description="Route A Table S10: MACE-MP-0-medium Backbone Replication")
    parser.add_argument("--backbone", default="medium", help="Official MACE-MP model tag: medium, large, etc.")
    parser.add_argument("--model_path", default=None, help="Optional local path to cached MACE foundation .model")
    parser.add_argument("--train_file", default="data/3bpa/train_fps_centroid_50.xyz")
    parser.add_argument("--val_file", default="data/3bpa/val_10.xyz")
    parser.add_argument("--test_300k", default="data/3bpa/test_300K.xyz")
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tag = Path(args.model_path).stem if args.model_path else f"mace_mp0_{args.backbone}"
    out_dir = Path("experiments/routeA_supplement/results")
    ckpt_dir = Path(f"models/routeA_s10_{tag}")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    f300_frames = read(args.test_300k, index=":")
    inorg_frames = build_inorganic_testset(n_per_crystal=8, seed=42)
    base_calc = load_base_calculator(args.backbone, args.model_path, device=device)
    inorg_ref_f = []
    for at in inorg_frames:
        a = at.copy(); a.calc = base_calc
        inorg_ref_f.append(a.get_forces())
    qe_cache = {k: (read(p, index=":"), act, frz) for k, (p, act, frz) in QE_FILES.items()}

    rows = []
    pf_all = []

    # 1. ZeroShot (n = 1 deterministic reference)
    zs_metrics, zs_pf = evaluate_calc_full(base_calc, f300_frames, inorg_frames, inorg_ref_f, qe_cache)
    rows.append({"backbone": tag, "method": "ZeroShot", "seed": 0, **zs_metrics})
    for r in zs_pf:
        pf_all.append({"backbone": tag, "method": "ZeroShot", "seed": 0, **r})
    print(
        f"[ZeroShot {tag}] 3BPA={zs_metrics['f300_meV_A']:.2f} | "
        f"BN={zs_metrics['BN_pbe_all']:.2f} | SiC={zs_metrics['SiC_pbe_all']:.2f} | ZrC={zs_metrics['ZrC_pbe_all']:.2f}"
    )

    # 2. Adapted Tucker variants (n = 3 seeds)
    specs = [
        ("Masked_Tucker", 0.0,  0.0),
        ("Shared_anchor", 5e-4, 0.0),
        ("Dual_anchor_II",5e-4, 2e-4),
    ]
    for method, sreg, ereg in specs:
        for seed in seeds:
            ckpt = ckpt_dir / f"{method}_n50_s{seed}.model"
            if not (args.resume and ckpt.exists()):
                train_tucker_backbone(
                    args.backbone, args.model_path, args.train_file, args.val_file, str(ckpt),
                    shared_reg=sreg, elem_reg=ereg, seed=seed, epochs=args.epochs, device=device,
                )
            else:
                print(f"[Resume skip] {ckpt}")
            calc = MACECalculator(model_paths=str(ckpt), device=device, default_dtype="float32")
            metrics, pf_rows = evaluate_calc_full(calc, f300_frames, inorg_frames, inorg_ref_f, qe_cache)
            rows.append({"backbone": tag, "method": method, "seed": seed, **metrics})
            for r in pf_rows:
                pf_all.append({"backbone": tag, "method": method, "seed": seed, **r})
            print(
                f"  [Eval {tag}] {method} s={seed}: 3BPA={metrics['f300_meV_A']:.2f} | Inorg8={metrics['inorg8_drift_meV_A']:.2f} | "
                f"BN={metrics['BN_pbe_all']:.2f} (B={metrics['BN_pbe_frozen']:.2f}) | "
                f"SiC={metrics['SiC_pbe_all']:.2f} (Si={metrics['SiC_pbe_frozen']:.2f}) | "
                f"ZrC={metrics['ZrC_pbe_all']:.2f} (Zr={metrics['ZrC_pbe_frozen']:.2f})"
            )

    raw_df = pd.DataFrame(rows)
    raw_df.to_csv(out_dir / "table_s10_raw.csv", index=False)

    pf_df = pd.DataFrame(pf_all)
    pf_paired = (
        pf_df.groupby(["backbone", "formula", "frame_idx", "method"])[["dft_mae_all", "dft_mae_active", "dft_mae_frozen"]]
        .mean()
        .reset_index()
    )
    pf_paired.to_csv(out_dir / "table_s10_per_frame_paired.csv", index=False)

    num_cols = [c for c in raw_df.columns if c not in ("backbone", "method", "seed")]
    summ_rows = []
    for method in ["ZeroShot", "Masked_Tucker", "Shared_anchor", "Dual_anchor_II"]:
        g = raw_df[raw_df["method"] == method]
        srow = {"backbone": tag, "method": method, "n_seeds": len(g)}
        for c in num_cols:
            srow[f"{c}_mean"] = float(g[c].mean())
            srow[f"{c}_std"] = float(g[c].std(ddof=1)) if len(g) > 1 else 0.0
        summ_rows.append(srow)
    pd.DataFrame(summ_rows).to_csv(out_dir / "table_s10_summary.csv", index=False)
    print(f"\n[DONE] Saved table_s10_raw.csv, table_s10_summary.csv, table_s10_per_frame_paired.csv in {out_dir}")


if __name__ == "__main__":
    main()
