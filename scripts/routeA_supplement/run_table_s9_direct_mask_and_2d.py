"""
Route A — Table S9: Non-Tucker Direct Element-Masked Fine-Tuning & Complete 2D LoRA Ablation.
- Backbone: MACE-MP-0-small
- Training set: 50-frame 3BPA (data/3bpa/train_fps_centroid_50.xyz, val: data/3bpa/val_10.xyz)
- Seeds: 42, 43, 44 (n = 3)
- Hyperparameters: AdamW (weight_decay=0), 200 epochs, bs=4, E:F=1:100, lr 3e-3 -> 1e-4 cosine
- Zero new DFT: evaluates on 3BPA 300 K, 8 disjoint crystals (vs MACE-MP-0-small), and existing 24 QE-PBE frames.
"""
import argparse
import copy
import csv
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from ase.io import read
from mace.calculators import MACECalculator, mace_mp
from mace.tools import AtomicNumberTable

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from eval_inorganic_retention import build_inorganic_testset
from train_lora_fair import (
    align_atomic_energy_offset,
    build_dataloader,
    evaluate_val_predictions,
    inject_lora_fair,
    merge_and_verify_exact,
)

QE_FILES = {
    "BN":  ("experiments/oos_npj_v2/qe_dft/BN_qe_pbe_dft_8frames.xyz",  "N", "B"),
    "SiC": ("experiments/oos_npj_v2/qe_dft/SiC_qe_pbe_dft_8frames.xyz", "C", "Si"),
    "ZrC": ("experiments/oos_npj_v2/qe_dft/ZrC_qe_pbe_dft_8frames.xyz", "C", "Zr"),
}


def build_direct_elem_mask(param, name, num_elements, elem_mask_1d, channels=128):
    """Build exact entry-wise binary mask (1=active species, 0=inactive) in native parameter shape."""
    is_node_emb = ("node_embedding" in name and param.ndim == 1 and param.numel() == num_elements * channels)
    is_skip_tp = ("skip_tp" in name and param.ndim == 1 and param.numel() == channels * num_elements * channels)
    is_sym_3d = (param.ndim == 3 and param.shape[0] == num_elements)

    if is_node_emb:
        # (num_elements, channels) flattened
        m = elem_mask_1d.view(num_elements, 1).expand(num_elements, channels).reshape(param.shape)
        return m, "node_emb"
    if is_sym_3d:
        # (num_elements, d1, d2)
        d0, d1, d2 = param.shape
        m = elem_mask_1d.view(d0, 1, 1).expand(d0, d1, d2).reshape(param.shape)
        return m, "sym_3d"
    if is_skip_tp:
        # e3nn native layout (channels, num_elements, channels) flattened
        m = elem_mask_1d.view(1, num_elements, 1).expand(channels, num_elements, channels).reshape(param.shape)
        return m, "skip_tp"
    return None, None


def train_direct_element_masked(
    train_file, val_file, save_path, shared_reg, elem_reg, seed=42,
    epochs=200, batch_size=4, lr=3e-3, device="cuda"
):
    """Non-Tucker direct element-masked fine-tuning: native shapes, zeroed inactive gradients & anchors."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    calc = mace_mp(model="small", device=str(device), default_dtype="float32")
    model = calc.models[0].to(device).float()
    model_z = [int(z) for z in model.atomic_numbers]
    num_elements = len(model_z)
    z_table = AtomicNumberTable(model_z)
    r_max = float(model.r_max)

    train_loader, active_z = build_dataloader(train_file, z_table, r_max, batch_size, shuffle=True)
    val_loader, _ = build_dataloader(val_file, z_table, r_max, batch_size, shuffle=False)

    elem_mask_1d = torch.zeros(num_elements, device=device, dtype=torch.float32)
    for z in active_z:
        elem_mask_1d[model_z.index(z)] = 1.0

    # Identical active-species E0 offset
    align_atomic_energy_offset(model, train_loader, device, active_z=active_z, model_z=model_z)

    # Identify exact same adapted layer set as train_lora_fair.py (no factorization)
    for p in model.parameters():
        p.requires_grad = False

    elem_entries = []    # (name, param, mask_tensor, w0)
    shared_entries = []  # (name, param, w0)

    # Detect channel width from node_embedding
    channels = 128
    for n, p in model.named_parameters():
        if "node_embedding" in n and p.ndim == 1 and p.numel() % num_elements == 0:
            channels = p.numel() // num_elements
            break

    for mod_name, module in model.named_modules():
        if isinstance(module, nn.ParameterList):
            continue
        for attr_name, param in module.named_parameters(recurse=False):
            full_name = f"{mod_name}.{attr_name}" if mod_name else attr_name
            if "readouts" in full_name:
                param.requires_grad = True
                shared_entries.append((full_name, param, param.detach().clone()))
                continue
            if param.numel() < 1024:
                continue
            if param.ndim == 2 and min(param.shape) < 16:
                continue
            if param.ndim == 1 and param.numel() % channels != 0:
                continue
            if param.ndim > 3:
                continue

            mask_t, kind = build_direct_elem_mask(param, mod_name, num_elements, elem_mask_1d, channels=channels)
            param.requires_grad = True
            if mask_t is not None:
                elem_entries.append((full_name, param, mask_t.to(device=device, dtype=param.dtype), param.detach().clone()))
            else:
                shared_entries.append((full_name, param, param.detach().clone()))

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_trainable_tensors = sum(p.numel() for p in trainable_params)
    n_effective_active = (
        sum(int(m.sum().item()) for _, _, m, _ in elem_entries)
        + sum(p.numel() for _, p, _ in shared_entries)
    )
    print(
        f"[DirectMask] s={seed} | λ_s={shared_reg:.1e}, λ_e={elem_reg:.1e} | "
        f"elem_layers={len(elem_entries)}, shared+readout={len(shared_entries)} | "
        f"trainable_numel={n_trainable_tensors:,} (effective_active={n_effective_active:,})"
    )

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)

    best_val_f = float("inf")
    best_epoch = 0
    best_state = None
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()

            out = model(batch.to_dict(), training=True, compute_force=True)
            loss_e = torch.mean((out["energy"] - batch.energy) ** 2)
            loss_f = torch.mean((out["forces"] - batch.forces) ** 2)
            loss = 1.0 * loss_e + 100.0 * loss_f

            if shared_reg > 0.0 and shared_entries:
                sh_l2 = sum(torch.sum((p - w0) ** 2) for _, p, w0 in shared_entries)
                loss = loss + shared_reg * sh_l2
            if elem_reg > 0.0 and elem_entries:
                el_l2 = sum(torch.sum(((p - w0) * m) ** 2) for _, p, m, w0 in elem_entries)
                loss = loss + elem_reg * el_l2

            loss.backward()
            # Strictly zero out inactive element slice gradients every step
            with torch.no_grad():
                for _, p, m, _ in elem_entries:
                    if p.grad is not None:
                        p.grad.mul_(m)
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=10.0)
            optimizer.step()
            # Guard against any AdamW numerical drift on inactive entries
            with torch.no_grad():
                for _, p, m, w0 in elem_entries:
                    p.data.copy_(torch.where(m > 0.5, p.data, w0))

        scheduler.step()
        if epoch % 5 == 0 or epoch == 1 or epoch == epochs:
            _, val_f, _, _ = evaluate_val_predictions(model, val_loader, device)
            if val_f < best_val_f:
                best_val_f = val_f
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
            if epoch % 50 == 0 or epoch == 1 or epoch == epochs:
                print(f"  Epoch {epoch:3d}/{epochs} | Val F={val_f:.2f} meV/Å (best={best_val_f:.2f} @ ep {best_epoch})")

    elapsed = time.time() - t0
    if best_state is not None:
        model.load_state_dict(best_state)

    # Verify exact zero inactive displacement before saving
    max_inactive = 0.0
    with torch.no_grad():
        for _, p, m, w0 in elem_entries:
            diff_inact = float(torch.max(torch.abs((p.data - w0) * (1.0 - m))).item())
            max_inactive = max(max_inactive, diff_inact)
    assert max_inactive == 0.0, f"Inactive slice drift detected: {max_inactive}"

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(model, save_path)
    print(f"  Saved {save_path} | elapsed={elapsed:.1f}s | max|ΔW_inactive|={max_inactive:.1e}")
    return save_path


def train_2d_masked_lora(
    train_file, val_file, save_path, shared_reg, elem_reg, seed=42,
    epochs=200, batch_size=4, lr=3e-3, device="cuda"
):
    """Train Masked 2D LoRA (elem_rank=2, shared rank=16) using exact train_lora_fair protocol."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    calc = mace_mp(model="small", device=str(device), default_dtype="float32")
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
    lora_pairs, _, _, _, _ = inject_lora_fair(
        model, mode="2d_masked", rank=16, elem_rank=2, alpha=32.0, shared_alpha=32.0,
        elem_mask=elem_mask, freeze_shared=False, device=device,
    )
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
                print(f"  [2D-LoRA s={seed}] Epoch {epoch:3d}/{epochs} | Val F={val_f:.2f} (best={best_val_f:.2f})")

    if best_state is not None:
        model.load_state_dict(best_state)
    merge_and_verify_exact(model, save_path, val_loader, device)
    print(f"  Saved {save_path} | elapsed={time.time() - t0:.1f}s")
    return save_path


def evaluate_checkpoint(model_path, f300_frames, inorg_frames, inorg_ref_f, qe_cache, device="cuda"):
    calc = MACECalculator(model_paths=str(model_path), device=str(device), default_dtype="float32")

    # 1. 3BPA 300 K force MAE (meV/Å)
    diffs_300 = []
    for at in f300_frames:
        a = at.copy()
        a.calc = calc
        f_pred = a.get_forces()
        f_ref = at.get_forces()
        diffs_300.append(np.abs(f_pred - f_ref).ravel() * 1000.0)
    f300_mae = float(np.mean(np.concatenate(diffs_300)))

    # 2. Disjoint 8-crystal drift vs MACE-MP-0-small (meV/Å)
    diffs_inorg = []
    for at, rf in zip(inorg_frames, inorg_ref_f):
        a = at.copy()
        a.calc = calc
        diffs_inorg.append(np.abs(a.get_forces() - rf).ravel() * 1000.0)
    inorg8_drift = float(np.mean(np.concatenate(diffs_inorg)))

    # 3. 24-frame QE-PBE force MAE (all, active, frozen)
    res = {"f300_meV_A": f300_mae, "inorg8_drift_meV_A": inorg8_drift}
    for formula, (frames, act_sym, frz_sym) in qe_cache.items():
        all_d, act_d, frz_d = [], [], []
        for at in frames:
            a = at.copy()
            a.calc = calc
            f_pred = a.get_forces()
            f_ref = at.get_forces()
            syms = np.array(at.get_chemical_symbols())
            ae = np.abs(f_pred - f_ref) * 1000.0
            all_d.append(ae.ravel())
            act_d.append(ae[syms == act_sym].ravel())
            frz_d.append(ae[syms == frz_sym].ravel())
        res[f"{formula}_pbe_all"] = float(np.mean(np.concatenate(all_d)))
        res[f"{formula}_pbe_active"] = float(np.mean(np.concatenate(act_d)))
        res[f"{formula}_pbe_frozen"] = float(np.mean(np.concatenate(frz_d)))
    return res


def main():
    parser = argparse.ArgumentParser(description="Route A Table S9: Direct Element-Masked FT & Complete 2D LoRA")
    parser.add_argument("--train_file", default="data/3bpa/train_fps_centroid_50.xyz")
    parser.add_argument("--val_file", default="data/3bpa/val_10.xyz")
    parser.add_argument("--test_300k", default="data/3bpa/test_300K.xyz")
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--resume", action="store_true", help="Skip training if checkpoint already exists")
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path("experiments/routeA_supplement/results")
    ckpt_dir = Path("models/routeA_s9")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Preload evaluation sets once
    print("Loading evaluation sets (3BPA 300 K, 8 disjoint crystals, 24 QE-PBE frames)...")
    f300_frames = read(args.test_300k, index=":")
    inorg_frames = build_inorganic_testset(n_per_crystal=8, seed=42)
    base_calc = mace_mp(model="small", device=device, default_dtype="float32")
    inorg_ref_f = []
    for at in inorg_frames:
        a = at.copy()
        a.calc = base_calc
        inorg_ref_f.append(a.get_forces())
    qe_cache = {k: (read(p, index=":"), act, frz) for k, (p, act, frz) in QE_FILES.items()}

    # Methods to run/evaluate for Table S9
    specs = [
        ("DirectMask_Unanchored",   "direct", 0.0,  0.0,  None),
        ("DirectMask_SharedAnchor", "direct", 5e-4, 0.0,  None),
        ("DirectMask_DualAnchor_II","direct", 5e-4, 2e-4, None),
        ("Masked2D_LoRA_Unanchored","2d",     0.0,  0.0,  "models/p5_fair_ablation/Masked2D_r2_SReg0_n50_s{seed}.model"),
        ("Masked2D_LoRA_Shared",    "2d",     5e-4, 0.0,  "models/p5_fair_ablation/Masked2D_r2_SReg5e4_n50_s{seed}.model"),
        ("Masked2D_LoRA_Dual_II",   "2d",     5e-4, 2e-4, None),
    ]

    rows = []
    for method, kind, sreg, ereg, existing_pat in specs:
        for seed in seeds:
            existing = Path(existing_pat.format(seed=seed)) if existing_pat else None
            if existing is not None and existing.exists():
                ckpt_path = existing
                print(f"[Reuse existing] {method} s={seed} -> {ckpt_path}")
            else:
                ckpt_path = ckpt_dir / f"{method}_n50_s{seed}.model"
                if not (args.resume and ckpt_path.exists()):
                    if kind == "direct":
                        train_direct_element_masked(
                            args.train_file, args.val_file, str(ckpt_path),
                            shared_reg=sreg, elem_reg=ereg, seed=seed,
                            epochs=args.epochs, device=device,
                        )
                    else:
                        train_2d_masked_lora(
                            args.train_file, args.val_file, str(ckpt_path),
                            shared_reg=sreg, elem_reg=ereg, seed=seed,
                            epochs=args.epochs, device=device,
                        )
                else:
                    print(f"[Resume skip] {ckpt_path}")

            metrics = evaluate_checkpoint(ckpt_path, f300_frames, inorg_frames, inorg_ref_f, qe_cache, device=device)
            row = {"method": method, "seed": seed, "ckpt": str(ckpt_path.as_posix()), **metrics}
            rows.append(row)
            print(
                f"  [Eval] {method} s={seed}: 3BPA={metrics['f300_meV_A']:.2f} | "
                f"Inorg8={metrics['inorg8_drift_meV_A']:.2f} | "
                f"BN={metrics['BN_pbe_all']:.2f} (B={metrics['BN_pbe_frozen']:.2f}) | "
                f"SiC={metrics['SiC_pbe_all']:.2f} (Si={metrics['SiC_pbe_frozen']:.2f}) | "
                f"ZrC={metrics['ZrC_pbe_all']:.2f} (Zr={metrics['ZrC_pbe_frozen']:.2f})"
            )

    raw_df = pd.DataFrame(rows)
    raw_csv = out_dir / "table_s9_raw.csv"
    raw_df.to_csv(raw_csv, index=False)

    num_cols = [c for c in raw_df.columns if c not in ("method", "seed", "ckpt")]
    summ_rows = []
    for method, _, _, _, _ in specs:
        g = raw_df[raw_df["method"] == method]
        srow = {"method": method, "n_seeds": len(g)}
        for c in num_cols:
            srow[f"{c}_mean"] = float(g[c].mean())
            srow[f"{c}_std"] = float(g[c].std(ddof=1)) if len(g) > 1 else 0.0
        summ_rows.append(srow)
    summ_df = pd.DataFrame(summ_rows)
    summ_csv = out_dir / "table_s9_summary.csv"
    summ_df.to_csv(summ_csv, index=False)
    print(f"\n[DONE] Saved {raw_csv} and {summ_csv}")


if __name__ == "__main__":
    main()
