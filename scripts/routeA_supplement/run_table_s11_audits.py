"""
Route A — Table S11: Code, Numerical, Efficiency, and 24-Frame DFT Geometry Audits.
- Audit A: Merge equivalence max|F_merged - F_unmerged| & zero-mask proof max|ΔW_inactive|
- Audit B: Single-GPU efficiency benchmark across 6 methods (params, peak VRAM GB, s/epoch, total min, ms/frame)
- Audit C: 24-frame QE-PBE geometry & force health check (RMS displacement, d_min, true PBE force mean/max)
"""
import argparse
import gc
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.utils.parametrize as parametrize
from ase.build import bulk
from ase.io import read
from mace.calculators import MACECalculator, mace_mp
from mace.data import AtomicData, config_from_atoms
from mace.data.utils import KeySpecification
from mace.tools import AtomicNumberTable
from mace.tools.torch_geometric import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from train_lora_fair import (
    align_atomic_energy_offset,
    build_dataloader,
    inject_lora_fair,
)
from experiments.routeA_supplement.run_table_s9_direct_mask_and_2d import build_direct_elem_mask

QE_SPECS = {
    "BN":  ("experiments/oos_npj_v2/qe_dft/BN_qe_pbe_dft_8frames.xyz",  "zincblende", 3.615),
    "SiC": ("experiments/oos_npj_v2/qe_dft/SiC_qe_pbe_dft_8frames.xyz", "zincblende", 4.360),
    "ZrC": ("experiments/oos_npj_v2/qe_dft/ZrC_qe_pbe_dft_8frames.xyz", "rocksalt",   4.698),
}


def sync_cuda():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def eval_forces_energies_loader(model, loader, device):
    model.eval()
    es, fs = [], []
    for batch in loader:
        batch = batch.to(device)
        out = model(batch.to_dict(), training=False, compute_force=True)
        es.append(out["energy"].detach().cpu().numpy())
        fs.append(out["forces"].detach().cpu().numpy())
    return np.concatenate(es), np.concatenate(fs)


def build_eval_loader(frames, z_table, r_max, batch_size=4):
    key_spec = KeySpecification(info_keys={"energy": "REF_energy"}, arrays_keys={"forces": "REF_forces"})
    data_list = []
    for at in frames:
        a = at.copy()
        a.info["REF_energy"] = float(at.get_potential_energy()) if at.calc is not None else 0.0
        a.arrays["REF_forces"] = np.array(at.get_forces(), dtype=np.float64) if at.calc is not None else np.zeros((len(a), 3))
        cfg = config_from_atoms(a, key_specification=key_spec)
        data_list.append(AtomicData.from_config(cfg, z_table=z_table, cutoff=r_max))
    return DataLoader(data_list, batch_size=batch_size, shuffle=False)


def measure_max_inactive_delta(model, base_state, active_z, model_z):
    """Compare all 85 inactive species slices against pretrained W_0 across node_embedding, sym_3d, skip_tp."""
    num_elements = len(model_z)
    active_idx = {model_z.index(z) for z in active_z}
    inact_mask_1d = torch.tensor([0.0 if i in active_idx else 1.0 for i in range(num_elements)], dtype=torch.float32)

    channels = 128
    for n, p in model.named_parameters():
        if "node_embedding" in n and p.ndim == 1 and p.numel() % num_elements == 0:
            channels = p.numel() // num_elements
            break

    max_delta = 0.0
    checked_layers = 0
    for name, p in model.named_parameters():
        if name not in base_state:
            continue
        w0 = base_state[name].cpu().float()
        w1 = p.detach().cpu().float()
        is_node = ("node_embedding" in name and w1.ndim == 1 and w1.numel() == num_elements * channels)
        is_skip = ("skip_tp" in name and w1.ndim == 1 and w1.numel() == channels * num_elements * channels)
        is_sym = (w1.ndim == 3 and w1.shape[0] == num_elements)
        if not (is_node or is_skip or is_sym):
            continue
        if is_node:
            m = inact_mask_1d.view(num_elements, 1).expand(num_elements, channels).reshape(w1.shape)
        elif is_sym:
            m = inact_mask_1d.view(num_elements, 1, 1).expand(w1.shape)
        else:
            m = inact_mask_1d.view(1, num_elements, 1).expand(channels, num_elements, channels).reshape(w1.shape)
        d = float(torch.max(torch.abs((w1 - w0) * m)).item())
        max_delta = max(max_delta, d)
        checked_layers += 1
    return max_delta, checked_layers


def run_audit_a(train_file, val_file, device="cuda"):
    """Audit A: Merge equivalence max|F_merged - F_unmerged| and max|ΔW_inactive|."""
    print("\n=== Running Audit A: Merge Equivalence & Zero-Mask Proof ===")
    base_calc = mace_mp(model="small", device=device, default_dtype="float32")
    base_model = base_calc.models[0].to(device).float()
    base_state = {k: v.detach().cpu().clone() for k, v in base_model.named_parameters()}
    model_z = [int(z) for z in base_model.atomic_numbers]
    z_table = AtomicNumberTable(model_z)
    r_max = float(base_model.r_max)

    train_loader, active_z = build_dataloader(train_file, z_table, r_max, batch_size=4, shuffle=True)
    eval_frames = list(read(val_file, index=":"))
    for p, _, _ in QE_SPECS.values():
        eval_frames.extend(read(p, index=":"))
    eval_loader = build_eval_loader(eval_frames, z_table, r_max, batch_size=4)

    rows = []
    for label, mode in [
        ("Dual_anchor_II_Tucker3D", "3d_tucker"),
        ("Dual_anchored_2D_LoRA",   "2d_masked"),
        ("Direct_element_masked_FT","direct"),
    ]:
        torch.manual_seed(42)
        calc = mace_mp(model="small", device=device, default_dtype="float32")
        model = calc.models[0].to(device).float()
        elem_mask = torch.zeros((len(model_z), 1), device=device, dtype=torch.float32)
        for z in active_z:
            elem_mask[model_z.index(z), 0] = 1.0
        align_atomic_energy_offset(model, train_loader, device, active_z=active_z, model_z=model_z)

        if mode in ("3d_tucker", "2d_masked"):
            inject_lora_fair(model, mode=mode, rank=16, elem_rank=2, tucker_ranks=(8, 32, 32),
                             alpha=32.0, shared_alpha=32.0, elem_mask=elem_mask, device=device)
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-3, weight_decay=0.0)
            model.train()
            for _ in range(10):  # 10 epochs gives non-trivial learned adapter weights
                for batch in train_loader:
                    batch = batch.to(device)
                    opt.zero_grad()
                    out = model(batch.to_dict(), training=True, compute_force=True)
                    loss = torch.mean((out["energy"] - batch.energy) ** 2) + 100.0 * torch.mean((out["forces"] - batch.forces) ** 2)
                    loss.backward()
                    opt.step()

            pre_e, pre_f = eval_forces_energies_loader(model, eval_loader, device)
            with torch.no_grad():
                for _, module in list(model.named_modules()):
                    if hasattr(module, "parametrizations"):
                        for attr in list(module.parametrizations.keys()):
                            mw = getattr(module, attr).detach().clone()
                            parametrize.remove_parametrizations(module, attr, leave_parametrized=False)
                            setattr(module, attr, nn.Parameter(mw))
            post_e, post_f = eval_forces_energies_loader(model, eval_loader, device)
            max_de = float(np.max(np.abs(post_e - pre_e)) * 1000.0)
            max_df = float(np.max(np.abs(post_f - pre_f)) * 1000.0)
        else:
            # Direct element-masked FT: already native weights (no merge step needed)
            for p in model.parameters():
                p.requires_grad = False
            elem_entries = []
            elem_mask_1d = elem_mask.squeeze(-1)
            for mod_name, module in model.named_modules():
                if isinstance(module, nn.ParameterList):
                    continue
                for attr_name, param in module.named_parameters(recurse=False):
                    full_name = f"{mod_name}.{attr_name}" if mod_name else attr_name
                    if "readouts" in full_name:
                        param.requires_grad = True
                        continue
                    if param.numel() < 1024 or (param.ndim == 2 and min(param.shape) < 16) or (param.ndim == 1 and param.numel() % 128 != 0) or param.ndim > 3:
                        continue
                    m_t, _ = build_direct_elem_mask(param, mod_name, len(model_z), elem_mask_1d, channels=128)
                    param.requires_grad = True
                    if m_t is not None:
                        elem_entries.append((param, m_t.to(device=device, dtype=param.dtype), param.detach().clone()))
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-3, weight_decay=0.0)
            model.train()
            for _ in range(10):
                for batch in train_loader:
                    batch = batch.to(device)
                    opt.zero_grad()
                    out = model(batch.to_dict(), training=True, compute_force=True)
                    loss = torch.mean((out["energy"] - batch.energy) ** 2) + 100.0 * torch.mean((out["forces"] - batch.forces) ** 2)
                    loss.backward()
                    with torch.no_grad():
                        for p, m_t, _ in elem_entries:
                            if p.grad is not None:
                                p.grad.mul_(m_t)
                    opt.step()
                    with torch.no_grad():
                        for p, m_t, w0 in elem_entries:
                            p.data.copy_(torch.where(m_t > 0.5, p.data, w0))
            max_de, max_df = 0.0, 0.0

        max_inact, n_chk = measure_max_inactive_delta(model, base_state, active_z, model_z)
        rows.append({
            "method": label,
            "n_eval_frames": len(eval_frames),
            "max_abs_dE_merge_meV": max_de,
            "max_abs_dF_merge_meV_A": max_df,
            "checked_elem_layers": n_chk,
            "max_abs_dW_inactive": max_inact,
        })
        print(f"  {label:28s} | max|ΔE|={max_de:.3e} meV | max|ΔF|={max_df:.3e} meV/Å | max|ΔW_inactive|={max_inact:.3e} ({n_chk} layers)")
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return pd.DataFrame(rows)


def build_proxy_ewc_frames():
    """48 proxy crystal configurations: 6 crystals x 8 rattled frames {Fe, Ni, Ag, W, KCl, Mg}."""
    rng = np.random.default_rng(123)
    protos = [
        bulk("Fe",  "bcc",      a=2.87).repeat((2, 2, 2)),
        bulk("Ni",  "fcc",      a=3.52).repeat((2, 2, 2)),
        bulk("Ag",  "fcc",      a=4.09).repeat((2, 2, 2)),
        bulk("W",   "bcc",      a=3.16).repeat((2, 2, 2)),
        bulk("KCl", "rocksalt", a=6.29).repeat((2, 2, 2)),
        bulk("Mg",  "hcp",      a=3.21, c=5.21).repeat((2, 2, 2)),
    ]
    frames = []
    for p in protos:
        for _ in range(8):
            a = p.copy()
            a.rattle(stdev=0.05, seed=int(rng.integers(0, 100000)))
            frames.append(a)
    return frames


def measure_inference_ms(model, sample_batch, device, n_warmup=20, n_timed=100):
    model.eval()
    sample_batch = sample_batch.to(device)
    for _ in range(n_warmup):
        _ = model(sample_batch.to_dict(), training=False, compute_force=True)
    sync_cuda()
    t0 = time.perf_counter()
    for _ in range(n_timed):
        _ = model(sample_batch.to_dict(), training=False, compute_force=True)
    sync_cuda()
    return (time.perf_counter() - t0) * 1000.0 / n_timed


def run_audit_b(train_file, device="cuda", warmup_epochs=2, timed_epochs=10, total_epochs=200):
    """Audit B: Single-GPU efficiency benchmark across 6 methods."""
    print(f"\n=== Running Audit B: Single-GPU Efficiency ({warmup_epochs} warmup + {timed_epochs} timed epochs -> {total_epochs} ep projection) ===")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"  Device: {gpu_name}")

    base_calc = mace_mp(model="small", device=device, default_dtype="float32")
    base_model = base_calc.models[0].to(device).float()
    base_param_count = sum(p.numel() for p in base_model.parameters())
    model_z = [int(z) for z in base_model.atomic_numbers]
    z_table = AtomicNumberTable(model_z)
    r_max = float(base_model.r_max)
    del base_model, base_calc
    gc.collect()

    train_loader, active_z = build_dataloader(train_file, z_table, r_max, batch_size=4, shuffle=True)
    # Single-frame inference batches (1 frame 3BPA 27 atoms; 1 frame c-BN 8 atoms)
    b_3bpa = next(iter(build_eval_loader([read(train_file, index=0)], z_table, r_max, batch_size=1)))
    b_bn = next(iter(build_eval_loader([read(QE_SPECS["BN"][0], index=0)], z_table, r_max, batch_size=1)))

    methods = [
        ("Masked_Tucker",            "tucker", 0.0,  0.0),
        ("Dual_anchor_II",           "tucker", 5e-4, 2e-4),
        ("Anchored_2D_LoRA",         "2d",     5e-4, 0.0),
        ("Direct_element_masked_FT", "direct", 5e-4, 2e-4),
        ("Full_FT",                  "full",   0.0,  0.0),
        ("Proxy_calibrated_DiagEWC", "ewc",    5e-2, 0.0),
    ]

    rows = []
    for label, kind, sreg, ereg in methods:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        torch.manual_seed(42)
        calc = mace_mp(model="small", device=device, default_dtype="float32")
        model = calc.models[0].to(device).float()
        elem_mask = torch.zeros((len(model_z), 1), device=device, dtype=torch.float32)
        for z in active_z:
            elem_mask[model_z.index(z), 0] = 1.0

        elem_lora, shared_lora, readout_anchors, elem_entries, shared_entries = [], [], [], [], []
        fisher_dict, w0_dict = {}, {}
        calib_sec = 0.0

        if kind in ("tucker", "2d"):
            m_mode = "3d_tucker" if kind == "tucker" else "2d_masked"
            lora_pairs, _, _, _, _ = inject_lora_fair(
                model, mode=m_mode, rank=16, elem_rank=2, tucker_ranks=(8, 32, 32),
                alpha=32.0, shared_alpha=32.0, elem_mask=elem_mask, device=device,
            )
            elem_lora = [m for _, m in lora_pairs if not m.is_shared]
            shared_lora = [m for _, m in lora_pairs if m.is_shared]
            readout_anchors = [(p, p.detach().clone()) for n, p in model.named_parameters() if ("readouts" in n and p.requires_grad)]
        elif kind == "direct":
            for p in model.parameters():
                p.requires_grad = False
            elem_mask_1d = elem_mask.squeeze(-1)
            for mod_name, module in model.named_modules():
                if isinstance(module, nn.ParameterList):
                    continue
                for attr_name, param in module.named_parameters(recurse=False):
                    full_name = f"{mod_name}.{attr_name}" if mod_name else attr_name
                    if "readouts" in full_name:
                        param.requires_grad = True
                        shared_entries.append((param, param.detach().clone()))
                        continue
                    if param.numel() < 1024 or (param.ndim == 2 and min(param.shape) < 16) or (param.ndim == 1 and param.numel() % 128 != 0) or param.ndim > 3:
                        continue
                    m_t, _ = build_direct_elem_mask(param, mod_name, len(model_z), elem_mask_1d, channels=128)
                    param.requires_grad = True
                    if m_t is not None:
                        elem_entries.append((param, m_t.to(device=device, dtype=param.dtype), param.detach().clone()))
                    else:
                        shared_entries.append((param, param.detach().clone()))
        elif kind == "full":
            for p in model.parameters():
                p.requires_grad = True
        elif kind == "ewc":
            for p in model.parameters():
                p.requires_grad = True
            # Time exact proxy Fisher calibration (48 configs, 4 random probes each)
            proxy_loader = build_eval_loader(build_proxy_ewc_frames(), z_table, r_max, batch_size=4)
            sync_cuda()
            tc0 = time.perf_counter()
            model.eval()
            for n, p in model.named_parameters():
                fisher_dict[n] = torch.zeros_like(p)
                w0_dict[n] = p.detach().clone()
            for batch in proxy_loader:
                batch = batch.to(device)
                for _ in range(4):
                    model.zero_grad()
                    out = model(batch.to_dict(), training=True, compute_force=True)
                    f = out["forces"]
                    probe = torch.randn_like(f)
                    scalar = torch.sum(f * probe) / np.sqrt(f.numel())
                    scalar.backward()
                    with torch.no_grad():
                        for n, p in model.named_parameters():
                            if p.grad is not None:
                                fisher_dict[n] += p.grad.detach() ** 2
            for n in fisher_dict:
                fisher_dict[n] /= (len(proxy_loader) * 4.0)
            sync_cuda()
            calib_sec = time.perf_counter() - tc0

        trainable = [p for p in model.parameters() if p.requires_grad]
        trainable_count = sum(p.numel() for p in trainable)
        opt = torch.optim.AdamW(trainable, lr=3e-3, weight_decay=0.0)

        ep_times = []
        for ep in range(warmup_epochs + timed_epochs):
            sync_cuda()
            te0 = time.perf_counter()
            model.train()
            for batch in train_loader:
                batch = batch.to(device)
                opt.zero_grad()
                out = model(batch.to_dict(), training=True, compute_force=True)
                loss = torch.mean((out["energy"] - batch.energy) ** 2) + 100.0 * torch.mean((out["forces"] - batch.forces) ** 2)
                if kind in ("tucker", "2d"):
                    if sreg > 0.0:
                        sh_l2 = torch.tensor(0.0, device=device)
                        if shared_lora:
                            sh_l2 = sh_l2 + sum(m.delta_w_l2() for m in shared_lora)
                        if readout_anchors:
                            sh_l2 = sh_l2 + sum(torch.sum((p - p0) ** 2) for p, p0 in readout_anchors)
                        loss = loss + sreg * sh_l2
                    if ereg > 0.0 and elem_lora:
                        loss = loss + ereg * sum(m.delta_w_l2() for m in elem_lora)
                elif kind == "direct":
                    if sreg > 0.0 and shared_entries:
                        loss = loss + sreg * sum(torch.sum((p - w0) ** 2) for p, w0 in shared_entries)
                    if ereg > 0.0 and elem_entries:
                        loss = loss + ereg * sum(torch.sum(((p - w0) * m_t) ** 2) for p, m_t, w0 in elem_entries)
                elif kind == "ewc":
                    ewc_pen = sum(torch.sum(fisher_dict[n] * (p - w0_dict[n]) ** 2) for n, p in model.named_parameters())
                    loss = loss + sreg * ewc_pen

                loss.backward()
                if kind == "direct":
                    with torch.no_grad():
                        for p, m_t, _ in elem_entries:
                            if p.grad is not None:
                                p.grad.mul_(m_t)
                torch.nn.utils.clip_grad_norm_(trainable, max_norm=10.0)
                opt.step()
                if kind == "direct":
                    with torch.no_grad():
                        for p, m_t, w0 in elem_entries:
                            p.data.copy_(torch.where(m_t > 0.5, p.data, w0))
            sync_cuda()
            dt = time.perf_counter() - te0
            if ep >= warmup_epochs:
                ep_times.append(dt)

        peak_vram_gb = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if torch.cuda.is_available() else 0.0
        sec_per_ep = float(np.mean(ep_times))
        total_min = (calib_sec + sec_per_ep * total_epochs) / 60.0

        # Merge adapters before inference timing
        with torch.no_grad():
            for _, module in list(model.named_modules()):
                if hasattr(module, "parametrizations"):
                    for attr in list(module.parametrizations.keys()):
                        mw = getattr(module, attr).detach().clone()
                        parametrize.remove_parametrizations(module, attr, leave_parametrized=False)
                        setattr(module, attr, nn.Parameter(mw))
        inf_3bpa_ms = measure_inference_ms(model, b_3bpa, device)
        inf_bn_ms = measure_inference_ms(model, b_bn, device)

        rows.append({
            "gpu": gpu_name,
            "method": label,
            "trainable_params": trainable_count,
            "pct_of_base": round(100.0 * trainable_count / base_param_count, 2),
            "peak_vram_GB": round(peak_vram_gb, 3),
            "proxy_calib_sec": round(calib_sec, 2),
            "sec_per_epoch": round(sec_per_ep, 3),
            "total_200ep_min": round(total_min, 2),
            "infer_3bpa_ms_per_frame": round(inf_3bpa_ms, 2),
            "infer_cBN_ms_per_frame": round(inf_bn_ms, 2),
        })
        print(
            f"  {label:26s} | params={trainable_count:>9,} ({100.0*trainable_count/base_param_count:5.2f}%) | "
            f"VRAM={peak_vram_gb:.3f} GB | {sec_per_ep:.3f} s/ep | total={total_min:.2f} min (calib={calib_sec:.1f}s) | "
            f"infer={inf_3bpa_ms:.2f}/{inf_bn_ms:.2f} ms"
        )
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return pd.DataFrame(rows)


def run_audit_c():
    """Audit C: 24-frame QE-PBE geometry and force health check (pure CPU, exact minimum-image)."""
    print("\n=== Running Audit C: 24-Frame QE-PBE Geometry & Force Health Check ===")
    rows = []
    for formula, (path, struct_type, a_lat) in QE_SPECS.items():
        frames = read(path, index=":")
        proto = bulk(formula, struct_type, a=a_lat, cubic=True)
        assert len(proto) == 8, f"Expected 8 atoms in cubic {formula}, got {len(proto)}"
        # Ideal nearest-neighbor distance
        d_proto = proto.get_all_distances(mic=True)
        d0 = float(np.min(d_proto[d_proto > 1e-6]))

        rms_list, dmin_list, f_comp_list, f_norm_list = [], [], [], []
        for at in frames:
            # Minimum-image displacement from ideal cubic sites
            cell = at.get_cell().array
            diff = at.get_positions() - proto.get_positions()
            frac = diff @ np.linalg.inv(cell)
            frac -= np.round(frac)
            disp = frac @ cell
            rms_list.append(float(np.sqrt(np.mean(np.sum(disp ** 2, axis=1)))))

            dm = at.get_all_distances(mic=True)
            dmin_list.append(float(np.min(dm[dm > 1e-6])))

            f = at.get_forces() * 1000.0  # meV/Å
            f_comp_list.append(np.abs(f).ravel())
            f_norm_list.append(np.linalg.norm(f, axis=1))

        all_comp = np.concatenate(f_comp_list)
        all_norm = np.concatenate(f_norm_list)
        rows.append({
            "crystal": "c-BN" if formula == "BN" else formula,
            "structure": f"{struct_type} (8-atom, a={a_lat:.3f} Å)",
            "perturbation": "Gaussian rattle (stdev=0.05 Å)",
            "n_frames": len(frames),
            "rms_disp_mean_A": round(float(np.mean(rms_list)), 4),
            "rms_disp_min_A": round(float(np.min(rms_list)), 4),
            "rms_disp_max_A": round(float(np.max(rms_list)), 4),
            "ideal_d0_A": round(d0, 4),
            "d_min_A": round(float(np.min(dmin_list)), 4),
            "d_min_over_d0": round(float(np.min(dmin_list) / d0), 4),
            "pbe_mean_abs_comp_meV_A": round(float(np.mean(all_comp)), 2),
            "pbe_max_abs_comp_meV_A": round(float(np.max(all_comp)), 2),
            "pbe_mean_vec_norm_meV_A": round(float(np.mean(all_norm)), 2),
            "pbe_max_vec_norm_meV_A": round(float(np.max(all_norm)), 2),
        })
        print(
            f"  {rows[-1]['crystal']:4s} | RMS disp={rows[-1]['rms_disp_mean_A']:.4f} Å | "
            f"d_min={rows[-1]['d_min_A']:.4f} Å (d0={d0:.4f} Å) | "
            f"PBE |F_comp| mean={rows[-1]['pbe_mean_abs_comp_meV_A']:.1f}, max={rows[-1]['pbe_max_abs_comp_meV_A']:.1f} meV/Å"
        )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Route A Table S11: Audits A, B, and C")
    parser.add_argument("--train_file", default="data/3bpa/train_fps_centroid_50.xyz")
    parser.add_argument("--val_file", default="data/3bpa/val_10.xyz")
    parser.add_argument("--timed_epochs", type=int, default=10, help="Timed epochs per method in Audit B (projected to 200)")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path("experiments/routeA_supplement/results")
    out_dir.mkdir(parents=True, exist_ok=True)

    df_a = run_audit_a(args.train_file, args.val_file, device=device)
    df_a.to_csv(out_dir / "table_s11a_equivalence_and_mask.csv", index=False)

    df_b = run_audit_b(args.train_file, device=device, warmup_epochs=2, timed_epochs=args.timed_epochs, total_epochs=200)
    df_b.to_csv(out_dir / "table_s11b_efficiency.csv", index=False)

    df_c = run_audit_c()
    df_c.to_csv(out_dir / "table_s11c_dft_geometry_audit.csv", index=False)

    print(f"\n[DONE] Saved Table S11 A/B/C CSVs to {out_dir}")


if __name__ == "__main__":
    main()
