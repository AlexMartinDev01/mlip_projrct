"""Inspect registered parameters in archived torch checkpoints without executing model code."""
from collections import OrderedDict
from pathlib import Path
import argparse
import codecs
import csv
import hashlib
import io
import pickle
import zipfile

import numpy as np


class State:
    def __new__(cls, *args):
        return super().__new__(cls)

    def __init__(self, *args):
        if args and isinstance(args[0], dict):
            self.__dict__.update(args[0])


def read_weights(path):
    with zipfile.ZipFile(path) as archive:
        entry = next(n for n in archive.namelist() if n.endswith("/data.pkl"))
        prefix = entry.removesuffix("data.pkl")

        class Reader(pickle.Unpickler):
            def find_class(self, module, name):
                return {
                    ("collections", "OrderedDict"): OrderedDict,
                    ("__builtin__", "set"): set,
                    ("_codecs", "encode"): codecs.encode,
                    ("torch._utils", "_rebuild_parameter"): lambda data, *_: data,
                    ("torch._utils", "_rebuild_tensor_v2"): rebuild,
                    ("torch", "DoubleStorage"): "<f8",
                    ("torch", "FloatStorage"): "<f4",
                    ("torch", "LongStorage"): "<i8",
                    ("torch", "BoolStorage"): "?",
                }.get((module, name), State)

            def persistent_load(self, key):
                _, dtype, index, _, _ = key
                return dtype, index

        def rebuild(storage, offset, shape, stride, *_):
            dtype, idx = storage
            dt = np.dtype(dtype)
            return np.ndarray(shape, dt, archive.read(prefix + "data/" + idx),
                              offset * dt.itemsize, tuple(s * dt.itemsize for s in stride))

        model = Reader(io.BytesIO(archive.read(entry))).load()
        def walk(obj, prefix=""):
            for name, value in getattr(obj, "_parameters", {}).items():
                if value is not None:
                    yield prefix + name, value
            for name, sub in getattr(obj, "_modules", {}).items():
                if sub is not None:
                    yield from walk(sub, prefix + name + ".")
        return list(model._buffers["atomic_numbers"]), dict(walk(model))


def species_first(name, array, n, channels):
    if "node_embedding" in name:
        return array.reshape(n, channels)
    if "skip_tp" in name:
        return array.reshape(channels, n, -1).swapaxes(0, 1)
    if "symmetric_contractions" in name and array.ndim == 3 and array.shape[0] == n:
        return array
    raise ValueError(f"Unsupported species layout: {name} {array.shape}")


def verify(base_path, path, label, active):
    species, base = read_weights(base_path)
    model_species, adapted = read_weights(path)
    assert species == model_species and base.keys() == adapted.keys()
    n = len(species)
    channels = next(v.size // n for k, v in base.items() if "node_embedding" in k)
    inactive = ~np.isin(species, list(active))
    rows = []
    shared = 0.
    for name, before in base.items():
        after = adapted[name]
        assert before.shape == after.shape
        diff = np.abs(after - before.astype(after.dtype))
        if any(token in name for token in ("skip_tp", "node_embedding", "symmetric_contractions")):
            view = species_first(name, diff, n, channels)
            rows.append(dict(checkpoint=label, parameter=name, shape="x".join(map(str, diff.shape)),
                             inactive_species_count=int(inactive.sum()), compared_entries=view[inactive].size,
                             max_abs_dW_inactive=float(view[inactive].max()), max_abs_dW_active=float(view[~inactive].max())))
        elif "atomic_energies" not in name:
            shared = max(shared, float(diff.max()))
    base_hash = hashlib.sha256(base_path.read_bytes()).hexdigest()
    checkpoint_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    for row in rows:
        row.update(max_abs_dW_shared=shared, base_sha256=base_hash,
                   checkpoint_sha256=checkpoint_hash)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base_dir", type=Path, help="Directory containing the two original MACE-MP-0 release models")
    parser.add_argument("--model-root", type=Path, help="Optional alternate model tree")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    out = Path(__file__).parent / "results"
    missing = []
    rows = []
    for record in csv.DictReader((out / "p0_anomaly_mask_audit.csv").open()):
        label = record["checkpoint"]
        medium = label.startswith("Medium")
        dataset = ("p1b_acac" if "AcAc" in label else "p2a_lips" if "LiPS" in label else
                   "routeA_s10_mace_mp0_medium" if medium else "p1a_multiseed")
        active = {1,6,8} if "AcAc" in label else {3,15,16} if "LiPS" in label else {1,6,7,8}
        base = args.base_dir / ("2023-12-03-mace-128-L1_epoch-199.model" if medium else "2023-12-10-mace-128-L0_energy_epoch-249.model")
        target = (args.model_root or root / "models") / dataset / record["path"]
        if not target.exists():
            missing.append(str(target))
            continue
        result = verify(base, target, label, active)
        assert len(result) == int(record["checked_elem_layers"])
        assert max(r["max_abs_dW_inactive"] for r in result) == float(record["max_abs_dW_inactive"])
        assert result[0]["max_abs_dW_shared"] == float(record["max_abs_dW_shared"])
        assert max(r["max_abs_dW_active"] for r in result) == float(record["max_abs_dW_elem_active"])
        print(label, len(result), sum(r["compared_entries"] for r in result), result[0]["max_abs_dW_shared"])
        rows.extend(result)
    with (out / "native_mask_layer_coverage.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
    if missing:
        raise SystemExit("Missing for full layer audit: " + ", ".join(missing))

