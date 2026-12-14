"""M3 evaluation of trained runs (inference only; no training, no checkpoint choice).

For every run directory it writes `eval_preds.npz` (per-patch probabilities) and `eval_summary.json`:
  test/clean           the official test split, as in train.py
  test/clean_tta       the same, averaged over the 8 dihedral transforms (test-time augmentation)
  valid/clean(_tta)    validation predictions, used only to choose operating thresholds
  test/<family>_<lvl>  the test split under a controlled colour/stain shift (pcam/shifts.py)
  external/<centre>    for runs trained on one hospital: every train+valid patch of the other one

    python evaluate.py --runs runs/m2_baseline runs/rq1_color_s0 ...
"""
import argparse
import json
import time
from pathlib import Path

import h5py
import numpy as np
import torch

from pcam.augment import D4_ELEMENTS, d4, normalize, to_float
from pcam.data import DATA_DIR, centre_indices, load_split
from pcam.metrics import binary_metrics
from pcam.model import build_resnet18
from pcam.shifts import FAMILIES, LEVELS, apply_shift, shift_params
from train import amp_dtype, get_device

BATCH = 1024


@torch.no_grad()
def predict(model, x, device, amp, tta=False, shift=None):
    """x: uint8 NHWC tensor/array. shift: (family, params) applied before normalisation."""
    model.eval()
    out = []
    for i in range(0, len(x), BATCH):
        xb = x[i : i + BATCH]
        xb = to_float(xb if isinstance(xb, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(xb)), device)
        if shift is not None:
            xb = apply_shift(xb, shift[0], shift[1], slice(i, i + len(xb)))
        xb = normalize(xb)
        views = D4_ELEMENTS if tta else [(0, False)]
        p = 0.0
        for k, f in views:
            with torch.autocast(device.type, dtype=amp_dtype(device), enabled=amp):
                logits = model(d4(xb, k, f).contiguous(memory_format=torch.channels_last)).squeeze(1)
            p = p + torch.sigmoid(logits.float())
        out.append((p / len(views)).cpu().numpy())
    return np.concatenate(out)


def h5_rows(split, idx, chunk=16384):
    """Yield the image rows `idx` (sorted) of a split, reading the HDF5 file sequentially."""
    idx = np.sort(idx)
    with h5py.File(DATA_DIR / f"camelyonpatch_level_2_split_{split}_x.h5", "r") as f:
        d = f["x"]
        for s in range(0, len(d), chunk):
            sel = idx[(idx >= s) & (idx < s + chunk)]
            if len(sel):
                yield d[s : s + chunk][sel - s]


def load_model(run, device):
    ckpt = torch.load(run / "best.pt", map_location=device)
    model = build_resnet18(pretrained=False)
    model.load_state_dict(ckpt["model"])
    model = model.to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    return model, ckpt


def evaluate_run(run: Path, xte, yte, xva, yva, device, amp, limit=0):
    cfg = json.loads((run / "config.json").read_text())
    model, ckpt = load_model(run, device)
    preds, t0 = {}, time.time()

    preds["test/clean"] = predict(model, xte, device, amp)
    preds["test/clean_tta"] = predict(model, xte, device, amp, tta=True)
    val_idx = centre_indices("valid", cfg["val_centre"]) if cfg.get("val_centre") else np.arange(len(yva))
    val_idx = val_idx[val_idx < len(yva)]  # only matters with --limit
    xv = xva[torch.from_numpy(val_idx).to(xva.device)] if isinstance(xva, torch.Tensor) else xva[val_idx]
    preds["valid/clean"] = predict(model, xv, device, amp)
    preds["valid/clean_tta"] = predict(model, xv, device, amp, tta=True)
    labels = {"test": yte, "valid": yva[val_idx]}

    for fam in FAMILIES:
        for lvl in LEVELS:
            params = shift_params(fam, lvl, len(yte))
            preds[f"test/{fam}_{lvl}"] = predict(model, xte, device, amp, shift=(fam, params))

    if cfg.get("train_centre"):  # unseen hospital: all of its train + valid patches
        other = "UMCU" if cfg["train_centre"] == "RUMC" else "RUMC"
        ys, ps = [], []
        for split in ("train", "valid"):
            idx = centre_indices(split, other)
            if limit:
                idx = idx[idx < limit]
            with h5py.File(DATA_DIR / f"camelyonpatch_level_2_split_{split}_y.h5", "r") as f:
                ys.append(f["y"][:].reshape(-1)[idx])
            ps.append(np.concatenate([predict(model, xb, device, amp) for xb in h5_rows(split, idx)]))
        preds[f"external/{other}"] = np.concatenate(ps)
        labels[f"external/{other}"] = np.concatenate(ys)

    def label_of(key):
        return labels[key.split("/")[0]] if key.split("/")[0] in ("test", "valid") else labels[key]

    summary = {"run": run.name, "best_epoch": ckpt["epoch"], "config": cfg,
               "auc": {k: binary_metrics(label_of(k), p)["auc"] for k, p in preds.items()},
               "eval_minutes": (time.time() - t0) / 60}
    np.savez_compressed(run / "eval_preds.npz", **{k.replace("/", "__"): p.astype(np.float16) for k, p in preds.items()},
                        **{f"y__{k.replace('/', '__')}": v.astype(np.uint8) for k, v in labels.items()},
                        valid_idx=val_idx)
    (run / "eval_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"{run.name}: " + " ".join(f"{k} {v:.4f}" for k, v in summary["auc"].items()), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--force", action="store_true", help="re-evaluate runs that already have eval_summary.json")
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--limit", type=int, default=0, help="debug: only the first N test/valid patches")
    a = p.parse_args()
    device = get_device()
    amp = a.amp and device.type == "cuda"
    data_dev = device if device.type == "cuda" else None
    xte, yte = load_split("test", limit=a.limit, device=data_dev)
    xva, yva = load_split("valid", limit=a.limit, device=data_dev)
    for r in map(Path, a.runs):
        if not (r / "best.pt").exists():
            print(f"[skip] {r.name}: no best.pt (not trained yet)"); continue
        if (r / "eval_summary.json").exists() and not a.force:
            print(f"[skip] {r.name}: already evaluated"); continue
        evaluate_run(r, xte, yte, xva, yva, device, amp, a.limit)


if __name__ == "__main__":
    main()
