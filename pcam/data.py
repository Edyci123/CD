"""PCam loading: images either streamed once into GPU memory, or memory-mapped from a one-time
.npy copy; plus nested label-budget subsets."""
import re
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SPLIT_SIZES = {"train": 262144, "valid": 32768, "test": 32768}
PATCH_BYTES = 96 * 96 * 3


def _npy_copy(h5_path: Path, key: str = "x", chunk: int = 8192) -> Path:
    """Copy an HDF5 dataset to an .npy file next to it (once), so it can be memory-mapped.
    The full train split is 7.25 GB; reading it into RAM does not fit a free Colab runtime
    (12.7 GB) next to PyTorch. A memmap keeps it on disk and lets the OS cache what fits."""
    npy = h5_path.with_suffix(".npy")
    if npy.exists():
        return npy
    tmp = h5_path.with_suffix(".npy.tmp")
    with h5py.File(h5_path, "r") as f:
        d = f[key]
        print(f"one-time copy {h5_path.name} -> {npy.name} ({d.nbytes / 1e9:.2f} GB)", flush=True)
        out = np.lib.format.open_memmap(tmp, mode="w+", dtype=d.dtype, shape=d.shape)
        for i in range(0, len(d), chunk):
            out[i : i + chunk] = d[i : i + chunk]
        out.flush()
        del out
    tmp.rename(npy)  # only a finished copy gets the final name
    return npy


def _h5_to_device(h5_path: Path, device, key: str = "x", chunk: int = 8192) -> torch.Tensor:
    """Stream an HDF5 image array into one uint8 tensor on `device`, chunk by chunk, so host RAM
    only ever holds one chunk. Random batch gathers then run on the GPU instead of the disk."""
    with h5py.File(h5_path, "r") as f:
        d = f[key]
        out = torch.empty(d.shape, dtype=torch.uint8, device=device)
        for i in range(0, len(d), chunk):
            out[i : i + chunk] = torch.from_numpy(d[i : i + chunk]).to(device)
    return out


def fits_on_device(device, splits=("train", "valid"), margin_gb: float = 4.0) -> bool:
    """True if `splits` fit in free CUDA memory with `margin_gb` left for the model and activations."""
    if device.type != "cuda":
        return False
    need = sum(SPLIT_SIZES[s] for s in splits) * PATCH_BYTES
    free, _ = torch.cuda.mem_get_info(device)
    return free > need + margin_gb * 1e9


def load_split(split: str, data_dir: Path = DATA_DIR, limit: int = 0, device=None):
    """Return (x, y). y is uint8 [N] (numpy). x is uint8 [N,96,96,3]:
      - device given: a torch tensor resident on that device (fastest; needs the memory),
      - otherwise: a read-only numpy memmap of a one-time .npy copy.
    limit > 0 reads only the first `limit` samples (for quick debugging)."""
    stem = Path(data_dir) / f"camelyonpatch_level_2_split_{split}"
    with h5py.File(f"{stem}_y.h5", "r") as f:
        y = f["y"][:].reshape(-1)
    if limit:
        with h5py.File(f"{stem}_x.h5", "r") as f:
            x = f["x"][:limit]
        return (torch.from_numpy(x).to(device) if device is not None else x), y[:limit]
    if device is not None:
        x = _h5_to_device(Path(f"{stem}_x.h5"), device)
    else:
        x = np.load(_npy_copy(Path(f"{stem}_x.h5")), mmap_mode="r")
    assert len(x) == len(y), (stem, x.shape, y.shape)
    return x, y


def centre_of(wsi: str) -> str:
    """CAMELYON16 training slides: RUMC = tumor_001-070 + normal_001-100 (+ tumor_111, renamed from
    normal_086); UMCU = tumor_071-110 + normal_101-160. Test slides are a mix of both and not labelled."""
    m = re.match(r"camelyon16_train_(tumor|normal)_(\d+)", wsi)
    if not m:
        return "test (mixed)"
    kind, n = m.group(1), int(m.group(2))
    if kind == "tumor":
        return "RUMC" if n <= 70 or n == 111 else "UMCU"
    return "RUMC" if n <= 100 else "UMCU"


def load_meta(split: str, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """PCam metadata (source slide, coordinates) plus the hospital of each patch's slide."""
    m = pd.read_csv(Path(data_dir) / f"camelyonpatch_level_2_split_{split}_meta.csv", index_col=0)
    m["centre"] = m.wsi.map(centre_of)
    return m


def centre_indices(split: str, centre: str, data_dir: Path = DATA_DIR) -> np.ndarray:
    """Indices of the patches of `split` that come from hospital `centre` (RUMC or UMCU)."""
    return np.flatnonzero(load_meta(split, data_dir).centre.values == centre)


def label_budget_indices(y: np.ndarray, frac: float, seed: int = 0, pool: np.ndarray = None) -> np.ndarray:
    """Stratified subset of size ~frac*N of `pool` (default: all indices). Nested across fractions
    for a fixed seed (the 10% subset is contained in the 25% subset), so budgets differ only in size."""
    pool = np.arange(len(y)) if pool is None else np.asarray(pool)
    if frac >= 1.0:
        return pool
    rng = np.random.default_rng(seed)
    keep = []
    for c in np.unique(y[pool]):
        idx = pool[y[pool] == c]
        idx = idx[rng.permutation(len(idx))]
        keep.append(idx[: int(round(frac * len(idx)))])
    return np.sort(np.concatenate(keep))


def iterate_batches(x, y, batch_size, shuffle, rng=None, indices=None):
    """Yield (uint8 NHWC tensor, float label tensor). The image batch lives wherever x lives
    (GPU tensor or CPU memmap); labels are always on CPU."""
    idx = np.arange(len(y)) if indices is None else indices
    if shuffle:
        idx = idx[rng.permutation(len(idx))]
    on_device = isinstance(x, torch.Tensor)
    for i in range(0, len(idx), batch_size):
        b = np.sort(idx[i : i + batch_size])  # sorted gather is friendlier to memory
        xb = x[torch.from_numpy(b).to(x.device)] if on_device else torch.from_numpy(x[b])
        yield xb, torch.from_numpy(y[b].astype(np.float32))
