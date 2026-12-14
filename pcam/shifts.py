"""Controlled colour / stain shifts for the robustness test (RQ1).

Every test patch i gets its own shift parameters, drawn once from a generator seeded by
(family, level), so every model is evaluated on exactly the same perturbed images.

Families
  hed       stain concentration change (alpha, beta per stain)  - same family as HED augmentation
  hsv       hue / saturation / brightness / contrast            - same family as HSV augmentation
  stainvec  the H and E stain colours themselves rotate         - NOT produced by any augmentation
Level 0 is the clean test set. Level 2 is about the training augmentation strength; levels 3-4 go
beyond it, so they test extrapolation, not only interpolation.
"""
import torch

from pcam.augment import hed_transform, hsv_transform, rotated_stain_matrix

LEVELS = (1, 2, 3, 4)
HED_SIGMA = {0: 0.0, 1: 0.05, 2: 0.10, 3: 0.20, 4: 0.30}
HSV = {0: (0.0, 0.0, 0.0, 0.0), 1: (0.02, 0.125, 0.05, 0.05), 2: (0.04, 0.25, 0.10, 0.10),
       3: (0.08, 0.50, 0.20, 0.20), 4: (0.12, 0.75, 0.30, 0.30)}   # (hue, sat, bright, contrast)
STAINVEC_DEG = {0: 0.0, 1: 5.0, 2: 10.0, 3: 20.0, 4: 30.0}           # max rotation of each stain vector
FAMILIES = ("hed", "hsv", "stainvec")
_FAMILY_ID = {f: i for i, f in enumerate(FAMILIES)}


def shift_params(family: str, level: int, n: int, seed: int = 1234) -> dict:
    """Per-patch parameters (CPU tensors, length n) for one family and level."""
    g = torch.Generator().manual_seed(seed + 1000 * _FAMILY_ID[family] + level)
    if family == "hed":
        s = HED_SIGMA[level]
        u = torch.rand(2, n, 3, generator=g)
        return {"alpha": 1 + s * (2 * u[0] - 1), "beta": s * (2 * u[1] - 1)}
    if family == "hsv":
        h, sa, b, c = HSV[level]
        u = torch.rand(4, n, generator=g)
        return {"hue": h * (2 * u[0] - 1), "sat": 1 + sa * (2 * u[1] - 1),
                "bright": 1 + b * (2 * u[2] - 1), "contrast": 1 + c * (2 * u[3] - 1)}
    if family == "stainvec":
        ang = STAINVEC_DEG[level] * torch.rand(n, 2, generator=g)
        return {"matrix": rotated_stain_matrix(ang, generator=g)}
    raise ValueError(family)


def apply_shift(x: torch.Tensor, family: str, params: dict, sl: slice) -> torch.Tensor:
    """Apply the parameters of patches `sl` (the positions of batch x in the test set)."""
    dev = x.device
    p = {k: v[sl].to(dev) for k, v in params.items()}
    if family == "hed":
        return hed_transform(x, p["alpha"], p["beta"])
    if family == "hsv":
        return hsv_transform(x, p["hue"], p["sat"], p["bright"], p["contrast"])
    if family == "stainvec":
        ones = torch.ones(x.shape[0], 3, device=dev)
        return hed_transform(x, ones, torch.zeros_like(ones), p["matrix"])
    raise ValueError(family)
