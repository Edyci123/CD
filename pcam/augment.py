"""Batched GPU-side preprocessing and augmentation. Inputs are float [B,3,H,W] in [0,1].

Colour operations work per sample (every patch in a batch gets its own random parameters):
  - HED jitter (Tellez et al. 2019): colour deconvolution into haematoxylin / eosin / residual
    optical densities, then c' = alpha * c + beta per stain, then back to RGB.
  - HSV-style jitter: hue rotation (in YIQ space, a linear op), saturation, brightness, contrast.
"""
import math

import torch

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

# Ruifrok & Johnston stain vectors (rows: H, E, residual/DAB) in optical-density RGB space,
# the same matrix as skimage.color.rgb_from_hed.
RGB_FROM_HED = torch.tensor([[0.65, 0.70, 0.29],
                             [0.07, 0.99, 0.11],
                             [0.27, 0.57, 0.78]])
RGB_FROM_HED = RGB_FROM_HED / RGB_FROM_HED.norm(dim=1, keepdim=True)
HED_FROM_RGB = torch.linalg.inv(RGB_FROM_HED)
OD_EPS = 1.0 / 255.0  # clamp before log: keeps OD finite (max ~5.5) for black pixels

# RGB <-> YIQ (NTSC); hue rotation = rotating the (I, Q) chroma plane
RGB_TO_YIQ = torch.tensor([[0.299, 0.587, 0.114],
                           [0.596, -0.274, -0.322],
                           [0.211, -0.523, 0.312]])
YIQ_TO_RGB = torch.linalg.inv(RGB_TO_YIQ)
LUMA = torch.tensor([0.299, 0.587, 0.114])


def to_float(xb_uint8_nhwc: torch.Tensor, device) -> torch.Tensor:
    """uint8 NHWC (CPU) -> float NCHW in [0,1] on device."""
    return xb_uint8_nhwc.to(device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255.0)


def normalize(x: torch.Tensor) -> torch.Tensor:
    return (x - IMAGENET_MEAN.to(x.device)) / IMAGENET_STD.to(x.device)


# ---------------------------------------------------------------- geometry (dihedral group D4)
def d4(x: torch.Tensor, k: int, flip: bool) -> torch.Tensor:
    """One fixed element of D4: rotate by k*90 degrees, then optionally flip horizontally."""
    x = torch.rot90(x, k, dims=(2, 3)) if k else x
    return x.flip(3) if flip else x


D4_ELEMENTS = [(k, f) for f in (False, True) for k in range(4)]


def geometric(x: torch.Tensor) -> torch.Tensor:
    """Random element of the dihedral group D4 per sample (rot90 x {0,1,2,3} and h-flip).
    Exact symmetries of the patch: the 32x32 label centre is preserved and no
    interpolation or padding is introduced."""
    b = x.shape[0]
    k = torch.randint(0, 4, (b,), device=x.device)
    out = x.clone()
    for r in (1, 2, 3):
        m = k == r
        if m.any():
            out[m] = torch.rot90(x[m], r, dims=(2, 3))
    flip = torch.rand(b, device=x.device) < 0.5
    out[flip] = out[flip].flip(3)
    return out


# ---------------------------------------------------------------- stain space (HED)
def rgb_to_od(x: torch.Tensor) -> torch.Tensor:
    return -torch.log(x.clamp(min=OD_EPS))


def od_to_rgb(od: torch.Tensor) -> torch.Tensor:
    return torch.exp(-od).clamp(0.0, 1.0)


def hed_transform(x: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor,
                  stain_matrix: torch.Tensor = None) -> torch.Tensor:
    """x [B,3,H,W] in [0,1]; alpha, beta [B,3] per-stain scale and offset (in OD units).
    stain_matrix [B,3,3] (rows = stain OD vectors) re-renders the concentrations with different
    stain colours; None = the standard matrix (pure concentration change)."""
    dev = x.device
    od = rgb_to_od(x)                                                  # [B,3,H,W]
    conc = torch.einsum("bchw,cs->bshw", od, HED_FROM_RGB.to(dev))     # stain concentrations
    conc = conc * alpha[:, :, None, None] + beta[:, :, None, None]  # no clamp: identity must be exact
    m = RGB_FROM_HED.to(dev).expand(x.shape[0], 3, 3) if stain_matrix is None else stain_matrix
    od2 = torch.einsum("bshw,bsc->bchw", conc, m)
    return od_to_rgb(od2)


def random_hed(x: torch.Tensor, sigma: float, generator=None) -> torch.Tensor:
    """Tellez-style HED jitter: alpha ~ U(1-sigma, 1+sigma), beta ~ U(-sigma, sigma) per stain."""
    b = x.shape[0]
    u = torch.rand(2, b, 3, generator=generator, device=x.device if generator is None else "cpu").to(x.device)
    alpha = 1.0 + sigma * (2 * u[0] - 1)
    beta = sigma * (2 * u[1] - 1)
    return hed_transform(x, alpha, beta)


def rotated_stain_matrix(angles_deg: torch.Tensor, generator=None) -> torch.Tensor:
    """Per-sample stain matrices whose H and E vectors are each rotated by the given angle
    [B,2] (degrees) in a random direction; the residual vector is kept. Models a lab whose
    dyes have a different hue, which a concentration change (HED jitter) cannot produce."""
    b = angles_deg.shape[0]
    base = RGB_FROM_HED.clone()
    out = base.expand(b, 3, 3).clone()
    for s in (0, 1):
        v = base[s].expand(b, 3)
        r = torch.randn(b, 3, generator=generator)
        u = r - (r * v).sum(1, keepdim=True) * v          # orthogonal to v
        u = u / u.norm(dim=1, keepdim=True)
        th = torch.deg2rad(angles_deg[:, s]).unsqueeze(1)
        w = torch.cos(th) * v + torch.sin(th) * u
        out[:, s] = w / w.norm(dim=1, keepdim=True)
    return out


# ---------------------------------------------------------------- HSV-style (linear, per sample)
def hsv_transform(x: torch.Tensor, hue: torch.Tensor, sat: torch.Tensor,
                  bright: torch.Tensor, contrast: torch.Tensor) -> torch.Tensor:
    """hue: rotation as a fraction of a full turn [B]; sat, bright, contrast: multiplicative
    factors [B] (1 = unchanged)."""
    dev, b = x.device, x.shape[0]
    th = 2 * math.pi * hue
    c, s = torch.cos(th), torch.sin(th)
    rot = torch.zeros(b, 3, 3, device=dev)
    rot[:, 0, 0] = 1
    rot[:, 1, 1], rot[:, 1, 2], rot[:, 2, 1], rot[:, 2, 2] = c, -s, s, c
    m = YIQ_TO_RGB.to(dev) @ rot @ RGB_TO_YIQ.to(dev)                  # [B,3,3]
    x = torch.einsum("bij,bjhw->bihw", m, x)
    gray = torch.einsum("c,bchw->bhw", LUMA.to(dev), x).unsqueeze(1)
    x = gray + sat[:, None, None, None] * (x - gray)                   # saturation
    x = x * bright[:, None, None, None]                                # brightness
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    x = mean + contrast[:, None, None, None] * (x - mean)              # contrast
    return x.clamp(0.0, 1.0)


def random_hsv(x: torch.Tensor, hue: float, sat: float, bright: float, contrast: float,
               generator=None) -> torch.Tensor:
    b = x.shape[0]
    u = torch.rand(4, b, generator=generator, device=x.device if generator is None else "cpu").to(x.device)
    return hsv_transform(x, hue * (2 * u[0] - 1), 1 + sat * (2 * u[1] - 1),
                         1 + bright * (2 * u[2] - 1), 1 + contrast * (2 * u[3] - 1))


# ---------------------------------------------------------------- training augmentations
# Training colour strength. The robustness test (pcam/shifts.py) uses levels below, at and
# above these values, plus a stain-colour shift that is not in the training family at all.
TRAIN_HED_SIGMA = 0.10
TRAIN_HSV = dict(hue=0.04, sat=0.25, bright=0.10, contrast=0.10)


def hed_aug(x):
    return random_hed(x, TRAIN_HED_SIGMA)


def hsv_aug(x):
    return random_hsv(x, **TRAIN_HSV)


def colour_aug(x):
    """HED jitter followed by HSV-style jitter (Tellez et al.'s best-generalising combination)."""
    return hsv_aug(hed_aug(x))


AUGMENTATIONS = {
    "none": lambda x: x,
    "geo": geometric,
    "geo+hed": lambda x: hed_aug(geometric(x)),
    "geo+hsv": lambda x: hsv_aug(geometric(x)),
    "geo+color": lambda x: colour_aug(geometric(x)),
}
