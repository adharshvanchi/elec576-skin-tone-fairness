"""Skin-tone color augmentation in CIELAB space (mitigation E2).

Individual Typology Angle (ITA), a standard colorimetric skin-tone measure
(Chardon et al. 1991; used for dermatology datasets by Kinyanjui et al. 2020):
    ITA = arctan((L* - 50) / b*) * 180 / pi
Higher ITA = lighter skin. Rough bands: > 55 very light, 41-55 light,
28-41 intermediate, 10-28 tan, -30-10 brown, < -30 dark.

The transform estimates the image's skin tone from its median L* and b*
(most of a clinical photo is skin around the lesion), draws a target ITA,
and shifts every pixel by the same (dL*, db*) to move the median onto the
target. A uniform shift keeps the lesion's contrast with the surrounding
skin. This is an approximation: real pigmentation also changes texture and
how lesions look, which a color shift cannot simulate.
"""

from __future__ import annotations

import math
import random

import numpy as np
from PIL import Image

_M_RGB2XYZ = np.array([[0.4124564, 0.3575761, 0.1804375],
                       [0.2126729, 0.7151522, 0.0721750],
                       [0.0193339, 0.1191920, 0.9503041]])
_M_XYZ2RGB = np.linalg.inv(_M_RGB2XYZ)
_WHITE = np.array([0.95047, 1.0, 1.08883])  # D65


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """uint8 or [0,1] float RGB (H, W, 3) -> CIELAB (L in 0-100)."""
    c = rgb.astype(np.float64) / (255.0 if rgb.dtype == np.uint8 else 1.0)
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    xyz = c @ _M_RGB2XYZ.T / _WHITE
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    """CIELAB -> uint8 RGB, clipped to the sRGB gamut."""
    fy = (lab[..., 0] + 16) / 116
    f = np.stack([fy + lab[..., 1] / 500, fy, fy - lab[..., 2] / 200], -1)
    xyz = np.where(f > 6 / 29, f ** 3, 3 * (6 / 29) ** 2 * (f - 4 / 29)) * _WHITE
    c = np.clip(xyz @ _M_XYZ2RGB.T, 0, 1)
    c = np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)
    return (np.clip(c, 0, 1) * 255 + 0.5).astype(np.uint8)


def ita(L: float, b: float) -> float:
    return math.degrees(math.atan2(L - 50, b))


class SkinToneShift:
    """With probability p, shift the image's skin tone to a random target ITA.

    The target is drawn uniformly from [ita_min, ita_max] (default covers very
    light to dark). The image keeps its median b*-based chroma "radius": the
    median (L*, b*) point is rotated to the target angle around (50, 0) in the
    (b*, L*) plane, and the shift is capped at |dL*| <= max_dl to avoid
    unrealistic results.
    """

    def __init__(self, p: float = 0.5, ita_min: float = -50.0, ita_max: float = 60.0, max_dl: float = 35.0):
        self.p, self.ita_min, self.ita_max, self.max_dl = p, ita_min, ita_max, max_dl

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        lab = rgb_to_lab(np.asarray(img.convert("RGB")))
        L0, b0 = float(np.median(lab[..., 0])), float(np.median(lab[..., 2]))
        r = max(math.hypot(L0 - 50, b0), 10.0)  # distance from (L=50, b=0); floor avoids degenerate grey images
        t = math.radians(random.uniform(self.ita_min, self.ita_max))
        L1, b1 = 50 + r * math.sin(t), r * math.cos(t)
        dl = float(np.clip(L1 - L0, -self.max_dl, self.max_dl))
        db = b1 - b0
        lab[..., 0] = np.clip(lab[..., 0] + dl, 0, 100)
        lab[..., 2] = lab[..., 2] + db
        return Image.fromarray(lab_to_rgb(lab))

    def __repr__(self) -> str:
        return f"SkinToneShift(p={self.p}, ita=[{self.ita_min}, {self.ita_max}], max_dl={self.max_dl})"
