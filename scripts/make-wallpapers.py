#!/usr/bin/env python3
"""Generate the original abstract wallpapers shipped with the Liquid Glass themes.

Requires Pillow and numpy (`pip install pillow numpy`). The images are
deterministic: same seeds/parameters produce the same PNGs. Run from the
plugin root:

    python3 scripts/make-wallpapers.py

Both wallpapers are original gradients built from soft rotated blobs, so no
third-party artwork or Apple wallpaper is redistributed. Each output is
checked to stay below the 8 MiB backgroundImage limit and its WCAG luminance
range is printed for the contrast calculations in verify.py.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
IMAGES = ROOT / "images"
WIDTH, HEIGHT = 2560, 1600
MAX_BYTES = 8 * 1024 * 1024


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.03928, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def luminance(rgb_u8: np.ndarray) -> np.ndarray:
    c = srgb_to_linear(rgb_u8.astype(np.float64) / 255.0)
    return 0.2126 * c[..., 0] + 0.7152 * c[..., 1] + 0.0722 * c[..., 2]


def hex_rgb(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[i : i + 2], 16) for i in (0, 2, 4)], dtype=np.float64)


# Each blob: centre, radii (fractions of width/height), colour, max strength, rotation (degrees).
DARK = {
    "base_top": "#070a12",
    "base_bottom": "#0a1220",
    "blobs": [
        (0.24, 0.20, 0.50, 0.38, "#1e5fbf", 0.64, -18),
        (0.78, 0.26, 0.46, 0.40, "#5a2fbf", 0.52, 22),
        (0.66, 0.82, 0.52, 0.42, "#0f7a8c", 0.46, 12),
        (0.16, 0.86, 0.42, 0.36, "#2a4fb0", 0.48, -24),
        (0.93, 0.70, 0.36, 0.32, "#9a3a86", 0.34, 30),
        (0.48, 0.48, 0.30, 0.22, "#56b8ff", 0.17, 0),
    ],
    "sheen": ("#b9dcff", 0.055),
}

LIGHT = {
    "base_top": "#f4f7fc",
    "base_bottom": "#e6edf9",
    "blobs": [
        (0.20, 0.18, 0.55, 0.42, "#aecbff", 0.58, -18),
        (0.82, 0.22, 0.48, 0.40, "#d7c6ff", 0.52, 22),
        (0.72, 0.80, 0.50, 0.40, "#b9ecdf", 0.48, 12),
        (0.20, 0.82, 0.46, 0.36, "#ffd5c4", 0.48, -24),
        (0.50, 0.50, 0.34, 0.28, "#cfe6ff", 0.42, 0),
        (0.92, 0.62, 0.32, 0.28, "#ffd2e4", 0.40, 30),
    ],
    "sheen": ("#ffffff", 0.08),
}


def render(spec: dict) -> np.ndarray:
    w, h = WIDTH, HEIGHT
    yy, xx = np.mgrid[0:h, 0:w]
    u = xx / (w - 1)
    v = yy / (h - 1)

    top = hex_rgb(spec["base_top"])
    bottom = hex_rgb(spec["base_bottom"])
    t = (0.72 * v + 0.28 * u)[..., None]
    img = top * (1 - t) + bottom * t

    for cx, cy, rx, ry, color, strength, deg in spec["blobs"]:
        dx = (u - cx) * (w / h)  # work in isotropic coordinates (aspect-corrected)
        dy = v - cy
        rx_iso = rx * (w / h)
        ry_iso = ry
        a = math.radians(deg)
        xr = dx * math.cos(a) + dy * math.sin(a)
        yr = -dx * math.sin(a) + dy * math.cos(a)
        d2 = (xr / rx_iso) ** 2 + (yr / ry_iso) ** 2
        weight = np.exp(-0.5 * d2) * strength
        weight = np.clip(weight, 0.0, 0.85)[..., None]
        img = img * (1 - weight) + hex_rgb(color) * weight

    # One broad soft light band (the "liquid glass" sheen across the diagonal).
    sheen_color, sheen_strength = spec["sheen"]
    diag = ((u * 1.1 + v * 0.9) - 0.95) / 0.22
    sheen = np.exp(-0.5 * diag**2) * sheen_strength
    img = img * (1 - sheen[..., None]) + hex_rgb(sheen_color) * sheen[..., None]

    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def main() -> int:
    IMAGES.mkdir(parents=True, exist_ok=True)
    for name, spec in (("wallpaper-dark", DARK), ("wallpaper-light", LIGHT)):
        rgb = render(spec)
        out = IMAGES / f"{name}.png"
        Image.fromarray(rgb, "RGB").save(out, format="PNG", optimize=True)
        size = out.stat().st_size
        if size > MAX_BYTES:
            raise SystemExit(f"{out.name}: {size} bytes exceeds {MAX_BYTES} (8 MiB)")
        lum = luminance(rgb)
        print(
            f"{out.name}: {WIDTH}x{HEIGHT} {size} bytes "
            f"({size / 1024:.0f} KiB) luminance min={lum.min():.4f} "
            f"max={lum.max():.4f} mean={lum.mean():.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
