"""Generate the README visuals from the environment itself (nothing hand-drawn, nothing staged).

    python scripts/make_readme_assets.py            # everything
    python scripts/make_readme_assets.py hero tools  # a subset

Needs numpy, pillow and matplotlib. Fonts: macOS system fonts, falling back to PIL's default font.
Outputs go to docs/assets/.
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
import sys
import textwrap

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "env"))
OUT = os.path.join(ROOT, "docs", "assets")

from spatialgym.core import LEVELS, sample_task  # noqa: E402
from spatialgym.render import Camera, render, orbit_camera  # noqa: E402

# ---------------------------------------------------------------- fonts and colours
SANS = "/System/Library/Fonts/SFNS.ttf"
MONO = "/System/Library/Fonts/Menlo.ttc"


def font(size: int, weight: str = "Regular", mono: bool = False):
    try:
        if mono:
            return ImageFont.truetype(MONO, size, index=1 if weight == "Bold" else 0)
        f = ImageFont.truetype(SANS, size)
        f.set_variation_by_name(weight)
        return f
    except Exception:
        return ImageFont.load_default()


# GitHub dark palette, used for the "screen" style assets (they read well on light and dark pages alike)
BG, PANEL, BORDER = (13, 17, 23), (22, 27, 34), (48, 54, 61)
TEXT, DIM, BLUE = (230, 237, 243), (139, 148, 158), (88, 166, 255)
GREEN, RED, PURPLE, ORANGE = (63, 185, 80), (248, 81, 73), (210, 168, 255), (255, 166, 87)


def save_gif(frames, durations, path, colors=200):
    pal = [f.convert("RGB").quantize(colors=colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
           for f in frames]
    pal[0].save(path, save_all=True, append_images=pal[1:], duration=durations, loop=0, optimize=True,
                disposal=2)
    print(f"  {os.path.relpath(path, ROOT)}  {len(frames)} frames  {os.path.getsize(path) / 1e6:.2f} MB")


def rounded(draw, box, r, fill=None, outline=None, width=1):
    draw.rounded_rectangle(box, radius=r, fill=fill, outline=outline, width=width)


def scene_center(scene) -> np.ndarray:
    pts = np.array([[o.pos[0], o.pos[1]] for o in scene.objects], dtype=float)
    c = pts.mean(axis=0)
    return np.array([c[0], 0.45, c[1]])


# ---------------------------------------------------------------- 1. hero banner (orbit GIF)
def hero(n_frames: int = 60, W: int = 1000, H: int = 360):
    """A slow orbit around a real level-3 scene (the one in the episode GIF), with the title on the left."""
    scene, _ = sample_task(53000, 3, "count")
    c = scene_center(scene)
    frames = []
    title_f, tag_f, chip_f, small_f = font(70, "Heavy"), font(23, "Medium"), font(16, "Semibold"), font(15)
    # text layer drawn once (translucent shapes need their own layer, then alpha_composite)
    sd = np.zeros((H, W, 4), dtype=np.uint8)
    # solid panel behind the text with a short soft edge: few unique colours, so no banding and a smaller GIF
    xs = np.arange(W) / W
    alpha = np.clip((0.70 - xs) / 0.14, 0, 1) ** 1.6 * 246
    sd[..., :3] = (10, 14, 30)
    sd[..., 3] = alpha[None, :].astype(np.uint8)
    overlay = Image.fromarray(sd, "RGBA")
    d = ImageDraw.Draw(overlay)
    x0 = 44
    d.text((x0, 50), "SpatialGym", font=title_f, fill=(255, 255, 255, 255))
    d.text((x0 + 3, 140), "Train and test VLM agents on 3D spatial reasoning:", font=tag_f, fill=(222, 230, 255, 255))
    d.text((x0 + 3, 170), "Python in, a camera to move, exact answers out.", font=tag_f, fill=(222, 230, 255, 255))
    chips = Image.new("RGBA", (W, H))
    dc = ImageDraw.Draw(chips)
    cx = x0
    for chip in ["code as action", "active camera", "exact ground truth", "OpenEnv"]:
        w = dc.textlength(chip, font=chip_f) + 26
        rounded(dc, (cx, 222, cx + w, 254), 16, fill=(255, 255, 255, 38), outline=(255, 255, 255, 120))
        dc.text((cx + 13, 229), chip, font=chip_f, fill=(255, 255, 255, 255))
        cx += w + 10
    dc.text((x0 + 2, 300), "built on a verified reproduction of SpatialClaw (NeurIPS 2026)", font=small_f,
            fill=(178, 190, 228, 255))
    overlay = Image.alpha_composite(overlay, chips)
    for k in range(n_frames):
        az = 20 + 360.0 * k / n_frames
        cam = orbit_camera(az, 26, 14.2, target=tuple(c), width=W, height=H, fov_deg=34)
        # shift the look-at point to the camera's left, so the scene sits in the right part of the frame
        f = cam.target - cam.eye
        f /= np.linalg.norm(f)
        right = np.cross(f, np.array([0.0, 1.0, 0.0]))
        right /= np.linalg.norm(right)
        cam = Camera(eye=cam.eye, target=cam.target - right * 5.6, width=W, height=H, fov_deg=34)
        img = Image.fromarray(render(scene, cam).rgb).convert("RGBA")
        frames.append(Image.alpha_composite(img, overlay).convert("RGB"))
    save_gif(frames, [80] * n_frames, os.path.join(OUT, "hero.gif"))


ALL = {"hero": hero}

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for name in (sys.argv[1:] or list(ALL)):
        print(name)
        ALL[name]()
