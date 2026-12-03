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


def save_gif(frames, durations, path, colors=200, swatches=None):
    """Per-frame palettes by default. With `swatches`, one shared palette built from the frames plus those exact
    colours, so small UI accents (window dots, highlights) keep their colour instead of being merged away."""
    if swatches:
        thumbs = [f.convert("RGB").resize((f.width // 4, f.height // 4)) for f in frames[:: max(1, len(frames) // 8)]]
        sw = Image.new("RGB", (len(swatches) * 24, 24 * 6))
        ds = ImageDraw.Draw(sw)
        for k, c in enumerate(swatches):
            ds.rectangle((k * 24, 0, k * 24 + 23, 24 * 6), fill=c)
        mosaic = Image.new("RGB", (max(max(t.width for t in thumbs), sw.width), sum(t.height for t in thumbs) + sw.height))
        y = 0
        for t in thumbs:
            mosaic.paste(t, (0, y))
            y += t.height
        mosaic.paste(sw, (0, y))
        palimg = mosaic.quantize(colors=colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        pal = [f.convert("RGB").quantize(palette=palimg, dither=Image.Dither.NONE) for f in frames]
    else:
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


# ---------------------------------------------------------------- 2. episode replay (GIF)
def _b64img(b: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(b))).convert("RGB")


TOKEN = None


def _draw_code_line(d, x, y, line, f, max_w):
    """Minimal Python colouring: comments, strings, numbers, keywords, calls."""
    import re

    global TOKEN
    if TOKEN is None:
        TOKEN = re.compile(r"(#.*$)|('(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\")|(\b\d+(?:\.\d+)?\b)|"
                           r"(\b(?:for|in|if|else|elif|def|return|import|from|and|or|not|while|True|False|None)\b)|"
                           r"(\b[A-Za-z_]\w*(?=\())")
    colours = [DIM, (165, 214, 255), (121, 192, 255), (255, 123, 114), PURPLE]
    pos, cx = 0, x
    segs = []
    for m in TOKEN.finditer(line):
        if m.start() > pos:
            segs.append((line[pos:m.start()], TEXT))
        g = next(i for i in range(5) if m.group(i + 1) is not None)
        segs.append((m.group(0), colours[g]))
        pos = m.end()
    if pos < len(line):
        segs.append((line[pos:], TEXT))
    for s, col in segs:
        w = d.textlength(s, font=f)
        if cx + w > x + max_w:  # clip long lines with an ellipsis
            keep = s
            while keep and cx + d.textlength(keep + "…", font=f) > x + max_w:
                keep = keep[:-1]
            d.text((cx, y), keep + "…", font=f, fill=col)
            return
        d.text((cx, y), s, font=f, fill=col)
        cx += w


def _turn_of(code: str):
    import re

    m = re.search(r"look\(\s*(?:turn\s*=\s*)?(-?\d+(?:\.\d+)?)", code)
    return float(m.group(1)) if m else None


def episode(family: str = "count", kind: str = "win"):
    """Replay a real held-out episode of the GRPO-trained model (data: explainer/data/episodes.json)."""
    data = json.load(open(os.path.join(ROOT, "explainer", "data", "episodes.json")))
    e = next(x for x in data["episodes"] if x["family"] == family and x["kind"] == kind)
    ep, base = e["models"]["GRPO step 75"], e["models"]["Qwen3.5-4B base"]
    W, H = 1000, 590
    f_ui, f_ui_b, f_small = font(15, "Medium"), font(15, "Bold"), font(13, "Medium")
    f_q, f_code, f_big = font(17, "Semibold"), font(13, mono=True), font(22, "Bold")
    views = [_b64img(v) for v in ep["views"]]
    turns = [0.0]
    budget = 8

    def frame(step_i, code, output, status, views_now, turns_now, highlight):
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        # window chrome
        rounded(d, (0, 0, W - 1, 46), 0, fill=PANEL)
        for i, col in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
            d.ellipse((18 + i * 20, 17, 30 + i * 20, 29), fill=col)
        d.text((88, 14), f"SpatialGym  ·  level {e['level']}  ·  {family}  ·  seed {e['seed']}", font=f_ui, fill=TEXT)
        lbl = "GRPO-trained Qwen3.5-4B"
        d.text((W - 20 - d.textlength(lbl, font=f_ui_b), 14), lbl, font=f_ui_b, fill=BLUE)
        d.line((0, 46, W, 46), fill=BORDER)
        # main view + thumbnails
        main = views_now[highlight].resize((420, 420), Image.LANCZOS)
        img.paste(main, (20, 62))
        rounded(d, (19, 61, 441, 483), 6, outline=BORDER, width=2)
        d.text((28, 68), f"view {highlight}", font=f_small, fill=(255, 255, 255))
        # mini-map: where the camera has been (turn 0 = the first view), seen from above
        mx, my, r = 396, 438, 30
        d.ellipse((mx - r - 8, my - r - 8, mx + r + 8, my + r + 8), fill=(13, 17, 23))
        d.ellipse((mx - r, my - r, mx + r, my + r), outline=(110, 118, 129), width=1)
        d.ellipse((mx - 3, my - 3, mx + 3, my + 3), fill=(110, 118, 129))
        for j, t in enumerate(turns_now):
            if t is None:
                continue
            a = math.radians(t)
            px, py = mx + r * math.sin(a), my + r * math.cos(a)
            cur = j == highlight
            if cur:
                d.line((px, py, mx, my), fill=BLUE, width=2)
            rr = 5 if cur else 3
            d.ellipse((px - rr, py - rr, px + rr, py + rr), fill=BLUE if cur else (139, 148, 158))
        x = 20
        for j, v in enumerate(views_now[-6:]):
            jj = len(views_now) - len(views_now[-6:]) + j
            img.paste(v.resize((62, 62), Image.LANCZOS), (x, 500))
            rounded(d, (x - 1, 499, x + 63, 563), 4, outline=BLUE if jj == highlight else BORDER, width=2)
            x += 72
        # right column: task, cell, output
        rx, rw = 462, W - 462 - 20
        d.text((rx, 60), "TASK", font=f_small, fill=DIM)
        qy = 80
        for ln in textwrap.wrap(ep["question"], 58)[:3]:
            d.text((rx, qy), ln, font=f_q, fill=TEXT)
            qy += 24
        # budget pips
        d.text((rx, qy + 8), "cells", font=f_small, fill=DIM)
        for k in range(budget):
            px = rx + 44 + k * 16
            d.ellipse((px, qy + 11, px + 10, qy + 21), fill=BLUE if k < step_i else (48, 54, 61))
        looks_used = sum(1 for t in turns_now[1:] if t is not None)
        d.text((rx + 190, qy + 8), "looks", font=f_small, fill=DIM)
        for k in range(6):
            px = rx + 236 + k * 16
            d.ellipse((px, qy + 11, px + 10, qy + 21), fill=ORANGE if k < looks_used else (48, 54, 61))
        cy0 = qy + 40
        d.text((rx, cy0), f"CELL {step_i}/{budget}" if step_i else "CELL", font=f_small, fill=DIM)
        if status:
            d.text((rx + rw - d.textlength(status, font=f_small), cy0), status, font=f_small,
                   fill=GREEN if "done" in status else ORANGE)
        box_top, box_bot = cy0 + 20, 420
        rounded(d, (rx, box_top, rx + rw, box_bot), 6, fill=PANEL, outline=BORDER)
        lines = [ln.rstrip() for ln in code.strip("\n").split("\n")]
        while lines and not lines[0].strip():
            lines.pop(0)
        max_lines = (box_bot - box_top - 16) // 17
        if len(lines) > max_lines:
            lines = lines[:max_lines - 1] + [f"# … {len(lines) - max_lines + 1} more lines"]
        y = box_top + 9
        for ln in lines:
            _draw_code_line(d, rx + 12, y, ln, f_code, rw - 24)
            y += 17
        d.text((rx, 432), "OUTPUT", font=f_small, fill=DIM)
        rounded(d, (rx, 452, rx + rw, 563), 6, fill=(1, 4, 9), outline=BORDER)
        out_lines = [ln for ln in output.split("\n") if ln.strip() and not ln.startswith("[stdout]")][:5]
        y = 461
        for ln in out_lines:
            col = GREEN if ln.startswith("[answer") else (ORANGE if ln.startswith(("[new views]", "[warning]")) else DIM)
            while ln and d.textlength(ln, font=f_code) > rw - 24:
                ln = ln[:-2] + "…" if not ln.endswith("…") else ln[:-2] + "…"
            d.text((rx + 12, y), ln, font=f_code, fill=col)
            y += 19
        return img

    frames, durs = [], []
    vnow, tnow = views[:1], turns[:1]
    frames.append(frame(0, "# The agent sees the question and view 0.\n# Each step it writes ONE Python cell that runs\n"
                           "# in a persistent, sandboxed kernel with tools:\n#   depth(i), points(i), to_world(i, pts),\n"
                           "#   segment(i, text), look(turn, elevation, distance)\n# and finishes with answer(...).",
                        "", "", vnow, tnow, 0))
    durs.append(3800)
    vi = 1
    for k, st in enumerate(ep["steps"], start=1):
        t = _turn_of(st["code"])
        frames.append(frame(k, st["code"], "", "running…", vnow, tnow, len(vnow) - 1))
        durs.append(1300)
        for im in st["images"]:
            vnow = vnow + [_b64img(im)]
            tnow = tnow + [t]
            vi += 1
        done = "[answer received]" in st["output"]
        frames.append(frame(k, st["code"], st["output"], "done" if done else "", vnow, tnow, len(vnow) - 1))
        durs.append(2600 if st["images"] or done else 2000)
    # result card
    last = frames[-1].copy().convert("RGBA")
    card = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dc = ImageDraw.Draw(card)
    dc.rectangle((0, 0, W, H), fill=(1, 4, 9, 170))
    rounded(dc, (150, 170, 850, 420), 14, fill=(22, 27, 34, 250), outline=(48, 54, 61, 255), width=2)
    ok = (ep["score"] or 0) >= 0.5
    dc.text((190, 198), ("✓  " if ok else "✗  ") + f"score {ep['score']:.2f}", font=font(34, "Heavy"),
            fill=GREEN if ok else RED)
    dc.text((190, 252), f"answer  {json.dumps(ep['answer'])}", font=font(15, mono=True), fill=TEXT)
    dc.text((190, 276), f"truth   {json.dumps(ep['ground_truth'])}", font=font(15, mono=True), fill=DIM)
    dc.line((190, 312, 810, 312), fill=(48, 54, 61, 255))
    bs = base["score"] if not base["truncated"] else 0.0
    dc.text((190, 326), "Same scene, untrained Qwen3.5-4B:", font=f_ui_b, fill=TEXT)
    btxt = (f"answered {json.dumps(base['answer'])}  →  score {bs:.2f}" if base["answer"] is not None
            else "ran out of cells without answering  →  score 0.00")
    dc.text((190, 352), btxt, font=font(14, mono=True), fill=RED if bs < 0.5 else GREEN)
    if family == "count" and base["answer"] is not None:  # verified in its trace: its final note double-counts
        dc.text((190, 378), "(its final note: \"3 yellow spheres + 1 brown sphere\"; there are 2 yellow)",
                font=f_small, fill=DIM)
    frames.append(Image.alpha_composite(last, card).convert("RGB"))
    durs.append(6500)
    save_gif(frames, durs, os.path.join(OUT, f"episode_{family}.gif"), colors=256,
             swatches=[(255, 95, 86), (255, 189, 46), (39, 201, 63), BLUE, GREEN, RED, ORANGE, PURPLE, TEXT, DIM, BG,
                       PANEL, BORDER, (1, 4, 9), (165, 214, 255), (121, 192, 255), (255, 123, 114)])
    return frames


# ---------------------------------------------------------------- 3. what the tools return (tiles)
def _session(seed: int, level: int, family: str):
    """The kernel's own tool session, in-process: the exact arrays an agent gets (noise included)."""
    from spatialgym import SpatialGymCore
    from spatialgym.kernel import _Session

    core = SpatialGymCore()
    obs = core.reset(seed=seed, level=level, family=family)
    spec = core.kernel.spec
    core.close()
    return _Session(spec, []), obs


def _save(img: Image.Image, name: str):
    p = os.path.join(OUT, name)
    img.save(p, optimize=True)
    print(f"  {os.path.relpath(p, ROOT)}  {img.size[0]}x{img.size[1]}  {os.path.getsize(p) / 1e3:.0f} kB")


def tools(seed: int = 52003, level: int = 2):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sess, obs = _session(seed, level, "count")
    rgb = sess.renders[0].rgb
    _save(Image.fromarray(rgb), "tool_rgb.png")
    # depth(0): metric depth along the view axis (noisy at this level), sky = inf
    d = sess.depth(0)
    fin = np.isfinite(d)
    lo, hi = np.percentile(d[fin], [1, 99])
    cm = matplotlib.colormaps["magma_r"]
    dv = cm(np.clip((d - lo) / (hi - lo), 0, 1))[..., :3]
    dv[~fin] = np.array(BG) / 255
    _save(Image.fromarray((dv * 255).astype(np.uint8)), "tool_depth.png")
    # segment(0, word): one mask per visible instance, no identity
    word = "sphere" if any("sphere" in o.name for o in sess.spec.scene.objects) else "cube"
    masks = sess.segment(0, word)
    base = rgb.astype(float) * 0.48
    pal = [(88, 166, 255), (255, 166, 87), (63, 185, 80), (210, 168, 255), (248, 81, 73), (121, 192, 255)]
    for j, m in enumerate(masks):
        col = np.array(pal[j % len(pal)], float)
        base[m["mask"]] = rgb[m["mask"]] * 0.35 + col * 0.65
        edge = m["mask"] & ~(np.roll(m["mask"], 1, 0) & np.roll(m["mask"], -1, 0) & np.roll(m["mask"], 1, 1)
                             & np.roll(m["mask"], -1, 1))
        base[edge] = (255, 255, 255)
    _save(Image.fromarray(base.astype(np.uint8)), "tool_segment.png")
    # to_world(0, points(0)): every pixel lifted to world coordinates, seen from above
    wp = sess.to_world(0, sess.points(0))
    ok = np.isfinite(wp).all(-1)
    ids = sess.renders[0].ids
    ys, xs = np.nonzero(ok)
    sel = (ys % 2 == 0) & (xs % 2 == 0)
    floor = ids[ys, xs] == -1
    fig = plt.figure(figsize=(3.84, 3.84), dpi=100, facecolor=np.array(BG) / 255)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor=np.array(BG) / 255)
    fsel = sel & floor  # the floor, dim, so the objects (and the holes the walls cast) stand out
    ax.scatter(wp[ys[fsel], xs[fsel], 0], wp[ys[fsel], xs[fsel], 2], c=[(0.30, 0.33, 0.37)], s=0.8, marker="s",
               linewidths=0)
    osel = ~floor
    ax.scatter(wp[ys[osel], xs[osel], 0], wp[ys[osel], xs[osel], 2], c=rgb[ys[osel], xs[osel]] / 255, s=2.2,
               marker="s", linewidths=0)
    P = wp[ys[sel], xs[sel]]
    eye = sess.renders[0].camera.eye
    tgt = sess.renders[0].camera.target
    ax.plot([eye[0]], [eye[2]], marker="o", ms=7, color=np.array(BLUE) / 255)
    ax.annotate("", xy=(eye[0] + (tgt[0] - eye[0]) * 0.35, eye[2] + (tgt[2] - eye[2]) * 0.35),
                xytext=(eye[0], eye[2]), arrowprops=dict(arrowstyle="->", color=np.array(BLUE) / 255, lw=1.8))
    ax.text(eye[0], eye[2] + 0.55, "camera", color=np.array(BLUE) / 255, ha="center", fontsize=9)
    xr = (min(P[:, 0].min(), eye[0]) - 0.6, max(P[:, 0].max(), eye[0]) + 0.6)
    zr = (min(P[:, 2].min(), eye[2]) - 0.9, max(P[:, 2].max(), eye[2]) + 0.6)
    span = max(xr[1] - xr[0], zr[1] - zr[0]) / 2
    cx_, cz_ = sum(xr) / 2, sum(zr) / 2
    ax.set_xlim(cx_ - span, cx_ + span)
    ax.set_ylim(cz_ + span, cz_ - span)  # z towards the viewer at the bottom, like the camera image
    ax.set_aspect("equal")
    ax.axis("off")
    p = os.path.join(OUT, "tool_world.png")
    fig.savefig(p, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  {os.path.relpath(p, ROOT)}")
    # look(turn=120): a brand-new rendered view
    idx = sess._look(120, 30, 7.0)
    _save(Image.fromarray(sess.renders[idx].rgb), "tool_look.png")
    meta = {"seed": seed, "level": level, "segment_word": word, "n_masks": len(masks),
            "depth_range_m": [round(float(lo), 2), round(float(hi), 2)],
            "question": obs["text"].split("TASK: ")[1].split("\n")[0]}
    json.dump(meta, open(os.path.join(OUT, "tools.json"), "w"), indent=1)
    print("  ", meta)


# ---------------------------------------------------------------- 4. curriculum + task family tiles
def curriculum():
    info = {}
    for lv in range(4):
        scene, task = sample_task(50000 + 1000 * lv, lv, "count")
        _save(Image.fromarray(render(scene, task.initial_views[0]).rgb), f"level_{lv}.png")
        info[lv] = {"objects": LEVELS[lv]["scene"].n_objects, "walls": LEVELS[lv]["scene"].n_walls,
                    "tools": LEVELS[lv]["tools"], "question": task.question}
    json.dump(info, open(os.path.join(OUT, "levels.json"), "w"), indent=1)


def families(level: int = 2):
    from spatialgym.tasks import FAMILIES

    info = {}
    for k, fam in enumerate(FAMILIES):  # one held-out eval seed per family, so every tile is a different scene
        scene, task = sample_task(50000 + 1000 * level + k, level, fam)
        ims = [Image.fromarray(render(scene, c).rgb) for c in task.initial_views]
        if len(ims) == 1:
            tile = ims[0]
        else:  # rotation: the two views stacked, each cropped to the band that holds the objects, square overall
            tile = Image.new("RGB", (384, 384), BG)
            lab_f = font(17, "Semibold")
            for j, im in enumerate(ims[:2]):
                band = im.crop((0, 130, 384, 318))
                tile.paste(band, (0, j * 196))
                d = ImageDraw.Draw(tile)
                rounded(d, (8, j * 196 + 8, 84, j * 196 + 34), 9, fill=BG)
                d.text((17, j * 196 + 11), f"view {j}", font=lab_f, fill=(255, 255, 255))
        _save(tile, f"family_{fam}.png")
        info[fam] = {"question": task.question, "answer_format": task.answer_format, "truth": task.gt}
    json.dump(info, open(os.path.join(OUT, "families.json"), "w"), indent=1, default=str)
    for k, v in info.items():
        print(f"   {k}: {v['question']}")


# ---------------------------------------------------------------- 5. charts (light + dark, for <picture>)
THEMES = {
    "light": dict(bg="#ffffff", fg="#1f2328", muted="#59636e", grid="#d8dee4", blue="#0969da", green="#1a7f37",
                  orange="#bc4c00", gray="#8c959f", purple="#8250df", band="#ddf4ff"),
    "dark": dict(bg="#0d1117", fg="#e6edf3", muted="#9198a1", grid="#30363d", blue="#58a6ff", green="#3fb950",
                 orange="#ffa657", gray="#6e7681", purple="#d2a8ff", band="#16314f"),
}


def _style(plt, t):
    plt.rcParams.update({
        "font.family": "Helvetica Neue", "font.size": 12, "axes.edgecolor": t["grid"], "axes.labelcolor": t["muted"],
        "xtick.color": t["muted"], "ytick.color": t["muted"], "text.color": t["fg"], "axes.facecolor": t["bg"],
        "figure.facecolor": t["bg"], "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": t["grid"], "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
    })


def charts():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for name, t in THEMES.items():
        _style(plt, t)
        # (a) every agent on the same 192 held-out episodes
        rows = [("Guessing from the question", 0.083, t["gray"]), ("Qwen3.5-4B, untrained", 0.121, t["gray"]),
                ("Qwen3.5-4B + GRPO (75 steps)", 0.346, t["blue"]),
                ("Gemma-4-31B (12 cells, thinking)", 0.640, t["orange"]),
                ("Scripted expert, agent tools only", 0.935, t["green"])]
        fig, ax = plt.subplots(figsize=(9.6, 3.6), dpi=170)
        ys = np.arange(len(rows))[::-1]
        ax.barh(ys, [r[1] for r in rows], color=[r[2] for r in rows], height=0.62)
        for y, (lab, v, _c) in zip(ys, rows):
            ax.text(v + 0.012, y, f"{v:.2f}", va="center", fontsize=12, fontweight="bold", color=t["fg"])
        ax.set_yticks(ys, [r[0] for r in rows], fontsize=12.5, color=t["fg"])
        ax.set_xlim(0, 1.04)
        ax.set_xlabel("mean score over 192 held-out episodes (levels 0-3, six task families)")
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, f"chart_agents_{name}.png"))
        plt.close(fig)

        # (b) every evaluated checkpoint vs total GRPO steps
        series = [("round 1", t["blue"], [(0, .121), (75, .346)]),
                  ("round 2, no KL", t["orange"], [(75, .346), (100, .356), (125, .294)]),
                  ("KL 0.04 + mask", t["green"], [(75, .346), (100, .340), (125, .318), (150, .332), (175, .351)]),
                  ("KL 0.02 + mask", t["purple"], [(75, .346), (100, .370), (125, .369), (150, .321), (175, .322)]),
                  ("mask only, lr 5e-6", t["gray"], [(75, .346), (100, .303), (125, .357), (150, .311), (175, .310)])]
        fig, ax = plt.subplots(figsize=(9.6, 4.4), dpi=170)
        ax.axhspan(0.346 - 0.033, 0.346 + 0.033, color=t["band"], zorder=0, lw=0)
        for yref, lab, col in [(0.935, "scripted expert 0.94", t["green"]), (0.640, "Gemma-4-31B 0.64", t["orange"])]:
            ax.axhline(yref, color=col, ls=(0, (5, 4)), lw=1.3)
            ax.text(178, yref + 0.015, lab, ha="right", va="bottom", color=col, fontsize=11)
        for lab, col, pts in series:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "-o", color=col, lw=2.4, ms=6, label=lab)
        ax.text(3, 0.346 + 0.04, "±1 SE around step 75", color=t["muted"], fontsize=10)
        ax.set_xlim(-4, 182)
        ax.set_ylim(0, 1.0)
        ax.set_xticks([0, 25, 50, 75, 100, 125, 150, 175])
        ax.set_xlabel("total GRPO steps (Qwen3.5-4B, LoRA r32)")
        ax.set_ylabel("eval score")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=5, fontsize=10.5, labelcolor=t["fg"],
                  handlelength=1.6, columnspacing=1.2)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, f"chart_training_{name}.png"))
        plt.close(fig)

        # (c) the reproduction: paper vs ours
        fig, ax = plt.subplots(figsize=(9.6, 3.9), dpi=170)
        bench = ["MindCube", "MMSI-Bench"]
        vals = {"No-tool, paper": ([57.5, 37.9], None), "No-tool, ours": ([59.0, 36.0], [3.5, 3.4]),
                "SpatialClaw, paper": ([72.8, 51.3], None), "SpatialClaw, ours": ([73.5, 53.7], [3.1, 3.6])}
        cols = [t["gray"], t["gray"], t["blue"], t["blue"]]
        x = np.arange(2)
        wbar = 0.19
        for j, ((lab, (v, se)), col) in enumerate(zip(vals.items(), cols)):
            pos = x + (j - 1.5) * wbar * 1.08
            paper = "paper" in lab
            ax.bar(pos, v, wbar, color=t["bg"] if paper else col, edgecolor=col, linewidth=2, hatch="///" if paper else None,
                   label=lab, yerr=se, error_kw=dict(ecolor=t["fg"], capsize=4, lw=1.2))
            for p_, vv in zip(pos, v):
                ax.text(p_, vv + (4.6 if se else 1.4), f"{vv:.1f}", ha="center", fontsize=11, fontweight="bold",
                        color=t["fg"])
        ax.set_xticks(x, bench, fontsize=13, color=t["fg"])
        ax.set_ylim(0, 90)
        ax.set_ylabel("accuracy (%)")
        ax.grid(axis="x", visible=False)
        ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.14), fontsize=11, labelcolor=t["fg"])
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, f"chart_repro_{name}.png"))
        plt.close(fig)
    for f in sorted(os.listdir(OUT)):
        if f.startswith("chart_"):
            print(f"  docs/assets/{f}  {os.path.getsize(os.path.join(OUT, f)) / 1e3:.0f} kB")


# ---------------------------------------------------------------- 6. active perception: the agent's camera path
def flight(n_between: int = 12, S: int = 400):
    """Fly between the exact poses the trained agent chose with look() in the counting episode.
    look() orbits the scene centre, and view 0 sits at turn 0 on the same orbit, so the keyframes are exact."""
    data = json.load(open(os.path.join(ROOT, "explainer", "data", "episodes.json")))
    e = next(x for x in data["episodes"] if x["family"] == "count" and x["kind"] == "win")
    scene, task = sample_task(e["seed"], e["level"], "count")
    c0 = task.initial_views[0]
    rel = c0.eye - c0.target
    dist0 = float(np.linalg.norm(rel))
    el0 = float(np.degrees(np.arcsin(rel[1] / dist0)))
    keys = [(0.0, el0, dist0, "view 0  (given)")]
    for k, st in enumerate(e["models"]["GRPO step 75"]["steps"], start=1):
        t = _turn_of(st["code"])
        if t is not None:
            keys.append((t, 25.0, 6.5, f"view {len(keys)}  ·  cell {k}: look(turn={t:g})"))
    f_lab, f_small = font(16, "Semibold"), font(13, "Medium")

    def draw(turn, el, dist, label, visited):
        cam = orbit_camera(turn, el, dist, width=S, height=S)
        img = Image.fromarray(render(scene, cam).rgb).convert("RGBA")
        ov = Image.new("RGBA", (S, S))
        d = ImageDraw.Draw(ov)
        tw = d.textlength(label, font=f_lab)
        rounded(d, (10, 10, 30 + tw, 42), 10, fill=(13, 17, 23, 205))
        d.text((20, 16), label, font=f_lab, fill=(255, 255, 255, 255))
        mx, my, r = S - 52, S - 52, 30
        d.ellipse((mx - r - 10, my - r - 10, mx + r + 10, my + r + 10), fill=(13, 17, 23, 215))
        d.ellipse((mx - r, my - r, mx + r, my + r), outline=(139, 148, 158, 255), width=1)
        for vt in visited:
            a = math.radians(vt)
            px, py = mx + r * math.sin(a), my + r * math.cos(a)
            d.ellipse((px - 3, py - 3, px + 3, py + 3), fill=(139, 148, 158, 255))
        a = math.radians(turn)
        px, py = mx + r * math.sin(a), my + r * math.cos(a)
        d.line((px, py, mx, my), fill=BLUE + (255,), width=2)
        d.ellipse((px - 5, py - 5, px + 5, py + 5), fill=BLUE + (255,))
        return Image.alpha_composite(img, ov).convert("RGB")

    frames, durs, visited = [], [], []
    for i, (t, el, dist, lab) in enumerate(keys):
        if i > 0:
            t0, el_0, d0, _ = keys[i - 1]
            dt = ((t - t0 + 180) % 360) - 180  # shortest way round
            for s in range(1, n_between):
                u = s / n_between
                u = u * u * (3 - 2 * u)  # ease in and out
                frames.append(draw(t0 + dt * u, el_0 + (el - el_0) * u, d0 + (dist - d0) * u, lab, visited))
                durs.append(70)
        visited.append(t)
        frames.append(draw(t, el, dist, lab, visited))
        durs.append(1500 if i < len(keys) - 1 else 2600)
    save_gif(frames, durs, os.path.join(OUT, "camera_flight.gif"), colors=200)


# ---------------------------------------------------------------- 7. composed strips + diagrams (light + dark)
CARD = {
    "dark": dict(bg=(13, 17, 23), panel=(22, 27, 34), border=(48, 54, 61), text=(230, 237, 243), dim=(145, 152, 161),
                 blue=(88, 166, 255), green=(63, 185, 80), orange=(255, 166, 87), purple=(210, 168, 255),
                 code=(165, 214, 255)),
    "light": dict(bg=(255, 255, 255), panel=(246, 248, 250), border=(208, 215, 222), text=(31, 35, 40),
                  dim=(89, 99, 110), blue=(9, 105, 218), green=(26, 127, 55), orange=(188, 76, 0),
                  purple=(130, 80, 223), code=(10, 48, 105)),
}


def _wrap(d, text, f, width):
    lines, cur = [], ""
    for w in text.split():
        t = (cur + " " + w).strip()
        if d.textlength(t, font=f) <= width:
            cur = t
        else:
            lines.append(cur)
            cur = w
    return lines + ([cur] if cur else [])


def _strip(tiles, labels, captions, name, mono_labels=False, tile=260, gap=20, m=24, cap_px=27, lab_px=23):
    """Tiles in a row on a card. Sized for GitHub, which shows README images about 740-880 px wide: the type is
    large on the canvas so it stays readable after scaling down."""
    for theme, c in CARD.items():
        f_lab = font(lab_px, "Bold", mono=True) if mono_labels else font(lab_px + 4, "Bold")
        f_cap = font(cap_px, "Medium")
        line = int(cap_px * 1.28)
        W = m * 2 + len(tiles) * tile + (len(tiles) - 1) * gap
        probe = ImageDraw.Draw(Image.new("RGB", (10, 10)))
        cap_lines = [_wrap(probe, cap, f_cap, tile) for cap in captions]
        top = m + lab_px + 18
        H = top + tile + 14 + max(len(cl) for cl in cap_lines) * line + m
        img = Image.new("RGB", (W, H), c["bg"])
        d = ImageDraw.Draw(img)
        rounded(d, (0, 0, W - 1, H - 1), 18, fill=c["panel"], outline=c["border"], width=2)
        for k, (t, lab, cl) in enumerate(zip(tiles, labels, cap_lines)):
            x = m + k * (tile + gap)
            d.text((x, m), lab, font=f_lab, fill=c["code"] if mono_labels else c["text"])
            img.paste(t.resize((tile, tile), Image.LANCZOS), (x, top))
            rounded(d, (x - 1, top - 1, x + tile, top + tile), 8, outline=c["border"], width=2)
            y = top + tile + 12
            for ln in cl:
                d.text((x, y), ln, font=f_cap, fill=c["dim"])
                y += line
        _save(img, f"{name}_{theme}.png")


def strips():
    names = ["tool_rgb", "tool_depth", "tool_segment", "tool_world", "tool_look"]
    tiles = [Image.open(os.path.join(OUT, n + ".png")).convert("RGB") for n in names]
    _strip(tiles, ["views[0]", "depth(0)", 'segment(0,"sphere")', "to_world(0, pts)", "look(turn=120)"],
           ["the starting image", "depth in metres, noisy from level 1", "one mask per instance, no identity",
            "lifted to the world, from above: black = hidden", "a new view, costs 0.02"],
           "strip_tools", mono_labels=True)
    tiles = [Image.open(os.path.join(OUT, f"level_{k}.png")).convert("RGB") for k in range(4)]
    _strip(tiles, ["Level 0", "Level 1", "Level 2", "Level 3"],
           ["4 objects, exact tools", "5 objects, 1 wall, noisy tools", "7 objects, 2 walls, look-alikes",
            "8 objects, 3 walls, tight gaps"], "strip_levels", tile=300, cap_px=29, lab_px=26)


def _box(d, x, y, w, h, title, sub, c, accent, f_t, f_s, fill=None):
    rounded(d, (x, y, x + w, y + h), 16, fill=fill or c["panel"], outline=c["border"], width=2)
    d.rounded_rectangle((x, y, x + 8, y + h), radius=4, fill=accent)
    tx = x + 26
    lines = _wrap(d, title, f_t, w - 44)
    sub_lines = []
    for part in sub.split("\n"):
        sub_lines += _wrap(d, part, f_s, w - 44)
    lt, ls = int(f_t.size * 1.25), int(f_s.size * 1.3)
    total = len(lines) * lt + 6 + len(sub_lines) * ls
    yy = y + (h - total) // 2
    for ln in lines:
        d.text((tx, yy), ln, font=f_t, fill=c["text"])
        yy += lt
    yy += 6
    for ln in sub_lines:
        d.text((tx, yy), ln, font=f_s, fill=c["dim"])
        yy += ls


def _arrow(d, pts, col, width=4, head=14, both=False, dashed=False):
    pts = [tuple(map(float, p)) for p in pts]
    for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
        if dashed:
            L = math.hypot(x2 - x1, y2 - y1)
            n = max(1, int(L // 18))
            for i in range(0, n, 2):
                a, b = i / n, min(1, (i + 1) / n)
                d.line((x1 + (x2 - x1) * a, y1 + (y2 - y1) * a, x1 + (x2 - x1) * b, y1 + (y2 - y1) * b), fill=col,
                       width=width)
        else:
            d.line((x1, y1, x2, y2), fill=col, width=width)

    def tip(p_from, p_to):
        (x1, y1), (x2, y2) = p_from, p_to
        a = math.atan2(y2 - y1, x2 - x1)
        d.polygon([(x2, y2), (x2 - head * math.cos(a - 0.45), y2 - head * math.sin(a - 0.45)),
                   (x2 - head * math.cos(a + 0.45), y2 - head * math.sin(a + 0.45))], fill=col)

    tip(pts[-2], pts[-1])
    if both:
        tip(pts[1], pts[0])


def _label(d, x, y, text, c, f, col=None):
    w = d.textlength(text, font=f)
    rounded(d, (x - w / 2 - 10, y - 15, x + w / 2 + 10, y + 15), 10, fill=c["bg"], outline=c["border"], width=1)
    d.text((x - w / 2, y - 12), text, font=f, fill=col or c["dim"])


def diagrams():
    """Architecture (top to bottom) and the GRPO loop, on ~1100 px canvases so the type survives GitHub's scaling."""
    for theme, c in CARD.items():
        f_t, f_s, f_l, f_h, f_hs = font(30, "Bold"), font(23, "Medium"), font(21, "Semibold"), font(31, "Heavy"), font(22, "Medium")
        # ---- architecture
        W, H = 1100, 1195
        img = Image.new("RGB", (W, H), c["bg"])
        d = ImageDraw.Draw(img)
        d.text((25, 20), "CLIENTS", font=f_l, fill=c["dim"])
        clients = [("TRL GRPOTrainer", "environment_factory:\none env per rollout", c["blue"]),
                   ("Any VLM agent", "vLLM, HF router, any\nOpenAI-compatible API", c["orange"]),
                   ("Gradio playground", "play by hand, or watch\nthe scripted expert", c["purple"])]
        cxs = [25, 385, 745]
        for (t, s_, a), x in zip(clients, cxs):
            _box(d, x, 58, 330, 190, t, s_, c, a, f_t, f_s)
        sy0, sy1 = 330, 820
        for x in cxs:
            _arrow(d, [(x + 165, 250), (x + 165, sy0 - 3)], c["dim"], width=3, head=13, both=True)
        _label(d, 550, 290, "reset · step · state", c, f_l)
        rounded(d, (25, sy0, 1075, sy1), 22, fill=c["bg"], outline=c["blue"], width=3)
        d.text((50, sy0 + 20), "SpatialGym server", font=f_h, fill=c["text"])
        d.text((50, sy0 + 62), "OpenEnv · FastAPI + WebSocket · Docker", font=f_hs, fill=c["dim"])
        stages = [("Generator", "scene + question,\nmargin-checked\nanswer"),
                  ("Ray tracer", "pure numpy:\nRGB, exact depth,\ninstance ids"),
                  ("Kernel", "sandboxed Python:\ndepth, points,\nsegment, look"),
                  ("Scorer", "score − 0.02·looks\n− 0.01·(cells − 1)")]
        bw, gap = 228, 30
        sxs = [49 + k * (bw + gap) for k in range(4)]
        for (t, s_), x in zip(stages, sxs):
            _box(d, x, sy0 + 120, bw, 300, t, s_, c, c["green"], f_t, f_s)
        for x1, x2 in zip(sxs, sxs[1:]):
            _arrow(d, [(x1 + bw + 2, sy0 + 270), (x2 - 3, sy0 + 270)], c["dim"], width=3, head=12)
        # self-play
        py = 900
        d.text((25, py - 38), "SELF-PLAY", font=f_l, fill=c["dim"])
        _box(d, 25, py, 420, 200, "Verifier", "physically valid, and solved\nby the scripted expert\nwith the agent's tools?", c,
             c["orange"], f_t, f_s)
        _box(d, 655, py, 420, 200, "Designer LLM", "writes new scenes as JSON,\nrewarded when the\nsolver fails", c,
             c["orange"], f_t, f_s)
        _arrow(d, [(653, py + 100), (448, py + 100)], c["dim"], width=3, head=13)
        _label(d, 550, py + 70, "scene JSON", c, f_l)
        gx = sxs[0] + bw / 2
        _arrow(d, [(gx, py - 2), (gx, sy1 + 3)], c["green"], width=3, head=13)
        _label(d, gx + 70, (py + sy1) / 2, "accepted", c, f_l, col=c["green"])
        _arrow(d, [(235, py + 202), (235, py + 250), (865, py + 250), (865, py + 203)], c["orange"], width=3, head=12,
               dashed=True)
        _label(d, 550, py + 250, "designer reward: −0.2 invalid · 0 unfair · 1 − solver score", c, f_l,
               col=c["orange"])
        _save(img, f"diagram_architecture_{theme}.png")

        # ---- GRPO training loop: a two-row cycle
        W, H = 1100, 640
        img = Image.new("RGB", (W, H), c["bg"])
        d = ImageDraw.Draw(img)
        bw, bh = 320, 200
        X = [25, 390, 755]
        r1, r2 = 50, 390
        _box(d, X[0], r1, bw, bh, "Prompt row", "seed, level, family\nquestion + view 0", c, c["dim"], f_t, f_s)
        _box(d, X[1], r1, bw, bh, "8 rollouts", "Qwen3.5-4B + LoRA,\nsampled with vLLM", c, c["blue"], f_t, f_s)
        _box(d, X[2], r1, bw, bh, "SpatialGym", "one env per rollout,\nrun_python calls", c, c["green"], f_t, f_s)
        _box(d, X[2], r2, bw, bh, "Advantages", "each reward vs. the\nmean of its group", c, c["orange"], f_t, f_s)
        _box(d, X[1], r2, bw, bh, "LoRA update", "TRL GRPOTrainer,\nr = 32, lr 1e-5", c, c["purple"], f_t, f_s)
        mid1, mid2 = r1 + bh / 2, r2 + bh / 2
        _arrow(d, [(X[0] + bw + 2, mid1), (X[1] - 3, mid1)], c["dim"], width=3, head=13)
        _arrow(d, [(X[1] + bw + 2, mid1), (X[2] - 3, mid1)], c["dim"], width=3, head=13, both=True)
        _arrow(d, [(X[2] + bw / 2, r1 + bh + 2), (X[2] + bw / 2, r2 - 3)], c["dim"], width=3, head=13)
        _label(d, X[2] + bw / 2, (r1 + bh + r2) / 2, "rewards", c, f_l)
        _arrow(d, [(X[2] - 2, mid2), (X[1] + bw + 3, mid2)], c["dim"], width=3, head=13)
        _arrow(d, [(X[1] + bw / 2, r2 - 2), (X[1] + bw / 2, r1 + bh + 3)], c["purple"], width=3, head=13, dashed=True)
        _label(d, X[1] + bw / 2, (r1 + bh + r2) / 2, "next batch", c, f_l, col=c["purple"])
        rounded(d, (X[0], r2, X[0] + bw, r2 + bh), 16, outline=c["border"], width=2)
        d.text((X[0] + 22, r2 + 22), "THIS REPO'S RUN", font=f_l, fill=c["dim"])
        for k, ln in enumerate(["2 prompts × 8 rollouts", "per step, 8-cell budget", "75 steps:", "0.12 → 0.35"]):
            d.text((X[0] + 22, r2 + 60 + k * 32), ln, font=f_s if k < 3 else font(26, "Bold"),
                   fill=c["text"] if k == 3 else c["dim"])
        _save(img, f"diagram_training_{theme}.png")


ALL = {"hero": hero, "episode": episode, "tools": tools, "curriculum": curriculum, "families": families,
       "charts": charts, "flight": flight, "strips": strips, "diagrams": diagrams}

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for name in (sys.argv[1:] or list(ALL)):
        print(name)
        ALL[name]()
