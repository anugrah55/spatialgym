"""Procedural scene sampler.

Every object gets a unique colour, so "the red cube" always names exactly one
object. Difficulty knobs live in :class:`SceneSpec`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .render import Obj, Scene

COLORS = {
    "red": (0.85, 0.15, 0.15),
    "blue": (0.15, 0.35, 0.90),
    "green": (0.15, 0.70, 0.25),
    "yellow": (0.95, 0.85, 0.15),
    "purple": (0.55, 0.25, 0.75),
    "orange": (0.95, 0.50, 0.10),
    "cyan": (0.10, 0.80, 0.85),
    "pink": (0.95, 0.50, 0.70),
    "white": (0.95, 0.95, 0.95),
    "black": (0.12, 0.12, 0.12),
    "brown": (0.50, 0.32, 0.18),
}
SHAPES = ("cube", "sphere", "cylinder", "plank")
WALL_COLOR = (0.55, 0.57, 0.60)


@dataclass
class SceneSpec:
    n_objects: int = 5
    n_walls: int = 0  # grey wall panels that create occlusion
    radius: float = 3.0  # objects are placed inside this disc
    min_gap: float = 0.35  # minimum free space between footprints (m)
    size_range: tuple = (0.35, 1.0)


def _footprint_radius(o: Obj) -> float:
    return float(np.hypot(o.size[0], o.size[2]) / 2)


def make_object(rng: np.random.Generator, color: str, shape: str, pos, spec: SceneSpec) -> Obj:
    lo, hi = spec.size_range
    s = float(rng.uniform(lo, hi))
    if shape == "cube":
        size, yaw = (s, s, s), float(rng.uniform(0, np.pi / 2))
        kind = "box"
    elif shape == "plank":  # long, low box
        size = (float(rng.uniform(lo, hi) * 1.6), float(rng.uniform(lo, hi) * 0.5), float(rng.uniform(lo, hi) * 0.6))
        yaw, kind = float(rng.uniform(0, np.pi)), "box"
    elif shape == "sphere":
        size, yaw, kind = (s, s, s), 0.0, "sphere"
    elif shape == "cylinder":
        r = float(rng.uniform(lo, hi) * 0.6)
        size, yaw, kind = (r, float(rng.uniform(lo, hi) * 1.8), r), 0.0, "cylinder"
    else:
        raise ValueError(shape)
    return Obj(name=f"{color} {shape}", shape=kind, color=COLORS[color], pos=tuple(pos), size=size, yaw=yaw)


def sample_scene(rng: np.random.Generator, spec: SceneSpec, shapes: Optional[List[str]] = None,
                 max_tries: int = 400) -> Scene:
    colors = list(COLORS)
    rng.shuffle(colors)
    objs: List[Obj] = []
    shapes = shapes or [SHAPES[int(rng.integers(len(SHAPES)))] for _ in range(spec.n_objects)]
    for i in range(spec.n_objects):
        for _ in range(max_tries):
            r = spec.radius * np.sqrt(rng.uniform())
            th = rng.uniform(0, 2 * np.pi)
            pos = (float(r * np.cos(th)), float(r * np.sin(th)))
            cand = make_object(rng, colors[i], shapes[i], pos, spec)
            ok = all(
                np.hypot(cand.pos[0] - o.pos[0], cand.pos[1] - o.pos[1])
                > _footprint_radius(cand) + _footprint_radius(o) + spec.min_gap
                for o in objs
            )
            if ok:
                objs.append(cand)
                break
        else:
            raise RuntimeError("could not place objects; lower n_objects or raise radius")
    for w in range(spec.n_walls):
        for _ in range(max_tries):
            r = spec.radius * float(rng.uniform(0.3, 0.9))
            th = rng.uniform(0, 2 * np.pi)
            yaw = float(rng.uniform(0, np.pi))
            cand = Obj(name=f"wall {w + 1}", shape="box", color=WALL_COLOR,
                       pos=(float(r * np.cos(th)), float(r * np.sin(th))),
                       size=(float(rng.uniform(1.2, 2.0)), float(rng.uniform(1.0, 1.6)), 0.12), yaw=yaw)
            ok = all(
                np.hypot(cand.pos[0] - o.pos[0], cand.pos[1] - o.pos[1])
                > _footprint_radius(cand) * 0.6 + _footprint_radius(o) + 0.2
                for o in objs
            )
            if ok:
                objs.append(cand)
                break
    return Scene(objects=objs)


def named_objects(scene: Scene) -> List[Obj]:
    """Objects a question may refer to (walls excluded)."""
    return [o for o in scene.objects if not o.name.startswith("wall")]
