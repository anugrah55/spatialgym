"""Designer side of SpatialGym self-play: a policy writes scenes, a verifier keeps it honest.

The designer submits a scene as JSON. The verifier

1. checks it is physically valid (inside the arena, no overlapping footprints, sizes in range,
   unique colours, at most 3 walls, 3-9 objects),
2. samples a question on it with the regular task generators (margin checks included), and
3. requires the scripted expert to solve it *through the agent tools* (score >= 0.8).

Only then is the solver run. Designer reward = 1 - mean solver score on verified scenes, -0.2 for scenes
the verifier rejects, and 0 for scenes the expert cannot solve (impossible or ambiguous scenes earn
nothing). So the designer is paid for scenes that are hard *for the solver* but fair.

    {"objects": [{"color": "red", "shape": "cube", "x": 0.5, "z": -1.0, "size": 0.6, "yaw": 30}, ...],
     "walls":   [{"x": 1.0, "z": 0.5, "length": 1.6, "height": 1.3, "yaw": 90}],
     "family":  "count"}
"""

from __future__ import annotations

import json
import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .core import Budget, SpatialGymCore
from .expert import expert_cells
from .render import Obj, Scene
from .scenes import COLORS, WALL_COLOR, _footprint_radius
from .tasks import FAMILIES

DESIGNER_PROMPT = f"""\
You are the scene DESIGNER in SpatialGym. Write one 3D scene (JSON) that a vision-language agent will
probably get WRONG, but that is still fair: a careful agent using depth, segmentation and extra camera
views must be able to solve it. Unfair scenes earn nothing.

Rules (scenes breaking them are rejected, reward -0.2):
- 3 to 9 objects; colours from {sorted(COLORS)}; shapes cube, sphere, cylinder, plank.
- Every object has a different colour.
- Positions x, z in metres with x^2 + z^2 <= 3.3^2.
- No overlaps: for every two objects, distance between centres >= r1 + r2 + 0.25, where the footprint radius r is
  cube 0.71*size, sphere 0.71*size, cylinder 0.32*size + 0.07, plank 0.79*size + 0.03.
  For a wall r = 0.28*length (and only 0.05 m of extra clearance is needed next to a wall).
- size: 0.3-1.0 (cube edge / sphere diameter / plank length scale / cylinder height scale); yaw in degrees.
- Up to 3 grey walls: x, z, length 1.0-2.0, height 0.8-1.6, yaw in degrees. Walls may hide objects.
- family: one of {list(FAMILIES)}. The question itself is generated for you on your scene.
The first camera looks at the scene centre from +z (azimuth 0), about 6-7 m away, 18-32 deg up.

Format example (reply with ONLY one JSON object like this):
{{"objects": [{{"color": "red", "shape": "cube", "x": 0.5, "z": -1.0, "size": 0.6, "yaw": 30}},
             {{"color": "blue", "shape": "cylinder", "x": -1.2, "z": 0.8, "size": 0.7}}],
 "walls": [{{"x": 1.0, "z": 0.5, "length": 1.6, "height": 1.3, "yaw": 90}}],
 "family": "count"}}
"""


def _xz(o: Dict[str, Any], what: str):
    if "x" in o and "z" in o:
        return float(o["x"]), float(o["z"])
    if "position" in o and len(o["position"]) >= 2:  # common alias
        p = o["position"]
        return float(p[0]), float(p[-1] if len(p) == 2 else p[2])
    raise ValueError(f"{what}: needs numeric 'x' and 'z'")


def _obj_from_spec(o: Dict[str, Any], idx: int) -> Obj:
    for k in ("color", "shape"):
        if k not in o:
            raise ValueError(f"object {idx}: missing '{k}'")
    color, shape = str(o["color"]).lower(), str(o["shape"]).lower()
    if color not in COLORS:
        raise ValueError(f"object {idx}: unknown colour {color!r}")
    s = float(o.get("size", 0.6))
    if not 0.3 <= s <= 1.0:
        raise ValueError(f"object {idx}: size {s} out of range 0.3-1.0")
    yaw = math.radians(float(o.get("yaw", 0.0)))
    if shape == "cube":
        size, kind = (s, s, s), "box"
    elif shape == "sphere":
        size, kind, yaw = (s, s, s), "sphere", 0.0
    elif shape == "cylinder":
        size, kind, yaw = (0.45 * s + 0.1, 1.6 * s, 0.45 * s + 0.1), "cylinder", 0.0
    elif shape == "plank":
        size, kind = (1.5 * s, 0.3 * s + 0.05, 0.45 * s + 0.05), "box"
    else:
        raise ValueError(f"object {idx}: unknown shape {shape!r}")
    return Obj(name=f"{color} {shape}", shape=kind, color=COLORS[color],
               pos=_xz(o, f"object {idx}"), size=size, yaw=yaw)


def build_scene(spec: Dict[str, Any]) -> Tuple[Scene, str]:
    objs_spec = list(spec.get("objects", []))
    if not 3 <= len(objs_spec) <= 9:
        raise ValueError(f"need 3-9 objects, got {len(objs_spec)}")
    objs = [_obj_from_spec(o, i) for i, o in enumerate(objs_spec)]
    colors = [o.name.split()[0] for o in objs]
    if len(set(colors)) != len(colors):
        raise ValueError("every object must have a different colour")
    walls = list(spec.get("walls", []))
    if len(walls) > 3:
        raise ValueError("at most 3 walls")
    for k, w in enumerate(walls):
        L, H = float(w.get("length", 1.5)), float(w.get("height", 1.2))
        if not (1.0 <= L <= 2.0 and 0.8 <= H <= 1.6):
            raise ValueError(f"wall {k}: length 1.0-2.0 and height 0.8-1.6")
        objs.append(Obj(name=f"wall {k + 1}", shape="box", color=WALL_COLOR, pos=_xz(w, f"wall {k + 1}"),
                        size=(L, H, 0.12), yaw=math.radians(float(w.get("yaw", 0.0)))))
    for o in objs:
        if math.hypot(*o.pos) > 3.3 + (0.6 if o.name.startswith("wall") else 0):
            raise ValueError(f"{o.name} is outside the arena")
    for i in range(len(objs)):
        for j in range(i + 1, len(objs)):
            a, b = objs[i], objs[j]
            gap = 0.05 if (a.name.startswith("wall") or b.name.startswith("wall")) else 0.25
            fa = _footprint_radius(a) * (0.55 if a.name.startswith("wall") else 1)
            fb = _footprint_radius(b) * (0.55 if b.name.startswith("wall") else 1)
            if math.hypot(a.pos[0] - b.pos[0], a.pos[1] - b.pos[1]) < fa + fb + gap:
                raise ValueError(f"{a.name} and {b.name} overlap")
    family = str(spec.get("family", ""))
    if family not in FAMILIES:
        raise ValueError(f"family must be one of {list(FAMILIES)}")
    return Scene(objects=objs), family


def parse_design(text: str) -> Dict[str, Any]:
    t = text.strip()
    if "```" in t:
        t = t.split("```")[1]
        t = t[4:] if t.startswith("json") else t
    i, j = t.find("{"), t.rfind("}")
    return json.loads(t[i:j + 1])


class FixedSceneCore(SpatialGymCore):
    """SpatialGymCore whose scene comes from a designer instead of the sampler."""

    def __init__(self, scene: Scene, family: str, level: int = 3, **kw):
        super().__init__(**kw)
        self._fixed = (scene, family, level)

    def sample_fn(self, seed_, level_, family_=None, max_tries=200):
        import copy

        scene, fam, lvl = self._fixed
        rng = np.random.default_rng(seed_)
        for _ in range(max_tries):
            sc = copy.deepcopy(scene)
            task = FAMILIES[fam](rng, sc, lvl)
            if task is not None:
                return sc, task
        raise RuntimeError("the task generator could not ask a clear question on this scene")

    def reset(self, seed: Optional[int] = None, level: int = 3, family: Optional[str] = None,
              tools: Optional[str] = None):
        _, fam, lvl = self._fixed
        return super().reset(seed=seed, level=lvl, family=fam, tools=tools)


def verify_and_score(design_text: str, solver: Optional[Callable[[Callable[[], SpatialGymCore], int], float]] = None,
                     n_solver: int = 2, seed: int = 0) -> Dict[str, Any]:
    """Returns {"verdict", "reward", "reason", "expert_score", "solver_scores"}.

    ``solver(env_factory, seed) -> score`` plays one episode on the designed scene.
    """
    try:
        spec = parse_design(design_text)
        scene, family = build_scene(spec)
    except Exception as e:  # invalid JSON or rule violation
        return {"verdict": "rejected", "reward": -0.2, "reason": str(e)[:300]}

    def factory():
        return FixedSceneCore(scene, family, budget=Budget())

    try:
        env = factory()
        env.reset(seed=seed)
    except Exception as e:
        return {"verdict": "rejected", "reward": -0.2, "reason": f"no clear question on this scene: {e}"[:300]}
    task = env.task
    o = None
    for cell in expert_cells(task.family, task.meta, task.question):
        o = env.step(cell)
        if o["done"]:
            break
    env.close()
    expert = float(o["info"].get("score", 0.0)) if o else 0.0
    if expert < 0.8:
        return {"verdict": "unfair", "reward": 0.0, "expert_score": expert, "family": family,
                "reason": "the scripted expert could not solve it with the tools"}
    if solver is None:
        return {"verdict": "verified", "reward": None, "expert_score": expert, "family": family}
    scores = [float(solver(factory, seed)) for _ in range(n_solver)]
    return {"verdict": "verified", "reward": 1.0 - float(np.mean(scores)), "expert_score": expert,
            "solver_scores": scores, "family": family, "question": task.question}
