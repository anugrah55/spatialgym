"""Question families with exact answers.

Each generator returns a :class:`Task` or ``None`` when the sampled scene cannot
give a question with a clear, unique answer (the caller then resamples). The
margin checks are what make the reward trustworthy: an answer is only ever
graded against a ground truth that is far from any decision boundary.

Scoring is designed so that guessing earns close to nothing:
- numbers are scored with mean relative accuracy (MRA, as in VSI-Bench);
- categorical questions come in *pairs* that must both be right;
- names are free-form (no A/B/C/D options to pick from).
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from .render import Camera, Scene, orbit_camera, render
from .scenes import named_objects

MRA_THRESHOLDS = np.arange(0.5, 0.96, 0.05)


def mra(pred: float, gt: float) -> float:
    if pred is None or not math.isfinite(pred) or gt == 0:
        return 0.0
    rel = abs(pred - gt) / abs(gt)
    return float(np.mean(rel < (1 - MRA_THRESHOLDS)))


def _num(x: Any) -> Optional[float]:
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return float(x)
    if isinstance(x, str):
        m = re.search(r"-?\d+(\.\d+)?", x)
        return float(m.group()) if m else None
    return None


def _norm(s: Any) -> str:
    return re.sub(r"[^a-z0-9 ]", "", str(s).lower()).replace("the ", "").strip()


@dataclass
class Task:
    family: str
    question: str
    answer_format: str  # shown to the agent
    gt: Any
    score_fn: Callable[[Any], float]
    initial_views: List[Camera]
    hidden_pose: bool = False  # True: the agent is not told where the initial views were taken
    meta: Dict[str, Any] = field(default_factory=dict)

    def score(self, answer: Any) -> float:
        try:
            return float(self.score_fn(answer))
        except Exception:
            return 0.0


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------


def floor_dist(a, b) -> float:
    return float(np.hypot(a.pos[0] - b.pos[0], a.pos[1] - b.pos[1]))


def visible_pixels(scene: Scene, cam: Camera) -> Dict[str, int]:
    r = render(scene, cam, shadows=False)
    out = {}
    for i, o in enumerate(scene.objects):
        out[o.name] = int((r.ids == i).sum())
    return out


def default_view(rng, elevation=(18, 32), distance=(6.0, 7.5)) -> Camera:
    return orbit_camera(0.0, float(rng.uniform(*elevation)), float(rng.uniform(*distance)))


def _all_visible(scene, cam, names, min_px=60) -> bool:
    vp = visible_pixels(scene, cam)
    return all(vp[n] >= min_px for n in names)


# ----------------------------------------------------------------------------
# families
# ----------------------------------------------------------------------------


def task_distance(rng, scene: Scene, level: int) -> Optional[Task]:
    """Two distances in one question; score = product of their MRAs (guessing floor ~0.1)."""
    objs = named_objects(scene)
    if len(objs) < 3:
        return None
    pairs = []
    for _ in range(20):
        a, b = rng.choice(len(objs), 2, replace=False)
        key = tuple(sorted((int(a), int(b))))
        if key not in [tuple(sorted(p)) for p in pairs]:
            pairs.append((int(a), int(b)))
        if len(pairs) == 2:
            break
    if len(pairs) < 2:
        return None
    (A, B), (C, D) = [(objs[i], objs[j]) for i, j in pairs]
    gt = [floor_dist(A, B), floor_dist(C, D)]
    cam = default_view(rng)
    if level == 0 and not _all_visible(scene, cam, [A.name, B.name, C.name, D.name]):
        return None
    q = (f"Measured between the centres of their footprints on the floor, (1) what is the distance in metres "
         f"between the {A.name} and the {B.name}, and (2) between the {C.name} and the {D.name}?")

    def score(ans):
        if isinstance(ans, str):
            ans = json.loads(ans)
        ans = list(ans)
        return mra(_num(ans[0]), gt[0]) * mra(_num(ans[1]), gt[1])

    return Task("distance", q, "a list of two numbers in metres, in the order asked, e.g. answer([2.4, 1.1])", gt,
                score, [cam], meta={"pairs": [[A.name, B.name], [C.name, D.name]]})

QUADRANTS = ["front-right", "front-left", "back-left", "back-right"]


def _egocentric(stand, face, target):
    h = np.array([face.pos[0] - stand.pos[0], face.pos[1] - stand.pos[1]])
    h = h / np.linalg.norm(h)
    v = np.array([target.pos[0] - stand.pos[0], target.pos[1] - stand.pos[1]])
    right = np.array([-h[1], h[0]])
    ang = math.degrees(math.atan2(-(v @ right), v @ h))  # + = to the left
    return ang


def _quadrant(ang):
    if 0 <= ang < 90:
        return "front-left"
    if ang >= 90:
        return "back-left"
    if -90 <= ang < 0:
        return "front-right"
    return "back-right"


def task_direction_pair(rng, scene: Scene, level: int) -> Optional[Task]:
    objs = named_objects(scene)
    if len(objs) < 4:
        return None
    idx = rng.choice(len(objs), 4, replace=False)
    S, F, C, D = (objs[i] for i in idx)
    margin = [20, 15, 12, 10][min(level, 3)]
    gts = {}
    for T in (C, D):
        ang = _egocentric(S, F, T)
        dists = [abs(ang - b) for b in (0, 90, -90, 180, -180)]
        if min(dists) < margin:
            return None
        gts[T.name] = _quadrant(ang)
    if len(set(gts.values())) < 2 and rng.uniform() < 0.7:
        return None  # prefer pairs whose answers differ
    q = (f"Imagine you are standing at the {S.name} and facing the {F.name}. "
         f"For each of the {C.name} and the {D.name}, say whether it is front-left, front-right, "
         f"back-left or back-right of you.")
    fmt = ('a dict from object name to direction, e.g. answer({"' + C.name + '": "back-left", "'
           + D.name + '": "front-right"})')

    def score(ans):
        if isinstance(ans, str):
            ans = json.loads(ans)
        got = {_norm(k): _norm(v) for k, v in dict(ans).items()}
        return float(all(got.get(_norm(k)) == _norm(v) for k, v in gts.items()))

    return Task("direction_pair", q, fmt, gts, score, [default_view(rng)],
                meta={"stand": S.name, "face": F.name})


def task_closest(rng, scene: Scene, level: int) -> Optional[Task]:
    objs = named_objects(scene)
    if len(objs) < 3:
        return None
    A = objs[int(rng.integers(len(objs)))]
    others = sorted((floor_dist(A, o), o.name) for o in objs if o is not A)
    ratio = [1.4, 1.3, 1.2, 1.15][min(level, 3)]
    if others[1][0] < others[0][0] * ratio:
        return None
    gt = others[0][1]
    q = f"Which object is closest to the {A.name} (centre to centre, measured on the floor)?"
    return Task("closest", q, 'the object name, e.g. answer("purple sphere")', gt,
                lambda ans: float(_norm(ans) == _norm(gt)), [default_view(rng)], meta={"a": A.name})


def task_count(rng, scene: Scene, level: int) -> Optional[Task]:
    """Count two shapes at once; both counts must be exact (guessing floor ~0.05)."""
    objs = named_objects(scene)
    by_shape: Dict[str, List] = {}
    for o in objs:
        by_shape.setdefault(o.name.split()[-1], []).append(o)
    shapes = [s for s in by_shape if len(by_shape[s]) >= 1]
    multi = [s for s in shapes if len(by_shape[s]) >= 2]
    if len(shapes) < 2 or not multi:
        return None
    s1 = multi[int(rng.integers(len(multi)))]
    rest = [s for s in shapes if s != s1]
    s2 = rest[int(rng.integers(len(rest)))]
    if level >= 2 and rng.uniform() < 0.7:
        # lookalikes: two objects of the counted shape share a colour, so they can only be told apart
        # (and not double counted across views) by where they are in 3D.
        a, b = rng.choice(len(by_shape[s1]), 2, replace=False)
        A, B = by_shape[s1][a], by_shape[s1][b]
        B.color, B.name = A.color, A.name
    cam = default_view(rng)
    vp = visible_pixels(scene, cam)
    hidden = sum(vp[o.name] < 40 for s in (s1, s2) for o in by_shape[s])
    if level >= 1 and hidden == 0:
        return None  # at level >= 1 at least one counted object is hidden from the first view
    plural = {"cube": "cubes", "sphere": "spheres", "cylinder": "cylinders", "plank": "planks"}
    gt = {plural[s1]: len(by_shape[s1]), plural[s2]: len(by_shape[s2])}
    q = (f"How many {plural[s1]} and how many {plural[s2]} are there in the whole scene? "
         f"Some may be hidden from the first view.")
    fmt = 'a dict, e.g. answer({"' + plural[s1] + '": 2, "' + plural[s2] + '": 1})'

    def score(ans):
        if isinstance(ans, str):
            ans = json.loads(ans)
        got = {_norm(k): _num(v) for k, v in dict(ans).items()}
        return float(all(got.get(_norm(k)) is not None and round(got[_norm(k)]) == v for k, v in gt.items()))

    return Task("count", q, fmt, gt, score, [cam],
                meta={"shapes": [s1, s2], "hidden_in_first_view": hidden,
                      "lookalikes": len({o.name for o in by_shape[s1]}) < len(by_shape[s1])})

def task_rotation(rng, scene: Scene, level: int) -> Optional[Task]:
    el = float(rng.uniform(18, 32))
    dist = float(rng.uniform(6.0, 7.5))
    lo, hi = [(60, 120), (40, 140), (30, 160), (20, 170)][min(level, 3)]
    delta = float(rng.uniform(lo, hi)) * (1 if rng.uniform() < 0.5 else -1)
    c1 = orbit_camera(0.0, el, dist)
    c2 = orbit_camera(delta, el, dist)
    gt = {"degrees": abs(delta), "direction": "counterclockwise" if delta > 0 else "clockwise"}
    q = ("You are given two views of the same scene. The camera orbited around the scene centre between "
         "view 0 and view 1, at the same height and distance. By how many degrees did it orbit, and in "
         "which direction as seen from above (clockwise or counterclockwise)?")
    fmt = 'a dict, e.g. answer({"degrees": 75, "direction": "clockwise"})'

    def score(ans):
        if isinstance(ans, str):
            ans = json.loads(ans)
        ok_dir = _norm(ans.get("direction", "")).replace(" ", "") == gt["direction"]
        return float(ok_dir) * mra(_num(ans.get("degrees")), gt["degrees"])

    return Task("rotation", q, fmt, gt, score, [c1, c2], hidden_pose=True, meta={"delta": delta})


def task_taller_pair(rng, scene: Scene, level: int) -> Optional[Task]:
    """Three real-world height comparisons; all must be right (guessing floor 1/8)."""
    objs = named_objects(scene)
    if len(objs) < 4:
        return None
    cam = default_view(rng)
    pairs, seen = [], set()
    for _ in range(60):
        i, j = (int(x) for x in rng.choice(len(objs), 2, replace=False))
        A, B = objs[i], objs[j]
        if (min(i, j), max(i, j)) in seen or max(A.height, B.height) < 1.2 * min(A.height, B.height):
            continue
        seen.add((min(i, j), max(i, j)))
        pairs.append((A, B))
        if len(pairs) == 3:
            break
    if len(pairs) < 3:
        return None
    gts = {f"{A.name} vs {B.name}": (A.name if A.height > B.height else B.name) for A, B in pairs}
    q = ("Answer three comparisons about real-world height (not how tall they look in the image): "
         + "; ".join(f"which is taller, the {A.name} or the {B.name}?" for A, B in pairs))
    keys = list(gts)
    fmt = ('a dict from comparison to the taller object, e.g. answer({"' + keys[0] + '": "...", "'
           + keys[1] + '": "...", "' + keys[2] + '": "..."})')

    def score(ans):
        if isinstance(ans, str):
            ans = json.loads(ans)
        got = {_norm(k): _norm(v) for k, v in dict(ans).items()}
        return float(all(got.get(_norm(k)) == _norm(v) for k, v in gts.items()))

    return Task("taller_pair", q, fmt, gts, score, [cam])

FAMILIES = {
    "distance": task_distance,
    "direction_pair": task_direction_pair,
    "closest": task_closest,
    "count": task_count,
    "rotation": task_rotation,
    "taller_pair": task_taller_pair,
}
