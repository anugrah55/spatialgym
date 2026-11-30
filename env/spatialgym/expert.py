"""Scripted expert: solves every family *through the agent's kernel API only*.

It never touches the scene or ground truth directly, so its success rate is an
honest check that tasks are solvable with the tools, and its cells are usable as
demonstrations (e.g. SFT warm-start before RL).
"""

from __future__ import annotations

from typing import List

PRELUDE = r'''
import numpy as np, math, json
COLORS = ["red","blue","green","yellow","purple","orange","cyan","pink","white","black","brown"]
SHAPES = ["cube","sphere","cylinder","plank"]

def world_centroids(i, query):
    """3D floor-centroid and top height of each instance matching `query` in view i (known pose)."""
    out = []
    P = to_world(i, points(i))
    for s in segment(i, query):
        p = P[s["mask"]]
        p = p[np.isfinite(p).all(1)]
        if len(p) < 10:
            continue
        out.append({"xz": np.median(p[:, [0, 2]], 0), "top": float(np.percentile(p[:, 1], 98)), "n": len(p)})
    return out

def cam_centroids(i, query):
    out = []
    P = points(i)
    for s in segment(i, query):
        p = P[s["mask"]]
        p = p[np.isfinite(p).all(1)]
        if len(p) < 10:
            continue
        out.append(np.median(p, 0))
    return out

def survey(turns=(0, 120, 240), elevation=40, distance=8.0):
    """View indices with known pose covering the scene."""
    idx = [0]
    for t in turns:
        if t == 0:
            continue
        idx.append(look(t, elevation, distance))
    return idx

def locate(name, idx):
    """Best floor position + height for a uniquely named object, merging views."""
    best = None
    for i in idx:
        c = world_centroids(i, name)
        if c:
            c = max(c, key=lambda d: d["n"])
            if best is None or c["n"] > best["n"]:
                best = c
    return best

def all_objects(idx):
    found = {}
    for col in COLORS:
        for sh in SHAPES:
            name = col + " " + sh
            o = locate(name, idx)
            if o is not None:
                found[name] = o
    return found
'''


def _q(s: str) -> str:
    return repr(s)


def expert_cells(family: str, meta: dict, question: str) -> List[str]:
    if family == "distance":
        pairs = meta["pairs"]
        return [PRELUDE + f'''
idx = [0]
names = {sorted({n for p in pairs for n in p})!r}
loc = {{n: locate(n, idx) for n in names}}
if any(v is None for v in loc.values()):
    idx = survey()
    loc = {{n: locate(n, idx) for n in names}}
answer([float(np.linalg.norm(loc[a]["xz"] - loc[b]["xz"])) for a, b in {pairs!r}])
''']
    if family == "closest":
        a = meta["a"]
        return [PRELUDE + f'''
idx = survey()
objs = all_objects(idx)
A = objs.pop({_q(a)})
best = min(objs, key=lambda n: np.linalg.norm(objs[n]["xz"] - A["xz"]))
answer(best)
''']
    if family == "direction_pair":
        s, f = meta["stand"], meta["face"]
        # the two target names are the ones mentioned after "For each of the"
        tail = question.split("For each of the ", 1)[1]
        c = tail.split(" and the ", 1)[0]
        d = tail.split(" and the ", 1)[1].split(",", 1)[0]
        return [PRELUDE + f'''
idx = survey()
S, F = locate({_q(s)}, idx)["xz"], locate({_q(f)}, idx)["xz"]
h = (F - S) / np.linalg.norm(F - S)
right = np.array([-h[1], h[0]])
res = {{}}
for name in [{_q(c)}, {_q(d)}]:
    v = locate(name, idx)["xz"] - S
    fwd, side = v @ h, v @ right
    res[name] = ("front" if fwd > 0 else "back") + "-" + ("right" if side > 0 else "left")
print(res)
answer(res)
''']
    if family == "count":
        shapes = meta["shapes"]
        plural = {"cube": "cubes", "sphere": "spheres", "cylinder": "cylinders", "plank": "planks"}
        return [PRELUDE + f'''
idx = survey(turns=(0, 90, 180, 270), elevation=55, distance=9.0)
def count(shape):
    clusters = []  # each: xz running mean + set of views it was seen in
    for i in idx:
        dets = [c["xz"] for c in world_centroids(i, shape)]
        used = set()
        for p in dets:
            # two detections in the same view are always different objects (cannot-link)
            cand = [(np.linalg.norm(cl["xz"] - p), k) for k, cl in enumerate(clusters)
                    if i not in cl["views"] and k not in used]
            cand = [c for c in cand if c[0] < 0.9]
            if cand:
                _, k = min(cand)
                cl = clusters[k]; m = len(cl["views"])
                cl["xz"] = (cl["xz"] * m + p) / (m + 1); cl["views"].add(i); used.add(k)
            else:
                clusters.append({{"xz": p, "views": {{i}}}}); used.add(len(clusters) - 1)
    return len(clusters)
res = {{{plural[shapes[0]]!r}: count({shapes[0]!r}), {plural[shapes[1]]!r}: count({shapes[1]!r})}}
print(res)
answer(res)
''']
    if family == "rotation":
        return [PRELUDE + r'''
# world positions of every object from view 0 (known pose), camera-frame positions in view 1
W, C = {}, {}
for col in COLORS:
    for sh in SHAPES:
        n = col + " " + sh
        w = world_centroids(0, n); c = cam_centroids(1, n)
        if len(w) == 1 and len(c) == 1:
            W[n] = w[0]["xz"]; C[n] = c[0]
names = sorted(W)
print("matched", names)
# camera-frame (x right, z forward) vs world floor (x, z): find yaw by least squares (2D Kabsch)
cw = np.array([[C[n][0], C[n][2]] for n in names]); ww = np.array([W[n] for n in names])
best = None
for yaw in np.radians(np.arange(-180, 180, 0.5)):
    # camera forward on the floor for an orbit camera at azimuth a is (-sin a, -cos a), right is (cos a, -sin a)
    rx, rz = np.cos(yaw), -np.sin(yaw)
    fx, fz = -np.sin(yaw), -np.cos(yaw)
    pred = cw[:, :1] * np.array([rx, rz]) + cw[:, 1:2] * np.array([fx, fz])
    off = (ww - pred).mean(0)
    err = np.square(ww - (pred + off)).sum()
    if best is None or err < best[0]:
        best = (err, yaw)
deg = math.degrees(best[1])
deg = (deg + 180) % 360 - 180
answer({"degrees": abs(deg), "direction": "counterclockwise" if deg > 0 else "clockwise"})
''']
    if family == "taller_pair":
        comps = [c.strip() for c in question.split(": ", 1)[1].split(";")]
        pairs = []
        for c in comps:
            body = c.replace("which is taller, the ", "").rstrip("?")
            a, b = body.split(" or the ")
            pairs.append((a.strip(), b.strip()))
        return [PRELUDE + f'''
idx = survey()
res = {{}}
for a, b in {pairs!r}:
    A, B = locate(a, idx), locate(b, idx)
    res[a + " vs " + b] = a if A["top"] > B["top"] else b
print(res)
answer(res)
''']
    raise ValueError(family)
