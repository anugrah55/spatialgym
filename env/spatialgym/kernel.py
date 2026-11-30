"""Persistent, sandboxed Python kernel: SpatialClaw's code-as-action interface.

Each episode owns one child process that keeps a namespace alive across steps
(variables, masks and point maps persist, as in the paper's persistent Jupyter
kernel). Agent code is AST-checked, run with restricted builtins and a per-cell
timeout; a timeout kills the process and starts a fresh one with the same views.
"""

from __future__ import annotations

import ast
import base64
import contextlib
import io
import multiprocessing as mp
import traceback
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np

ALLOWED_IMPORTS = {"numpy", "math", "itertools", "collections", "heapq", "statistics", "functools", "json"}
BANNED_NAMES = {"open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars", "input",
                "breakpoint", "exit", "quit", "memoryview", "getattr", "setattr", "delattr", "help"}

TOOLS_DOC = """\
Kernel API (variables persist between steps):
  views                  list of RGB images (numpy uint8, HxWx3) you have so far; views[0] is the first view
  show(*items)           attach images to your next observation: view indices or arrays (max 4 per step)
  look(turn, elevation=25, distance=6.5) -> int   (elevation 5-60 deg, distance 3-12 m)
                         render a NEW view: orbit the camera `turn` degrees counterclockwise (seen from above)
                         from where view 0 was taken, around the scene centre. Costs reward. Returns its index.
  pose(i) -> dict|None   {"turn", "elevation", "distance"} of view i, or None if not given to you
  depth(i) -> HxW float  metric depth along the view axis (metres), inf for sky        [tool]
  points(i) -> HxWx3     camera-frame 3D points: x right, y up, z forward (metres)       [tool]
  to_world(i, pts) -> ..x3  camera-frame points of a known-pose view -> world frame (y up, floor y=0) [tool]
  segment(i, text) -> list of {"label", "mask", "pixels"}   one instance mask per visible object matching
                         `text` (colour and/or shape words, e.g. "red", "cylinder", "red cube"). Masks carry
                         no identity: the same object seen in two views is NOT linked for you.  [tool]
  answer(value)          submit your final answer and end the episode
Allowed imports: numpy (as np is preloaded), math, itertools, collections, heapq, statistics, functools, json.
The floor is tiled with 0.5 m squares. Object shapes are cube, sphere, cylinder and plank (a long, low box);
every object has one colour. Grey wall panels are obstacles, not objects, and are never counted or asked about.
"""


class SandboxError(Exception):
    pass


def check_code(code: str) -> None:
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for m in mods:
                if m.split(".")[0] not in ALLOWED_IMPORTS:
                    raise SandboxError(f"import of '{m}' is not allowed")
        elif isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            raise SandboxError(f"use of '{node.id}' is not allowed")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise SandboxError("access to underscore attributes is not allowed")
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            raise SandboxError("global/nonlocal are not allowed")


def _safe_builtins():
    import builtins

    allowed = ["abs", "all", "any", "bool", "dict", "enumerate", "filter", "float", "format", "frozenset",
               "int", "isinstance", "len", "list", "map", "max", "min", "next", "print", "range", "repr",
               "reversed", "round", "set", "slice", "sorted", "str", "sum", "tuple", "zip", "Exception",
               "ValueError", "KeyError", "IndexError", "TypeError", "ZeroDivisionError", "divmod", "pow",
               "hasattr", "iter", "type", "object", "property", "staticmethod", "classmethod", "super"]
    b = {k: getattr(builtins, k) for k in allowed}

    def _import(name, *a, **kw):
        if name.split(".")[0] not in ALLOWED_IMPORTS:
            raise ImportError(f"import of '{name}' is not allowed")
        return __import__(name, *a, **kw)

    b["__import__"] = _import
    b["__build_class__"] = builtins.__build_class__
    b["__name__"] = "kernel"
    return b


def encode_png(arr: np.ndarray) -> str:
    from PIL import Image

    a = np.asarray(arr)
    if a.ndim == 2:  # float map -> grey image
        f = np.where(np.isfinite(a), a, np.nan).astype(np.float64)
        lo, hi = np.nanmin(f), np.nanmax(f)
        g = np.nan_to_num((f - lo) / max(hi - lo, 1e-9), nan=1.0)
        a = (np.stack([g] * 3, -1) * 255).astype(np.uint8)
    elif a.dtype == bool:
        a = (a.astype(np.uint8) * 255)
    if a.dtype != np.uint8:
        a = np.clip(a, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


# ----------------------------------------------------------------------------
# worker side
# ----------------------------------------------------------------------------


@dataclass
class EpisodeSpec:
    scene: Any
    cameras: List[Any]  # initial cameras
    known_pose: List[Optional[dict]]  # per initial view
    tools: str  # "oracle" | "noisy" | "none"
    max_looks: int
    seed: int
    base_elevation: float
    base_distance: float


class _Session:
    def __init__(self, spec: EpisodeSpec, extra_looks: List[tuple]):
        from .render import orbit_camera, render

        self.spec = spec
        self.render = render
        self.orbit = orbit_camera
        self.rng = np.random.default_rng(spec.seed + 7)
        self.renders = [render(spec.scene, c) for c in spec.cameras]
        self.poses = list(spec.known_pose)
        self.depth_scale = {}
        self.looks: List[tuple] = []
        for lk in extra_looks:
            self._look(*lk, replay=True)
        self.shown: List[str] = []
        self.answer = None
        self.answered = False

    # --- tools ------------------------------------------------------------
    def _need_tools(self):
        if self.spec.tools == "none":
            raise RuntimeError("perception tools are disabled in this episode (tools='none')")

    def _look(self, turn, elevation=25.0, distance=6.5, replay=False):
        if not replay and len(self.looks) >= self.spec.max_looks:
            raise RuntimeError(f"look budget exhausted ({self.spec.max_looks} looks)")
        turn, elevation, distance = float(turn), float(elevation), float(distance)
        if not (5 <= elevation <= 60) or not (3 <= distance <= 12):
            raise ValueError("elevation must be in [5, 60] and distance in [3, 12]")
        cam = self.orbit(turn, elevation, distance)
        self.renders.append(self.render(self.spec.scene, cam))
        self.poses.append({"turn": turn, "elevation": elevation, "distance": distance})
        self.looks.append((turn, elevation, distance))
        return len(self.renders) - 1

    def _view(self, i) -> Any:
        i = int(i)
        if not (0 <= i < len(self.renders)):
            raise IndexError(f"no view {i}; you have {len(self.renders)} views")
        return self.renders[i]

    def depth(self, i):
        self._need_tools()
        r = self._view(i)
        d = r.depth.copy()
        if self.spec.tools == "noisy":
            if i not in self.depth_scale:
                self.depth_scale[i] = float(self.rng.normal(1.0, 0.04))
            d = d * self.depth_scale[i] * (1 + self.rng.normal(0, 0.01, d.shape))
        return d

    def points(self, i):
        d = self.depth(i)
        cam = self._view(i).camera
        h, w = d.shape
        tan = np.tan(np.radians(cam.fov_deg) / 2)
        xs = ((np.arange(w) + 0.5) / w * 2 - 1) * tan * (w / h)
        ys = (1 - (np.arange(h) + 0.5) / h * 2) * tan
        px, py = np.meshgrid(xs, ys)
        return np.stack([px * d, py * d, d], -1)

    def to_world(self, i, pts):
        self._need_tools()
        if self.poses[int(i)] is None:
            raise RuntimeError(f"the pose of view {i} is not given, so it cannot be mapped to the world frame")
        r, u, f = self._view(i).camera.basis()
        eye = self._view(i).camera.eye
        p = np.asarray(pts, dtype=np.float64)
        with np.errstate(invalid="ignore"):
            w = eye + p[..., :1] * r + p[..., 1:2] * u + p[..., 2:3] * f
        return np.where(np.isfinite(p).all(-1, keepdims=True), w, np.inf)

    def segment(self, i, text):
        self._need_tools()
        r = self._view(i)
        words = [w for w in str(text).lower().split() if w not in ("the", "a", "an")]
        out = []
        for k, o in enumerate(self.spec.scene.objects):
            if not all(w in o.name.split() or w in o.name for w in words):
                continue
            m = r.ids == k
            px = int(m.sum())
            min_px = 25 if self.spec.tools == "oracle" else 120
            if px < min_px:
                continue
            if self.spec.tools == "noisy":  # thin the mask boundary a little
                inner = m.copy()
                inner[1:-1, 1:-1] = m[1:-1, 1:-1] & m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:]
                m = inner if inner.sum() > 10 else m
            out.append({"label": str(text), "mask": m, "pixels": int(m.sum())})
        return out

    def show(self, *items):
        for it in items:
            if len(self.shown) >= 4:
                break
            arr = self._view(it).rgb if isinstance(it, (int, np.integer)) else it
            self.shown.append(encode_png(arr))

    def submit(self, value):
        self.answer = value
        self.answered = True

    def namespace(self):
        s = self

        class _Views(list):
            pass

        views = _Views(r.rgb.copy() for r in self.renders)

        def look(turn, elevation=25.0, distance=6.5):
            idx = s._look(turn, elevation, distance)
            views.append(s.renders[idx].rgb.copy())
            return idx

        return {
            "__builtins__": _safe_builtins(), "np": np, "views": views,
            "look": look, "pose": lambda i: (dict(s.poses[int(i)]) if s.poses[int(i)] else None),
            "depth": s.depth, "points": s.points, "to_world": s.to_world, "segment": s.segment,
            "show": s.show, "answer": s.submit,
        }


def _condense_tb(code: str) -> str:
    etype, evalue, tb = __import__("sys").exc_info()
    frames = [f for f in traceback.extract_tb(tb) if f.filename == "<cell>"]
    line = ""
    if frames:
        ln = frames[-1].lineno
        src = code.splitlines()
        if 0 < ln <= len(src):
            line = f"line {ln}: {src[ln - 1].strip()}\n"
    return f"{line}{etype.__name__}: {evalue}"


def _worker(conn, spec: EpisodeSpec, extra_looks):
    sess = _Session(spec, extra_looks)
    ns = sess.namespace()
    conn.send(("ready", None))
    while True:
        msg, payload = conn.recv()
        if msg == "close":
            return
        if msg == "exec":
            code = payload
            sess.shown = []
            n_before = len(sess.renders)
            out = io.StringIO()
            err = None
            try:
                check_code(code)
                with contextlib.redirect_stdout(out):
                    exec(compile(code, "<cell>", "exec"), ns)
            except SandboxError as e:
                err = f"SandboxError: {e}"
            except SyntaxError as e:
                err = f"SyntaxError: {e}"
            except Exception:
                err = _condense_tb(code)
            text = out.getvalue()
            if len(text) > 4000:
                text = text[:4000] + "\n...[output truncated]"
            conn.send(("result", {
                "stdout": text, "error": err, "images": sess.shown,
                "answered": sess.answered, "answer": _jsonable(sess.answer),
                "looks": list(sess.looks), "n_views": len(sess.renders),
                "new_view_images": [encode_png(r.rgb) for r in sess.renders[n_before:]],
            }))


def _jsonable(x):
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return x


class Kernel:
    """Parent-side handle to one episode's sandboxed worker process."""

    def __init__(self, spec: EpisodeSpec, timeout: float = 20.0):
        self.spec = spec
        self.timeout = timeout
        self.looks: List[tuple] = []
        self._ctx = mp.get_context("spawn")
        self._start()

    def _start(self):
        self.conn, child = self._ctx.Pipe()
        self.proc = self._ctx.Process(target=_worker, args=(child, self.spec, list(self.looks)), daemon=True)
        self.proc.start()
        if not self.conn.poll(60):
            raise RuntimeError("kernel failed to start")
        self.conn.recv()

    def run(self, code: str) -> Dict[str, Any]:
        self.conn.send(("exec", code))
        if not self.conn.poll(self.timeout):
            self.proc.kill()
            self.proc.join(2)
            self._start()
            return {"stdout": "", "images": [], "answered": False, "answer": None, "looks": list(self.looks),
                    "error": f"TimeoutError: cell exceeded {self.timeout:.0f}s; the kernel was restarted, "
                             f"variables were lost, views were kept",
                    "n_views": len(self.spec.cameras) + len(self.looks), "restarted": True}
        _, res = self.conn.recv()
        self.looks = [tuple(x) for x in res["looks"]]
        return res

    def close(self):
        try:
            self.conn.send(("close", None))
            self.proc.join(2)
        except Exception:
            pass
        if self.proc.is_alive():
            self.proc.kill()
