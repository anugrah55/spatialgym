"""Tiny vectorised numpy ray tracer for SpatialGym scenes.

No GPU, no OpenGL: it runs anywhere numpy runs (a free CPU Space, a laptop, a
training node). Every render returns the RGB image *and* exact per-pixel depth
and instance ids, so ground truth for every question and tool is exact.

World frame: right-handed, y is up, the floor is the plane y = 0.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

EPS = 1e-4
FAR = 1e9


# ----------------------------------------------------------------------------
# Scene description
# ----------------------------------------------------------------------------


@dataclass
class Obj:
    """One object. ``shape`` is "sphere", "box" or "cylinder".

    ``pos`` is the centre of the object's footprint on the floor (x, z);
    the object rests on the floor. ``size`` is (width_x, height_y, depth_z)
    before yaw for boxes, (2r, h, 2r) for cylinders and (2r, 2r, 2r) for spheres.
    """

    name: str
    shape: str
    color: Tuple[float, float, float]
    pos: Tuple[float, float]
    size: Tuple[float, float, float]
    yaw: float = 0.0  # radians, rotation about +y (boxes only)

    @property
    def center(self) -> np.ndarray:
        return np.array([self.pos[0], self.size[1] / 2.0, self.pos[1]], dtype=np.float64)

    @property
    def height(self) -> float:
        return float(self.size[1])


@dataclass
class Camera:
    eye: np.ndarray
    target: np.ndarray
    fov_deg: float = 60.0
    width: int = 384
    height: int = 384

    def basis(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        f = self.target - self.eye
        f = f / np.linalg.norm(f)
        up = np.array([0.0, 1.0, 0.0])
        r = np.cross(f, up)
        r = r / np.linalg.norm(r)
        u = np.cross(r, f)
        return r, u, f

    def rays(self) -> Tuple[np.ndarray, np.ndarray]:
        r, u, f = self.basis()
        aspect = self.width / self.height
        tan = np.tan(np.radians(self.fov_deg) / 2.0)
        xs = (np.arange(self.width) + 0.5) / self.width * 2 - 1
        ys = 1 - (np.arange(self.height) + 0.5) / self.height * 2
        px, py = np.meshgrid(xs * tan * aspect, ys * tan)
        d = px[..., None] * r + py[..., None] * u + f
        d = d / np.linalg.norm(d, axis=-1, keepdims=True)
        o = np.broadcast_to(self.eye, d.shape)
        return o.reshape(-1, 3), d.reshape(-1, 3)

    def project(self, p: np.ndarray) -> Optional[Tuple[float, float, float]]:
        """World point -> (pixel x, pixel y, depth along view). None if behind."""
        r, u, f = self.basis()
        v = np.asarray(p, dtype=np.float64) - self.eye
        z = float(v @ f)
        if z <= EPS:
            return None
        tan = np.tan(np.radians(self.fov_deg) / 2.0)
        aspect = self.width / self.height
        x_ndc = float(v @ r) / (z * tan * aspect)
        y_ndc = float(v @ u) / (z * tan)
        px = (x_ndc + 1) / 2 * self.width
        py = (1 - y_ndc) / 2 * self.height
        return px, py, z


@dataclass
class Scene:
    objects: List[Obj]
    light_dir: np.ndarray = field(
        default_factory=lambda: np.array([0.45, 0.85, 0.3]) / np.linalg.norm([0.45, 0.85, 0.3])
    )
    floor_extent: float = 6.0

    def by_name(self, name: str) -> Obj:
        for o in self.objects:
            if o.name == name:
                return o
        raise KeyError(name)


# ----------------------------------------------------------------------------
# Intersections (all vectorised over N rays)
# ----------------------------------------------------------------------------


def _hit_sphere(o, d, c, rad):
    oc = o - c
    b = np.einsum("ij,ij->i", oc, d)
    cc = np.einsum("ij,ij->i", oc, oc) - rad * rad
    disc = b * b - cc
    ok = disc > 0
    sq = np.sqrt(np.where(ok, disc, 0.0))
    t0 = -b - sq
    t1 = -b + sq
    t = np.where(t0 > EPS, t0, np.where(t1 > EPS, t1, FAR))
    t = np.where(ok, t, FAR)
    p = o + d * t[:, None]
    n = (p - c) / rad
    return t, n


def _rot_y(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _hit_box(o, d, c, half, yaw):
    R = _rot_y(yaw)
    lo = (o - c) @ R  # world -> local  (R is orthonormal, local = R^T (o-c))
    ld = d @ R
    ld = np.where(np.abs(ld) < 1e-12, 1e-12, ld)
    t1 = (-half - lo) / ld
    t2 = (half - lo) / ld
    tmin_axes = np.minimum(t1, t2)
    tmax_axes = np.maximum(t1, t2)
    tmin = tmin_axes.max(axis=1)
    tmax = tmax_axes.min(axis=1)
    hit = (tmax >= np.maximum(tmin, EPS))
    t = np.where(tmin > EPS, tmin, tmax)
    t = np.where(hit, t, FAR)
    # normal: the axis that produced tmin (entering face)
    axis = np.argmax(tmin_axes, axis=1)
    sign = -np.sign(np.take_along_axis(ld, axis[:, None], 1)[:, 0])
    nl = np.zeros_like(lo)
    nl[np.arange(len(lo)), axis] = sign
    n = nl @ R.T
    return t, n


def _hit_cylinder(o, d, c, rad, h):
    # vertical cylinder, axis through c (centre), spans y in [c.y - h/2, c.y + h/2]
    ox, oy, oz = (o - c).T
    dx, dy, dz = d.T
    a = dx * dx + dz * dz
    b = 2 * (ox * dx + oz * dz)
    cc = ox * ox + oz * oz - rad * rad
    disc = b * b - 4 * a * cc
    ok = (disc > 0) & (a > 1e-12)
    sq = np.sqrt(np.where(ok, disc, 0.0))
    a_safe = np.where(a > 1e-12, a, 1.0)
    ts = []
    ns = []
    for root in ((-b - sq) / (2 * a_safe), (-b + sq) / (2 * a_safe)):
        y = oy + dy * root
        good = ok & (root > EPS) & (np.abs(y) <= h / 2)
        ts.append(np.where(good, root, FAR))
        px, pz = ox + dx * root, oz + dz * root
        ns.append(np.stack([px / rad, np.zeros_like(px), pz / rad], 1))
    for ycap, ny in ((h / 2, 1.0), (-h / 2, -1.0)):
        dy_safe = np.where(np.abs(dy) < 1e-12, 1e-12, dy)
        tc = (ycap - oy) / dy_safe
        px, pz = ox + dx * tc, oz + dz * tc
        good = (tc > EPS) & (px * px + pz * pz <= rad * rad)
        ts.append(np.where(good, tc, FAR))
        ns.append(np.tile([0.0, ny, 0.0], (len(o), 1)))
    T = np.stack(ts, 1)
    k = np.argmin(T, 1)
    t = T[np.arange(len(o)), k]
    N = np.stack(ns, 1)[np.arange(len(o)), k]
    return t, N


def _intersect_obj(o, d, ob: Obj):
    c = ob.center
    if ob.shape == "sphere":
        return _hit_sphere(o, d, c, ob.size[0] / 2)
    if ob.shape == "box":
        return _hit_box(o, d, c, np.array(ob.size) / 2, ob.yaw)
    if ob.shape == "cylinder":
        return _hit_cylinder(o, d, c, ob.size[0] / 2, ob.size[1])
    raise ValueError(ob.shape)


def trace(scene: Scene, o: np.ndarray, d: np.ndarray):
    """Nearest hit. Returns t (N,), normal (N,3), id (N,): -1 floor, -2 sky, >=0 object."""
    n_rays = len(o)
    best_t = np.full(n_rays, FAR)
    best_n = np.zeros((n_rays, 3))
    best_id = np.full(n_rays, -2, dtype=np.int32)
    # floor y = 0
    dy = np.where(np.abs(d[:, 1]) < 1e-12, -1e-12, d[:, 1])
    tf = -o[:, 1] / dy
    pf = o + d * tf[:, None]
    floor_ok = (tf > EPS) & (np.abs(pf[:, 0]) < scene.floor_extent) & (np.abs(pf[:, 2]) < scene.floor_extent)
    best_t = np.where(floor_ok, tf, best_t)
    best_n[floor_ok] = [0.0, 1.0, 0.0]
    best_id[floor_ok] = -1
    for i, ob in enumerate(scene.objects):
        t, n = _intersect_obj(o, d, ob)
        closer = t < best_t
        best_t = np.where(closer, t, best_t)
        best_n[closer] = n[closer]
        best_id[closer] = i
    return best_t, best_n, best_id


@dataclass
class Render:
    rgb: np.ndarray  # (H, W, 3) uint8
    depth: np.ndarray  # (H, W) float, distance along the view axis (z-depth), inf for sky
    ids: np.ndarray  # (H, W) int, -2 sky, -1 floor, >=0 object index
    camera: Camera


def render(scene: Scene, cam: Camera, shadows: bool = True) -> Render:
    o, d = cam.rays()
    t, n, ids = trace(scene, o, d)
    hit = ids != -2
    p = o + d * t[:, None]

    # base colour
    col = np.zeros((len(o), 3))
    sky_t = np.clip(0.5 * (d[:, 1] + 1), 0, 1)[:, None]
    sky = (1 - sky_t) * np.array([0.92, 0.94, 0.97]) + sky_t * np.array([0.62, 0.74, 0.90])
    col[~hit] = sky[~hit]
    floor = ids == -1
    checker = ((np.floor(p[:, 0] / 0.5) + np.floor(p[:, 2] / 0.5)) % 2 == 0)
    col[floor] = np.where(checker[floor, None], [0.78, 0.76, 0.72], [0.64, 0.62, 0.58])
    for i, ob in enumerate(scene.objects):
        m = ids == i
        col[m] = ob.color

    # lighting
    L = scene.light_dir
    lam = np.clip(n @ L, 0, 1)
    shade = 0.35 + 0.65 * lam
    if shadows:
        so = p + n * 1e-3
        sd = np.broadcast_to(L, so.shape).copy()
        st, _, sid = trace(scene, so[hit], sd[hit])
        occl = np.zeros(len(o), dtype=bool)
        occl[np.where(hit)[0]] = sid >= 0
        shade = np.where(occl, 0.35, shade)
    col[hit] = col[hit] * shade[hit, None]
    rgb = (np.clip(col, 0, 1) * 255).astype(np.uint8).reshape(cam.height, cam.width, 3)

    _, _, f = cam.basis()
    zdepth = np.where(hit, t * (d @ f), np.inf)
    return Render(
        rgb=rgb,
        depth=zdepth.reshape(cam.height, cam.width),
        ids=ids.reshape(cam.height, cam.width),
        camera=cam,
    )


def orbit_camera(azimuth_deg: float, elevation_deg: float, distance: float,
                 target=(0.0, 0.4, 0.0), **kw) -> Camera:
    """Camera on a sphere around ``target``. Azimuth 0 looks along -z from +z;
    azimuth increases counter-clockwise when seen from above."""
    az, el = np.radians(azimuth_deg), np.radians(elevation_deg)
    tgt = np.asarray(target, dtype=np.float64)
    eye = tgt + distance * np.array([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)])
    return Camera(eye=eye, target=tgt, **kw)
