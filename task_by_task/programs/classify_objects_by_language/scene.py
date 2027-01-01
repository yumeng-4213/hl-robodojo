"""Known objects: their meshes drawn into the head picture, and pose fits against what the camera sees.

The shapes and paint colours come from the object files; nothing here was trained.
"""
import functools
import os

import cv2
import numpy as np

from . import kin
from .cubes import SEEN

HERE = os.path.dirname(__file__)
TABLE = .765
EMPTY = cv2.imread(os.path.join(HERE, "empty_table.png"), cv2.IMREAD_UNCHANGED)[..., 2::-1].astype(np.float32)
ASIDE = cv2.imread(os.path.join(HERE, "empty_aside.png"), cv2.IMREAD_UNCHANGED)[..., 2::-1].astype(np.float32)
CLEAR = np.zeros((480, 640), bool)
CLEAR[62:380] = True       # rows without any part of the robot when both arms are aside
SUN = np.array([-.1, -.35, .93])


class Obj:
    def __init__(self, name):
        d = np.load(os.path.join(HERE, "objs", name.rstrip("~") + ".npz"))
        self.name, self.v, self.f, self.c = name, d["v"].astype(float), d["f"].astype(int), d["c"].astype(float)
        self.p, self.pc = d["p"].astype(float), d["pc"].astype(float)      # points spread evenly over the surface, with colour
        self._q = None

    def skin(self, n=24000):
        """Points spread over the surface with the direction the surface faces there."""
        if self._q is None:
            T = self.v[self.f]
            m = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
            a = np.linalg.norm(m, axis=1)
            rng = np.random.default_rng(0)
            i = rng.choice(len(a), n, p=a / a.sum())
            u = rng.random((n, 2))
            u = np.where(u.sum(1, keepdims=True) > 1, 1 - u, u)
            self._q = T[i, 0] + u[:, :1] * (T[i, 1] - T[i, 0]) + u[:, 1:] * (T[i, 2] - T[i, 0]), m[i] / (a[i, None] + 1e-12)
        return self._q


@functools.lru_cache(None)
def obj(name):
    return Obj(name)


def yawR(w):
    return kin.rot(2, w)


def draw(ob, R, t, up=1, pad=6, flat=False):
    """Paint one object. Returns (row slice, column slice, mask, colour picture) for a window at `up` times the camera resolution, or None."""
    W = ob.v @ R.T + t
    U = kin.project(W)
    c0, r0 = np.maximum(np.floor(U.min(0)).astype(int) - pad, 0)
    c1, r1 = np.minimum(np.ceil(U.max(0)).astype(int) + pad + 1, (640, 480))
    if c1 - c0 < 3 or r1 - r0 < 3:
        return None
    m = np.zeros(((r1 - r0) * up, (c1 - c0) * up), np.uint8)
    T = W[ob.f]
    P = np.int32(np.round(((U[ob.f] - (c0, r0) + .5) * up - .5) * 16))
    if flat:
        for q in P:
            cv2.fillConvexPoly(m, q, 1, shift=4)
        return slice(r0, r1), slice(c0, c1), m > 0, None
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    n *= np.sign(((kin.CAM - T.mean(1)) * n).sum(1))[:, None]
    col = ob.c * (.45 + .55 * np.clip(n @ SUN, 0, 1))[:, None]
    im = np.zeros((*m.shape, 3), np.uint8)
    for i in np.argsort(-np.linalg.norm(T.mean(1) - kin.CAM, axis=1)):
        cv2.fillConvexPoly(im, P[i], tuple(col[i]), shift=4)
        cv2.fillConvexPoly(m, P[i], 1, shift=4)
    return slice(r0, r1), slice(c0, c1), m > 0, im


def big(v, up):
    return cv2.resize(v.astype(np.uint8), None, fx=up, fy=up, interpolation=cv2.INTER_NEAREST) > 0 if up > 1 else v


def iou(mask, see, ob, R, t, up=2, out=.15):
    w = draw(ob, R, t, up, flat=True)
    if w is None:
        return 0.
    r, c, f, _ = w
    m, s = big(mask[r, c], up), big(see[r, c], up)
    return (f & m & s).sum() / max(1, ((f | m) & s).sum() + out * (f & ~s).sum())


def refine(score, x, y, w, step=.006, dw=np.deg2rad(8), end=.0004):
    """Hill climb of score(x, y, yaw)."""
    best = (score(x, y, w), x, y, w)
    while step > end:
        q, x, y, w = best
        new = max(((score(x + a, y + b, w + d), x + a, y + b, w + d) for a, b, d in ((step, 0, 0), (-step, 0, 0), (0, step, 0), (0, -step, 0), (0, 0, dw), (0, 0, -dw))), key=lambda v: v[0])
        if new[0] > best[0]:
            best = new
        else:
            step, dw = step / 2, dw / 2
    return best


def union_iou(mask, see, items, box, up=2, out=.15):
    """Overlap of several drawn objects together with the mask inside box (row slice, column slice). items: (obj, R, t)."""
    r, c = box
    f = np.zeros(((r.stop - r.start) * up, (c.stop - c.start) * up), np.uint8)
    for ob, R, t in items:
        U = kin.project(ob.v @ R.T + t)
        for q in np.int32(np.round(((U[ob.f] - (c.start, r.start) + .5) * up - .5) * 16)):
            cv2.fillConvexPoly(f, q, 1, shift=4)
    f = f > 0
    m, s = big(mask[r, c], up), big(see[r, c], up)
    return (f & m & s).sum() / max(1, ((f | m) & s).sum() + out * (f & ~s).sum())


def fit_many(mask, see, ob, z, starts, yaws, Rrest=np.eye(3), lim=None, up=2):
    """Fit len(starts) equal objects (origin height z) to one mask, all at once. starts: (x, y). Returns (overlap, [(x, y, yaw)])."""
    v, u = np.nonzero(mask)
    if len(v) == 0:
        return 0., []
    box = slice(max(0, v.min() - 14), min(480, v.max() + 15)), slice(max(0, u.min() - 14), min(640, u.max() + 15))
    make = lambda S: [(ob, yawR(w) @ Rrest, np.array([x, y, z])) for x, y, w in S]
    val = lambda S: 0. if lim and any(not lim[0] <= s[2] <= lim[1] for s in S) else union_iou(mask, see, make(S), box, up)
    S = [(x, y, yaws[len(yaws) // 2]) for x, y in starts]
    for i in range(len(S)):
        S = max((S[:i] + [(*S[i][:2], w)] + S[i + 1:] for w in yaws), key=val)
    best, step, dw = val(S), .008, np.deg2rad(8)
    while step > .0005:
        T = [(val(t), t) for i, (x, y, w) in enumerate(S) for a, b, d in ((step, 0, 0), (-step, 0, 0), (0, step, 0), (0, -step, 0), (0, 0, dw), (0, 0, -dw)) for t in [S[:i] + [(x + a, y + b, w + d)] + S[i + 1:]]]
        q, t = max(T, key=lambda k: k[0])
        if q > best:
            best, S = q, t
        else:
            step, dw = step / 2, dw / 2
    return best, S


def clusters(mask, k, z, rounds=20):
    """k-means of the mask pixels, as table points at height z; several starts, the tightest wins."""
    v, u = np.nonzero(mask)
    P, g, best = np.c_[u, v].astype(float), np.random.default_rng(0), None
    if len(P) < k:
        return []
    for _ in range(12):
        C = P[g.choice(len(P), k, replace=False)]
        for _ in range(rounds):
            j = np.linalg.norm(P[:, None] - C[None], axis=2).argmin(1)
            C = np.array([P[j == i].mean(0) if (j == i).any() else P[g.integers(len(P))] for i in range(k)])
        e = np.linalg.norm(P - C[j], axis=1).mean()
        if best is None or e < best[0]:
            best = e, C
    return [tuple(kin.unproject(c, z)[:2]) for c in best[1]]


def area(x0=-.5, x1=.5, y0=-.33, y1=.12, z=TABLE):
    """Pixels that show this part of the table."""
    m = np.zeros((480, 640), np.uint8)
    cv2.fillConvexPoly(m, np.int32(kin.project(np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]])).round()), 1)
    return m > 0


def splat(ob, R, t, pad=1):
    """Fast version of draw at camera resolution: the surface points painted far to near."""
    W = ob.p @ R.T + t
    U = np.round(kin.project(W)).astype(int)
    c0, r0 = np.maximum(U.min(0) - pad, 0)
    c1, r1 = np.minimum(U.max(0) + pad + 1, (640, 480))
    if c1 - c0 < 3 or r1 - r0 < 3:
        return None
    d = ((W - kin.CAM) ** 2).sum(1)
    k = np.argsort(-d)
    u, v = U[k, 0] - c0, U[k, 1] - r0
    ok = (u >= 0) & (v >= 0) & (u < c1 - c0) & (v < r1 - r0)
    im = np.zeros((r1 - r0, c1 - c0, 3), np.uint8)
    m = np.zeros((r1 - r0, c1 - c0), np.uint8)
    im[v[ok], u[ok]] = ob.pc[k][ok] * .85
    m[v[ok], u[ok]] = 1
    f = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    hole = (f > 0) & (m == 0)
    if hole.any():
        im[hole] = cv2.dilate(im, np.ones((3, 3), np.uint8))[hole]
    return slice(r0, r1), slice(c0, c1), f > 0, im
