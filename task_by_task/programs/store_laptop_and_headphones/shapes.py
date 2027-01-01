"""Finding known objects in the head picture: draw the object's outline from its 3-D surface points and match it to a mask.

shapes.npz holds evenly spread surface points of each object model (plain geometry, metres, model frame).
"""
import os

import cv2
import numpy as np

from . import kin
from .cubes import SEEN

_D = dict(np.load(os.path.join(os.path.dirname(__file__), "shapes.npz")))   # all in memory: helper processes must not share the open file
REF = cv2.imread(os.path.join(os.path.dirname(__file__), "empty_table.png"))[:, :, ::-1].astype(np.float32)
TABLE = .765


def points(name, n=None):
    v = _D[name].astype(float)
    return v if n is None else v[:n]


TINT = 2000     # so many quarter-size pixels of wood must look bluish


def tinted(rgb, ref, least=TINT, size=31):
    """The renderer can leave bluish patches on the red wood after a restart. Returns (picture with the wood's colours put right, where), or None when there are none."""
    a, e = (cv2.resize(np.asarray(v, np.float32), None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA) + 8 for v in (rgb, ref))
    wood = cv2.erode(np.uint8((e[..., 0] > 1.35 * e[..., 2]) & (e.sum(2) > 110)), np.ones((3, 3))) > 0
    r = np.stack([cv2.medianBlur(np.uint8(np.clip((a / e)[..., c] * 100, 0, 255)), size) for c in range(3)], 2).astype(np.float32) / 100
    r = cv2.GaussianBlur(r, (15, 15), 0)
    w = np.clip((r[..., 2] / (r[..., 0] + .01) - 1.12) / .08, 0, 1) * ((r.mean(2) > .68) & (r.mean(2) < 1.45) & (r[..., 0] < 1.06) & wood)
    if (w > .5).sum() < least:
        return None
    big = (rgb.shape[1], rgb.shape[0])
    g = cv2.resize(1 + cv2.GaussianBlur(np.float32(w), (9, 9), 0)[..., None] * (r - 1), big)
    return np.clip((rgb.astype(np.float32) + 8) / g - 8, 0, 255), cv2.resize(cv2.dilate(np.uint8(w > .1), np.ones((15, 15))), big, interpolation=cv2.INTER_NEAREST) > 0


def plain(rgb, ref=REF, tol=24, dark=.55, light=1.12, red=9.):
    """Pixels that are not the empty scene. Shadows on the wood are darker and redder than the wood; things that are not wood are less red."""
    a, e = cv2.GaussianBlur(rgb.astype(np.float32), (3, 3), 0), cv2.GaussianBlur(np.asarray(ref, np.float32), (3, 3), 0)
    s = np.clip((a * e).sum(2) / ((e * e).sum(2) + 1), dark, light)
    A, E = a / (a.sum(2, keepdims=True) + 6), e / (e.sum(2, keepdims=True) + 6)
    dr, db = A[..., 0] - E[..., 0], A[..., 2] - E[..., 2]
    shadow = (dr > .02) & (db < -.02) & (a[..., 0] < .8 * e[..., 0]) & (dr < red)
    return ((np.abs(a - s[..., None] * e).max(2) > tol) & ~shadow) | (dr < -.04)


def foreground(rgb, ref=REF, tol=24, dark=.55, light=1.12, red=9., least=TINT):
    """As plain(), also where the wood has the wrong colour for a while."""
    t = tinted(rgb, ref, least)
    if t is None:
        return plain(rgb, ref, tol, dark, light, red)
    m = plain(t[0], ref, tol, dark, light, red)
    a, e = cv2.GaussianBlur(rgb.astype(np.float32), (3, 3), 0), cv2.GaussianBlur(np.asarray(ref, np.float32), (3, 3), 0)
    A, E, L = a / (a.sum(2, keepdims=True) + 6), e / (e.sum(2, keepdims=True) + 6), (a.sum(2) + 20) / (e.sum(2) + 20)
    d = A - E
    even = (L > .55) & (L < 1.6)
    wood = even & (d[..., 0] < .01) & (d[..., 1] > -.01) & (d[..., 2] > -.02) & (d[..., 2] > -.25 * d[..., 0]) | even & (d[..., 0] >= 0) & (d[..., 0] < .13) & (np.abs(d[..., 2]) < .09)
    b = cv2.GaussianBlur(t[0], (3, 3), 0)
    near = np.abs(b - np.clip((b * e).sum(2) / ((e * e).sum(2) + 1), .6, 1.3)[..., None] * e).max(2) < 26
    m[t[1] & wood & near] = False
    return cv2.morphologyEx(cv2.morphologyEx(np.uint8(m), cv2.MORPH_CLOSE, np.ones((5, 5))), cv2.MORPH_OPEN, np.ones((3, 3))) > 0


def yaw_R(w):
    return kin.rot(2, w)


def splat(uv, box, up=1, close=5):
    """Filled picture of projected surface points inside box (c0, r0, c1, r1)."""
    c0, r0, c1, r1 = box
    m = np.zeros(((r1 - r0) * up, (c1 - c0) * up), np.uint8)
    x, y = np.floor((uv[:, 0] - c0) * up).astype(int), np.floor((uv[:, 1] - r0) * up).astype(int)
    ok = (x >= 0) & (y >= 0) & (x < m.shape[1]) & (y < m.shape[0])
    if not ok.all():
        x, y = x[ok], y[ok]
    m.ravel()[y * m.shape[1] + x] = 1
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((close, close), np.uint8)) > 0


def _compiled():
    """Projection, drawing and counting in compiled form (same numbers, much quicker); None without numba."""
    try:
        import numba
    except Exception:
        return None
    F, CX, CY, CAM, RC = float(kin.F), float(kin.CX), float(kin.CY), np.array(kin.CAM, float), np.array(kin._RC, float)

    @numba.njit(cache=False)
    def draw(P, R, t, pad):
        n = len(P)
        M = np.zeros((3, 3))                                       # rows: camera axes in the object's frame
        o = np.zeros(3)
        for i in range(3):
            for j in range(3):
                o[i] += (t[j] - CAM[j]) * RC[j, i]
                for k in range(3):
                    M[i, k] += RC[j, i] * R[j, k]
        U, V = np.empty(n), np.empty(n)
        u0, u1, v0, v1 = 1e18, -1e18, 1e18, -1e18
        for i in range(n):
            x, y, z = P[i, 0], P[i, 1], P[i, 2]
            w = -(M[2, 0] * x + M[2, 1] * y + M[2, 2] * z + o[2])
            u = CX + F * (M[0, 0] * x + M[0, 1] * y + M[0, 2] * z + o[0]) / w
            v = CY - F * (M[1, 0] * x + M[1, 1] * y + M[1, 2] * z + o[1]) / w
            U[i], V[i] = u, v
            u0, u1, v0, v1 = min(u0, u), max(u1, u), min(v0, v), max(v1, v)
        c0, r0 = max(int(np.floor(u0)) - pad, 0), max(int(np.floor(v0)) - pad, 0)
        c1, r1 = min(int(np.ceil(u1)) + pad + 1, 640), min(int(np.ceil(v1)) + pad + 1, 480)
        c1, r1 = max(c1, c0 + 1), max(r1, r0 + 1)
        m = np.zeros((r1 - r0, c1 - c0), np.uint8)
        for i in range(n):
            x, y = int(np.floor(U[i] - c0)), int(np.floor(V[i] - r0))
            if 0 <= x < c1 - c0 and 0 <= y < r1 - r0:
                m[y, x] = 1
        return m, c0, r0, c1, r1

    @numba.njit(cache=False)
    def count(f, m, s):
        both, either, hid = 0, 0, 0
        for i in range(f.shape[0]):
            for j in range(f.shape[1]):
                if s[i, j]:
                    if f[i, j]:
                        either += 1
                        both += m[i, j]
                    elif m[i, j]:
                        either += 1
                elif f[i, j]:
                    hid += 1
        return both / max(1., either + .1 * hid)
    z = np.zeros((4, 4), bool)
    draw(np.array([[0., 0, 0], [.01, .01, .01]]), np.eye(3), np.array([0., 0, .8]), 8)
    count(z, z, z), count(z, np.zeros((8, 8), bool)[:4, :4], np.zeros((8, 8), bool)[:4, :4])
    return draw, count


try:
    _FAST = _compiled()
except Exception:
    _FAST = None
_P = {}
_K5 = np.ones((5, 5), np.uint8)


def silhouette(name, R, t, pad=8):
    if _FAST:
        if name not in _P:
            _P[name] = np.ascontiguousarray(points(name))
        m, c0, r0, c1, r1 = _FAST[0](_P[name], np.array(R, float), np.array(t, float), pad)
        return cv2.morphologyEx(m, cv2.MORPH_CLOSE, _K5) > 0, (c0, r0, c1, r1)
    uv = kin.project(points(name) @ np.asarray(R).T + t)
    u, v = uv[:, 0], uv[:, 1]
    c0, r0 = max(int(np.floor(u.min())) - pad, 0), max(int(np.floor(v.min())) - pad, 0)
    c1, r1 = min(int(np.ceil(u.max())) + pad + 1, 640), min(int(np.ceil(v.max())) + pad + 1, 480)
    c1, r1 = max(c1, c0 + 1), max(r1, r0 + 1)
    return splat(uv, (c0, r0, c1, r1)), (c0, r0, c1, r1)


def score(mask, see, name, R, t):
    """Overlap (intersection over union) of the drawn object with the mask, looking only at visible pixels near the object."""
    f, (c0, r0, c1, r1) = silhouette(name, R, t)
    m, s = mask[r0:r1, c0:c1], see[r0:r1, c0:c1]
    if _FAST and m.shape == f.shape and m.dtype == s.dtype == bool:
        return _FAST[1](f, m, s)
    n = np.count_nonzero
    return n(f & m & s) / max(1., n((f | m) & s) + .1 * n(f & ~s))


def ground(name, R, z=TABLE):
    """Height of the model origin when its lowest point rests at z."""
    return z - (points(name) @ np.asarray(R).T)[:, 2].min()


def fit(mask, name, R0, xy, yaw=0., z=None, see=SEEN, step=.008, dyaw=0., stop=.0004):
    """Climb from a start pose. dyaw: first yaw step in radians, 0 keeps the yaw. Returns (x, y, yaw, overlap)."""
    zt = ground(name, R0) if z is None else z
    had = {}

    def q(x, y, w):
        k = round(x, 7), round(y, 7), round(w, 7)
        if k not in had:
            had[k] = score(mask, see, name, yaw_R(w) @ R0, np.array([x, y, zt]))
        return had[k]
    best = (q(*xy, yaw), *xy, yaw)
    while step > stop:
        _, x, y, w = best
        T = [(step, 0, 0), (-step, 0, 0), (0, step, 0), (0, -step, 0)] + ([(0, 0, dyaw), (0, 0, -dyaw)] if dyaw else [])
        new = max((q(x + a, y + b, w + d), x + a, y + b, w + d) for a, b, d in T)
        if new[0] > best[0]:
            best = new
        else:
            step, dyaw = step / 2, dyaw / 2
    return best[1], best[2], best[3], best[0]


def place(name, R, z, uv):
    """(x, y) that puts the centre of the drawn object at picture position uv."""
    xy = kin.unproject(np.asarray(uv, float), z)[:2]
    for _ in range(4):
        f, (c0, r0, _, _) = silhouette(name, R, np.r_[xy, z], 2)
        v, u = np.nonzero(f)
        if not len(u):
            break
        xy = xy + kin.unproject(np.asarray(uv, float), z)[:2] - kin.unproject(np.array([u.mean() + c0, v.mean() + r0]), z)[:2]
    return xy


def find(mask, name, R0, yaws=(0.,), z=None, see=SEEN, uv=None, dyaw=0., top=3):
    """Best pose of the object for a mask that holds mostly this object. yaws: starts to try. Returns (x, y, yaw, overlap) or None."""
    if uv is None:
        v, u = np.nonzero(mask & see)
        if len(u) < 20:
            return None
        uv = (u.mean(), v.mean())
    zt = ground(name, R0) if z is None else z
    C = []
    for w in yaws:
        R = yaw_R(w) @ R0
        xy = place(name, R, zt, uv)
        C.append((score(mask, see, name, R, np.r_[xy, zt]), xy[0], xy[1], w))
    C.sort(reverse=True)
    return max((fit(mask, name, R0, c[1:3], c[3], z, see, dyaw=dyaw) for c in C[:top]), key=lambda f: f[3])


def blobs(mask, least=30):
    """Connected parts of a mask, largest first: list of (area, (u, v), part mask)."""
    n, lab, st, cen = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return [(int(st[k, 4]), tuple(cen[k]), lab == k) for k in sorted(range(1, n), key=lambda k: -st[k, 4]) if st[k, 4] >= least]
