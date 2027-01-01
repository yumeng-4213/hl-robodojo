"""Known object shapes: draw their outline in a camera picture and fit position and yaw so that the outline covers the object's pixels.

shapes.npz holds coarse surfaces of the objects (geometry only). Cameras: the head camera (fixed) or a wrist camera (from the joint state).
"""
import os

import cv2
import numpy as np

from . import kin

_Z = dict(np.load(os.path.join(os.path.dirname(__file__), "shapes.npz")))
_REF = cv2.imread(os.path.join(os.path.dirname(__file__), "empty_table.png"), cv2.IMREAD_UNCHANGED)
_REF_ASIDE = cv2.imread(os.path.join(os.path.dirname(__file__), "empty_aside.png"), cv2.IMREAD_UNCHANGED)
FW = 640 * 13 / 20.955      # wrist camera focal length in pixels


def shape(name):
    return _Z["v_" + name].astype(float), _Z["f_" + name]


class Head:
    @staticmethod
    def project(P):
        return kin.project(P) - .5      # pixel i covers i .. i+1

    @staticmethod
    def unproject(uv, z):
        return kin.unproject(np.asarray(uv, float) + .5, z)


class Wrist:
    """Wrist camera of one arm at given joints: sits on the hand, looks along the fingers and 30 degrees towards their line."""
    OFF = np.array([.0845, 0, .05])
    R = np.stack([[0, -1., 0], [.5, 0, np.sqrt(3) / 2], [-np.sqrt(3) / 2, 0, .5]], 1)   # columns: image right, up, backwards, in the hand frame

    def __init__(self, arm, q):
        t, M = kin.fk(arm, q)
        self.p = t - kin.TIP * M[:, 0] + M @ (self.OFF + .001 * (kin.rot(1, .3491)[:, 2]))
        self.M = M @ self.R

    @classmethod
    def at(cls, p, M):
        """The camera of a hand whose fingertips are at p."""
        c = cls.__new__(cls)
        c.p, c.M = p - kin.TIP * M[:, 0] + M @ (cls.OFF + .001 * (kin.rot(1, .3491)[:, 2])), M @ cls.R
        return c

    def project(self, P):
        c = (np.asarray(P, float) - self.p) @ self.M
        return np.stack([319.5 + FW * c[..., 0] / -c[..., 2], 239.5 - FW * c[..., 1] / -c[..., 2]], -1)

    def unproject(self, uv, z):
        uv = np.asarray(uv, float)
        d = np.stack([(uv[..., 0] - 319.5) / FW, (239.5 - uv[..., 1]) / FW, -np.ones(uv.shape[:-1])], -1) @ self.M.T
        return self.p + d * ((z - self.p[2]) / d[..., 2])[..., None]


def draw(V, F, cam, c0=0, r0=0, size=(480, 640), up=1):
    """Filled outline of a surface already placed in the world."""
    m = np.zeros(size, np.uint8)
    p = np.int32(np.round(((cam.project(V) - (c0, r0) + .5) * up - .5) * 16))
    for t in p[F]:
        cv2.fillConvexPoly(m, t, 1, shift=4)
    return m


def yaw_R(a):
    return kin.rot(2, a)


def foreground(rgb, aside=False, thr=26, shadow=False, spread=.10, dark=.35):
    """Pixels that differ from the empty table. Returns (mask, visible) - visible: not hidden by the arms at rest.
    shadow=True: also drop pixels that are only darker than the table, with the same colour."""
    ref = _REF_ASIDE if aside else _REF
    see = ref[..., 3] > 0
    a, b = (cv2.GaussianBlur(v.astype(float), (3, 3), 0) for v in (rgb, ref[..., 2::-1]))
    m = (np.abs(a - b).max(2) > thr) & see
    if shadow:
        k = ((a + 3) / 255) ** 2.2 / ((b + 3) / 255) ** 2.2
        k = k / np.array([1, 1, 1.])
        lo, hi = k.min(2), k.max(2)
        m &= ~((hi < 1.05) & (lo > dark ** 2.2) & (hi - lo < spread + .25 * hi))
    return m, see


def fit(mask, see, name, x, y, z, yaws, R0=np.eye(3), cam=Head, up=2, pad=14, step=.006, dstep=np.deg2rad(6), move=True, keep=3, end=.0003):
    """Best (score, x, y, yaw) near (x, y): the object is R(yaw) R0 at height z. The score is overlap / union over visible pixels."""
    V, F = shape(name)
    V = V @ np.asarray(R0).T
    rad = np.linalg.norm(V, axis=1).max()
    box = cam.project(np.array([[x + a * rad, y + b * rad, z + c * rad] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]))
    c0, r0 = np.maximum(np.floor(box.min(0)).astype(int) - pad, 0)
    c1, r1 = np.minimum(np.ceil(box.max(0)).astype(int) + pad, (640, 480))
    if c1 - c0 < 4 or r1 - r0 < 4:
        return 0., x, y, float(yaws[0])
    big = lambda v: cv2.resize(v[r0:r1, c0:c1].astype(np.uint8), None, fx=up, fy=up, interpolation=cv2.INTER_NEAREST) > 0
    m, s = big(mask), big(see)

    def q(x, y, a):
        f = draw(V @ yaw_R(a).T + [x, y, z], F, cam, c0, r0, m.shape, up) > 0
        return (f & m & s).sum() / max(1, ((f | m) & s).sum() + .1 * (f & ~s).sum())
    S = sorted(((q(x, y, a), x, y, a) for a in yaws), reverse=True)
    out = None
    for b in S[:keep]:
        st, dw = step, dstep
        while st > end:
            tries = [(0, 0, dw), (0, 0, -dw)] + ([(st, 0, 0), (-st, 0, 0), (0, st, 0), (0, -st, 0)] if move else [])
            new = max((q(b[1] + i, b[2] + j, b[3] + d), b[1] + i, b[2] + j, b[3] + d) for i, j, d in tries)
            if new[0] > b[0]:
                b = new
            else:
                st, dw = st / 2, dw / 2
        out = max(out or b, b)
    return tuple(float(v) for v in out)


def blobs(mask, least=20):
    """Connected pieces of a mask: list of (pixel mask, centre u, centre v, area), biggest first."""
    n, lab, st, cen = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return [(lab == i, *cen[i], int(st[i, 4])) for i in 1 + np.argsort(-st[1:, 4]) if st[i, 4] >= least]
