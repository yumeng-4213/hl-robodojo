"""Where the arm itself is: points on its links from the robot's own model files, against simple boxes standing around."""
import functools
import os

import numpy as np

from . import kin


CAM = True          # False: without the camera on the wrist, the last resort when there is no other way
BARE = 151          # points of link 6 itself


@functools.lru_cache(None)
def _links():
    d = np.load(os.path.join(os.path.dirname(__file__), "objs", "arm2.npz"))
    return [d[f"l{i}"] for i in range(2, 9)]


def points(arm, Q, half):
    """World points (N, M, 3) of links 2..8 for joints Q (N, 6); half: finger half opening."""
    Q = np.atleast_2d(np.asarray(Q, float))
    n = len(Q)
    p, R, out = np.tile(kin.BASE[arm], (n, 1)), np.tile(kin.rot(2, np.pi / 2), (n, 1, 1)), []
    L = _links()
    if not CAM:
        L = [v[:BARE] if i == 4 else v for i, v in enumerate(L)]
    half = np.broadcast_to(np.asarray(half, float), (n,))
    for j, (o, F, ax) in enumerate(kin._FIX):
        p = p + R @ o
        R = R @ F @ kin._rot_b(ax, Q[:, j])
        if j >= 1:
            out.append(np.einsum("nij,mj->nmi", R, L[j - 1]) + p[:, None])
    for e, l in ((1, L[5]), (-1, L[6])):
        q = l[None] + np.array([.08657, e * .0249, -.00024]) + np.stack([0 * half, e * half, 0 * half], -1)[:, None]
        out.append(np.einsum("nij,nmj->nmi", R, q) + p[:, None])
    return np.concatenate(out, 1)


class Field:
    """Distance to the surface of a known thing (its own mesh at rest, origin at the table under it), looked up in a grid."""
    H = .005

    def __init__(self, name):
        from scipy import ndimage

        from . import scene, things
        self.fat = 0.
        if name.startswith("rest:"):          # the other arm, waiting beside its base
            from .base import ASIDE
            P, self.fat = points(name[5:], ASIDE[name[5:]], .054)[0] - [0, 0, .765], .025
        else:
            name, fat = (name.split("+") + ["0"])[:2]          # name+7: 7 mm larger all round
            self.fat = float(fat) / 1000
            name, k = (name.split("#") + ["0"])[:2]
            R0, h = things.rests(name)[int(k)]
            P = scene.obj(name).skin(60000)[0] @ R0.T + [0, 0, h]
        self.lo = P.min(0) - .045
        n = np.ceil((P.max(0) + .045 - self.lo) / self.H).astype(int) + 1
        V = np.ones(n, bool)
        i = np.round((P - self.lo) / self.H).astype(int)
        V[i[:, 0], i[:, 1], i[:, 2]] = False
        self.d = (ndimage.distance_transform_edt(V) * self.H).astype(np.float32)
        self.n = n
        self.up = self.lo + (n - 1) * self.H

    def __call__(self, P):
        i = np.round((P - self.lo) / self.H).astype(int)
        a, b, c = i[..., 0], i[..., 1], i[..., 2]
        k = (a >= 0) & (a < self.n[0]) & (b >= 0) & (b < self.n[1]) & (c >= 0) & (c < self.n[2])
        r = np.full(P.shape[:-1], .045, np.float32)
        r[k] = self.d[a[k], b[k], c[k]]
        r[k] -= self.fat
        return r


@functools.lru_cache(None)
def field(name):
    return Field(name)


def gap(P, walls):
    """Smallest distance of points (..., M, 3) to the walls. A wall is a box (low corner, high corner; negative inside)
    or a known thing (name or name#which rest pose, x, y, yaw, height it stands at)."""
    shape = P.shape[:-2]
    P = np.asarray(P).reshape(-1, *P.shape[-2:])
    r = np.full(len(P), 9.)
    lo, hi = P.min(1), P.max(1)
    for b in walls:          # poses whose bounding box is far from the wall are not looked at closely
        if isinstance(b[0], str) and b[0].startswith("arm:"):          # only for the other arm, see gap_arm
            continue
        if isinstance(b[0], str):
            f, R, c = field(b[0]), kin.rot(2, b[3]), np.array([b[1], b[2], b[4] if len(b) > 4 else .765])
            m = R @ ((f.lo + f.up) / 2) + c
            h = np.abs(R) @ ((f.up - f.lo) / 2)          # its grid reaches 45 mm beyond the thing
            k = np.nonzero(((lo < m + h) & (hi > m - h)).all(1))[0]
            r = np.minimum(r, .045)
            if len(k):
                r[k] = np.minimum(r[k], f((P[k] - c) @ R).min(-1))
        else:
            b = np.asarray(b, float)
            c, h = (b[:3] + b[3:]) / 2, (b[3:] - b[:3]) / 2
            k = np.nonzero(np.maximum(lo - c - h, c - h - hi).max(1) < r)[0]
            if len(k):
                d = np.abs(P[k] - c) - h
                r[k] = np.minimum(r[k], np.maximum(np.maximum(d[..., 0], d[..., 1]), d[..., 2]).min(-1))
    return r.reshape(shape)


STOP4 = -1.95          # joint 4 runs into the forearm a little further on and then stays stuck there


def gap_arm(arm, Q, half, boxes):
    d = gap(points(arm, Q, half), [b if b[0] not in ("arm:left", "arm:right") else ("rest:" + b[0][4:], *b[1:]) for b in boxes if not (isinstance(b[0], str) and b[0] == "arm:" + arm)])
    return np.where(np.asarray(Q)[:, 3] < STOP4, -1., d)


def bump(P, T, M, half, deep=.063):
    """Does the open hand at tip T with frame M touch the thing it is about to take (points P)? Returns the share of points inside the hand."""
    q = (P - T) @ M
    x, y, z = q[:, 0], np.abs(q[:, 1]), np.abs(q[:, 2])
    palm = (x < -deep) & (x > -deep - .08) & (y < .088) & (z < .035)
    fing = (x < .002) & (x > -.075) & (y > half) & (y < half + .024) & (z < np.where(x > -.03, .009, .014))
    return float((palm | fing).mean())
