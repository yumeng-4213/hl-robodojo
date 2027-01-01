"""Find the ruler and the three cubes in the head camera picture, using only colour and known sizes."""
import cv2
import numpy as np

from . import kin

TABLE = .765
SIDE = .035
LENGTH = .55
UP = 3  # masks are compared at 3x resolution
X0, Y0, X1, Y1 = 90, 90, 550, 330  # part of the picture that shows the work area


def masks(rgb):
    r, g, b = [cv2.GaussianBlur(rgb, (3, 3), 0)[:, :, i].astype(np.float32) for i in range(3)]
    cube = (r > 1.5 * g + 10) & (b > 1.5 * g + 10)
    white = (np.minimum(np.minimum(r, g), b) > 105) & (np.maximum(np.maximum(r, g), b) < 1.35 * np.minimum(np.minimum(r, g), b) + 10)
    return cube, white


def hull(x, y, yaw):
    c, s, h = np.cos(yaw), np.sin(yaw), SIDE / 2
    P = [[x + c * a - s * b, y + s * a + c * b, TABLE + z] for a in (-h, h) for b in (-h, h) for z in (0, SIDE)]
    return cv2.convexHull(np.float32(kin.project(np.array(P))))[:, 0]


def draw(shape, poses, org=(X0, Y0)):
    m = np.zeros(shape, np.uint8)
    for p in poses:
        cv2.fillConvexPoly(m, np.int32(np.round((hull(*p) - org + .5) * UP * 16 - 8)), 1, shift=4)
    return m > 0


def find_cubes(mask):
    """Three (x, y, yaw), yaw within +-45 degrees, and the overlap quality."""
    v, u = np.nonzero(mask[Y0:Y1, X0:X1])
    if len(u) < 60:
        return None, 0.
    a, b, c, d = max(u.min() - 12, 0) + X0, max(v.min() - 12, 0) + Y0, u.max() + 13 + X0, v.max() + 13 + Y0
    m = cv2.resize(mask[b:d, a:c].astype(np.float32), None, fx=UP, fy=UP, interpolation=cv2.INTER_LINEAR) > .5
    W = kin.unproject(np.c_[u + X0, v + Y0].astype(float), TABLE + SIDE / 2)[:, :2].astype(np.float32)
    _, _, C = cv2.kmeans(W, 3, None, (3, 50, 1e-5), 8, cv2.KMEANS_PP_CENTERS)
    q = lambda P: (m & (d := draw(m.shape, P, (a, b)))).sum() / max(1, (m | d).sum())
    P = np.c_[C, np.zeros(3)].astype(float)
    for k in range(3):  # coarse yaw
        P[k, 2] = max(np.deg2rad(np.arange(-45, 45, 10)), key=lambda t: q(np.r_[P[:k], [[*P[k, :2], t]], P[k + 1:]]))
    best = q(P)
    for st, sa in ((.006, .15), (.003, .08), (.0015, .04), (.0007, .02)):
        for _ in range(8):
            moved = False
            for k in range(3):
                for d in ((st, 0, 0), (-st, 0, 0), (0, st, 0), (0, -st, 0), (0, 0, sa), (0, 0, -sa)):
                    T = P.copy()
                    T[k] += d
                    s = q(T)
                    if s > best + 1e-6:
                        P, best, moved = T, s, True
            if not moved:
                break
    P[:, 2] = (P[:, 2] + np.pi / 4) % (np.pi / 2) - np.pi / 4
    return P, best


def find_ruler(white):
    """Middle, yaw and visible length of the long white strip. Works even if glare on the wood touches it."""
    v, u = np.nonzero(white[Y0:Y1, X0:X1])
    W = kin.unproject(np.c_[u + X0, v + Y0].astype(float), TABLE + .008)[:, :2]
    W = W[(np.abs(W[:, 0]) < .42) & (W[:, 1] > -.33) & (W[:, 1] < .25)]
    best = (0,)
    for t in np.deg2rad(np.arange(-45, 46, 1.)):  # the strip as wide as the ruler that is filled along the greatest length
        ux, n = np.array([np.cos(t), np.sin(t)]), np.array([-np.sin(t), np.cos(t)])
        G = np.zeros((90, 125), bool)
        G[np.clip(((W @ ux + .45) / .01).astype(int), 0, 89), np.clip(((W @ n + .5) / .008).astype(int), 0, 124)] = True
        F = G[:, :-3] | G[:, 1:-2] | G[:, 2:-1]
        k = int(F.sum(0).argmax())
        if F[:, k].sum() > best[0]:
            best = (F[:, k].sum(), t, (k + 1.5) * .008 - .5)
    if best[0] < 25:
        return None
    ux, n = np.array([np.cos(best[1]), np.sin(best[1])]), np.array([-np.sin(best[1]), np.cos(best[1])])
    t, off = best[1], best[2]
    for half in (.034, .026, .020, .018, .018):  # refine the line on 1 cm slices that are as wide as the ruler, so glare and grippers drop out
        ux, n = np.array([np.cos(t), np.sin(t)]), np.array([-np.sin(t), np.cos(t)])
        s, d = W @ ux, W @ n - off
        k = np.round(s / .01).astype(int)
        S = []
        for i in np.unique(k):
            e = d[(k == i) & (np.abs(d) < half)]
            if len(e) > 3 and .014 < np.ptp(e) < .029:
                S.append((i * .01, (e.min() + e.max()) / 2))
        S = np.array(S)
        if len(S) < 15:
            return None
        i, j = np.triu_indices(len(S), 8)
        a = np.median((S[j, 1] - S[i, 1]) / (S[j, 0] - S[i, 0]))
        z = np.median(S[:, 1] - a * S[:, 0])
        t, off = t + np.arctan(a), (off + z) * np.cos(np.arctan(a))
    S = S[np.abs(S[:, 1] - a * S[:, 0] - z) < .004, 0]
    S = max(np.split(S, np.nonzero(np.diff(S) > .13)[0] + 1), key=len)
    ux, n = np.array([np.cos(t), np.sin(t)]), np.array([-np.sin(t), np.cos(t)])
    lo, hi = S[0] - .005, S[-1] + .005
    return ux * (lo + hi) / 2 + n * off, t, hi - lo  # a hidden end only shifts the middle along the ruler, which the sweep tolerates


def find_scene(rgb):
    """Returns (ruler middle, ruler yaw, cube centres 3x2, cube yaws). Raises ValueError if something cannot be seen."""
    cube, white = masks(rgb)
    P, fit = find_cubes(cube)
    if P is None:
        raise ValueError("no cubes")
    r = find_ruler(white)
    if r is None:
        raise ValueError("no ruler")
    find_scene.last = {"cube_yaw": P[:, 2], "fit": fit, "length": r[2]}
    return r[0], r[1], P[:, :2], P[:, 2]
