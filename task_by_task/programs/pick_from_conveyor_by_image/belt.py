"""Things on the moving belt: finding them in the head picture, telling what they are, and taking hold of them on the move.

belt.png is the empty belt; grips.json lists, per object model and resting pose, places where a hand coming from above can close on it (worked out
from the model geometry): score, point (x, y, height above the belt), opening direction, lean, half width, distance from the middle."""
import json
import os

import cv2
import numpy as np

from . import kin
from . import shapes as S
from .base import grip
from .clear import body
from .path import Path, frame, reachable

UPW = np.array([0, 0, 1.])
BELT = .7615
SPEED = .004                                         # metres per step, towards +x
_here = os.path.dirname(__file__)
REF = cv2.imread(os.path.join(_here, "belt.png"))[:, :, ::-1].astype(np.float32)
GRIPS = json.load(open(os.path.join(_here, "grips.json")))


def mask(rgb):
    """Pixels that differ from the empty belt, without the soft shadows."""
    a, e = cv2.GaussianBlur(rgb.astype(np.float32), (3, 3), 0), cv2.GaussianBlur(REF, (3, 3), 0)
    d = np.abs(a - e).max(2)
    r = a / (e + 1)
    even = r.max(2) - r.min(2) < .12
    shade = even & (r.mean(2) < 1) & (r.mean(2) > .42)
    m = ((d > 20) | (r.mean(2) > 1.22) & (d > 7) | (r.mean(2) < .42)) & ~shade
    m = cv2.morphologyEx(np.uint8(m), cv2.MORPH_CLOSE, np.ones((3, 3))) > 0
    m[:75] = False
    m[330:] = False
    return m


UP_POSE = json.load(open(os.path.join(_here, "up.json")))   # model turn when standing on the belt


class Kind:
    def __init__(self, name, pose, quat, colour):
        quat = quat or UP_POSE[name]
        self.name, self.pose, self.R0, self.colour = name, pose, kin.quat_R(quat), np.array(colour, float)
        self.z = S.ground(name, self.R0, BELT)
        self.grips = GRIPS[f"{name}/{pose}"]
        if name == "donut_0":                            # across the ring, also with the hand slanting outward from the middle (12th number, degrees): round as it is, it is held as well, and further away
            self.grips = self.grips + [[g[0] - .004 * t, *g[1:3], g[3] + h, *g[4:], t] for t, h in ((15, 0.), (25, 0.)) for g in self.grips]


def tell(rgb, m, uv, kinds, see, yaws=np.deg2rad((-35, 0, 35)), weight=150., few=4):
    """Which kind the blob is and where: list of (score, kind, (x, y, yaw, overlap)), best first."""
    out = []
    e = cv2.erode(np.uint8(m & see), np.ones((3, 3))) > 0
    if e.sum() > 20:                                 # only the kinds of about that colour
        c = rgb[e].mean(0)
        kinds = sorted(kinds, key=lambda k: np.linalg.norm(k.colour - c))[:few]
    for k in kinds:
        r = S.find(m, k.name, k.R0, yaws=yaws, z=k.z, see=see, uv=uv, dyaw=np.deg2rad(12), top=2)
        if r is None:
            continue
        f, (c0, r0, c1, r1) = S.silhouette(k.name, kin.rot(2, r[2]) @ k.R0, np.array([r[0], r[1], k.z]))
        px = rgb[r0:r1, c0:c1][f & see[r0:r1, c0:c1]]
        c = np.linalg.norm(px.mean(0) - k.colour) if len(px) > 20 else 200.
        out.append((r[3] - c / weight, k, r))
    return sorted(out, key=lambda v: -v[0])


def seek(rgb, m, kinds, see, colour=45., least=.55):
    """All things of the given kinds: (overlap, kind, (x, y, yaw, overlap)), also where things touch each other."""
    out = []
    for a, uv, b in S.blobs(m, 150):
        v, u = np.nonzero(b)
        n = max(1, int(round((u.max() - u.min()) / 75)))
        starts = [uv] if n == 1 else [(u[k].mean(), v[k].mean()) for k in np.array_split(np.argsort(u), n) if len(k) > 40]
        for k in kinds:
            got = len(out)
            for p in starts:
                r = S.find(m, k.name, k.R0, yaws=np.deg2rad((-35, 0, 35)), z=k.z, see=see, uv=p, dyaw=np.deg2rad(12), top=2)
                if r is None or r[3] < least:
                    continue
                f, (c0, r0, c1, r1) = S.silhouette(k.name, kin.rot(2, r[2]) @ k.R0, np.array([r[0], r[1], k.z]))
                w = f & see[r0:r1, c0:c1]
                if c0 < 1 or c1 > 639 or w.sum() < .5 * f.sum() or np.linalg.norm(rgb[r0:r1, c0:c1][w].mean(0) - k.colour) > colour:
                    continue
                out.append((r[3], k, r))
            if len(got_ := out[got:]) and max(o[0] for o in got_) > .7 or a > 15000:
                continue
            C = []                                   # it may touch something else: try places all over the patch by cover and colour
            v0, u0 = v.min(), u.min()
            for pu in range(u0 + 8, u.max(), 14):
                for pv in range(v0 + 8, v.max(), 14):
                    if not b[pv, pu]:
                        continue
                    for w_ in np.deg2rad((-35, 0, 35) if k.name != "peeler_0" else (-52, -35, -17, 0, 17, 35, 52)):
                        Rk = kin.rot(2, w_) @ k.R0
                        xy = S.place(k.name, Rk, k.z, (pu, pv))
                        f, (c0, r0, c1, r1) = S.silhouette(k.name, Rk, np.array([*xy, k.z]))
                        w = f & see[r0:r1, c0:c1]
                        if c0 < 1 or c1 > 639 or w.sum() < .5 * f.sum() or f.sum() > 1.3 * a:
                            continue
                        cover = (w & m[r0:r1, c0:c1]).sum() / w.sum()
                        far = np.linalg.norm(rgb[r0:r1, c0:c1][w].mean(0) - k.colour)
                        if cover > .75 and far < colour:
                            C.append((cover - far / 100, xy[0], xy[1], w_))
            for c in sorted(C, reverse=True)[:2]:
                x, y, w_, e = outline(rgb, k, c[1:], see)
                if e > .55 and shade(rgb, k, (x, y, w_)) < .8 * colour:
                    out.append((e, k, (x, y, w_, e)))
    out.sort(key=lambda v: -v[0])
    keep = []
    for o in out:
        if all(np.hypot(o[2][0] - q[2][0], o[2][1] - q[2][1]) > .05 for q in keep):
            keep.append(o)
    return keep


def edges(rgb):
    """Filled closed shapes of edges that the empty belt does not have."""
    G = []
    for v in (rgb.astype(np.float32), REF):
        a = cv2.GaussianBlur(v.astype(np.float32), (3, 3), 0)
        G.append(np.max([np.hypot(cv2.Sobel(a[..., c], cv2.CV_32F, 1, 0), cv2.Sobel(a[..., c], cv2.CV_32F, 0, 1)) for c in range(3)], 0))
    m = np.uint8(G[0] - G[1] > 22)
    m[:75] = 0
    m[262:] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7)))
    out = np.zeros_like(m)
    cv2.drawContours(out, [c for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0] if cv2.contourArea(c) > 250], -1, 1, -1)
    return cv2.erode(out, np.ones((3, 3))) > 0


def pattern(rgb, z, name="remote.npy", start=-.40):
    """Places (score, x, y, yaw) where the top of a thing (points and brightness against the empty belt in a file) shows up in the picture, best first: for dark things whose outline cannot be seen."""
    T = np.load(os.path.join(_here, name))
    P, M = T[:, :3], T[:, 3]
    F = [np.float32(np.minimum(cv2.GaussianBlur(v.astype(np.float32).mean(2), (3, 3), 0) / (cv2.GaussianBlur(REF.mean(2), (3, 3), 0) + 5), 1.6)) for v in (rgb,)][0]

    def score(X, Y, w, p, t, F):
        W = p[:, :2] @ kin.rot(2, w)[:2, :2].T
        Q = np.concatenate([(W[None] + np.stack([X, Y], 1)[:, None]).reshape(-1, 2), np.tile(p[:, 2] + z, len(X))[:, None]], 1)
        uv = np.float32(kin.project(Q)).reshape(len(X), -1, 2)
        out = []
        for i in range(0, len(X), 8000):
            s = cv2.remap(F, uv[i:i + 8000, :, 0], uv[i:i + 8000, :, 1], cv2.INTER_LINEAR)
            s = s - s.mean(1, keepdims=True)
            out.append((s * t).mean(1) / (s.std(1) + .02))
        return np.concatenate(out)
    c = slice(None, None, 4)
    n = lambda v: (v - v.mean()) / v.std()
    X, Y = [v.ravel() for v in np.meshgrid(np.arange(start, -.075, .008), np.arange(-.15, .165, .008), indexing="ij")]
    A, m = cv2.GaussianBlur(F, (7, 7), 0), n(M[c])
    C = []
    for w in np.deg2rad(np.arange(-60, 61, 8)):
        s = score(X, Y, w, P[c], m, A)
        C += [(s[i], X[i], Y[i], w) for i in np.argsort(-s)[:12]]
    out = []
    for _, x, y, w in sorted(C, reverse=True)[:40]:
        if any(np.hypot(x - o[1], y - o[2]) < .03 for o in out):
            continue
        b = (-1., x, y, w)
        for d, a in ((.006, 6.), (.003, 3.), (.0015, 1.5)):
            for _ in range(3):
                dx, dy = [v.ravel() for v in np.meshgrid((-d, 0, d), (-d, 0, d))]
                N = [(*(lambda s: (s.max(), b[1] + dx[s.argmax()], b[2] + dy[s.argmax()]))(score(b[1] + dx, b[2] + dy, b[3] + e, P, M, F)), b[3] + e) for e in np.deg2rad((-a, 0, a))]
                k = max(N)
                if k[0] <= b[0] + 1e-6:
                    break
                b = k
        if all(np.hypot(b[1] - o[1], b[2] - o[2]) > .03 for o in out):
            out.append(tuple(float(v) for v in b))
        if len(out) > 3:
            break
    return sorted(out, reverse=True)


def lit(rgb, m):
    """The part of the mask that is brighter than the belt or coloured: no shadow."""
    a, e = cv2.GaussianBlur(rgb.astype(np.float32), (3, 3), 0), cv2.GaussianBlur(REF, (3, 3), 0)
    w = a / (e + 1)
    s = m & ((a.max(2) > e.max(2) + 14) | (w.max(2) - w.min(2) > .15))
    return cv2.morphologyEx(np.uint8(s), cv2.MORPH_CLOSE, np.ones((5, 5))) > 0


def shade(rgb, k, v):
    """Difference between the kind's colour and the picture inside its outline."""
    f, (c0, r0, c1, r1) = S.silhouette(k.name, kin.rot(2, v[2]) @ k.R0, np.array([v[0], v[1], k.z]))
    w = f & S.SEEN[r0:r1, c0:c1]
    return float(np.linalg.norm(rgb[r0:r1, c0:c1][w].mean(0) - k.colour)) if w.any() else 255.


def _edge():
    try:
        import numba
    except Exception:
        return None

    @numba.njit(cache=False)
    def edge(f, g, see, r0, c0):
        """Mean of g along the border of f (one pixel to each side), where it can be seen, and the number of pixels."""
        H, W = f.shape
        t, n = 0., 0
        for i in range(-1, H + 1):
            y = r0 + i
            if y < 0 or y >= g.shape[0]:
                continue
            for j in range(-1, W + 1):
                x = c0 + j
                if x < 0 or x >= g.shape[1] or not see[y, x]:
                    continue
                on, off = False, False
                for a in range(i - 1, i + 2):
                    for b in range(j - 1, j + 2):
                        if 0 <= a < H and 0 <= b < W and f[a, b]:
                            on = True
                        else:
                            off = True
                if on and off:
                    t += g[y, x]
                    n += 1
        return t / max(n, 1), n
    z = np.zeros((4, 4), bool)
    edge(z, np.zeros((8, 8), np.float32), np.zeros((8, 8), bool), 0, 0)
    return edge


try:
    _EDGE = _edge()
except Exception:
    _EDGE = None


def outline(rgb, k, r, see, reach=.045):
    """Sharper pose of a dark thing on the dark belt, where its shadow spoils the filled shape: the drawn outline is laid on strong edges."""
    a = cv2.GaussianBlur(rgb.astype(np.float32), (3, 3), 0)
    g = np.max([np.hypot(cv2.Sobel(a[..., c], cv2.CV_32F, 1, 0), cv2.Sobel(a[..., c], cv2.CV_32F, 0, 1)) for c in range(3)], 0)
    g = cv2.GaussianBlur(np.minimum(g, 70.) / 70, (3, 3), 0)
    e0 = cv2.GaussianBlur(REF, (3, 3), 0)
    w = a / (e0 + 1)
    sure = (a.max(2) > e0.max(2) + 14) | (w.max(2) - w.min(2) > .15)   # brighter than the belt or coloured: no shadow, must lie inside
    sure |= g > .5                                                    # shadows have soft edges

    K3, K5, K21 = np.ones((3, 3)), np.ones((5, 5)), np.ones((21, 21))
    gf = g.astype(np.float32)

    def q(v, least=-9.):
        """Mean edge strength along the outline less what sticks out around it; below `least` only an upper limit."""
        f, (c0, r0, c1, r1) = S.silhouette(k.name, kin.rot(2, v[2]) @ k.R0, np.array([v[0], v[1], k.z]))
        inside = f
        if not (-20 < r0 - 1 < 470 and -20 < c0 - 1 < 630):
            return 0.
        if _EDGE:
            edge, n = _EDGE(f, gf, see, r0, c0)
        else:
            u = np.pad(np.uint8(f), 1)
            e = (cv2.dilate(u, K3) > 0) & (cv2.erode(u, K3) == 0)
            y0, x0 = max(0, 1 - r0), max(0, 1 - c0)
            e = e[y0:, x0:]
            y, x = max(r0 - 1, 0), max(c0 - 1, 0)
            G, V = gf[y:y + e.shape[0], x:x + e.shape[1]], see[y:y + e.shape[0], x:x + e.shape[1]]
            e = e[:G.shape[0], :G.shape[1]] & V
            n = e.sum()
            edge = float(G[e].mean()) if n else 0.
        if n <= 20:
            return 0.
        if edge < least:
            return edge - 1.
        lim = 14
        y1, x1 = max(0, r0 - lim), max(0, c0 - lim)
        y2, x2 = r0 + inside.shape[0] + lim, c0 + inside.shape[1] + lim
        near = sure[y1:y2, x1:x2] & see[y1:y2, x1:x2]
        big = np.zeros(near.shape, np.uint8)
        yy, xx = r0 - y1, c0 - x1
        h, l = min(inside.shape[0], big.shape[0] - yy), min(inside.shape[1], big.shape[1] - xx)
        big[yy:yy + h, xx:xx + l] = inside[:h, :l]
        ring = (cv2.dilate(big, K21) > 0) & (cv2.dilate(big, K5) == 0)
        return edge - .8 * np.count_nonzero(near & ring) / max(60., np.count_nonzero(inside))
    C, low = [], -9.
    for dx in np.arange(-reach, reach + .001, .009):
        for dy in np.arange(-reach, reach + .001, .009):
            for w in np.deg2rad(np.arange(-36, 37, 9)):
                C.append((q((r[0] + dx, r[1] + dy, w), low), r[0] + dx, r[1] + dy, w))
        C = sorted(C, reverse=True)[:4]
        low = C[-1][0]
    best = None
    for b in C:
        st = np.array([.004, .004, np.deg2rad(4)])
        while st[0] > .0006:
            n = max((q(v), *v) for v in (np.array(b[1:]) + d for d in np.vstack([np.diag(st), -np.diag(st)])))
            if n[0] > b[0]:
                b = n
            else:
                st = st / 2
        if best is None or b[0] > best[0]:
            best = b
    return best[1], best[2], best[3], best[0]


HULL = dict(np.load(os.path.join(_here, "hand_hull.npz")))      # the convex parts of the hand (body, camera, its foot, both fingers) as planes, tip at the origin


def _compiled():
    """inside_hand and deepest in compiled form; None without numba."""
    try:
        import numba
    except Exception:
        return None
    names = ("link6", "camera_base", "camera", "left", "right")
    E = np.vstack([HULL[k] for k in names]).astype(float)
    S = np.concatenate([np.full(len(HULL[k]), 1. if k == "left" else -1. if k == "right" else 0.) for k in names]) * E[:, 1]
    B = np.r_[0, np.cumsum([len(HULL[k]) for k in names])]

    @numba.njit(cache=False)
    def one(x, y, z, op, d):
        for h in range(5):
            m = 1e9
            for i in range(B[h], B[h + 1]):
                v = S[i] * op - (x * E[i, 0] + y * E[i, 1] + z * E[i, 2] + E[i, 3])
                if v < m:
                    m = v
                    if m <= d:
                        break
            if m > d:
                d = m
        return d

    @numba.njit(cache=False)
    def each(X, op):
        out = np.empty(len(X))
        for n in range(len(X)):
            out[n] = one(X[n, 0], X[n, 1], X[n, 2], op, -9.)
        return out

    @numba.njit(cache=False)
    def deep(X, T, R, op, d):
        for k in range(len(T)):
            for n in range(len(X)):
                a, b, c = X[n, 0] - T[k, 0], X[n, 1] - T[k, 1], X[n, 2] - T[k, 2]
                if a * a + b * b + c * c > .1225:                  # no part of the hand is that far from the fingertips
                    continue
                d = one(a * R[k, 0, 0] + b * R[k, 1, 0] + c * R[k, 2, 0], a * R[k, 0, 1] + b * R[k, 1, 1] + c * R[k, 2, 1], a * R[k, 0, 2] + b * R[k, 1, 2] + c * R[k, 2, 2], op[k], d)
        return d
    each(np.zeros((1, 3)), .01), deep(np.zeros((1, 3)), np.zeros((1, 3)), np.eye(3)[None].copy(), np.zeros(1), -1.)
    return each, deep


try:
    _FAST = _compiled()
except Exception:
    _FAST = None


def inside_hand(X, op):
    """How deep points (hand frame) are in the open hand, in metres; below zero: outside."""
    if _FAST:
        return _FAST[0](np.ascontiguousarray(X, float), float(op))
    d = np.full(len(X), -9.)
    for k in ("link6", "camera_base", "camera", "left", "right"):
        E = HULL[k]
        d = np.maximum(d, -(X @ E[:, :3].T + E[:, 3] - (op * E[:, 1] if k == "left" else -op * E[:, 1] if k == "right" else 0.)).max(1))
    return d


def deepest(X, T, R, op, floor=-.02):
    """How deep any of the points X gets into the hand on its way (fingertip places T, directions R, half openings op), at least `floor`."""
    if _FAST:
        return float(_FAST[1](np.ascontiguousarray(X, float), np.array(T, float).reshape(-1, 3), np.array(R, float).reshape(-1, 3, 3), np.array(op, float).reshape(-1), float(floor)))
    return max([floor] + [float(inside_hand((X - t) @ r, o).max()) for t, r, o in zip(T, R, op)])


def _skin():
    """Points on the hand's surface (hand frame) with the finger they move with: 0 none, 1 left, -1 right; for a closed hand."""
    out = []
    g = np.arange(-.20, .20, .009)
    X = np.stack(np.meshgrid(g, g, g), -1).reshape(-1, 3)
    for k in ("link6", "camera_base", "camera", "left", "right"):
        E = HULL[k]
        d = -(X @ E[:, :3].T + E[:, 3]).max(1)
        s = X[(d > 0) & (d < .012)]
        out.append(np.c_[s, np.full(len(s), 1. if k == "left" else -1. if k == "right" else 0.)])
    return np.vstack(out)


SKIN = _skin()


def hands_gap(A, B):
    """Smallest distance (metres, at least) between two open hands on their way. A, B: lists of (tip, matrix, half opening), step by step."""
    m = 9.
    for (t, R, o), (u, Q, w) in zip(A, B):
        if np.linalg.norm(t - u) > .40:
            m = min(m, .05)
            continue
        for (a, M, x), (b, N, y) in (((t, R, o), (u, Q, w)), ((u, Q, w), (t, R, o))):
            P = (SKIN[:, :3] + SKIN[:, 3:] * x * np.array([0, 1., 0])) @ M.T + a
            m = min(m, -float(inside_hand((P - b) @ N, y).max()))
    return m


def behind(rgb, b, uv, w, kinds):
    """Points of a thing of which only the patch b is seen beside the thing w, because the two overlap in the picture; None when nothing fits."""
    free = b | (cv2.dilate(w, np.ones((13, 13))) > 0)
    near = cv2.dilate(np.uint8(b), np.ones((5, 5))) > 0
    if not (cv2.dilate(w, np.ones((21, 21))) > 0)[b].any():
        return None
    best, n = None, b.sum()
    for q in kinds:
        for yaw in np.deg2rad((-35, 0, 35)):
            R = kin.rot(2, yaw) @ q.R0
            x0, p0 = S.place(q.name, R, q.z, uv), kin.unproject(np.asarray(uv, float), q.z)[:2]
            for du in range(-32, 33, 8):
                for dv in range(-32, 33, 8):
                    xy = x0 + kin.unproject(np.array([uv[0] + du, uv[1] + dv], float), q.z)[:2] - p0
                    f, (c0, r0, c1, r1) = S.silhouette(q.name, R, np.array([*xy, q.z]))
                    if c0 < 1 or r0 < 1 or c1 > 639 or r1 > 479:
                        continue
                    F = f.sum()
                    cover, fit = (f & b[r0:r1, c0:c1]).sum() / n, (f & (free | near)[r0:r1, c0:c1]).sum() / F
                    if cover < .75 or fit < .85:
                        continue
                    s = cover + fit - np.linalg.norm(rgb[r0:r1, c0:c1][f].mean(0) - q.colour) / 150
                    if best is None or s > best[0]:
                        best = s, q, R, xy
    if best is None or best[0] < 1.3:
        return None
    _, q, R, xy = best
    P = S.points(q.name)
    return P[::max(1, len(P) // 500)] @ R.T + [*xy, q.z]


def neighbours(rgb, m, k, r, kinds):
    """Points of the other things on the belt: each patch of the mask that does not belong to the thing itself is given the shape of the kind
    it looks most like, or a column up to 8 cm (11 cm for a large patch) where none fits."""
    f, (c0, r0, c1, r1) = S.silhouette(k.name, kin.rot(2, r[2]) @ k.R0, np.array([r[0], r[1], k.z]))
    w = np.zeros(m.shape, np.uint8)
    w[r0:r1, c0:c1] = f
    o = m & S.SEEN & (cv2.dilate(w, np.ones((13, 13))) == 0)
    l = cv2.morphologyEx(np.uint8(lit(rgb, o)), cv2.MORPH_OPEN, np.ones((5, 5))) > 0
    out = []
    for a, uv, b in S.blobs(l, 120):
        T = tell(rgb, b, uv, kinds, S.SEEN, few=5) if a < 16000 else []
        if T and T[0][2][3] > .5:
            _, q, v = T[0]
            P = S.points(q.name)
            P = P[::max(1, len(P) // 500)] @ (kin.rot(2, v[2]) @ q.R0).T + [v[0], v[1], q.z]
        else:
            v, u = np.nonzero(b)
            n = (v % 4 == 0) & (u % 4 == 0)
            if not n.any():
                continue
            h = behind(rgb, b, uv, w, kinds) if a < 3000 else None
            if h is not None:
                out.append(h)
            P = np.vstack([kin.unproject(np.stack([u[n], v[n]], 1).astype(float), BELT + h) for h in ((.015, .045, .08, .11) if a > 900 else (.015, .045, .08))])
        out.append(P)
    tall = [q for q in kinds if q.name in ("garage_16", "bag_0") and q.name != k.name]     # much higher than the columns: looked for as a whole
    for _, q, v in seek(rgb, o, tall, S.SEEN) if tall else []:
        P = S.points(q.name)
        out.append(P[::max(1, len(P) // 900)] @ (kin.rot(2, v[2]) @ q.R0).T + [v[0], v[1], q.z])
    if not out:
        return None
    P = np.vstack(out)
    P = P[(abs(P[:, 0] - r[0]) < .7) & (P[:, 2] > BELT + .003)]
    return P if len(P) else None


# grips below this score hardly ever held (0 of 5 ice cream and camera, 0 of 3 tape, 0 of 2 peeler, 3 of 6 toy)
SOUND = {"ice_cream_0": .8, "camera_2": 1.05, "correction_tape_0": 1.1, "peeler_0": 1.2, "toy_1": 1.1, "car_9": 1.1, "car_10": .84}


def take(*args, **kw):
    """Path that picks the thing up while it moves. at: (x, y, yaw) now; spots: x positions where to close; around: points of other things now; block: points of something that stands still beside the belt;
    held: points of the thing itself now, which must not touch that either; ahead: how far it is carried on while lifting;
    post: (low corner, high corner) of something the arm must not run into; draws: how far it may be drawn back against the belt while lifting;
    bump: function (steps, half opening) that tells how deep the arm runs into something while it lifts.
    weak: 1 also grips below SOUND, -1 only the best ones, 2 slanted ones.
    Returns (path, step of closing, grip) or None."""
    for way in ((0., .07), (-.04, .07), (-.02, .045), (-.05, .05)):       # from straight above, or, where that is out of reach, from the front or from lower
        f = _take(*args, way=way, **kw)
        if f:
            return f


def _take(arm, q, g, kind, at, spots, lag=-.7, lift=.16, back=0., most=200, around=None, block=None, held=None, ahead=.10, post=None, draws=(0.,), bump=None, way=(0., .07), weak=False):
    J = []
    G = kind.grips[:most]
    if weak == 2:                                     # out of reach for a hand from straight above: slant it a little, the finger nearer to the robot lower
        G = [[g[0] - .2 - .015 * (abs(c) - 8), *g[1:3], max(.006, g[3] + g[6] * np.sin(np.deg2rad(abs(c))) - (.002 if g[3] < .013 else 0.)), *(list(g[4:10]) + [0, 0])[:6], g[10] if len(g) > 10 else .014, c] for c in (8, -8, 12, -12, 20, -20) for g in G if g[5] == 0 and len(g) < 12 and (abs(c) < 9 or g[3] > .013)]      # over a flat thing the upper finger would slip
    for gr in G:
        sc, gx, gy, gz, th, lean, half = gr[:7]
        if kind.name == "car_10" and (lean > 40 or sc < .5):      # it slips out of these
            continue
        if sc < SOUND.get(kind.name, -9.) and not weak or weak == -1 and sc < 1.2:
            continue
        if kind.name == "car_10" and weak in (-1, 2) and (np.hypot(gx, gy) > .01 or abs(np.sin(np.deg2rad(th))) < .97):      # in its middle it always held (26 of 26)
            continue
        if kind.name in ("car_9", "car_10") and gx < -.02:             # so far to this end it drops out while it is carried (0 of 5)
            continue
        if kind.name == "sachet_0" and half < .034:       # above its widest part the bag is squeezed out of the fingers
            continue
        n_ = kind.name.rsplit("_", 1)[0]                # grips that slipped more often than others as good: 30 of 36, 5 of 7, 39 of 44
        slips = 10 * (n_ == "camera" and abs(sc - 1.142) < .002) + 15 * (n_ == "puppet" and half < .02) + 5 * (n_ == "game_machine" and th == 60)
        w = at[2]
        P = kin.rot(2, w) @ np.array([gx, gy, 0]) + [at[0], at[1], BELT + max(gz, .006)]
        o = kin.rot(2, w + np.deg2rad(th)) @ np.array([1., 0, 0])
        side = np.cross(UPW, o)
        b = np.deg2rad(lean)
        for sg in (1, -1):
            if len(gr) > 8 and gr[8] * sg < 0:        # the camera on the hand would touch the thing or the belt
                continue
            M = frame(-np.cos(b) * UPW + np.sin(b) * side, sg * o)
            if len(gr) > 11:
                c = np.deg2rad(gr[11])
                M = frame(-np.cos(c) * UPW - np.sin(c) * o, sg * (np.cos(c) * o - np.sin(c) * UPW))
            off = np.array([0, way[0], way[1]]) if lean < 40 and len(gr) < 12 else -(.095 if lean >= 40 else way[1]) * M[:, 0]       # a hand lying low comes from the side, under the wide rim of a cup
            room = gr[10] if len(gr) > 10 else .014
            pen = 0.
            if around is not None:
                X, op = (around - P) @ M, min(.044, half + room)
                pen = min(70., 5000 * max(0., .003 + max(inside_hand(X - u * off @ M, op).max() for u in (0, .3, .7))))
            for xm in spots:
                n = int((xm - P[0]) / SPEED)          # steps until the grip point is at xm
                for dr in draws if n >= 25 else ():
                    J.append((slips + 40 * (kind.name in ("car_9", "car_10", "remote_1") and (np.hypot(gx, gy) > (.03 if kind.name == "car_9" else .05 if kind.name == "car_10" else .045) or kind.name == "car_10" and .01 < np.hypot(gx, gy) < .04) or kind.name == "sachet_0" and np.hypot(gx, gy) > .035) + 40 * (kind.name == "car_10" and abs(np.sin(np.deg2rad(th))) < .97) - 80 * sc + 20 * abs(b) + .15 * n + pen + 400 * max(0., np.hypot(gx, gy) - .055) + 40 * dr, len(J), n, gr, P, M, off, np.array([xm, P[1], P[2]]), min(.044, half + room), dr))
    if not J:
        return None
    ok = reachable(arm, [j[7] - [.05, 0, 0] + j[6] for j in J] + [j[7] for j in J] + [j[7] + [ahead - j[9], -back, lift] for j in J], [j[5] for j in J] * 3).reshape(3, -1).all(0)
    J = sorted((j for j, k in zip(J, ok) if k), key=lambda j: j[:2])
    own = S.points(kind.name)
    own = own[::max(1, len(own) // 700)] @ (kin.rot(2, at[2]) @ kind.R0).T + [at[0], at[1], kind.z]
    best = None
    done = 0
    tall = None if around is None else around[around[:, 2] > BELT + .13]
    tall = None if tall is None or not len(tall) else tall[::max(1, len(tall) // 60)]
    for c, _, n, gr, P, M, off, _, op, dr in J:
        if done >= (60 if bump is None else 110):
            break
        done += 1
        if best is not None and c - 18 > best[0]:
            break
        og = grip(op)
        nd, nl = 9, 26                                 # steps going down and up
        T = lambda i: P + [SPEED * (i + lag), 0, 0]
        slow = lambda u: (u - u * u / 2) * nl          # come to rest while lifting
        up = lambda i, u: T(i) + [SPEED * slow(u) - dr * u * u, -back * u * u, lift * u * u * (3 - 2 * u)]
        if block is not None:
            D = max(inside_hand((block - x) @ M, o).max() for x, o in [(T(n - nd) + off, op), (T(n + 4), op)] + [(up(n + 9, u), max(.004, gr[6])) for u in (0., .3, .6, .85, 1.)])
            if held is not None:
                lo, hi = block.min(0) - .008, block.max(0) + .008
                for u in (0., .15, .3, .45, .6, .8, 1.):
                    Y = held + up(n + 9, u) - P
                    D = max(D, float(np.minimum(Y - lo, hi - Y).min(1).max()) - .004)
            if D > -.004:
                done -= .7
                c += 5000 * (D + .004)
        tried, ways = [], {}
        for high, late in ((0., 0), (.07, 0), (.14, 0), (0., 1), (.07, 1), (.14, 1)):      # wait higher where other things pass, or wait first and go there late
            p = Path(arm, q, g)
            p.quick = True
            nh = int(np.ceil(high / .012))
            if late:
                if (high, 0) not in ways or n - nd - nh - ways[high, 0] < 4:
                    continue
                p.hold(n - nd - nh - ways[high, 0])
            w0 = len(p)
            p.go(T(n - nd - nh) + off + [0, 0, high], M, og)
            if not p.ok or len(p) > n - nd - nh:
                continue
            ways[high, late] = len(p) - w0
            p.hold(n - nd - nh - len(p))
            for i in range(nh):
                p.pose(T(len(p) + 1) + off + [0, 0, high * (1 - (i + 1) / nh)], M, og)
            for i in range(nd):
                u = (i + 1) / nd
                p.pose(T(len(p) + 1) + off * (1 - u), M, og)
            p.pose(T(len(p) + 1), M, og)
            for i in range(6):
                p.pose(T(len(p) + 1), M, og * (1 - (i + 1) / 6))
            for i in range(3):
                p.pose(T(len(p) + 1), M, 0.)
            b0 = len(p)
            for i in range(nl):
                p.pose(up(b0, (i + 1) / nl), M, 0.)
            if not p.ok:
                continue
            hit = -.003
            if around is not None:
                for t in list(range(4, b0 - 9, 4)) + [b0 - 9, b0 - 4, b0 + 8, b0 + 16, len(p) - 1]:
                    x, R = kin.fk(arm, p.out[t][0])
                    hit = max(hit, inside_hand((around + [SPEED * t, 0, 0] - x) @ R, min(.044, max(.004, p.out[t][1] * .054 - .01, gr[6]))).max())
            touch = 0.                                 # the thing itself must not run into the waiting hand, nor be pushed over on the way down
            for t in list(range(4, b0 - 9, 4)) + [b0 - 15, b0 - 13, b0 - 11]:
                x, R = kin.fk(arm, p.out[t][0])
                touch = max(touch, inside_hand((own + [SPEED * (t + 1), 0, 0] - x) @ R, op).max() + (.007 if t < b0 - 19 - nh else -.001))       # well clear of it while waiting
            into = 0.
            if post is not None:
                X, r = body(arm, np.array([s[0] for s in p.out[::3]]), np.array([s[1] for s in p.out[::3]]), None)
                d = np.maximum(np.array(post[0]) - X, X - np.array(post[1])).max(-1)
                into = max(0., float((r - d).max()) - .012)
            if tall is not None:                       # nor the forearm into a high thing beside it
                I = np.arange(0, len(p), 4)
                X, r = body(arm, np.array([p.out[t][0] for t in I]), np.array([p.out[t][1] for t in I]), None)
                Y = tall[None] + np.stack([SPEED * I, 0 * I, 0 * I], 1)[:, None]
                d = np.sqrt(((X[:, :, None] - Y[:, None]) ** 2).sum(-1)).min(2)
                into = max(into, .5 * max(0., float((r - d).max()) - .004))
            tried.append((min(150., 5000 * (hit + .003)) + min(150., 6000 * touch) + min(300., 8000 * into) + 4 * bool(high) + 6 * late, high + late, p))
            if hit <= -.0029 and into <= 0 and touch <= 0:
                break
        if not tried:
            continue
        e, _, p = min(tried, key=lambda v: v[:2])
        if bump is not None:
            e += min(400., 8000 * bump(p.out[-nl - 6:], max(.004, gr[6])))
        c += e
        p.clash = e
        if e > 5:
            done -= .5
        if p.ok:
            c -= 60 * min(p.slack, .3)
            if best is None or c < best[0]:
                best = c, p, n, gr
    return best and best[1:]
