"""An open box in the head picture: where its floor is, how high its walls are; and how several things lie side by side in it."""
import itertools

import cv2
import numpy as np

from . import cutout, kin
from .base import TABLE


def edge_field(rgb):
    F = np.log(rgb.astype(np.float32) + 12)
    F = cv2.GaussianBlur(F, (0, 0), .9)
    gx, gy = cv2.Sobel(F, cv2.CV_32F, 1, 0, ksize=3) / 8, cv2.Sobel(F, cv2.CV_32F, 0, 1, ksize=3) / 8
    return gx, gy


def along(E, a, b, n=40):
    """How much of the line a-b (points in space) is an edge in the picture."""
    s = np.linspace(.04, .96, n)[:, None]
    uv = kin.HEAD.project(a + (b - a) * s).astype(np.float32)
    d = uv[-1] - uv[0]
    m = np.array([-d[1], d[0]]) / max(np.linalg.norm(d), 1e-6)
    best = 0
    for k in (-1, 0, 1):
        q = uv + k * m
        gx = cv2.remap(E[0], q[None, :, 0], q[None, :, 1], cv2.INTER_LINEAR)[0]
        gy = cv2.remap(E[1], q[None, :, 0], q[None, :, 1], cv2.INTER_LINEAR)[0]
        v = np.minimum(np.abs(gx * m[0] + gy * m[1]).max(1), .10) / .10
        best = max(best, float(v.mean()) * (1 - .15 * abs(k)))
    return best


def corners(p):
    """p: middle of the front edge on the table (x, y), direction, length, depth, height -> bottom and top corners (front left, front right, back right, back left)."""
    x, y, a, l, w, h = p
    u, v = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    c = np.array([x, y])
    B = np.array([c - u * l / 2, c + u * l / 2, c + u * l / 2 + v * w, c - u * l / 2 + v * w])
    return np.c_[B, np.full(4, TABLE)], np.c_[B, np.full(4, TABLE + h)]


def score(E, p):
    B, T = corners(p)
    S = [along(E, B[0], B[1])] + [along(E, T[i], T[(i + 1) % 4]) for i in range(4)] + [along(E, B[0], T[0]), along(E, B[1], T[1])]
    back = [along(E, B[3] + [0, 0, .003], B[2] + [0, 0, .003]), along(E, B[3], T[3]), along(E, B[2], T[2])]           # seen through the opening
    return 1.4 * S[0] + 1.2 * S[1] + .8 * S[2] + 1.2 * S[3] + .8 * S[4] + .5 * (S[5] + S[6]) + .8 * back[0] + .4 * (back[1] + back[2])


def settle(E, p, steps=(.006, .003, .0015)):
    """The box moved and stretched a little until its edges fit best."""
    p = np.array(p, float)
    s = score(E, p)
    for st in steps:
        for _ in range(8):
            moved = False
            for i, k in itertools.product(range(6), (-1, 1)):
                q = p.copy()
                q[i] += k * st * (3 if i == 2 else 1)
                v = score(E, q)
                if v > s + 1e-4:
                    s, p, moved = v, q, True
            if not moved:
                break
    return p, s / 7.8


def open_box(mask, rgb):
    """The box p (see corners) and how well its edges are seen."""
    E = edge_field(rgb)
    x = np.arange(640)
    has = mask.any(0)
    x = x[has]
    y = 479 - mask[::-1][:, has].argmax(0)
    P = kin.unproject(np.c_[x, y].astype(float), TABLE)[:, :2]
    lines = []
    rng = np.random.RandomState(0)
    for _ in range(400):                                    # the longest straight stretch of the lower outline is the foot of the front wall
        i, j = rng.choice(len(P), 2, replace=False)
        d = P[j] - P[i]
        if np.linalg.norm(d) < .05:
            continue
        d /= np.linalg.norm(d)
        r = np.abs((P - P[i]) @ [-d[1], d[0]]) < .0035
        low = ((P - P[i]) @ (np.array([-d[1], d[0]]) * np.sign(d[0] or 1)) < -.012).mean()
        s = r.sum() * (1 - 2 * low) * (abs(d[1]) < .8)
        lines.append((s, r))
    lines.sort(key=lambda o: -o[0])
    best = edges_from(E, P, lines[0][1])
    tried = [lines[0][1]]
    for s, r in lines[1:]:                                       # a thing beside it, or its shadow, can make a longer line than the wall
        if best[1] > .8 or len(tried) > 4 or s < .4 * lines[0][0]:
            break
        if all((r & o).sum() < .6 * min(r.sum(), o.sum()) for o in tried):
            tried.append(r)
            best = max(best, edges_from(E, P, r), key=lambda o: o[1])
    return best


def one_colour(mask, f):
    """The parts of an outline that have one tint, bright or dark: a box without what leans on it."""
    X = np.float32(f[mask] * [1, 1, .35])
    _, lab, C = cv2.kmeans(X, 3, None, (3, 20, .01), 3, cv2.KMEANS_PP_CENTERS)
    out = []
    for k in range(3):
        if (lab == k).mean() < .2:
            continue
        w = (mask & (np.linalg.norm(f[..., :2] - C[k][:2], axis=2) < .22)).astype(np.uint8)
        n, L, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(w, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)))
        if n > 1 and st[1:, 4].max() > 2500:
            w = (L == 1 + int(st[1:, 4].argmax())).astype(np.uint8)
            out.append(cv2.morphologyEx(w, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)) > 0)
    return out


def edges_from(E, P, on):
    """The box whose front wall stands on the points P[on]."""
    Q = P[on]
    k = np.nonzero(on)[0]                                        # the longest run without a larger gap
    run = np.split(np.arange(len(k)), np.nonzero(np.diff(k) > 9)[0] + 1)
    Q = Q[max(run, key=len)]
    c, d = Q.mean(0), np.linalg.svd(Q - Q.mean(0))[2][0]
    d = d * np.sign(d[0])
    t = (Q - c) @ d
    a0, l0, m0 = float(np.arctan2(d[1], d[0])), float(np.ptp(t)), c + d * (t.min() + t.max()) / 2
    top = None
    for w, h in itertools.product(np.arange(.10, .36, .01), np.arange(.05, .24, .01)):
        s = score(E, (*m0, a0, l0, w, h))
        if top is None or s > top[0]:
            top = s, np.array([*m0, a0, l0, w, h])
    s, p = top
    p, s = settle(E, p)
    if s < .9:                                                   # only a part of the front was seen: longer to the left or to the right
        d = np.array([np.cos(p[2]), np.sin(p[2])])
        more = [np.r_[p[:2] + e * d * (l - p[3]) / 2, p[2], l, p[4:]] for l in np.arange(p[3] + .015, .42, .01) for e in (-1, 1)]
        q = max(more, key=lambda q: score(E, q), default=None)
        if q is not None and score(E, q) / 7.8 > s - .1:
            p, s = max((p, s), settle(E, q), key=lambda o: o[1])
    return p, s



def flaps(p, mask, length=None, above=False):
    """The lid halves left and right that stand up or lean outwards: for both sides (length, angle from upright), as they fill the outline best."""
    B, T = corners(p)
    u = (B[1] - B[0]) / np.linalg.norm(B[1] - B[0])
    fill = lambda I, P: cv2.fillConvexPoly(I, cv2.convexHull(np.round(kin.HEAD.project(np.asarray(P))).astype(np.int32)), 1)
    base = np.zeros(mask.shape, np.uint8)
    fill(base, np.r_[B, T])
    out = []
    v_ = np.arange(mask.shape[0])[:, None]
    for i, j, e in ((0, 3, -u), (1, 2, u)):
        best = (0., 0., 0.)
        c = kin.HEAD.project(((T[i] + T[j]) / 2)[None])[0]
        x = np.arange(mask.shape[1])[None]
        zone = (np.abs(x - c[0]) < 130) & (base == 0) & (((x - c[0]) * (1 if e @ u > 0 else -1)) > -75)
        if above:                                                      # not what lies on the table and touches the box
            zone &= v_ < kin.HEAD.project(T[[i, j]])[:, 1].max() + 8
        for f, a in itertools.product(np.arange(.03, .17, .01) if length is None else (length,), np.deg2rad(np.arange(-20, 131, 10))):
            I = base.copy()
            k = f * (e * np.sin(a) + np.array([0, 0, np.cos(a)]))
            fill(I, [T[i], T[j], T[i] + k, T[j] + k])
            I = (I > 0) & zone
            m = mask & zone
            s = (I & m).sum() / max((I | m).sum(), 1)
            if s > best[0]:
                best = float(s), float(f), float(a)
        out.append(best[1:] if best[0] > .35 or length is not None else (0., 0.))
    if length is None and max(f for f, _ in out) > .02:                          # both halves are as long; one seen edge-on looks shorter
        return flaps(p, mask, max(f for f, _ in out), above)
    if length is None and not above and max(f for f, _ in out) < .02:
        return flaps(p, mask, None, True)
    return out


def flaps_by_edges(p, rgb):
    """The same from the edges in the picture, for when the outline does not hold them: both halves as long as each other."""
    E = edge_field(rgb)
    B, T = corners(p)
    u = (B[1] - B[0]) / np.linalg.norm(B[1] - B[0])
    best = (0., None)
    A = np.deg2rad(np.arange(-20, 131, 10))
    for f in np.arange(.05, .17, .01):
        S, W = 0., []
        for i, j, e in ((0, 3, -u), (1, 2, u)):
            V = []
            for a in A:
                k = f * (e * np.sin(a) + np.array([0, 0, np.cos(a)]))
                V.append((along(E, T[i], T[i] + k) + along(E, T[j], T[j] + k) + 1.5 * along(E, T[i] + k, T[j] + k)) / 3.5)
            n = int(np.argmax(V))
            S += V[n] / 2
            W.append((float(f), float(A[n])))
        if S > best[0]:
            best = S, W
    return best


def outline(p, F, shape):
    """All that the box and its two flaps cover in the picture."""
    B, T = corners(p)
    u = (B[1] - B[0]) / np.linalg.norm(B[1] - B[0])
    I = np.zeros(shape, np.uint8)
    put = lambda P: cv2.fillConvexPoly(I, cv2.convexHull(np.round(kin.HEAD.project(np.asarray(P))).astype(np.int32)), 1)
    put(np.r_[B, T])
    for (i, j, e), (f, a) in zip(((0, 3, -u), (1, 2, u)), F):
        for a_ in (a - .12, a, a + .12):
            k = f * (e * np.sin(a_) + np.array([0, 0, np.cos(a_)]))
            put([T[i], T[j], T[i] + k, T[j] + k])
    return I > 0


def lid_edges(E, p, F):
    """How well the two halves of the lid are seen where they should be (see flaps)."""
    B, T = corners(p)
    u = (B[1] - B[0]) / np.linalg.norm(B[1] - B[0])
    V = []
    for (i, j, e), (f, a) in zip(((0, 3, -u), (1, 2, u)), F):
        if f > .02:
            V.append(max((along(E, T[i], T[i] + k) + along(E, T[j], T[j] + k) + 1.5 * along(E, T[i] + k, T[j] + k)) / 3.5
                         for k in (f * (e * np.sin(b) + np.array([0, 0, np.cos(b)])) for b in (a - .1, a, a + .1))))
    return float(np.mean(V)) if V else None


def find_again(p, F, rgb, see, near=True):
    """Where a box of known size and lid stands now, however it was pushed or turned: (p, how well it fits, 0..1). p: where it stood before."""
    p = np.asarray(p, float)
    E = edge_field(rgb)
    size = p[3:]
    mid = lambda q: q[:2] + np.array([-np.sin(q[2]), np.cos(q[2])]) * size[1] / 2
    put = lambda c, a: np.r_[c - np.array([-np.sin(a), np.cos(a)]) * size[1] / 2, a, size]

    def value(q):
        """Upright walls seen from the front side; whichever wall is the nearest one."""
        v = score(E, q) / 7.8
        k = lid_edges(E, q, F)
        return v if k is None else .65 * v + .35 * k

    def climb(q, steps):
        q, v = q.copy(), value(q)
        for st in steps:
            for _ in range(10):
                best = None
                for i, k in itertools.product(range(3), (-1, 1)):
                    n = q.copy()
                    if i < 2:
                        n[i] += k * st
                    else:
                        n = put(mid(q), q[2] + k * st * 7)
                    w = value(n)
                    if w > v + 1e-4 and (best is None or w > best[0]):
                        best = w, n
                if best is None:
                    break
                v, q = best
        return q, v
    q, v = climb(p, (.006, .003, .0015))
    if near and v > .74:
        return q, v
    c0, C = mid(p), []
    for dx, dy, a in itertools.product(np.arange(-.27, .271, .03), np.arange(-.24, .241, .03), np.arange(0, 2 * np.pi, np.pi / 9)):
        c = c0 + [dx, dy]
        if abs(c[0]) < .5 and -.33 < c[1] < .30:
            C.append((coarse(E, put(c, p[2] + a)) - .2 * np.hypot(dx, dy), put(c, p[2] + a)))
    C.sort(key=lambda k: -k[0])
    top = [climb(k[1], (.012, .006)) for k in C[:40]]
    top.sort(key=lambda k: -k[1])
    top = [climb(k[0], (.003, .0015)) for k in top[:5]]
    return max([(q, v), *top], key=lambda k: k[1] - .1 * np.linalg.norm(mid(k[0]) - c0))


def coarse(E, p):
    """A quick first value: the edges of the opening and of the walls below it, blurred so that near is enough."""
    if not hasattr(coarse, "of") or coarse.of is not E[0]:
        g = np.minimum(np.hypot(np.abs(E[0]).max(2), np.abs(E[1]).max(2)), .10) / .10
        coarse.of, coarse.g = E[0], cv2.GaussianBlur(cv2.dilate(g, np.ones((3, 3), np.uint8)), (0, 0), 4)
    B, T = corners(p)
    s = np.linspace(.05, .95, 10)[:, None]
    L = np.concatenate([T[i] + (T[(i + 1) % 4] - T[i]) * s for i in range(4)] + [B[i] + (B[(i + 1) % 4] - B[i]) * s for i in range(4) if (B[i] + B[(i + 1) % 4])[1] < (B[0] + B[2])[1]])
    uv = kin.HEAD.project(L).astype(np.float32)
    return float(cv2.remap(coarse.g, uv[None, :, 0], uv[None, :, 1], cv2.INTER_LINEAR).mean())


def walls(p, F, step=.016):
    """Points all over the four walls and the two flaps."""
    B, T = corners(p)
    u = (B[1] - B[0]) / np.linalg.norm(B[1] - B[0])
    R = [(B[i], B[(i + 1) % 4], T[i]) for i in range(4)]
    for (i, j, e), (f, a) in zip(((0, 3, -u), (1, 2, u)), F):
        if f > .02:
            for a_ in (a, a + .22):                                      # how far it leans is seen only roughly, and it gives way outwards
                R.append((T[i], T[j], T[i] + f * (e * np.sin(a_) + np.array([0, 0, np.cos(a_)]))))
    out = []
    for a, b, c in R:
        n, m = (max(2, int(np.linalg.norm(v - a) / step) + 1) for v in (b, c))
        s, t = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, m))
        out.append(a + s.reshape(-1, 1) * (b - a) + t.reshape(-1, 1) * (c - a))
    return np.concatenate(out)
