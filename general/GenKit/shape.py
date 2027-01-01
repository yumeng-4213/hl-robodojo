"""Footprint and height of one thing from any number of views. No object models.

A thing on the table is taken as a column: footprint x [0, height]. A table point belongs to the footprint if, at every height of the column,
it stays inside the thing's outline in every camera that can see it. The best height is the one whose column redraws the outlines best.
"""
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import minimize

TABLE = .765


@dataclass
class View:
    cam: object
    fg: np.ndarray          # pixels that are not table
    see: np.ndarray         # pixels that can be trusted (not the robot, not beyond the table)


class Window:
    """A square piece of the table map around a point."""

    def __init__(self, xy, half=.08, cell=.0015):
        self.n = int(round(2 * half / cell))
        self.xy, self.half, self.cell = np.asarray(xy, float), half, cell

    def points(self, z=0.):
        a = (np.arange(self.n) + .5) * self.cell - self.half
        X, Y = np.meshgrid(self.xy[0] + a, self.xy[1] + a)
        return np.dstack([X, Y, np.full(X.shape, TABLE + z)])

    def homography(self, cam, z):
        c = np.array([[0, 0], [self.n, 0], [self.n, self.n], [0, self.n]], np.float32)
        P = np.c_[self.xy[0] - self.half + (c[:, 0] + .5) * self.cell, self.xy[1] - self.half + (c[:, 1] + .5) * self.cell, np.full(4, TABLE + z)]
        if cam.depth(P).min() < .02:
            return None
        return cv2.getPerspectiveTransform(c, np.float32(cam.project(P)))


def carve(views, win, heights=np.r_[np.arange(0, .06, .005), np.arange(.06, .16, .01)], start=None):
    """[(score, footprint, height, share redrawn per view)] for every height, best first."""
    n = win.n
    use = []
    for v in views:
        H0 = win.homography(v.cam, 0.)
        if H0 is not None:
            use.append((v, np.float32((v.fg | ~v.see) * 255), np.float32(v.see * 255)))
    if not use:
        return []
    out, inside, seen = [], np.full((n, n), 255., np.float32), np.zeros((n, n), np.float32)
    layers = []
    for h in heights:
        for v, m, s in use:
            H = win.homography(v.cam, h)
            if H is None:
                continue
            f = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
            inside = np.minimum(inside, cv2.warpPerspective(m, H, (n, n), flags=f, borderValue=255))
            seen = np.maximum(seen, cv2.warpPerspective(s, H, (n, n), flags=f, borderValue=0))
        F = (inside > 127) & (seen > 127)
        k, lab, st, cen = cv2.connectedComponentsWithStats(F.astype(np.uint8), connectivity=4)
        if k < 2:
            break
        c = (n - 1) / 2 if start is None else 0
        want = np.array([c, c]) if start is None else (np.asarray(start) - win.xy + win.half) / win.cell
        i = 1 + min(range(k - 1), key=lambda j: np.hypot(*(cen[j + 1] - want)) - .3 * np.sqrt(st[j + 1, 4]))
        F = lab == i
        if F.sum() < 12:
            break
        layers.append(h)
        shares, extra = [], []
        for v, m, s in use:
            draw = np.zeros(v.fg.shape, np.float32)
            for y in layers:
                H = win.homography(v.cam, y)
                if H is not None:
                    draw = np.maximum(draw, cv2.warpPerspective(np.float32(F * 255), H, draw.shape[::-1], flags=cv2.INTER_LINEAR))
            draw = (draw > 127) & v.see
            if draw.sum() < 30:
                shares.append(None)
                continue
            grown = v.fg & v.see
            k2, l2 = cv2.connectedComponents(grown.astype(np.uint8), connectivity=4)
            ids = np.unique(l2[draw & grown])
            big = max((int(i2) for i2 in ids if i2), key=lambda i2: (draw & (l2 == i2)).sum(), default=0)
            if not big:
                shares.append(None)
                continue
            blob = l2 == big
            shares.append(float((draw & blob).sum() / (draw | blob).sum()))
        got = [q for q in shares if q is not None]
        if not got:
            continue
        thin = 1.
        if h > .05:                                       # a long thing on edge, much higher than wide, would fall over: rather something lying, nearer to the table
            _, l, w, _ = box(F, win)
            thin = 1 - .12 * float(l > 2 * w and h > 1.6 * w)
        out.append(((float(np.min(got)) * .5 + float(np.mean(got)) * .5) * thin, F, float(h), shares))
    return sorted(out, key=lambda t: -t[0])


CIRC = np.stack([np.cos(np.arange(16) * np.pi / 8), np.sin(np.arange(16) * np.pi / 8)], -1)


def turned(views, xy, reach=.05, top=.16, wide=.055):
    """Something upright and round, taken as discs of any size on one axis (as from a lathe) instead of a straight column.

    For every place of the axis each disc is as large as all outlines allow; the best place is the one whose discs redraw the outlines best.
    Returns (score, xy, radius at each height, heights, share redrawn per view) or None."""
    Z = np.arange(0, top, .01)
    use = []
    for v in views:
        n, lab = cv2.connectedComponents((v.fg & v.see).astype(np.uint8), connectivity=4)
        use.append((v, v.fg | ~v.see, lab))

    def inside(v, ok, C, R):                         # C: N x 2 places, R: radii -> N x Z x R, may a disc be there
        P = np.zeros((len(C), len(Z), len(R), 16, 3))
        P[..., :2] = C[:, None, None, None] + CIRC[None, None, None] * R[None, None, :, None, None]
        P[..., 2] = TABLE + Z[None, :, None, None]
        Q = P.reshape(-1, 3)
        far = v.cam.depth(Q) > .03
        u = np.nan_to_num(v.cam.project(Q), nan=-1e4, posinf=-1e4, neginf=-1e4).clip(-1e4, 1e4).round().astype(int)
        out = (u[:, 0] < 0) | (u[:, 1] < 0) | (u[:, 0] > 639) | (u[:, 1] > 479)
        u = u.clip(0, [639, 479])
        return ((ok[u[:, 1], u[:, 0]] | out) & far).reshape(P.shape[:-1]).all(-1)

    def judge(C, R):
        ok = np.ones((len(C), len(Z), len(R)), bool)
        for v, m, _ in use:
            ok &= inside(v, m, C, R)
        ok = np.logical_and.accumulate(ok, 2).sum(2)                    # number of radii that fit
        res = []
        for c, k in zip(C, ok):
            k = np.where(np.logical_and.accumulate(k > 0), k, 0)
            h = int((k > 0).sum())
            if h < 2:
                continue
            r = R[k[:h] - 1]
            shares = []
            for v, _, lab in use:
                D = np.concatenate([np.c_[c + CIRC * r[i], np.full(16, TABLE + Z[i])] for i in range(h)])
                if v.cam.depth(D).min() < .03:
                    continue
                u = v.cam.project(D).reshape(h, 16, 2)
                d = np.zeros(lab.shape, np.uint8)
                for i in range(h - 1):
                    cv2.fillConvexPoly(d, cv2.convexHull(np.float32(np.r_[u[i], u[i + 1]])).round().astype(np.int32), 1)
                d = (d > 0) & v.see
                if d.sum() < 30:
                    continue
                w = np.bincount(lab[d])
                w[0] = 0
                if w.max() == 0:
                    continue
                b = lab == w.argmax()
                shares.append(float((d & b).sum() / (d | b).sum()))
            if len(shares) == len(use):
                res.append((.5 * min(shares) + .5 * float(np.mean(shares)), c, r, Z[:h], shares))
        return sorted(res, key=lambda q: -q[0])

    grid = lambda w, step: np.stack(np.meshgrid(*[np.arange(-w, w + 1e-6, step)] * 2), -1).reshape(-1, 2)
    R = np.arange(.004, wide, .004)
    got = judge(grid(reach, .007) + np.asarray(xy, float), R)
    seeds = []                                               # the right place may be a narrow one: go on from several
    for g in got:
        if len(seeds) < 4 and all(np.linalg.norm(g[1] - q) > .012 for q in seeds):
            seeds.append(g[1])
    if not seeds:
        return None
    fine = [g for c in seeds for g in judge(grid(.009, .003) + c, R)[:1]]
    if not fine:
        return got[0]
    best = max(fine, key=lambda g: g[0])
    last = judge(grid(.003, .0015) + best[1], np.arange(.004, wide, .002))
    return last[0] if last else best


def box(F, win):
    """(centre, length, width, yaw of the long side) of the smallest rectangle around a footprint."""
    j, i = np.nonzero(F)
    P = np.c_[i, j] * win.cell + win.cell / 2 - win.half + win.xy
    (cx, cy), (a, b), w = cv2.minAreaRect(np.float32((P - win.xy) * 1000))
    if a < b:
        a, b, w = b, a, w + 90
    return P.mean(0), a / 1000 + win.cell, b / 1000 + win.cell, np.deg2rad(w)


def round_fit(views, xy, r=.05, h=.05):
    """(score, centre, radius, height) of the horizontal circle (the rim of a bowl or cup) whose picture best covers the thing in all views."""
    w = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    use = []
    for v in views:
        k, lab = cv2.connectedComponents((v.fg & v.see).astype(np.uint8), connectivity=4)
        use.append((v, lab))

    def score(p):
        P = np.c_[p[0] + p[2] * np.cos(w), p[1] + p[2] * np.sin(w), np.full(48, .765 + p[3])]
        got = []
        for v, lab in use:
            if (v.cam.depth(P) < .02).any():
                continue
            d = np.zeros(lab.shape, np.uint8)
            cv2.fillConvexPoly(d, np.int32(np.round(v.cam.project(P) * 16)), 1, shift=4)
            d = (d > 0) & v.see
            if d.sum() < 200:
                continue
            ids = np.bincount(lab[d])
            ids[0] = 0
            if not ids.any():
                got.append(0.)
                continue
            m = lab == ids.argmax()
            got.append(float((d & m).sum() / (d | m).sum()))
        return min(got) * .5 + np.mean(got) * .5 if got else 0.
    best = max((score((*xy, a, b)), (*xy, a, b)) for a in (r * .8, r, r * 1.2) for b in (.02, .05, .08))
    step = np.array([.012, .012, .008, .015])
    while step[0] > .0008:
        c = [best]
        for i in range(4):
            for s in (-1, 1):
                q = np.array(best[1], float)
                q[i] += s * step[i]
                if q[2] > .012 and 0 <= q[3] < .2:
                    c.append((score(q), tuple(q)))
        # moving away from the camera and growing look alike: try them together too
        for s in (-1, 1):
            q = np.array(best[1], float) + s * np.array([0, step[1], 0, step[3]])
            if 0 <= q[3] < .2:
                c.append((score(q), tuple(q)))
        n = max(c)
        if n[0] <= best[0] + 1e-5:
            step = step / 2
        best = n
    q, p = best
    return q, np.array(p[:2]), p[2], p[3]


def cube_fit(mask, cam, xy, size=.035, see=None):
    """(overlap, centre, side, yaw): how well the outline is that of a cube standing on the table."""
    ys, xs = np.nonzero(mask)
    x0, x1, y0, y1 = max(xs.min() - 12, 0), xs.max() + 13, max(ys.min() - 12, 0), ys.max() + 13
    k = 4                                                # finer pixels: these things are small
    m = cv2.resize(mask[y0:y1, x0:x1].astype(np.uint8), None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST) > 0
    s = None if see is None else cv2.resize(see[y0:y1, x0:x1].astype(np.uint8), (m.shape[1], m.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    C = np.array([[a, b, c] for a in (-.5, .5) for b in (-.5, .5) for c in (0, 1)])

    def score(p):
        c, n = np.cos(p[3]), np.sin(p[3])
        P = C * p[2]
        P = np.c_[p[0] + c * P[:, 0] - n * P[:, 1], p[1] + n * P[:, 0] + c * P[:, 1], .765 + P[:, 2]]
        u = (cam.project(P) - [x0 - .5, y0 - .5]) * k - .5
        d = np.zeros(m.shape, np.uint8)
        cv2.fillConvexPoly(d, cv2.convexHull(np.float32(u)).round().astype(np.int32), 1)
        d = d > 0
        if s is not None:
            d &= s
        return float((d & m).sum() / max((d | m).sum(), 1))
    best = max((score((xy[0], xy[1] + dy, a, w)), (xy[0], xy[1] + dy, a, w)) for a in (size * .75, size, size * 1.3) for w in (0., .4, .8, 1.2) for dy in (0., -.01))
    step = np.array([.008, .008, .006, .25])
    while step[0] > .0008:
        c = [best]
        for i in range(4):
            for e in (-1, 1):
                q = list(best[1])
                q[i] += e * step[i]
                if .012 < q[2] < .09:
                    c.append((score(q), tuple(q)))
        n = max(c)
        if n[0] <= best[0] + 1e-5:
            step = step / 2
        best = n
    q, p = best
    return q, np.array(p[:2]), p[2], p[3]


def slopes(rgb):
    """Brightness/colour steps of a picture, as the strongest channel's gradient (x, y), scaled so that a clear edge is about 1."""
    g = cv2.GaussianBlur(np.float32(rgb), (0, 0), 1.6)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) / 8, cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) / 8
    k = (gx ** 2 + gy ** 2).argmax(2)[..., None]
    return np.concatenate([np.take_along_axis(gx, k, 2), np.take_along_axis(gy, k, 2)], 2) / 6.


def rim_edge(views, p0, wide=1., known=False):
    """(share of the circle that lies on a picture edge, centre, radius, height): a rim is a real edge all the way round, the border of a shadow is not. known: size and height are right, only the place is searched."""
    w = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    ring = np.c_[np.cos(w), np.sin(w)]
    use = [(v, v.slope) for v in views if getattr(v, "slope", None) is not None]
    if not use:
        return 0., np.array(p0[:2]), p0[2], p0[3]

    def score(Q):
        Q = np.atleast_2d(Q)
        tot, num = np.zeros(len(Q)), np.zeros(len(Q))
        P = np.concatenate([Q[:, None, :2] + Q[:, 2, None, None] * ring, np.repeat(TABLE + Q[:, 3, None, None], len(w), 1)], 2)
        for v, S in use:
            ok = (v.cam.depth(P.reshape(-1, 3)) > .02).reshape(P.shape[:2])
            u = v.cam.project(P.reshape(-1, 3)).reshape(*P.shape[:2], 2)
            t = np.roll(u, -1, 1) - np.roll(u, 1, 1)
            nrm = np.stack([t[..., 1], -t[..., 0]], -1) / np.maximum(np.linalg.norm(t, axis=-1, keepdims=True), 1e-6)
            i = np.round(np.nan_to_num(u, nan=-9, posinf=-9, neginf=-9)).clip(-9, 9999).astype(int)
            ok &= (i[..., 0] >= 0) & (i[..., 0] < S.shape[1]) & (i[..., 1] >= 0) & (i[..., 1] < S.shape[0])
            x, y = np.where(ok, i[..., 0], 0), np.where(ok, i[..., 1], 0)
            ok &= v.see[y, x]
            e = np.minimum(np.abs((S[y, x] * nrm).sum(-1)), 1.) * ok
            n = ok.sum(1)
            good = n > 24                       # at least a third of the rim in sight
            tot += np.where(good, e.sum(1) / np.maximum(n, 1), 0) * np.where(good, n / len(w), 0)
            num += np.where(good, n / len(w), 0)
        return tot / np.maximum(num, .3)
    rng = np.random.default_rng(0)
    p0 = np.array(p0, float)
    span = np.array([.05, .05, 0, .002] if known else [.016, .016, 0, .022]) * wide
    vary = np.array([.016, .016, p0[2] * (.01 if known else .15), .001 if known else .022])
    Q = np.r_[p0[None], p0 + rng.uniform(-1, 1, (3000, 4)) * span]
    Q[1:, 2] = p0[2] * rng.uniform(.97 if known else .80, 1.03 if known else 1.08, 3000)
    Q[:, 3] = Q[:, 3].clip(.012, .16)
    s = score(Q)
    top = Q[np.argsort(-s)[:12]]
    for r in (.35, .15, .06, .03):
        N = np.repeat(top, 60, 0)
        N = np.r_[top, N + rng.normal(0, 1, N.shape) * vary * r]
        N[:, 3] = N[:, 3].clip(.012, .16)
        s = score(N)
        top = N[np.argsort(-s)[:12]]
    b = top[0]
    return float(score(b)[0]), b[:2].copy(), float(b[2]), float(b[3])


_C = np.array([[a, b, c] for a in (-.5, .5) for b in (-.5, .5) for c in (0, 1)])


def cube_corners(p, z0=0.):
    c, n = np.cos(p[3]), np.sin(p[3])
    P = _C * p[2]
    return np.c_[p[0] + c * P[:, 0] - n * P[:, 1], p[1] + n * P[:, 0] + c * P[:, 1], TABLE + z0 + P[:, 2]]


def cube_views(seen, p0, z0=0., reach=1., fixed=False):
    """(mean overlap, centre, side, yaw, overlap per view): the one cube that explains an outline in each of several pictures. seen: [(mask, cam, see)]."""
    J = []
    for m, cam, see in seen:
        ys, xs = np.nonzero(m)
        k = min(4., 130. / max(np.ptp(xs), np.ptp(ys), 1))
        pad = 14
        x0, x1, y0, y1 = max(xs.min() - pad, 0), xs.max() + pad + 1, max(ys.min() - pad, 0), ys.max() + pad + 1
        size = (int(round((x1 - x0) * k)), int(round((y1 - y0) * k)))
        a = cv2.resize(np.float32(m[y0:y1, x0:x1]), size, interpolation=cv2.INTER_LINEAR) > .5
        x1, y1 = x0 + m[y0:y1, x0:x1].shape[1], y0 + m[y0:y1, x0:x1].shape[0]
        b = cv2.resize(np.float32(see[y0:y1, x0:x1]), size, interpolation=cv2.INTER_LINEAR) > .5
        J.append((a & b, b, cam, np.array([x0 - .5, y0 - .5]), k))

    def score(p):
        X, got = cube_corners(p, z0), []
        for a, b, cam, o, k in J:
            d = np.zeros(a.shape, np.uint8)
            cv2.fillConvexPoly(d, cv2.convexHull(np.float32((cam.project(X) - o) * k - .5)).round().astype(np.int32), 1)
            d = (d > 0) & b
            got.append(float((d & a).sum() / max((d | a).sum(), 1)))
        return float(np.mean(got)), got
    best = max(((score((*p0[:2], p0[2] * f, w)), (*p0[:2], p0[2] * f, w)) for f in ((1.,) if fixed else (.88, 1., 1.14)) for w in np.arange(0, 1.55, .26)), key=lambda t: t[0][0])
    step = np.array([.006, .006, .004, .2]) * reach
    while step[0] > .0004:
        c = [best]
        for i in ((0, 1, 3) if fixed else range(4)):
            for e in (-1, 1):
                q = list(best[1])
                q[i] += e * step[i]
                if .012 < q[2] < .09:
                    c.append((score(q), tuple(q)))
        n = max(c, key=lambda t: t[0][0])
        if n[0][0] <= best[0][0] + 1e-5:
            step = step / 2
        best = n
    (q, each), p = best
    return q, np.array(p[:2]), p[2], p[3], each


def cube_pair(view, rgb, c, head, propose, z0=0.):
    """Is head candidate c = (overlap, centre, side, yaw) (outline mask `head` = (mask, cam, see)) also a cube in this close-up? None or the joint fit."""
    X = cube_corners((*c[1], c[2], c[3]), z0)
    if view.cam.depth(X).min() < .03:
        return None
    u = view.cam.project(X)
    mid, size = u.mean(0), float(np.ptp(u, 0).max())
    if not (0 < mid[0] < view.see.shape[1] and 0 < mid[1] < view.see.shape[0]) or size < 12:
        return None
    r = 2.1 * size
    x0, x1, y0, y1 = int(max(mid[0] - r, 0)), int(min(mid[0] + r, view.see.shape[1])), int(max(mid[1] - r, 0)), int(min(mid[1] + r, view.see.shape[0]))
    k = min(1., 34. / size)                               # the finder knows things of about this many pixels
    small = cv2.resize(rgb[y0:y1, x0:x1], None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    see = cv2.resize(np.float32(view.see[y0:y1, x0:x1]), small.shape[1::-1], interpolation=cv2.INTER_LINEAR) > .9
    best = None
    for m in propose(small, see, 180, 2400):
        big = np.zeros(view.see.shape, bool)
        big[y0:y1, x0:x1] = cv2.resize(np.float32(m), (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR) > .5
        j, i = np.nonzero(big)
        if len(j) < 100 or np.hypot(i.mean() - mid[0], j.mean() - mid[1]) > 1.1 * size:
            continue
        q = cube_views([head, (big, view.cam, view.see)], (*c[1], c[2]), z0)
        if best is None or q[0] > best[0][0]:
            best = (q, big)
    return best


def register(P, Q, w0, cell=5e-4, blur=5.):
    """(turn, shift) that lay footprint P on footprint Q best, near the turn w0: least squares between smooth pictures of the two."""
    n, c = 280, 140.

    def pic(X):
        m, ij = np.zeros((n, n), np.float32), np.round(X / cell + c).astype(int)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                m[np.clip(ij[:, 1] + dy, 0, n - 1), np.clip(ij[:, 0] + dx, 0, n - 1)] = 1
        return cv2.GaussianBlur(m, (0, 0), blur)
    a, b = pic(P), pic(Q)
    g = np.stack(np.meshgrid(np.arange(20, n - 20, 3), np.arange(20, n - 20, 3)), -1).reshape(-1, 2)
    X, av = (g - c) * cell, a[g[:, 1], g[:, 0]]

    def cost(v):
        C, S = np.cos(w0 + v[0] / 40.), np.sin(w0 + v[0] / 40.)
        Y = ((X @ np.array([[C, S], [-S, C]]) + v[1:] * 1e-3) / cell + c).astype(np.float32)
        return float(((av - cv2.remap(b, Y[:, 0][None], Y[:, 1][None], cv2.INTER_LINEAR)[0]) ** 2).mean())
    best = None
    for w in 40 * np.deg2rad([-8, 0, 8]):
        r = minimize(cost, [w, 0, 0], method="Nelder-Mead", options=dict(initial_simplex=[[w, 0, 0], [w + 2.5, 0, 0], [w, 2.5, 0], [w, 0, 2.5]], xatol=.01, fatol=1e-8, maxiter=300))
        if best is None or r.fun < best.fun:
            best = r
    return w0 + best.x[0] / 40., best.x[1:] * 1e-3


def hold(r, z, top, widest):
    """Where to grip something round with these radii at these heights: well above its centre of mass, so that it hangs instead of tipping over, but not where the side slopes so much under the finger tips that they slide off."""
    r, z = np.asarray(r, float), np.asarray(z, float)
    want = (z * r ** 2).sum() / (r ** 2).sum() + .25 * top
    d = np.abs(np.diff(r) / np.diff(z))
    slope = np.maximum(np.r_[d[:1], d], np.r_[d, 1.])
    for most in (.66, .75):                                       # it mostly looks a centimetre or two taller than it is: held any higher, the pads close where it runs together and it slips out (much lower, it swings); further up only if it is too wide below
        ok = np.flatnonzero((2 * r <= widest) & (r > .55 * r.max()) & (z < min(most * top, top - .03)) & (z > .25 * top))
        if len(ok):
            return int(min(ok, key=lambda i: abs(z[i] - want) + .12 * max(0, slope[i] - .25)))
    return 0


def barrel(views, xy, height=.09, wide=.04, reach=.06, tall=(.03, .30), but=None, start=None, like=None, trust=4.):
    """An upright round body (it may widen upwards) with something sticking out of it, a handle or a spout: covering what is no thing costs much, leaving a part of the thing uncovered costs little.

    Returns (share of the body that lies on the thing, share of the thing that is covered, xy, radius below, radius above, height) or None.
    but: per view the pixels that do not count (what sticks out, once it is known where); then both shares weigh the same. start: numbers to begin from. like: the height others of its kind have."""
    use = []
    for n_, v in enumerate(views):
        n, lab = cv2.connectedComponents((v.fg & v.see).astype(np.uint8), connectivity=4)
        u = v.cam.project(np.array([[*xy, TABLE + .4 * height]]))[0]
        if n < 2 or not np.isfinite(u).all():
            continue
        y, x = np.nonzero(lab)
        i = np.argmin((x - u[0]) ** 2 + (y - u[1]) ** 2)
        if np.hypot(x[i] - u[0], y[i] - u[1]) > 40:
            continue
        m = lab == lab[y[i], x[i]]
        see = v.see
        if but is not None:
            m, see = m & ~but[n_], see & ~but[n_]
            if m.sum() < 60:
                continue
        y, x = np.nonzero(m)
        a, b = max(y.min() - 25, 0), max(x.min() - 25, 0)
        c, d = y.max() + 26, x.max() + 26
        k = max(int(np.sqrt(m.sum() / 2500)), 1)                            # big ones are looked at coarser
        use.append((v.cam, m[a:c:k, b:d:k], see[a:c:k, b:d:k], np.array([b, a]), k))
    if not use:
        return None
    w = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    ring = np.c_[np.cos(w), np.sin(w)]

    def shares(p):
        x, y, r0, r1, h = p
        P = np.r_[np.c_[ring * r0 + (x, y), np.full(24, TABLE)], np.c_[ring * r1 + (x, y), np.full(24, TABLE + h)]]
        out = []
        for cam, m, see, o, k in use:
            if cam.depth(P).min() < .03:
                return None
            d = np.zeros(m.shape, np.uint8)
            cv2.fillConvexPoly(d, cv2.convexHull(np.float32((cam.project(P) - o) / k)).round().astype(np.int32), 1)
            d = (d > 0) & see
            out.append(((d & m).sum() / max(d.sum(), 1), (d & m).sum() / m.sum()))
        return np.array(out)

    def cost(p):
        x, y, r0, r1, h = p
        if not (.012 < r0 < .09 and .012 < r1 < .09 and tall[0] < h < tall[1]) or np.hypot(x - xy[0], y - xy[1]) > reach:
            return 9.
        s = shares(p)
        if s is None:
            return 9.
        return float(((1.6, 1.2)[but is not None] * (1 - s[:, 0]) + (.8, 1.2)[but is not None] * (1 - s[:, 1])).mean() + .6 * max(r0 - r1, 0) / r1 + .25 * max(r1 / r0 - 1.25, 0) + (0 if like is None else trust * max(abs(h - like) - .004, 0)))

    best = None
    if start is not None:
        for h_ in (start[4], .05, .065, .08, .095, .11):                  # its height is what one sees worst: from several ones
            p = np.array([*start[:4], h_])
            c = cost(p)
            if best is None or c < best[0]:
                best = c, p
    for dx in (-.03, -.01, .01, .03) if start is None else ():
        for dy in (-.03, -.01, .01, .03):
            for r in (.75 * wide, wide, 1.25 * wide):
                p = np.array([xy[0] + dx, xy[1] + dy, r, r, height])
                c = cost(p)
                if best is None or c < best[0]:
                    best = c, p
    c, p = best
    step = np.array([.012, .012, .008, .008, .02])
    while step[0] > 4e-4:                                                # one number after the other, then finer
        better = False
        for i in range(5):
            for s in (1, -1):
                q = p.copy()
                q[i] += s * step[i]
                d = cost(q)
                if d < c - 1e-6:
                    c, p, better = d, q, True
        for q in (p + [0, 0, step[2], step[3], 0], p - [0, 0, step[2], step[3], 0], p + [0, -step[1], 0, 0, step[4]], p + [0, step[1], 0, 0, -step[4]]):
            d = cost(q)
            if d < c - 1e-6:
                c, p, better = d, q, True
        if not better:
            step = step / 2
    s = shares(p)
    if s is None:
        return None
    return float(s[:, 0].min()), float(s[:, 1].min()), p[:2].copy(), float(p[2]), float(p[3]), float(p[4])


def bare(views, xy, b, h, reach=.06, like=None, trust=4.):
    """Body and handle b, h (from barrel and handle) measured again: the body without what the handle covers in the pictures, then the handle on that body."""
    for _ in range(2):
        d, e = np.array([np.cos(h[0]), np.sin(h[0])]), np.array([-np.sin(h[0]), np.cos(h[0])])
        r = max(b[3], b[4])
        but = []
        for v in views:
            P = np.array([[*(b[2] + d * u + e * w), TABLE + z] for u in (r - .004, r + .05) for w in (-.014, .014) for z in (.05 * b[5], .97 * b[5])])
            m = np.zeros(v.fg.shape, np.uint8)
            if v.cam.depth(P).min() > .03:
                cv2.fillConvexPoly(m, cv2.convexHull(np.float32(v.cam.project(P))).round().astype(np.int32), 1)
            but.append(m > 0)
        b1 = barrel(views, xy, reach=reach, but=but, start=[*b[2], b[3], b[4], b[5]], like=like, trust=trust)
        if b1 is None or b1[0] < .8 or b1[1] < .65:
            break
        h1 = handle(views[-1], b1)
        if h1 is None or abs((h1[0] - h[0] + np.pi) % (2 * np.pi) - np.pi) > .5:
            break
        b, h = b1, h1
    return b, h


def handle(view, b):
    """What sticks out of an upright round body b (from shape.barrel) in a close-up: (direction, how far its end is from the body's middle, how wide it is seen from there, how much it is) or None.

    Shade and reflections leave ragged bits around the body, a handle is a narrow finger that starts at the body and points straight away from it."""
    cam, m = view.cam, (view.fg & view.see)
    xy, r0, r1, h = b[2], b[3], b[4], b[5]
    w = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    ring = np.c_[np.cos(w), np.sin(w)]
    r = max(r0, r1)
    P = np.r_[np.c_[ring * r0 + xy, np.full(48, TABLE)], np.c_[ring * r1 + xy, np.full(48, TABLE + h)]]
    if cam.depth(P).min() < .03:
        return None
    d = np.zeros(m.shape, np.uint8)
    cv2.fillConvexPoly(d, cv2.convexHull(np.float32(cam.project(P))).round().astype(np.int32), 1)
    # rays from the middle at half its height: how far does the thing go beyond the body in each direction?
    A = np.deg2rad(np.arange(0, 360, 2.))
    D = np.arange(.012, r + .075, .0015)
    X = np.stack([xy[0] + np.cos(A)[:, None] * D, xy[1] + np.sin(A)[:, None] * D, np.full((len(A), len(D)), TABLE + .55 * h)], -1)
    U = np.round(cam.project(X)).astype(int)
    H, W = m.shape
    u, v = U[..., 0].clip(0, W - 1), U[..., 1].clip(0, H - 1)
    inside = (U[..., 0] >= 0) & (U[..., 0] < W) & (U[..., 1] >= 0) & (U[..., 1] < H)
    fg, body = m[v, u] & inside, (d[v, u] > 0) & inside
    edge = np.array([D[np.flatnonzero(q)[-1]] if q.any() else 0. for q in body])          # where the body ends that way
    out = np.zeros(len(A))
    for i in range(len(A)):
        run, miss = 0., 0
        for k in np.flatnonzero(D > edge[i]):
            if fg[i, k]:
                run, miss = D[k] - edge[i], 0
            else:
                miss += 1
                if miss > 4:
                    break
        out[i] = run
    best = None
    n = len(A)
    for i in np.argsort(-out)[:40]:
        if out[i] < .007:
            break
        half = max(.45 * out[i], .005)
        a = b_ = 0
        while a < n // 2 and out[(i - a - 1) % n] > half:
            a += 1
        while b_ < n // 2 and out[(i + b_ + 1) % n] > half:
            b_ += 1
        wide = np.deg2rad(2. * (a + b_ + 1))
        if a + b_ >= n // 3:
            continue
        across = wide * (edge[i] + .6 * out[i])                                   # in metres
        k = np.arange(i - a, i + b_ + 1)
        s = out[i] - .5 * max(0., across - .024) - .3 * float(np.median(np.delete(out, k % n)))
        if best is None or s > best[0]:
            mid = float((out[k % n] * k).sum() / out[k % n].sum())
            best = s, np.deg2rad(2. * mid), edge[i] + out[i], across, out[i]
    if best is None:
        return None
    a = (best[1] + np.pi) % (2 * np.pi) - np.pi
    # its end as seen is the upper corner of it when it points away from the eye, the lower one when it points this way
    way = np.array([np.cos(a), np.sin(a)])
    eye = np.asarray(xy) - cam.pos[:2]
    c = float(way @ eye) / max(float(np.linalg.norm(np.r_[eye, cam.pos[2] - TABLE])), 1e-6)
    c = float(np.clip(2.5 * c, -1, 1))
    end = cam.unproject(cam.project(np.array([[*(np.asarray(xy) + way * best[2]), TABLE + .55 * h]])), TABLE + (.55 + .25 * c) * h)[0, :2]
    return float(a), float((end - xy) @ way), float(best[3]), float(best[0])
