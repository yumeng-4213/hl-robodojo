"""Nesting dolls in the head picture: five known sizes of one known shape, on a table whose empty picture is known."""
import os

import cv2
import numpy as np

from . import kin
from .cubes import SEEN

TABLE = .765
_ref = cv2.imread(os.path.join(os.path.dirname(__file__), "empty_table.png"), cv2.IMREAD_UNCHANGED)
EMPTY = _ref[..., 2::-1].astype(np.float32)
SCALE = (1., .846, .692, .538, .385)      # rank 0 = largest
HEIGHT = .1305
_Z = np.load(os.path.join(os.path.dirname(__file__), "dolls.npz"))
SHAPES = [_Z[k] for k in ("wood", "chrome", "duck")]  # a few hundred outer points each, standing on z = 0
UP = 2


WARM = np.float32([.27, -.045, -.225])
SHADE = float(os.environ.get('HL_SHADE', .15))
DARK_K = float(os.environ.get('HL_DARK', .42))   # darker than this is an object, not a shadow


def changed(rgb, ref=EMPTY):
    """Pixels that are not bare table. Soft shadows (same colour, a bit darker) are left out."""
    a = cv2.GaussianBlur(rgb, (3, 3), 0).astype(np.float32) + 3
    e = cv2.GaussianBlur(np.asarray(ref, np.float32), (3, 3), 0) + 3
    r = a / e
    k = r.mean(2)
    hue = np.abs(r / k[..., None] - 1).max(2)
    m = ((k > 1.28) & (hue > .10)) | (k < DARK_K) | (hue > .20) | (k > 2.2)
    # a deep shadow is lit by the warm lamp only: darker and redder table, always by the same colour
    h = r / k[..., None] - 1
    shade = (k > DARK_K) & (k < .95) & (np.abs(h - WARM).max(2) < SHADE)
    m &= ~shade
    m[:95] = False
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3)))
    # shadow-coloured paint inside a doll: fill small enclosed holes
    n, lab, st, _ = cv2.connectedComponentsWithStats((m == 0).astype(np.uint8), connectivity=4)
    small = st[:, 4] < 120
    small[0] = False
    return (m > 0) | small[lab]


def silhouette(kind, rank, x, y, yaw=0.):
    """Outline polygons (one for wood and chrome, body and head for the duck) in picture coordinates."""
    P = SHAPES[kind] * SCALE[rank]
    if yaw:
        P = P @ kin.rot(2, yaw).T
    U = np.float32(kin.project(P + [x, y, TABLE]))
    if kind < 2:
        return [cv2.convexHull(U)[:, 0]]
    h = SHAPES[kind][:, 2] / HEIGHT
    return [cv2.convexHull(U[h < .62])[:, 0], cv2.convexHull(U[h > .55])[:, 0]]


def window(polys, pad=10, up=1):
    p = np.vstack(polys)
    c0, r0 = np.maximum(np.floor(p.min(0)).astype(int) - pad, 0)
    c1, r1 = np.minimum(np.ceil(p.max(0)).astype(int) + pad + 1, (640, 480))
    if c1 <= c0 or r1 <= r0:
        return None
    f = np.zeros(((r1 - r0) * up, (c1 - c0) * up), np.uint8)
    for q in polys:
        cv2.fillConvexPoly(f, np.int32(np.round(((q - (c0, r0) + .5) * up - .5) * 16)), 1, shift=4)
    return slice(r0, r1), slice(c0, c1), f > 0


GX, GY = np.arange(-.47, .471, .01), np.arange(-.27, .061, .01)
_GRID = {}


def grid(kind, rank):
    if (kind, rank) not in _GRID:
        G = []
        for x in GX:
            for y in GY:
                w = window(silhouette(kind, rank, x, y), 6)
                if w:
                    ring = (cv2.dilate(w[2].astype(np.uint8), np.ones((9, 9))) > 0) & ~w[2]
                    G.append((x, y, *w, ring))
        _GRID[kind, rank] = G
    return _GRID[kind, rank]


def overlap(m, see, kind, rank, x, y, yaw=0., up=1):
    w = window(silhouette(kind, rank, x, y, yaw), 8, up)
    if w is None:
        return 0.
    r, c, f = w
    a, s = m[r, c], see[r, c]
    if up > 1:
        a, s = (cv2.resize(v.astype(np.uint8), None, fx=up, fy=up, interpolation=cv2.INTER_NEAREST) > 0 for v in (a, s))
    return (f & a & s).sum() / max(1, ((f | a) & s).sum() + .3 * (f & ~s).sum())


def paint(kind, rank, x, y, yaw, grow=1):
    f = np.zeros((480, 640), np.uint8)
    for q in silhouette(kind, rank, x, y, yaw):
        cv2.fillConvexPoly(f, np.int32(np.round(q * 16)), 1, shift=4)
    return cv2.dilate(f, np.ones((2 * grow + 1, 2 * grow + 1))) > 0


RADIUS = (.036, .046)      # upright doll radius of the largest size: wood and chrome, duck
SMALL = 3                  # the joint search compares pictures at a third of the size


def shrink(m):
    return cv2.resize(m.astype(np.float32), (640 // SMALL, 480 // SMALL), interpolation=cv2.INTER_AREA)


def candidates(m, see, kind, rank, n=16, apart=.022):
    """The best separate places for one size, each judged alone: how much of it is covered by changed pixels."""
    S = []
    for x, y, r, c, f, ring in grid(kind, rank):
        a, s = m[r, c], see[r, c]
        k, tot = (f & s).sum(), f.sum()
        if k > .12 * tot:
            S.append(((f & a).sum() / (k + .35 * (tot - k)), (ring & a).sum() / max(1, (ring & s).sum()), x, y))
    out = []
    for alone in (1., .35):  # first places that stand free, then places that may touch or hide behind a neighbour
        k = 0
        for q, x, y in sorted(((v[0] - alone * v[1], v[2], v[3]) for v in S), reverse=True):
            if all(np.hypot(x - u[0], y - u[1]) > apart for u in out):
                out.append((x, y))
                k += 1
                if k == n:
                    break
    return [(x, y, 0.) for x, y in out]  # the dolls always face the same way


def together(m, see, kind, width=150):
    """Choose the places of all five sizes at once, so that together they explain the changed pixels."""
    a, s = shrink(m & see), shrink(see)
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx((m & see).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3))))
    spots = [shrink(lab == i) for i in range(1, n) if st[i, 4] > 70]  # every separate spot must be explained by some doll
    C = {r: [(v, shrink(paint(kind, r, *v, 0))) for v in candidates(m, see, kind, r)] for r in range(5)}
    beam = [(0., {}, np.zeros_like(a))]
    for r in range(5):
        new = []
        for _, g, u in beam:
            for v, f in C[r]:
                near = [np.hypot(v[0] - w[0], v[1] - w[1]) < .8 * RADIUS[kind == 2] * (SCALE[r] + SCALE[k]) for k, w in g.items() if k != 'twice']
                if any(near):
                    continue
                t = np.maximum(u, f)
                # bare table under a doll is wrong now; changed pixels left over may still be explained by a smaller one
                bad = (np.maximum(t * s - a, 0)).sum() + .25 * (t * (1 - s)).sum()
                twice = g.get('twice', 0.) + .7 * np.minimum(u, f).sum()  # two dolls cannot fill the same place
                left = np.maximum(a - t, 0).sum()
                new.append((bad + left + twice, {**g, r: v, 'twice': twice}, t))
        if not new:
            return None
        beam = sorted(new, key=lambda v: v[0])[:width]
    end = min(beam, key=lambda v: v[0] + sum(20 + c.sum() for c in spots if np.minimum(c, v[2]).sum() < .3 * c.sum()))
    return {k: v for k, v in end[1].items() if k != 'twice'}


def fit(m, see, kind, got=None):
    got = dict(got) if got else together(m, see, kind)
    if got is None:
        return {}, {}
    q = {}
    for up, step0 in ((1, .008), (1, .004), (UP, .003)):
        for rank in range(5):
            others = m.copy()
            for k, v in got.items():
                if k != rank:
                    others &= ~(paint(kind, k, *v, 1))
            best, step, dw = (overlap(others, see, kind, rank, *got[rank], up=up), *got[rank]), step0, np.deg2rad(12)
            while step > .0006:
                T = [(step, 0, 0), (-step, 0, 0), (0, step, 0), (0, -step, 0)] + []
                new = max((overlap(others, see, kind, rank, best[1] + a, best[2] + b, best[3] + d, up=up), best[1] + a, best[2] + b, best[3] + d) for a, b, d in T)
                if new[0] > best[0]:
                    best = new
                else:
                    step, dw = step / 2, dw / 2
            got[rank], q[rank] = best[1:], best[0]
    return got, q


def find(rgb, kind=None):
    """Returns (kind, {rank: (x, y, yaw)}, {rank: fit quality})."""
    m = changed(rgb) & SEEN
    if kind is None:
        a = rgb.astype(int)
        yellow = m & (a[..., 0] > 170) & (a[..., 1] > 150) & (a[..., 2] < 110)
        kind = 2 if yellow.sum() > .3 * m.sum() else None
    R = [(k, *fit(m, SEEN, k)) for k in ((0, 1) if kind is None else (kind,))]
    return max(R, key=lambda v: sum(v[2].values()))


_a = cv2.imread(os.path.join(os.path.dirname(__file__), "empty_aside.png"), cv2.IMREAD_UNCHANGED)
CLEAR = np.zeros((480, 640), bool)
CLEAR[95:380] = True         # with both arms aside nothing of the robot is in these rows
EMPTY_ASIDE = np.where(SEEN[..., None], EMPTY, _a[..., 2::-1].astype(np.float32))


def find_aside(rgb, expect=None):
    """Like find(), for a picture taken with both arms swung aside. expect: (kind, places) to look at first."""
    m = changed(rgb, EMPTY_ASIDE) & CLEAR
    if expect:
        got, q = fit(m, CLEAR, expect[0], {r: (p[0], p[1], 0.) for r, p in expect[1].items()})
        if min(q.values()) > .5 and max(np.hypot(got[r][0] - p[0], got[r][1] - p[1]) for r, p in expect[1].items()) < .025:
            return expect[0], got, q
    a = rgb.astype(int)
    kind = 2 if (m & (a[..., 0] > 170) & (a[..., 1] > 150) & (a[..., 2] < 110)).sum() > .3 * m.sum() else None
    R = [(k, *fit(m, CLEAR, k)) for k in ((0, 1) if kind is None else (kind,))]
    best = max(R, key=lambda v: sum(v[2].values()))
    if kind is None and len(best[1]) == 5:  # wood and chrome have nearly the same shape, but chrome is much darker
        k = ((cv2.GaussianBlur(rgb, (3, 3), 0).astype(np.float32) + 3) / (cv2.GaussianBlur(EMPTY_ASIDE, (3, 3), 0) + 3)).mean(2)
        body = np.zeros(k.shape, np.uint8)
        for r, v in best[1].items():
            cv2.fillPoly(body, [np.int32(silhouette(best[0], r, *v[:2])[0]).reshape(-1, 1, 2)], 1)
        kind = int(np.median(k[body > 0]) < .57)
        best = next(v for v in R if v[0] == kind) if len(R[kind][1]) == 5 else best
    return best
