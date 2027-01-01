"""Finding the white, orange and red cube in a cluttered scene under coloured light.

The robot's own white hand shells tell the light colour. After dividing by it, each cube colour is nearly constant,
so a cube is a patch of its colour that has exactly the outline of a cube and stops at that outline.
"""
import itertools
import os

import cv2
import numpy as np

from . import kin
from .cubes import SEEN

TABLE = .765

SIZES = (.03, .035, .04)
_E = cv2.imread(os.path.join(os.path.dirname(__file__), "empty_table.png"))[:, :, ::-1].astype(int)
SHELL = cv2.erode(((~SEEN) & (_E.min(2) > 120) & (_E.max(2) - _E.min(2) < 25)).astype(np.uint8), np.ones((3, 3))) > 0
# colour (red share, green share after correction) and its spread; brightness of the lit top
MEAN = np.array([[.36, .34], [.55, .32], [.70, .12]])
SPREAD = np.array([[.045, .042], [.07, .05], [.11, .08]])
NAMES = ("white", "orange", "red")
UP = 2
W_FIT = 4.
RING = .5


def lin(v):
    return (np.asarray(v, float) / 255) ** 2.2


def light_of(rgb):
    """Colour of the light, read from the parked white hand shells."""
    return np.maximum(lin(np.median(rgb[SHELL], 0)), .004)


def corrected(rgb, light=None):
    """Light-corrected picture: (colour shares HxWx2, brightness HxW)."""
    a = lin(cv2.GaussianBlur(rgb, (3, 3), 0)) / (light_of(rgb) if light is None else light)
    s = a.sum(2) + 1e-4
    return a[..., :2] / s[..., None], s


# log brightness of top / front / side face after correction, per cube colour, with tolerance; share spread for the dark faces
LIGHT = np.array([[1.25, -.57, .23], [.97, -.77, -.02], [.48, -1.61, -.69]])
LTOL = np.array([[.45, .75, 1.1], [.42, .85, 1.1], [.46, 1.2, 1.5]])
DARK = np.array([[.43, .30], [.77, .19], [.86, .05]])
DTOL = np.array([[.30, .24], [.26, .20], [.30, .16]])


def colour_masks(rgb, light=None, white=.45):
    """For each cube colour: pixels that could be its top, front and side face."""
    c, s = corrected(rgb, light)
    v, M = np.log(s), []
    for k in range(3):
        top = (((c - MEAN[k]) / (SPREAD[k] * 2.6)) ** 2).sum(2) < 1
        low = (np.abs(c - DARK[k]) < DTOL[k]).all(2)
        M.append([top & (np.abs(v - LIGHT[k, 0]) < (LTOL[k, 0] if k else white))] + [low & (np.abs(v - LIGHT[k, i]) < LTOL[k, i]) for i in (1, 2)])
    return M


def outline(x, y, side, height, z0=TABLE):
    h = side / 2
    P = np.array([[x + a, y + b, z] for z in (z0, z0 + height) for a, b in ((-h, -h), (h, -h), (h, h), (-h, h))])
    return cv2.convexHull(np.float32(kin.project(P)))[:, 0]


def patch(p, pad=4, up=1):
    c0, r0 = np.maximum(np.floor(p.min(0)).astype(int) - pad, 0)
    c1, r1 = np.minimum(np.ceil(p.max(0)).astype(int) + pad + 1, (640, 480))
    f = np.zeros(((r1 - r0) * up, (c1 - c0) * up), np.uint8)
    cv2.fillConvexPoly(f, np.int32(np.round(((p - (c0, r0) + .5) * up - .5) * 16)), 1, shift=4)
    return slice(r0, r1), slice(c0, c1), f > 0


GX, GY = np.arange(-.46, .461, .008), np.arange(-.256, .009, .008)
_GRID = {}


def top_face(x, y, side, z):
    h = side / 2 * .86
    return np.float32(kin.project(np.array([[x - h, y - h, z], [x + h, y - h, z], [x + h, y + h, z], [x - h, y + h, z]])))


def poly(shape_, P, r, c, up):
    m = np.zeros(shape_, np.uint8)
    p = np.float32(kin.project(np.array(P)))
    cv2.fillConvexPoly(m, np.int32(np.round(((p - (c.start, r.start) + .5) * up - .5) * 16)), 1, shift=4)
    return m > 0


def shape(x, y, side, height, up=1, z0=TABLE):
    """Outline, its top, front and side faces, and the strip around the top edge, drawn into one small window."""
    r, c, f = patch(outline(x, y, side, height, z0), 4, up)
    h, m, z1, sx = side / 2 * .86, side / 2, z0 + height, (-1 if x > 0 else 1)
    zl, zh = z0 + .1 * height, z0 + .9 * height
    t = poly(f.shape, [[x - h, y - h, z1], [x + h, y - h, z1], [x + h, y + h, z1], [x - h, y + h, z1]], r, c, up)
    e = poly(f.shape, [[x - h, y - m, zl], [x + h, y - m, zl], [x + h, y - m, zh], [x - h, y - m, zh]], r, c, up)
    d = poly(f.shape, [[x + sx * m, y - h, zl], [x + sx * m, y + h, zl], [x + sx * m, y + h, zh], [x + sx * m, y - h, zh]], r, c, up)
    ring = (cv2.dilate(f.astype(np.uint8), np.ones((3 * up + (up == 1) * 2, 3 * up + (up == 1) * 2))) > 0) & ~(cv2.dilate(f.astype(np.uint8), np.ones((3, 3))) > 0)
    return r, c, f, t, e, d, ring


def grid(s):
    if s not in _GRID:
        _GRID[s] = [(x, y, *shape(x, y, s, s)) for x in GX for y in GY]
    return _GRID[s]


def foreground(rgb, light=None):
    """Pixels that differ from the table around them, in colour share or brightness."""
    c, s = corrected(rgb, light)
    v = np.dstack([c, np.log(s)])
    base = np.dstack([cv2.medianBlur(np.uint8(np.clip((v[..., i] - lo) * k, 0, 255)), 91) / k + lo for i, (lo, k) in enumerate(((0, 255), (0, 255), (-6, 32)))])
    d = np.abs(v - base) / np.array([.055, .055, .38])
    return (d ** 2).sum(2) > 1


def quality(fg, m, see, f, t, e, d, ring):
    """How well a cube explains the window: outline against the table, each face in its expected colour, no such colour just outside."""
    n = (t & see).sum()
    if (f & see).sum() < .4 * f.sum() or n < .35 * t.sum():
        return 0.
    top = (m[0] & t & see).sum() / n
    if top < .4:
        return 0.
    share = lambda k, a: (k & a & see).sum() / max(1, (a & see).sum()) if (a & see).sum() > .3 * a.sum() else .5
    o = (fg & f & see).sum() / max(1, ((fg & ~ring | f) & see).sum())
    seen = (f & see).sum() / f.sum()
    faces = top * (.15 + .85 * share(m[1], e)) ** .7 * (.3 + .7 * share(m[2], d)) ** .5
    return faces * (1 - .5 * share(m[0] & fg, ring) - RING * share((m[1] | m[2]) & fg, ring)) * (.4 + .6 * o) * (.7 + .3 * seen)


def fine(fg, m, x, y, s, z0=TABLE, height=None, see=SEEN):
    h = height or s

    def q(x, y):
        r, c, *a = shape(x, y, s, h, UP, z0)
        big = lambda v: cv2.resize(v[r, c].astype(np.uint8), None, fx=UP, fy=UP, interpolation=cv2.INTER_NEAREST) > 0
        return quality(big(fg), [big(k) for k in m], big(see), *a)
    best, step = (q(x, y), x, y), .004
    while step > .0005:
        new = max((q(best[1] + a, best[2] + b), best[1] + a, best[2] + b) for a, b in ((step, 0), (-step, 0), (0, step), (0, -step)))
        if new[0] > best[0]:
            best = new
        else:
            step /= 2
    return best


TOP_RATIO = (.85, .84, .80)  # measured side length of the evenly coloured top patch / true side


def side_from_top(v, x, y, s, k, see):
    """Side length read from the area of the evenly coloured patch around the cube's top centre, or None if it is cut off."""
    h = .0105
    P = kin.project(np.array([[x + i * h, y + j * h, TABLE + s] for i in (-1, -.5, 0, .5, 1) for j in (-1, -.5, 0, .5, 1)])).round().astype(int)
    ok = see[P[:, 1], P[:, 0]]
    if ok.sum() < 20:
        return None
    ref = np.median(v[P[ok, 1], P[ok, 0]], 0)
    r, c, *_ = shape(x, y, .045, .045)
    w = slice(max(0, r.start - 6), r.stop + 6), slice(max(0, c.start - 6), c.stop + 6)
    m = ((np.abs(v[w] - ref) / np.array([1, 1, .9])).max(2) < .07) & see[w]
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=4)
    l = lab[P[12, 1] - w[0].start, P[12, 0] - w[1].start]
    x0, y0, a, b, A = st[l]
    if l == 0 or x0 == 0 or y0 == 0 or x0 + a == m.shape[1] or y0 + b == m.shape[0]:
        return None
    unit = cv2.contourArea(np.float32(kin.project(np.array([[x - .5 * s, y - .5 * s, TABLE + s], [x + .5 * s, y - .5 * s, TABLE + s], [x + .5 * s, y + .5 * s, TABLE + s], [x - .5 * s, y + .5 * s, TABLE + s]]))))
    return s * float(np.sqrt(A / unit)) / TOP_RATIO[k]


# Look of the white cube (red share, green share, brightness of its top, then of its front) as a function of the light colour:
# least-squares fit on the 50 practice pictures; residual spread WHITE_SD.
WHITE = np.array([[ 0.3554,  0.3352,  1.1853,  0.4874,  0.2848, -0.3271],
 [-0.0901,  0.0559,  0.0368,  0.442 , -0.415 ,  0.2402],
 [-0.0175,  0.0229,  0.128 , -0.0069, -0.3706,  0.2206],
 [ 0.0317,  0.0733,  0.2155, -0.2366,  0.2536, -1.2442],
 [ 0.06  ,  0.0373,  0.2321, -0.5004,  0.2532, -0.9444],
 [ 0.0211,  0.1104, -0.0298, -0.4991,  0.5496, -1.4906]])
WHITE_SD = np.array([0.0102, 0.0116, 0.0541, 0.0528, 0.0329, 0.3227])
STRICT = 1.15


def white_look(v, light, x, y, s, see):
    """Factor 0..1: does a white cube here have the colour this light gives a white cube?"""
    l = np.log(light)
    d = l - l.mean()
    want = np.array([1, d[0], d[2], d[0] ** 2, d[2] ** 2, d[0] * d[2]]) @ WHITE
    r, c, f, t, e, *_ = shape(x, y, s, s)
    pen = []
    for a, w, sd in ((t, want[:3], WHITE_SD[:3]), (e, want[3:], WHITE_SD[3:])):
        a = a & see[r, c]
        pen.append(np.minimum(np.abs(np.median(v[r, c][a], 0) - w) / sd, 4).sum() if a.sum() > 5 else 4.)
    return float(np.exp(-.12 * min(pen[0], 9) - .03 * pen[1]))


def find_blocks(rgb, light=None, see=SEEN, side=None, top=5):
    """Look for the white cube with its usual brightness and with a wider range; a find with the usual one counts a little more."""
    A, B = (_find_blocks(rgb, light, see, side, top, w) for w in (.20, .45))
    return A if A[1][0] * STRICT >= B[1][0] else B


def distinct(f):
    """Best first, without repeats: several starting points often climb to the same place."""
    out = []
    for v in sorted(f, reverse=True):
        if all(np.hypot(v[1] - u[1], v[2] - u[2]) > .01 for u in out):
            out.append(v)
    return out


def _find_blocks(rgb, light, see, side, top, white):
    """Returns (centres 3x2 in the order white/orange/red, quality of each, side)."""
    M, fg = colour_masks(rgb, light, white), foreground(rgb, light)
    cand = []
    cc, ss = corrected(rgb, light)
    look = np.dstack([cc, np.log(ss)])
    light = light_of(rgb) if light is None else light
    for m in M:
        C = []
        for s in (SIZES[0], SIZES[2]) if side is None else (side,):
            S = np.array([quality(fg[r, c], [k[r, c] for k in m], see[r, c], *a) for x, y, r, c, *a in grid(s)])
            n = 0
            for i in np.argsort(-S)[:300]:
                x, y = grid(s)[i][:2]
                if S[i] > .1 and all(abs(x - u) + abs(y - v) > .016 for u, v in C):
                    C.append((x, y))
                    n += 1
                if n == (top if m is not M[0] else top + 3):
                    break
        cand.append(C)

    def pick(s):
        F = [[fine(fg, m, x, y, s, see=see) for x, y in C] for m, C in zip(M, cand)]
        F[0] = [(q * white_look(look, light, x, y, s, see), x, y) for q, x, y in F[0]]
        F = [distinct(f)[:5] or [(0., 0., 0.)] for f in F]
        far = lambda a, b: a[0] == 0 or b[0] == 0 or np.hypot(a[1] - b[1], a[2] - b[2]) > .8 * s
        return max((row for row in itertools.product(*[f + [(0., 0., 0.)] for f in F]) if all(far(a, b) for a, b in itertools.combinations(row, 2))), key=lambda row: sum(v[0] for v in row))
    if side is None:
        P = {s: pick(s) for s in SIZES}
        s = max(P, key=lambda z: sum(b[0] for b in P[z]))
        c, b = corrected(rgb, light)
        v = np.dstack([c, np.log(b) / 4])
        E = [e for e in (side_from_top(v, x, y, s, k, see) for k, (q, x, y) in enumerate(P[s]) if q > .3) if e]
        # both cues together: top-face areas (steady) and how well each size fits (leans small)
        side = max(SIZES, key=lambda z: W_FIT * sum(b[0] for b in P[z]) - sum(min(((e - z) / .0025) ** 2, 5) for e in E))
        best = P[side]
    else:
        best = pick(side)
    return np.array([b[1:] for b in best]), np.array([b[0] for b in best]), side


def obstacles(rgb, light=None):
    """Pixels covered by things other than bare table; plain shadows (same colour, moderately darker) do not count."""
    c, s = corrected(rgb, light)
    v = np.dstack([c, np.log(s)])
    base = np.dstack([cv2.medianBlur(np.uint8(np.clip((v[..., i] - lo) * k, 0, 255)), 91) / k + lo for i, (lo, k) in enumerate(((0, 255), (0, 255), (-6, 32)))])
    d = v - base
    return (np.abs(d[..., :2]).max(2) > .07) | (d[..., 2] > .45) | (d[..., 2] < -1.1)
