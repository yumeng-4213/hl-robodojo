"""Find three equal cubes (or towers of them) in the head picture by comparing it with the empty table. No learned model."""
from pathlib import Path

import cv2
import numpy as np

from . import kin

TABLE = .765
SIZES = (.03, .035, .04)
DARK, BRIGHT = .50, 1.20  # darker than any shadow, brighter than any glare measured on seeds 1 and 2
BOTTOM = int(kin.project(np.array([[0, -.30, TABLE]]))[0, 1])  # no cube can be nearer the robot than this image row
UP = 3
_ref = cv2.imread(str(Path(__file__).with_name("empty_table.png")), cv2.IMREAD_UNCHANGED)  # BGR + alpha (0 = hidden by the parked arms)
EMPTY, SEEN = _ref[..., 2::-1].astype(np.float32), _ref[..., 3] > 0


def outline(x, y, side, height):
    h = side / 2
    P = [[x + a, y + b, TABLE + z] for a in (-h, h) for b in (-h, h) for z in (0, height)]
    return cv2.convexHull(np.float32(kin.project(np.array(P))))[:, 0]


def top(x, y, side, height):
    h = side / 2
    return np.float32(kin.project(np.array([[x - h, y - h, TABLE + height], [x + h, y - h, TABLE + height], [x + h, y + h, TABLE + height], [x - h, y + h, TABLE + height]])))


def around(v):
    """Median of the surrounding 71x71 pixels (much larger than a block)."""
    u = np.where(SEEN, v, np.median(v[200:300][SEEN[200:300]]))
    return np.maximum(cv2.medianBlur(np.uint8(np.clip(u * 80, 0, 255)), 71) / 80., .2)


def changed(rgb):
    """(block pixels, pixels that can be trusted). Compared with the empty table, a shadow is darker and redder; blocks are brighter, much
    darker, less red or purple. The dark side of a striped block looks like a shadow, so shadow-like pixels count neither for nor against."""
    a, e = cv2.GaussianBlur(rgb, (3, 3), 0).astype(np.float32) + 1, cv2.GaussianBlur(EMPTY, (3, 3), 0) + 1
    k = (a * e).sum(-1) / (e * e).sum(-1)
    off = np.linalg.norm(a - k[..., None] * e, axis=-1)
    k = k / around(k)  # glare changes slowly over the table, blocks do not
    red = (a[..., 0] / a[..., 2]) / (e[..., 0] / e[..., 2])
    red = red / around(red)  # 1 = as red as the bare wood nearby
    d = (k > BRIGHT) | (k < DARK) | ((red < .8) & (off > 7)) | ((a[..., 1] < a[..., 2]) & (off > 7))
    d[:80], d[BOTTOM:] = False, False
    d &= SEEN
    d = cv2.morphologyEx(d.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    d = cv2.morphologyEx(d, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    return d, SEEN & (d | (k > .88))


def patch(poly, up=1, pad=0):
    """(slice rows, slice cols, filled mask) of a polygon, optionally at higher resolution."""
    x0, y0 = np.maximum(np.floor(poly.min(0)).astype(int) - pad, 0)
    x1, y1 = np.ceil(poly.max(0)).astype(int) + 1 + pad
    x1, y1 = min(x1, 640), min(y1, 480)
    m = np.zeros((max(1, (y1 - y0)) * up, max(1, (x1 - x0)) * up), np.uint8)
    cv2.fillConvexPoly(m, np.int32(np.round(((poly - (x0, y0) + .5) * up - .5) * 16)), 1, shift=4)
    return slice(y0, y1), slice(x0, x1), m > 0


_grids = {}


def grid(side, height):
    if (side, height) not in _grids:
        G = []
        for x in np.arange(-.48, .481, .008):
            for y in np.arange(-.28, .121, .008):
                r, c, p = patch(outline(x, y, side, height))
                s = SEEN[r, c]
                if (p & s).sum() > .3 * p.sum():
                    G.append((x, y, r, c, p, (p & ~s).sum()))
        _grids[side, height] = G
    return _grids[side, height]


def fit(mask, valid, shapes):
    """One outline per (side, height). Returns (centres, quality up to 1)."""
    c, q = fit_once(mask, valid, shapes)
    if q < .7:  # one outline may sit on a reflection: retry with each of the found places forbidden
        for bad in c.copy():
            d, k = fit_once(mask, valid, shapes, bad)
            if k > q:
                c, q = d, k
    return c, q


def fit_once(mask, valid, shapes, avoid=None, start=None):
    """start: known approximate centres; the search over the whole table is then skipped."""
    left, got = mask.copy(), [] if start is None else [tuple(c) for c in start]
    for sh in shapes if start is None else ():
        best = None
        for x, y, r, c, p, hid in grid(*sh):
            if any(max(abs(x - u), abs(y - v)) < .9 * sh[0] for u, v in got) or avoid is not None and max(abs(x - avoid[0]), abs(y - avoid[1])) < .04:
                continue
            hit = (p & left[r, c]).sum()
            if hit == 0:
                continue
            s = 2 * hit - (p & valid[r, c]).sum() - .3 * hid - .15 * (p & ~valid[r, c]).sum()
            if best is None or s > best[0]:
                best = (s, x, y, r, c, p)
        if best is None:
            return np.zeros((len(shapes), 2)), 0.
        _, x, y, r, c, p = best
        got.append((x, y))
        left[r, c] &= ~p
    got, S = np.array(got), [None] * len(shapes)
    for _ in range(2):
        for i, sh in enumerate(shapes):
            m, v = mask.copy(), valid.copy()
            for j, sj in enumerate(shapes):
                if j != i:
                    r, c, p = patch(outline(*got[j], *sj))
                    m[r, c] &= ~p
                    v[r, c] &= ~p
            cx, cy = got[i]
            r0, c0, _ = patch(outline(cx, cy, *sh), pad=10)
            size = ((c0.stop - c0.start) * UP, (r0.stop - r0.start) * UP)
            big = cv2.resize(m[r0, c0].astype(np.float32), size, interpolation=cv2.INTER_LINEAR) > .5
            dim = cv2.resize((SEEN & ~valid)[r0, c0].astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
            see = cv2.resize(v[r0, c0].astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0

            def q(x, y):
                f, t = np.zeros(big.shape, np.uint8), np.zeros(big.shape, np.uint8)
                for im, poly in ((f, outline(x, y, *sh)), (t, top(x, y, *sh))):
                    cv2.fillConvexPoly(im, np.int32(np.round(((poly - (c0.start, r0.start) + .5) * UP - .5) * 16)), 1, shift=4)
                f = f > 0
                n = (f & big).sum()  # a block's top is lit, so a shadow-like top counts against the fit
                d = max(1, ((f | big) & see).sum() + .15 * (f & ~see).sum() + .7 * ((t > 0) & dim).sum())
                return n / d, n, d
            b = (*q(cx, cy), cx, cy)
            for st in (.004, .002, .001, .0005):
                for _ in range(6):
                    t = max((*q(cx + a, cy + d), cx + a, cy + d) for a, d in ((st, 0), (-st, 0), (0, st), (0, -st)))
                    if t[0] <= b[0] + 1e-6:
                        break
                    b, cx, cy = t, t[3], t[4]
            got[i], S[i] = (cx, cy), b[1:3]
    rest = mask.copy()  # block pixels that no outline explains
    for g, sh in zip(got, shapes):
        r, c, _ = patch(outline(*g, *sh), pad=10)
        rest[r, c] = False
    n, d = np.sum(S, axis=0)
    return got, n / (d + rest.sum() * UP * UP)


def find_blocks(rgb):
    """First look, three loose cubes. Returns (centres 3x2, quality, side).
    The size is read from the white, black or purple cubes only: the wood-coloured ones blend into the table and look too small."""
    m, v = changed(rgb)
    s = SIZES[1]
    c, q = fit(m, v, [(s, s)] * 3)
    hue = []
    for p in c:
        rr, cc, f = patch(outline(*p, s, s))
        px = rgb[rr, cc][f & m[rr, cc]].astype(float) + 1
        hue.append(np.median(px[:, 1] / px[:, 2]) if len(px) > 20 else 9.)  # green / blue: wood is above 1.15
    score = np.zeros(len(SIZES))
    for i in [i for i in range(3) if hue[i] < 1.15] or [int(np.argmin(hue))]:
        alone = np.zeros_like(m)
        rr, cc, _ = patch(outline(*c[i], .04, .04), pad=6)
        alone[rr, cc] = m[rr, cc]
        for j in range(3):
            if j != i:
                rr, cc, f = patch(outline(*c[j], s, s))
                alone[rr, cc] &= ~f
        score += [fit_once(alone, v, [(z, z)])[1] for z in SIZES]
    s = SIZES[int(score.argmax())]
    return (*fit(m, v, [(s, s)] * 3), s)


def find_towers(rgb, side, expect=(), min_fit=0.):
    """Later looks. Returns (counts, centres, quality).
    expect: (counts, centres, bonus) for what the last move should have produced; it wins unless another reading is clearly better."""
    m, v = changed(rgb)
    H = [(n, *fit(m, v, [(side, k * side) for k in n]), 0.) for n in ((3,), (2, 1), (1, 1, 1))]
    H += [(n, *fit_once(m, v, [(side, k * side) for k in n], start=c), b) for n, c, b in expect]
    H = [h for h in H if len(h[0]) > 1 or h[2] >= min_fit]  # do not call it finished on a poor match
    best = max(H, key=lambda h: h[2] + h[3])
    return best[:3]
