"""Find the three identical bowls in the head image by fitting projected bowl outlines. No learned model."""
from pathlib import Path

import cv2
import numpy as np

from . import kin

TABLE = .765
OFF, DARK = 16., .30
SIZES = [(.055, .06), (.07, .06), (.08, .06), (.06, .05)]  # rim radius, height: the sizes met during development
_T = np.linspace(0, 2 * np.pi, 40, endpoint=False)
_C = np.c_[np.cos(_T), np.sin(_T)]
_ref = cv2.imread(str(Path(__file__).with_name("empty_table.png")), cv2.IMREAD_UNCHANGED)  # BGR + alpha (0 = hidden by the arms at home)
EMPTY, SEEN = (_ref[..., 2::-1].astype(np.int16), _ref[..., 3] > 0) if _ref is not None else (None, None)


def outline(x, y, R, h, z0=TABLE):
    """Convex image outline of an upright bowl standing at height z0."""
    top = np.c_[_C * R + (x, y), np.full(len(_C), z0 + h)]
    bot = np.c_[_C * R * .45 + (x, y), np.full(len(_C), z0)]
    return cv2.convexHull(kin.project(np.r_[top, bot]).astype(np.float32))[:, 0]


def _fill(shape, polys, s):
    m = np.zeros(shape, np.uint8)
    for p in polys:
        cv2.fillConvexPoly(m, np.round((p * s - .5 * (1 - s)) * 16).astype(np.int32), 1, cv2.LINE_8, 4)
    return m > 0


def changed(rgb):
    """Pixels that differ from the empty table by more than a shadow (a shadow scales the wood colour, it does not change its hue)."""
    a, e = rgb.astype(np.float32), EMPTY.astype(np.float32)
    k = (a * e).sum(-1) / np.maximum((e * e).sum(-1), 1)
    off = np.linalg.norm(a - k[..., None] * e, axis=-1)
    wood = (a[..., 0] > 1.35 * a[..., 2] + 12) & (a[..., 0] > 1.2 * a[..., 1])  # much redder than blue and green: wood, lit or in shadow
    d = ((off > OFF) | (k < DARK)) & ~wood | (k > 1.6)
    return cv2.morphologyEx(d.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0


def iou(m, seen, polys, s=1.):
    p = _fill(m.shape, polys, s)
    return (p & m & seen).sum() / max(1, ((p | m) & seen).sum())


def fit(full, shapes, spread=1.85):
    """Fit one outline per (rim radius, total height) to the changed pixels. Returns (centres, quality)."""
    s, seen = .25, SEEN
    m = cv2.resize(full.astype(np.float32), None, fx=s, fy=s, interpolation=cv2.INTER_AREA) > .5
    sn = cv2.resize(seen.astype(np.float32), None, fx=s, fy=s, interpolation=cv2.INTER_AREA) > .5
    left, got, grids = m.copy(), [], {}

    def visible(p):  # an outline mostly behind the parked arms could be anything, so it does not count as a bowl
        return (p & sn).sum() > .35 * p.sum()

    for R, h in shapes:  # greedy start: the outline that explains the most still-unexplained pixels
        if (R, h) not in grids:
            grids[R, h] = [g for g in [(x, y, _fill(m.shape, [outline(x, y, R, h)], s)) for x in np.arange(-.46, .461, .02) for y in np.arange(-.29, .251, .02)] if visible(g[2])]
        G = grids[R, h]
        sc = [(2. * (p & left & sn).sum() - (p & ~m & sn).sum() * 2 - .3 * (p & ~sn).sum(), i) for i, (x, y, p) in enumerate(G)
              if all(np.hypot(x - u, y - v) > spread * R for u, v in got)]
        i = max(sc)[1]
        got.append(G[i][:2])
        left &= ~G[i][2]
    got = np.array(got)
    q = iou(full, seen, [outline(*c, R, h) for c, (R, h) in zip(got, shapes)])
    for step in (.016, .008, .004, .002, .001):  # joint refinement at full resolution
        for _ in range(6):
            moved = False
            for k in range(len(shapes)):
                for d in ((step, 0), (-step, 0), (0, step), (0, -step)):
                    t = got.copy()
                    t[k] += d
                    near = min([np.hypot(*(t[k] - t[j])) for j in range(len(t)) if j != k] + [9])
                    if not (near > spread * shapes[k][0] and -.48 < t[k][0] < .48 and -.30 < t[k][1] < .27 and visible(_fill(m.shape, [outline(*t[k], *shapes[k])], s))):
                        continue  # nearer the robot there are only parked grippers
                    v = iou(full, seen, [outline(*c, R, h) for c, (R, h) in zip(t, shapes)])
                    if v > q + 1e-6:
                        got, q, moved = t, v, True
            if not moved:
                break
    return got, q


def _mask(rgb):
    full = changed(rgb)
    full[:80] = False
    return full


def find_bowls(rgb):
    """First look, three loose bowls. Returns (centres 3x2, rim radius, height, fit quality 0..1)."""
    full = _mask(rgb)
    return max(((*fit(full, [z] * 3), z) for z in SIZES), key=lambda v: v[1])


def find_stacks(rgb, R, h, gap):
    """Later looks. Returns (counts, centres, quality) for the best of: 1+1+1, 2+1, 3."""
    full, best = _mask(rgb), None
    for counts in ((3,), (2, 1), (1, 1, 1)):
        c, q = fit(full, [(R, h + (n - 1) * gap) for n in counts])
        if best is None or q > best[2]:
            best = (counts, c, q)
    return best
