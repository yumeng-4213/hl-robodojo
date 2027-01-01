"""Finds things on the table in one head picture, without knowing what they are.

1. Anything that differs from the table around it is part of a thing.
2. A thing stands on the table, so its footprint is the set of table points that stay inside its outline at every height
   from the table to its top. The largest height for which that footprint still explains the whole outline is its height.
"""
from dataclasses import dataclass

import os

import itertools

import cv2
import numpy as np

from . import kin

TABLE = .765
CAP, MISS = 4., 12.                            # height choice: strongest visible top edge, minus unexplained outline
SHADOW = 1.1                                   # a shadow keeps the table's colour and is at most this much darker (log)
SHIFT = .09                                     # and its colour shares may move this much more
CLEAR = 2.0                                     # a real thing is at least this unlike the table (70th percentile of its pixels)
CELL = .002                                    # table map: metres per cell
X0, X1, Y0, Y1 = -.56, .56, -.40, .40          # where the hands can work
NX, NY = int(round((X1 - X0) / CELL)), int(round((Y1 - Y0) / CELL))
HEIGHTS = np.r_[np.arange(0, .06, .005), np.arange(.06, .20, .01)]


def _map(z):
    """Homography: table-map cell -> picture pixel, for points at height z above the table."""
    uv = np.array([[0, 0], [NX, 0], [NX, NY], [0, NY]], np.float32)
    P = np.c_[X0 + (uv[:, 0] + .5) * CELL, Y0 + (uv[:, 1] + .5) * CELL, np.full(4, TABLE + z)]
    return cv2.getPerspectiveTransform(uv, np.float32(kin.project(P)))


_H = {round(float(z), 4): _map(z) for z in np.arange(0, .2001, .005)}


@dataclass(eq=False)
class Thing:
    mask: np.ndarray        # its pixels
    foot: np.ndarray        # footprint on the table map (bool, NY x NX)
    height: float
    fit: float              # share of the outline explained by footprint and height
    xy: np.ndarray          # centre of the footprint
    axes: tuple             # (length, width, yaw of the long side) of the smallest box around the footprint
    color: np.ndarray       # median light-corrected colour of the top
    area: float             # footprint, square metres
    base: object = None     # the thing it lies on, if not the table
    base_color: object = None


def lin(v):
    return (np.asarray(v, float) / 255) ** 2.2


def light_of(rgb, shell):
    """Colour of the light, read from the robot's own white hand shells."""
    return np.maximum(lin(np.median(rgb[shell], 0)), .004)


def looks(rgb, light):
    """Per pixel: red share, green share, log brightness, with the light's colour divided out."""
    a = lin(cv2.GaussianBlur(rgb, (3, 3), 0)) / light
    s = a.sum(2) + 1e-4
    return np.dstack([a[..., 0] / s, a[..., 1] / s, np.log(s)])


TWICE = os.environ.get("GEN_TWICE", "1") == "1"


def free_table(blobs, see, grow=7):
    """Where the bare table is seen, given a first round of outlines; None if there is too little of it."""
    fg = np.zeros(see.shape, np.uint8)
    for m in blobs:
        fg |= m
    t = see & (cv2.dilate(fg, np.ones((grow, grow), np.uint8)) == 0)
    return t if t.sum() > .3 * see.sum() else None


def contrast(v, size=91, raw=False, table=None, reach=20):
    """How unlike the table around it each pixel is; 1 = just noticeable. A plain darker patch of the same colour is a shadow and counts little (unless raw)."""
    base = np.dstack([cv2.medianBlur(np.uint8(np.clip((v[..., i] - lo) * k, 0, 255)), size) / k + lo for i, (lo, k) in enumerate(((0, 255), (0, 255), (-6, 32)))])
    if table is not None:                             # compare with the free table around instead of the local median, which fails between things
        w = table.astype(np.float32)
        base = cv2.GaussianBlur(v.astype(np.float32) * w[..., None], (0, 0), reach) / (cv2.GaussianBlur(w, (0, 0), reach)[..., None] + 1e-6)
    d = v - base
    dark = np.clip(-d[..., 2] / .5, 0, 1)            # shadows are lit by the room, not the lamp, so their colour shifts a little
    tol = .05 + (0 if raw else SHIFT * dark)
    color = (d[..., 0] / tol) ** 2 + (d[..., 1] / tol) ** 2
    bright = np.where(d[..., 2] > 0, d[..., 2] / .38, d[..., 2] / (.5 if raw else SHADOW))
    return np.sqrt(color + bright ** 2)


def stands_out(v, see, size=91):
    return (contrast(v, size) > 1) & see


def step_edge(v, T, top, side):
    """How clearly the picture changes from the predicted top face to the predicted side face (0 = not at all)."""
    if top.sum() < 6 or side.sum() < 6:
        return 0.
    k = np.ones((3, 3), np.uint8)
    a = top & (cv2.dilate(side.astype(np.uint8), k, iterations=2) > 0) & (cv2.dilate(side.astype(np.uint8), k) == 0)
    b = side & (cv2.dilate(top.astype(np.uint8), k, iterations=2) > 0) & (cv2.dilate(top.astype(np.uint8), k) == 0)
    if a.sum() < 3 or b.sum() < 3:
        return 0.
    w = np.array([.04, .04, .25])
    return float(np.linalg.norm((np.median(v[a], 0) - np.median(v[b], 0)) / w))


def footprint(mask, unknown=None, v=None):
    """(footprint, height, fit) of the thing with this outline. Many heights can explain one outline (a flat card and a thin wall look alike),
    so among them the one wins whose top edge is really visible inside the outline; with no visible edge the thing is flat."""
    m = mask | unknown if unknown is not None else mask
    m8, n = m.astype(np.uint8), mask.sum()
    r = np.flatnonzero(mask.any(1)); c = np.flatnonzero(mask.any(0))
    xy = kin.unproject(np.array([[c[0] - 3, r[-1] + 3], [c[-1] + 3, r[-1] + 3], [c[0] - 3, r[0] - 3], [c[-1] + 3, r[0] - 3]]), TABLE)[:, :2]
    i0, i1 = [int(np.clip(k, 0, NX)) for k in ((xy[:, 0].min() - X0) / CELL, (xy[:, 0].max() - X0) / CELL + 1)]
    j0, j1 = [int(np.clip(k, 0, NY)) for k in ((xy[:, 1].min() - Y0) / CELL, (xy[:, 1].max() - Y0) / CELL + 1)]
    if i1 - i0 < 2 or j1 - j0 < 2:
        return None
    S = np.array([[1, 0, i0], [0, 1, j0], [0, 0, 1.]])
    up = lambda H, src: cv2.warpPerspective(src, H @ S, (i1 - i0, j1 - j0), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    r0, c0 = max(r[0] - 6, 0), max(c[0] - 6, 0)
    win = (min(c[-1] + 7, mask.shape[1]) - c0, min(r[-1] + 7, mask.shape[0]) - r0)
    T = np.array([[1, 0, -c0], [0, 1, -r0], [0, 0, 1.]])
    big = (m8 * 255).astype(np.float32)
    tries = []
    inside, best, full = np.full((j1 - j0, i1 - i0), 255., np.float32), None, mask[r0:r0 + win[1], c0:c0 + win[0]]
    zs = [z for z in sorted(_H)]
    for k, z in enumerate(zs):
        inside = np.minimum(inside, up(_H[z], big))
        F = (inside > 127).astype(np.float32)
        if F.sum() < 6:
            break
        cover = np.zeros(full.shape, np.float32)
        for y in zs[:k + 1]:
            cover = np.maximum(cover, cv2.warpPerspective(F, T @ _H[y] @ S, win, flags=cv2.INTER_LINEAR))
        q = float(((cover > .5) & full).sum() / n)
        if q < .85:
            break
        top = (cv2.warpPerspective(F, T @ _H[z] @ S, win, flags=cv2.INTER_LINEAR) > .5) & full
        e = 0. if v is None or z == 0 else step_edge(v[r0:r0 + win[1], c0:c0 + win[0]], T, top, full & ~top)
        tries.append((min(e, CAP) - MISS * max(0., .96 - q), F > 0, z, q))
    if not tries:
        return None
    best = max(tries, key=lambda t: t[0])
    best = tries[0][1:] if best[0] < 1. else best[1:]
    foot = np.zeros((NY, NX), bool)
    foot[j0:j1, i0:i1] = best[0]
    return foot, best[1], best[2]


def filled(m):
    """The blob without holes."""
    c, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros(m.shape, np.uint8)
    cv2.drawContours(out, c, -1, 1, -1)
    return out > 0


def blobs_of(C, see, zone, least=25, link=2, raw=None):
    """Clean outlines (no holes, no faint tails) of everything that stands out, from a contrast picture."""
    blobs, todo = [], [(see, 1.)]
    pieces = []
    while todo:
        where, level = todo.pop()
        fg = cv2.morphologyEx(((C > level) & where).astype(np.uint8), cv2.MORPH_OPEN, np.ones((link, link)))
        n, lab, st, _ = cv2.connectedComponentsWithStats(fg, connectivity=4)
        for k in range(1, n):
            if st[k, 4] < least:
                continue
            m = lab == k
            strong = float(np.percentile(C[m], 70))
            if strong < CLEAR * level:           # leftovers of shadows and of the table's own pattern; but something clear may hang on to them
                if level < 3 and (C[m] > CLEAR * level).sum() > least:
                    todo.append((m, level * 1.6))
                continue
            if (m & zone).sum() < .7 * m.sum() or not (m & zone).any():
                continue
            pieces.append((m, strong))
    for m, strong in pieces:
        core = cv2.morphologyEx((filled(m) & (C > min(.35 * strong, 2.2)) | filled(m & (C > min(.35 * strong, 2.2)))).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3)))     # faint bridges and tails (shadows) go
        nc, lc, sc, _ = cv2.connectedComponentsWithStats(core, connectivity=4)
        big = [i for i in range(1, nc) if sc[i, 4] >= max(least, .08 * m.sum())]
        blobs += [filled(lc == i) for i in big] or [m]
    if raw is None:
        return blobs
    H = []                                       # dark parts of a dark thing look like shadow; inside the outline's hull they belong to it
    for m in blobs:
        c = np.vstack([p[:, 0] for p in cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]])
        h = np.zeros(m.shape, np.uint8)
        cv2.fillConvexPoly(h, cv2.convexHull(c), 1)
        H.append(h > 0)
    out = []
    for m, h in sorted(zip(blobs, H), key=lambda b: -b[0].sum()):
        full = m | (h & (raw > 1) & see)
        for o in out:
            if (o[1] & m).sum() > .4 * m.sum():
                o[0] |= full
                break
        else:
            out.append([full, h])
    return [filled(cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3)))) for m, _ in out]


def look(rgb, see, shell, least=25, light=None, twice=True, tall=False):
    """All things in the picture, biggest first."""
    light = light_of(rgb, shell) if light is None else light
    v = looks(rgb, light)
    C = contrast(v)
    out, ys, xs = [], *np.indices(see.shape)
    T = kin.unproject(np.stack([xs, ys], -1), TABLE)
    zone = (np.abs(T[..., 0]) < X1) & (T[..., 1] > Y0) & (T[..., 1] < Y1)
    blobs = blobs_of(C, see, zone, least, raw=contrast(v, raw=True))
    free = free_table(blobs, see) if TWICE and twice else None
    if free is not None:                              # second round: against the free table around the things, not the local median
        blobs = blobs_of(contrast(v, table=free), see, zone, least, raw=contrast(v, raw=True, table=free))
    for m in sorted(blobs, key=lambda b: -b.sum()):
        near = cv2.dilate(m.astype(np.uint8), np.ones((3, 3))) > 0
        f = footprint(m, None if not (near & ~see).any() else near & ~see, v)
        if f is None and tall and m.sum() > 300 and (m & ~zone).any():         # the picture of something tall reaches beyond the table while its foot is on it
            r = np.hypot(T[..., 0], T[..., 1] + .41)
            w = T[m & (r <= np.percentile(r[m], 15))]
            if (np.abs(w[:, 0]) < .5).all() and (np.abs(w[:, 1]) < .36).all():
                foot = np.zeros((NY, NX), bool)
                w = T[m & zone]
                foot[((w[:, 1] - Y0) / CELL).astype(int).clip(0, NY - 1), ((w[:, 0] - X0) / CELL).astype(int).clip(0, NX - 1)] = True
                f = cv2.morphologyEx(foot.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0, 0., .8
        if f is None or not f[0].any():
            continue
        foot, h, q = f
        j, i = np.nonzero(foot)
        P = np.c_[X0 + (i + .5) * CELL, Y0 + (j + .5) * CELL]
        (cx, cy), (a, b), w = cv2.minAreaRect(np.float32(P * 1000))
        if a < b:
            a, b, w = b, a, w + 90
        out.append(Thing(m, foot, h, q, P.mean(0), (a / 1000 + CELL, b / 1000 + CELL, np.deg2rad(w)), np.median(v[m], 0), len(P) * CELL ** 2))
    return out


def thing_of(m, see, v):
    """A Thing from its outline in the head picture."""
    near = cv2.dilate(m.astype(np.uint8), np.ones((3, 3))) > 0
    f = footprint(m, None if not (near & ~see).any() else near & ~see, v)
    if f is None or not f[0].any():                               # not a straight column: its outline as if it lay flat
        y, x = np.nonzero(m)
        P = kin.unproject(np.c_[x, y].astype(float), TABLE)[:, :2]
        foot = np.zeros((NY, NX), bool)
        foot[((P[:, 1] - Y0) / CELL).astype(int).clip(0, NY - 1), ((P[:, 0] - X0) / CELL).astype(int).clip(0, NX - 1)] = True
        f = cv2.morphologyEx(foot.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0, 0., .8
    foot, h, q = f
    j, i = np.nonzero(foot)
    P = np.c_[X0 + (i + .5) * CELL, Y0 + (j + .5) * CELL]
    (cx, cy), (a, b), w = cv2.minAreaRect(np.float32(P * 1000))
    if a < b:
        a, b, w = b, a, w + 90
    return Thing(m, foot, h, q, P.mean(0), (a / 1000 + CELL, b / 1000 + CELL, np.deg2rad(w)), np.median(v[m], 0), len(P) * CELL ** 2)


def parts(v, t, tol=.09, least=20):
    """Patches lying on a thing in a clearly different colour: something standing on it, or a print. Each becomes a Thing with .base = t."""
    rim = t.mask & (cv2.erode(t.mask.astype(np.uint8), np.ones((3, 3)), iterations=2) == 0)
    core = np.median(v[rim], 0)
    d = np.abs(v[..., :2] - core[:2]).max(2)
    m = t.mask & ((d > tol) | (np.abs(v[..., 2] - core[2]) > 1.1))
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out, whole = [], t.mask.sum()
    for i in range(1, n):
        a = st[i, 4]
        p = lab == i
        if a < max(least, .04 * whole) or a > .75 * whole:
            continue
        edge = cv2.dilate(p.astype(np.uint8), np.ones((3, 3))) > 0
        if (edge & ~t.mask).sum() > .35 * (edge & ~p).sum():         # a face of the thing itself, not something on it
            continue
        f = footprint(p, None, v)
        if f is None or not f[0].any():
            continue
        foot, h, q = f
        j, k = np.nonzero(foot)
        P = np.c_[X0 + (k + .5) * CELL, Y0 + (j + .5) * CELL]
        (cx, cy), (l, w), ang = cv2.minAreaRect(np.float32(P * 1000))
        if l < w:
            l, w, ang = w, l, ang + 90
        c = Thing(p, foot, h, q, P.mean(0), (l / 1000 + CELL, w / 1000 + CELL, np.deg2rad(ang)), np.median(v[p], 0), len(P) * CELL ** 2)
        c.base, c.base_color = t, core
        out.append(c)
    return out


def ground_colors(lab, see, most=4):
    """The main colours of a table with several of them (tiles, stripes): peaks of the colour histogram that each cover a good part of it."""
    P = lab[see]
    h, ax = np.histogramdd(P, bins=[np.arange(0, 108, 8), np.arange(-104, 112, 8), np.arange(-104, 112, 8)])
    h = cv2.blur(h.reshape(h.shape[0], -1).astype(np.float32), (1, 3)).reshape(h.shape) + h
    out = []
    for i in np.argsort(-h, axis=None)[:60]:
        c = np.array([a[k] + 4 for a, k in zip(ax, np.unravel_index(i, h.shape))])
        if all(np.linalg.norm((c - o) * [.6, 1, 1]) > 22 for o in out):
            if (np.linalg.norm((P - c) * [.6, 1, 1], axis=1) < 14).mean() < .06:
                continue
            out.append(c)
            if len(out) == most:
                break
    return np.array(out)


def proposals(rgb, see, lo=60, hi=1300):
    """Compact patches that differ from their surroundings at any of several scales and strengths: candidates for small solid things in clutter."""
    im = cv2.bilateralFilter(rgb, 5, 18, 3)
    lab = cv2.cvtColor(np.float32(im) / 255, cv2.COLOR_RGB2LAB)
    lab8 = cv2.cvtColor(im, cv2.COLOR_RGB2LAB)
    got, L = [], []
    q = np.log(lin(im) + .004)
    q = np.dstack([q[..., 0] - q[..., 1], q[..., 2] - q[..., 1], q.mean(2)])          # two hue ratios, which a shadow hardly changes, and brightness
    q8 = np.uint8(np.clip(q * [50, 50, 40] + [128, 128, 230], 0, 255))
    for size in (31, 51, 91):
        base = cv2.medianBlur(lab8, size).astype(np.float32) * [100 / 255, 1, 1] - [0, 128, 128]
        d = lab - base
        for w in ((.5, 1, 1), (1, 1, 1), (.15, 1, 1)):
            e = np.sqrt((d ** 2 * np.square(w)).sum(2))
            L += [(e, th) for th in (6, 8, 10, 12, 14, 16, 20, 26, 33, 42, 54)]
        if size == 31:
            continue
        c = q - (cv2.medianBlur(q8, size).astype(np.float32) - [128, 128, 230]) / [50, 50, 40]
        for k, ths in ((0, (.05, .1, .2, .4, .7, 1.1)), (1, (.05, .1, .2, .4, .7, 1.1)), (2, (.1, .15, .2, .25, .3, .4, .55, .8, 1.1, 1.5))):          # lighter and darker, redder and less red ... apart: a block and its shadow differ in sign
            for sign in (1, -1):
                L += [(sign * c[..., k], th) for th in ths]
    G = ground_colors(lab, see)
    if len(G) > 1:                                          # unlike every colour of the table, and unlike the blend of two of them at a seam
        w = np.array([.6, 1, 1])
        near = []
        for i, j in itertools.combinations(range(len(G)), 2):
            a, ab = G[i] * w, (G[j] - G[i]) * w
            t = np.clip(((lab * w - a) @ ab) / (ab @ ab), 0, 1)
            near.append(np.linalg.norm(lab * w - a - t[..., None] * ab, axis=2))
        e = np.min(near, 0)
        L += [(e, th) for th in (8, 11, 15, 20, 26, 34, 44, 56)]
    k3 = np.ones((3, 3), np.uint8)                          # closed edges, filled: a thing with a face as bright as the table still has an outline
    edge = np.sqrt((np.dstack([cv2.morphologyEx(lab[..., i], cv2.MORPH_GRADIENT, k3) for i in range(3)]) ** 2).sum(2))
    for th in (3, 4.5, 6, 8, 11, 15, 20):
        m = (edge > th) & see
        if m.mean() > .35:
            continue
        L.append((np.float32(cv2.erode(filled(m).astype(np.uint8), k3)), .5))
    if True:
        if True:
            for e, th in L:
                m = cv2.morphologyEx(((e > th) & see).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3)))
                n, l, st, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
                for i in range(1, n):
                    x, y, bw, bh, a = st[i]
                    if a < .6 * lo or bw * bh > 2 * hi or max(bw, bh) > 2.2 * min(bw, bh):
                        continue
                    c = cv2.findContours((l[y:y + bh, x:x + bw] == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE, offset=(int(x), int(y)))[0]
                    c = max(c, key=len)
                    if len(c) < 8:
                        continue
                    h = cv2.convexHull(c)
                    A, B = cv2.contourArea(c) + len(c) / 2, cv2.contourArea(h) + len(c) / 2
                    if not lo < A < hi or A < .86 * B:
                        continue
                    got.append((x, y, bw, bh, A, c))
    out = []
    for g in sorted(got, key=lambda g: -g[4]):             # drop near copies
        if any(abs(g[0] - o[0]) + abs(g[1] - o[1]) + abs(g[2] - o[2]) + abs(g[3] - o[3]) <= 3 for o in out):
            continue
        out.append(g)
    masks = []
    for *_, c in out:
        m = np.zeros(see.shape, np.uint8)
        cv2.drawContours(m, [c], -1, 1, -1)
        masks.append(m > 0)
    return masks


def bare_table(rgb, see):
    """Per pixel: how far its colour is from the table's own (1 = just noticeable). The table is the most common surface in reach."""
    lab = cv2.cvtColor(np.float32(cv2.GaussianBlur(rgb, (3, 3), 0)) / 255, cv2.COLOR_RGB2LAB)
    ys, xs = np.nonzero(see & (np.arange(see.shape[0])[:, None] > 90))
    P, xy = lab[ys, xs], np.c_[np.ones(len(ys)), xs / 640, ys / 480, (xs / 640) ** 2, (ys / 480) ** 2, xs * ys / 307200]
    keep = np.linalg.norm(P - np.median(P, 0), axis=1) < 30
    for _ in range(4):                                   # smooth light over one colour; things are outliers
        W = np.linalg.lstsq(xy[keep][::7], P[keep][::7], rcond=None)[0]
        r = P - xy @ W
        d = np.sqrt((r[:, 0] * .5) ** 2 + r[:, 1] ** 2 + r[:, 2] ** 2)
        keep = d < max(2.5 * np.median(d), 3)
    s = max(1.5 * float(np.median(d[keep])), 2.5)
    out = np.full(see.shape, 9., np.float32)
    out[ys, xs] = d / s / 2
    return out


def alone(m, far, see):
    """Share of the ring around an outline that is bare table (0..1); shadows on the lower side are common, so the best 3/4 count."""
    y, x = np.nonzero(m)
    a, b, c, d = max(y.min() - 9, 0), y.max() + 10, max(x.min() - 9, 0), x.max() + 10
    k = m[a:b, c:d].astype(np.uint8)
    ring = (cv2.dilate(k, np.ones((13, 13))) > 0) & (cv2.dilate(k, np.ones((5, 5))) == 0) & see[a:b, c:d]
    if ring.sum() < 20:
        return 0.
    return float(min(1., (far[a:b, c:d][ring] < 1.3).mean() / .75))


def mend(fg, see, gap=9):
    """Put pieces of one thing together that bands of table-like colour split: neighbours whose union has a clean convex outline."""
    n, lab, st, _ = cv2.connectedComponentsWithStats((fg & see).astype(np.uint8), connectivity=4)
    P = [lab == i for i in range(1, n) if st[i, 4] > 120]
    out = fg.copy()
    k = np.ones((gap, gap), np.uint8)
    while True:
        for i in range(len(P)):
            for j in range(i):
                A, B = P[i].astype(np.uint8), P[j].astype(np.uint8)
                t = cv2.dilate(A, k) & cv2.dilate(B, k)
                if t.sum() < 2 * gap * gap:
                    continue
                m = cv2.morphologyEx(A | B, cv2.MORPH_CLOSE, k)
                c = np.concatenate(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0])
                hull = cv2.fillConvexPoly(np.zeros_like(m), cv2.convexHull(c), 1)
                if (hull & (1 - m) & see).sum() > .10 * hull.sum():
                    continue
                P = [p for q, p in enumerate(P) if q not in (i, j)] + [(hull > 0) & see]
                out |= P[-1]
                break
            else:
                continue
            break
        else:
            return out


def waist(mask):
    """(score, part, part): the best straight cut through an outline between two dents, as where two things touch. Score = depth of the shallower dent over the cut's length."""
    m = mask.astype(np.uint8)
    C = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    if not C:
        return None
    c = max(C, key=len)
    if len(c) < 20:
        return None
    h = cv2.convexHull(c, returnPoints=False)
    d = cv2.convexityDefects(c, np.sort(h, axis=0)[::-1])
    if d is None:
        return None
    D = [(c[f, 0].astype(float), z / 256., f) for _, _, f, z in d[:, 0] if z / 256. > 2]
    E = [(D[i], D[j], 1.) for i in range(len(D)) for j in range(i)]
    for p, z, f in D:                             # a dent on one side only: across to the nearest point of the other side
        away = np.array([min(abs(k - f), len(c) - abs(k - f)) for k in range(len(c))]) > .2 * len(c)
        if away.any():
            q = c[away, 0].astype(float)
            E.append(((p, z, f), (q[np.linalg.norm(q - p, axis=1).argmin()], z, 0), .5))
    best = None
    for (p, a, _), (q, b, _), k in E:
        L = np.linalg.norm(p - q)
        s = k * min(a, b) / max(L, 3.)
        if best is None or s > best[0]:
            u = (q - p) / max(L, 1e-6)
            cut = m.copy()
            cv2.line(cut, tuple(np.int32(np.round(p - 3 * u))), tuple(np.int32(np.round(q + 3 * u))), 0, 2)
            n, lab, st, _ = cv2.connectedComponentsWithStats(cut, connectivity=4)
            big = sorted(range(1, n), key=lambda i: -st[i, 4])[:2]
            if len(big) == 2 and st[big[1], 4] > .15 * m.sum():
                best = (s, lab == big[0], lab == big[1])
    return best


def unhole(fg, v, see, table):
    """Close holes in the outline of something that nearly fills a close-up.

    fg, v, see: outline, looks and visible part of the close-up; table: N x 3 looks of the bare table as another camera sees it.
    A pixel belongs to the thing when its hue is outside what the table shows and like that of the outline next to it."""
    if len(table) < 200 or fg.sum() < 3000:
        return fg
    m = np.median(table[:, :2], 0)
    spread = np.percentile(np.abs(table[:, :2] - m).max(1), 80)
    rest = see & ~fg
    c = v[..., :2]
    like = rest & (np.abs(c - m).max(2) < spread + .10)
    here = np.median(c[like], 0) if like.sum() > 2000 else m              # the two cameras may see the same table a little differently
    own = c[fg]
    own = own[np.abs(own - here).max(1) > max(1.5 * spread, .10)]
    if len(own) < 2000:
        return fg
    k = np.median(own, 0)
    U = rest & (np.linalg.norm(c - k, axis=2) < .6 * np.linalg.norm(c - here, axis=2)) & (np.abs(c - here).max(2) > max(1.5 * spread, .10))
    if U.sum() < 400:
        return fg
    U = cv2.morphologyEx(U.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(U)
    out, rim = fg.copy(), cv2.dilate(fg.astype(np.uint8), np.ones((7, 7))) > 0
    for i in range(1, n):
        if st[i, 4] >= 400 and (rim & (lab == i)).any():
            out |= lab == i
    if out.sum() == fg.sum():
        return fg
    return (cv2.morphologyEx(out.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)) > 0) & see | fg
