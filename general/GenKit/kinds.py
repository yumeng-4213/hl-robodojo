"""Which things on the table are of a kind? Told by size and shape first: two cars may be of different colours, but a ring is never a pen. The very same colours are a hint too."""
import itertools

import cv2
import numpy as np

from . import kin

TABLE, MM = .765, .001


def _ground(P):
    return kin.unproject(np.asarray(P, float), TABLE + .008)[:, :2]


def cut_out(rgb, mask):
    """One thing seen from straight above, 1 mm per pixel: (what is thing, linear colours relative to the table around it, corner). Taken anew from the colours right around it: shadows go, thin bright parts come back."""
    y, x = np.nonzero(mask)
    P = _ground(np.c_[x, y])
    c = (P.min(0) + P.max(0)) / 2
    half = float(np.ptp(P, 0).max() / 2 + .035)
    n = int(round(2 * half / MM))
    X, Y = np.meshgrid(c[0] - half + (np.arange(n) + .5) * MM, c[1] + half - (np.arange(n) + .5) * MM)
    u = kin.project(np.stack([X, Y, np.full_like(X, TABLE + .008)], -1).reshape(-1, 3)).reshape(n, n, 2).astype(np.float32)
    q = cv2.remap(mask.astype(np.uint8) * 255, u[..., 0], u[..., 1], cv2.INTER_LINEAR) > 127
    f = (cv2.remap(rgb, u[..., 0], u[..., 1], cv2.INTER_LINEAR).astype(np.float32) / 255) ** 2.2 + .002
    far = cv2.dilate(q.astype(np.uint8), np.ones((25, 25), np.uint8)) == 0
    g = np.median(f[far], 0) if far.sum() > 200 else np.median(f[~q], 0)
    r = f / g
    b = r @ np.float32([.3, .5, .2])
    tint = np.abs(np.log(r / b[..., None])).max(2)
    ink = ((tint > .38) & (b > .06) | (b > 2.1) | (b < .22)).astype(np.uint8)
    shade = (b > .07) & (b < .75) & (r[..., 0] > .97 * b) & (r[..., 1] > .40 * r[..., 0]) & (r[..., 2] < 1.03 * b)                    # darker and only redder than the table: its shadow
    ink = cv2.morphologyEx(ink & ~shade, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    k, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    near = cv2.dilate(q.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    out = np.zeros((n, n), bool)
    for i in range(1, k):
        m = lab == i
        if st[i, 4] >= 25 and (m & near).sum() > .25 * st[i, 4] or (m & q).sum() > 60:
            out |= m
    out[:2], out[-2:], out[:, :2], out[:, -2:] = False, False, False, False
    k, lab, st, _ = cv2.connectedComponentsWithStats(out.astype(np.uint8), connectivity=8)
    for i in range(1, k):
        if st[i, 4] < .06 * st[1:, 4].max():
            out[lab == i] = False
    out &= cv2.dilate(q.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0             # not its neighbour
    k, lab, st, _ = cv2.connectedComponentsWithStats((~out).astype(np.uint8), connectivity=4)
    for i in range(1, k):                                     # a mark on it is no hole
        x0, y0, w, h, a = st[i]
        if x0 > 0 and y0 > 0 and x0 + w < n and y0 + h < n and a < .10 * out.sum():
            out[lab == i] = True
    out = out if out.sum() > 40 else q
    cut_out.at = np.c_[X[out], Y[out]]
    cut_out.true = np.clip(f, 0, 1)
    return out, r


def features(rgb, mask):
    """Measures of one thing: length, width, how much of its hull is air, how much of its box the hull fills, its colours."""
    ink, r = cut_out(rgb, mask)
    n = ink.shape[0]
    y, x = np.nonzero(ink)
    o = cv2.convexHull(np.int32(np.c_[x, y]))
    full = np.zeros((n, n), np.uint8)
    cv2.fillConvexPoly(full, o, 1)
    hull = float(full.sum())
    (_, (a, b), _) = cv2.minAreaRect(o)
    a, b = max(a, b) + 1, min(a, b) + 1
    gap = cv2.morphologyEx(((full > 0) & ~ink).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).sum()
    b_ = r @ np.float32([.3, .5, .2])
    bare = (np.abs(np.log(r / b_[..., None])).max(2) < .30) & (b_ > .10) & (b_ < 1.8)            # looks like the table, perhaps in the shade
    far = cv2.distanceTransform(cv2.copyMakeBorder(full, 1, 1, 1, 1, cv2.BORDER_CONSTANT), cv2.DIST_L2, 5)[1:-1, 1:-1]
    deep = far > .55 * far.max()
    hole = cv2.morphologyEx((bare & (full > 0)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    ring = float(hole[deep].mean()) if min(a, b) > .45 * max(a, b) else 0.
    c = r[ink]
    s = c.sum(1)
    h, _ = np.histogramdd(np.c_[c[:, 0] / s, c[:, 2] / s, np.log(s)], bins=(8, 8, 4), range=((.0, .6), (.1, .9), (-3.5, 4.)))
    h = cv2.GaussianBlur(h.reshape(8, 8, 4).astype(np.float32), (3, 3), .7)
    lab = cv2.cvtColor(cut_out.true[ink].reshape(-1, 1, 3).astype(np.float32), cv2.COLOR_LRGB2LAB).reshape(-1, 3)
    vivid = float((np.hypot(lab[:, 1], lab[:, 2]) > 28).mean())
    dark = float((lab[:, 0] < 32).mean())
    p, _ = np.histogramdd(lab, bins=(10, 16, 16), range=((0., 100.), (-64., 64.), (-64., 64.)))
    from scipy.ndimage import gaussian_filter
    p = gaussian_filter(p.astype(np.float32), 1.)
    return dict(paint=np.sqrt(p / max(p.sum(), 1e-6)), ring=ring, vivid=vivid, dark=dark, long=a * MM, wide=b * MM, air=float(gap) / hull, box=hull / (a * b), hist=h / max(h.sum(), 1e-6))


def whole_ones(masks, xy):
    """Outlines of the table's things, pieces of one thing joined (the two halves of a ring), specks left out. masks: outlines; returns lists of numbers."""
    pts = []
    for m in masks:
        y, x = np.nonzero(m)
        pts.append(kin.unproject(np.c_[x, y].astype(float), TABLE + .008)[:, :2][::max(len(x) // 300, 1)])
    size = lambda P: max(cv2.minAreaRect(np.float32(P * 1000))[1]) / 1000
    thin = lambda P: min(cv2.minAreaRect(np.float32(P * 1000))[1]) / 1000
    G = [[i] for i in range(len(masks))]
    while True:
        best = None
        for i, j in itertools.combinations(range(len(G)), 2):
            A, B = (np.concatenate([pts[k] for k in G[q]]) for q in (i, j))
            if min(thin(A), thin(B)) > .035 or size(np.r_[A, B]) > .10:
                continue
            gap = np.linalg.norm(A[:, None] - B[None], axis=2).min()
            if gap < .012 and (best is None or gap < best[0]):
                best = gap, i, j
        if best is None:
            break
        G[best[1]] += G.pop(best[2])
    return [g for g in G if size(np.concatenate([pts[k] for k in g])) > .032]


def unjoin(masks):
    """Two things that only touch, taken apart at the narrow place between them."""
    out = []
    for m in masks:
        c, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(c, key=cv2.contourArea)
        full = cv2.contourArea(cv2.convexHull(c))
        best = None
        if cv2.contourArea(c) < .86 * full and full > 500:
            q, D = m.astype(np.uint8), cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
            for r in range(2, 14):                              # how much has to be taken off all around until it falls in two
                z, lab, st, _ = cv2.connectedComponentsWithStats((D > r).astype(np.uint8))
                big = [i for i in range(1, z) if st[i, 4] > 25]
                if len(big) < 2:
                    continue
                far = [cv2.distanceTransform((lab != i).astype(np.uint8), cv2.DIST_L2, 5) for i in big]
                own = np.argmin(far, 0)
                P = [m & (own == i) for i in range(len(big))]
                P = sorted(P, key=lambda p: -p.sum())
                fill = [p.sum() / max(cv2.contourArea(cv2.convexHull(np.argwhere(p)[:, ::-1].astype(np.int32))), 1) for p in P]
                if len(P) == 2 and P[1].sum() > .18 * m.sum() and min(fill) > .80 and r < .5 * min(D[p].max() for p in P):
                    best = P
                break
        out += best or [m]
    return out


def open_box(m):
    """An open box with straight sides from its outline alone: (x0, x1, front, back, height) of its rim, or None if it is no such box.
    The lower edge of the outline stands on the table, the outline is widest where the front of the rim is, and its upper edge is the back of the rim."""
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
    r = np.flatnonzero(m.any(1))
    if len(r) < 25:
        return None
    x0, x1 = np.array([np.flatnonzero(m[i])[[0, -1]] for i in r], float).T
    w = np.convolve(np.pad(x1 - x0, 2, mode="edge"), np.ones(5) / 5, "valid")
    a, c = int(.04 * len(r)) + 2, int(np.flatnonzero(w >= w.max() - 1.5).mean())
    if w[a] < .7 * w.max() or not .45 * len(r) < c < .97 * len(r):               # round, or its rim does not show
        return None
    at = lambda x, y, h: kin.unproject(np.array([[x, y]], float), TABLE + h)[0, :2]
    b = -max(3, int(.05 * len(r)))
    f0, f1 = at(x0[b], r[-1], 0.), at(x1[b], r[-1], 0.)
    H = np.arange(.02, .25, .001)
    def off(q):                                                      # the walls lean outwards, to the front as much as to the sides
        g0, g1 = at(x0[c], r[c], q), at(x1[c], r[c], q)
        return abs(g0[1] - f0[1] + max((g1[0] - g0[0]) - (f1[0] - f0[0]), 0.) / 2)
    h = float(H[np.argmin([off(q) for q in H])])
    A, B, F0, F1 = at(x0[a], r[0], h), at(x1[a], r[0], h), at(x0[c], r[c], h), at(x1[c], r[c], h)
    return float((A[0] + F0[0]) / 2), float((B[0] + F1[0]) / 2), float((F0[1] + F1[1]) / 2), float((A[1] + B[1]) / 2), h


def table_things(rgb, masks):
    """[(numbers of the outlines that make up one thing, its measures)]"""
    out = []
    for g in whole_ones(masks, None):
        f = features(rgb, np.any([masks[i] for i in g], 0))
        f["at"] = {tuple(p) for p in np.round(cut_out.at / .003).astype(int)}
        for o in out:                                          # two outlines of the very same thing
            if len(f["at"] & o[1]["at"]) > .5 * min(len(f["at"]), len(o[1]["at"])):
                o[0].extend(g)
                if len(f["at"]) > len(o[1]["at"]):
                    o[1].update(f)
                break
        else:
            out.append((g, f))
    return out


W = dict(ring=3., slim=3., vivid=2.5, dark=2., round=.07, alone=2., hue=2.5)
SORT = {**W, "ring": 4.5, "alone": 3., "hue": 1.7}                      # loose things of several kinds: one thing alone is rarer, colours say less


def apart(a, b, W=W):
    """How unlike two things are: shape counts fully, other colours only so much."""
    d = [np.log(a["long"] / b["long"]) / .30, np.log(a["wide"] / b["wide"]) / .35, (np.log(a["long"] / a["wide"]) - np.log(b["long"] / b["wide"])) / .35,
         (np.sqrt(a["air"]) - np.sqrt(b["air"])) / .16, (a["box"] - b["box"]) / W["round"], W["vivid"] * (a["vivid"] - b["vivid"]), W["dark"] * (a["dark"] - b["dark"])]
    same = float(np.minimum(a["hist"], b["hist"]).sum())                    # 1: exactly the same colours
    d += [W["ring"] * (min(a["ring"] / .35, 1) - min(b["ring"] / .35, 1))]
    slim = [min(max(np.log(q["long"] / q["wide"]) - 1.1, 0) / .5, 1) for q in (a, b)]                                     # 1: a pen, a stick
    d += [W["slim"] * (slim[0] - slim[1])]
    return float(np.sqrt(np.sum(np.square(np.clip(d, -3, 3)))) * (1 - .5 * same) + W["hue"] * (1 - same))


def unalike(a, b):
    """How unlike two things are when they may be the very same model: size, and above all colours."""
    return float(abs(np.log(a["long"] / b["long"])) + .5 * abs(np.log(a["wide"] / b["wide"])) + abs(a["air"] - b["air"]) + 2 * (1 - (a["paint"] * b["paint"]).sum()))


def _relative(rgb, masks, see):
    """Every pixel's linear colour relative to the table there, as it would be without the things on it."""
    f = (cv2.GaussianBlur(rgb, (3, 3), 0).astype(np.float32) / 255) ** 2.2 + .002
    free = np.float32(see & (cv2.dilate(np.any(masks, 0).astype(np.uint8), np.ones((9, 9), np.uint8)) == 0))
    w = cv2.GaussianBlur(free, (0, 0), 22) + 1e-4
    g = np.dstack([cv2.GaussianBlur(f[..., i] * free, (0, 0), 22) / w for i in range(3)])
    return f / np.maximum(g, .002)


def tidy(rgb, masks, see):
    """Outlines without the shadows in them; things that were joined only by a shadow come apart."""
    if not masks:
        return masks
    r = _relative(rgb, masks, see)
    b = r @ np.float32([.3, .5, .2])
    shade = (b > .10) & (b < .72) & (r[..., 0] > .98 * b) & (r[..., 2] < 1.02 * b)
    out = []
    for m in masks:
        q = cv2.morphologyEx((m & ~shade).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        q = cv2.morphologyEx(q, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        z, lab, st, _ = cv2.connectedComponentsWithStats(q, connectivity=4)
        big = st[1:, 4].max(initial=0)
        parts = [i for i in range(1, z) if st[i, 4] > max(70, .06 * big)]
        if not parts or st[parts, 4].sum() < .35 * m.sum():             # all of it is dim and reddish: wood, not a shadow
            out.append(m)
            continue
        for i in parts:
            k = (lab == i).astype(np.uint8)
            c, _ = cv2.findContours(k, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            f = np.zeros_like(k)
            cv2.drawContours(f, c, -1, 1, -1)
            out.append((f > 0) & (m | (k > 0)))
    return out


def containers(rgb, masks, see, big, n=None):
    """A blob of boxes standing side by side, taken apart by colour. big: numbers of the outlines to look at; n: how many boxes there should be.

    Returns (outlines of the boxes, from left to right; outlines of other things that only touched them)."""
    r = _relative(rgb, masks, see)
    b = r @ np.float32([.3, .5, .2])
    tint = np.abs(np.log(r / b[..., None])).max(2)
    shade = (b > .07) & (b < .75) & (r[..., 0] > .97 * b) & (r[..., 2] < 1.03 * b)
    f = (cv2.GaussianBlur(rgb, (3, 3), 0).astype(np.float32) / 255) ** 2.2 + .003
    c = f[..., :2] / f.sum(2, keepdims=True)
    boxes, rest = [], []
    for i in big:
        m = masks[i]
        ink = m & ((tint > .38) | (b > 2.1) | (b < .12)) & ~shade
        left, found = ink.copy(), []
        for _ in range(8):
            if left.sum() < .04 * m.sum():
                break
            h, ex, ey = np.histogram2d(c[left][:, 0], c[left][:, 1], bins=12, range=((0, 1), (0, 1)))
            j, k = np.unravel_index(h.argmax(), h.shape)
            near = (np.abs(c[..., 0] - ex[j] - .042) < .11) & (np.abs(c[..., 1] - ey[k] - .042) < .11)
            q = cv2.morphologyEx((near & left).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            z, lab, st, _ = cv2.connectedComponentsWithStats(q, connectivity=4)
            left &= ~near
            for a in range(1, z):
                if st[a, 4] > .04 * m.sum():
                    y, x = np.nonzero(lab == a)
                    o = cv2.convexHull(np.int32(np.c_[x, y]))
                    full = np.zeros(m.shape, np.uint8)
                    cv2.fillConvexPoly(full, o, 1)
                    P = _ground(o[:, 0])
                    (_, (l, w), _) = cv2.minAreaRect(np.float32(P * 1000))
                    if min(l, w) > 110 and st[a, 4] > .35 * full.sum():
                        found.append((full > 0, max(l, w), o))
        keep = []
        for q in sorted(found, key=lambda q: -q[0].sum()):              # a print or an inside is part of its box
            if all((q[0] & k[0]).sum() < .4 * q[0].sum() for k in keep):
                keep.append(q)
        if n and len(big) == 1 and len(keep) == 1 and n > 1 and keep[0][1] > 170 * n:         # boxes of one colour: as many equal parts
            y, x = np.nonzero(keep[0][0])
            k = np.clip(((x - x.min()) * n / (np.ptp(x) + 1)).astype(int), 0, n - 1)
            parts = []
            for a in range(n):
                q = np.zeros(m.shape, bool)
                q[y[k == a], x[k == a]] = True
                parts.append((q, 0, None))
            keep = parts
        boxes += [q[0] for q in keep]
        out = ink.copy()
        for q in keep:
            out &= cv2.dilate(q[0].astype(np.uint8), np.ones((7, 7), np.uint8)) == 0
        out = cv2.morphologyEx(out.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        z, lab, st, _ = cv2.connectedComponentsWithStats(out, connectivity=8)
        rest += [lab == a for a in range(1, z) if st[a, 4] > 90]
    return sorted(boxes, key=lambda q: np.nonzero(q)[1].mean()), rest


def split(n, k):
    """All ways to share n things out into k groups that are not empty."""
    def go(i, g):
        if n - i < k - len(g):
            return
        if i == n:
            yield [list(q) for q in g]
            return
        for q in g:
            q.append(i)
            yield from go(i + 1, g)
            q.pop()
        if len(g) < k:
            g.append([i])
            yield from go(i + 1, g)
            g.pop()
    yield from go(0, [])


def groups(F, k, W=W):
    """The best sharing-out of things into k kinds: like with like; a kind of one thing only is unusual."""
    n = len(F)
    D = np.array([[apart(a, b, W) for b in F] for a in F])
    alone = np.sort(D[np.triu_indices(n, 1)])[:max(n // 2, 1)].mean() * W["alone"] + 1. if n > 1 else 0.
    if n > 10 or k >= n:                                      # too many ways: join the closest ones step by step
        g = [[i] for i in range(n)]
        while len(g) > k:
            i, j = min(itertools.combinations(range(len(g)), 2), key=lambda p: D[np.ix_(g[p[0]], g[p[1]])].mean())
            g[i] += g.pop(j)
        return g, D
    cost = lambda g: sum(alone if len(q) == 1 else D[np.ix_(q, q)].sum() / (len(q) - 1) for q in g)
    return min(split(n, k), key=cost), D


N = dict(glare=44., wood=2.5, grown=4., bright=1.5, alike=.08, high=.012, power=1., vague=1.25, edge=1.5, round=.03, full=.5)


def _woody(f):
    """The share of a thing that has the colour of wood: orange-brown, neither gray nor glaring."""
    p = np.square(f["paint"])
    a, b = np.meshgrid(np.arange(-60, 64, 8.), np.arange(-60, 64, 8.), indexing="ij")
    turn, full = np.degrees(np.arctan2(b, a)), np.hypot(a, b)
    return float((p * ((turn > 35) & (turn < 88) & (full > 9) & (full < N["glare"]))[None]).sum() / max(p.sum(), 1e-9))


def misfit(f, word, usual=None):
    """How badly the measures of a thing suit a name (noun phrase): what everybody knows about such things, not how a particular one looks. usual: its usual size."""
    from .lexicon import BOXY, GROWN, RINGS, VAGUE
    W_ = {str(w) for w in (word.noun, *word.words)} | {"".join([*word.words[-1:], str(word.noun)])}
    d = []
    hole = min(f["ring"] / .35, 1)
    if W_ & RINGS:                                                  # its hole may not show from where the camera stands; but it is small, low and not brightly coloured all over
        d += [N["edge"] * (1 - hole), max(np.log(f["long"] / .075), 0) / .2, 1.5 * max(f["vivid"] - .2, 0), max((f.get("high") or 0) - .03, 0) / N["high"]]
    else:
        d.append(3. * hole)
    if usual is not None and not W_ & RINGS:                       # (a ring stands, lies or leans: its outline says little)
        l, w = sorted(usual, reverse=True)[:2]
        k = N["vague"] if str(word.noun) in VAGUE else .5          # (a toy can have any size)
        d += [np.log(f["long"] / l) / k, np.log(f["wide"] / w) / k]
    if usual is not None and f.get("high") is not None and not W_ & RINGS:      # how high it is, lying on a side
        d.append((max(.4 * min(usual) - f["high"], 0) + max(f["high"] - 1.3 * min(usual) - .005, 0)) / N["high"])
    if W_ & BOXY:
        d.append(max(.95 - f["box"], 0) / .045)
    elif usual is not None or word.color == "brown":
        d.append(max(f["box"] - .91, 0) / .025)
    grown = bool(W_ & GROWN)
    d.append(max(f["box"] - .85, 0) / N["round"] if grown else 0.)
    d.append(N["grown"] * (1 - f["vivid"]) if grown else 0.)
    d.append(1.2 * min(f["long"] / f["wide"] - 1., 1.) if grown and usual is not None and max(usual) < 1.5 * min(usual) else 0.)
    if word.color == "brown":
        d.append(N["wood"] * (1 - min(_woody(f) / N["full"], 1)))
    elif not grown and not W_ & RINGS:                              # one bright colour all over is a fruit rather than anything else
        d.append(N["bright"] * max(f["vivid"] - .93, 0) / .07 * float(f["dark"] < .2))
    return float(np.sqrt(np.sum(np.square(np.clip(d, -3, 3)))))


def by_name(F, names, usual=None, all_used=True):
    """Which name each thing gets: it has to suit the name and to look like the others of that name; every name is used."""
    n, k = len(F), len(names)
    M = np.array([[misfit(f, w, u) for w, u in zip(names, usual or [None] * k)] for f in F]) ** N["power"]
    D = np.array([[apart(a, b, SORT) for b in F] for a in F])
    def cost(g):
        g = np.asarray(g)
        c = M[np.arange(n), g].sum()
        for j in range(k):
            q = np.nonzero(g == j)[0]
            c += N["alike"] * D[np.ix_(q, q)].sum() / (len(q) - 1) if len(q) > 1 else 1. if len(q) else 6. * all_used
        return c
    if k ** n <= 20000:
        return list(min(itertools.product(range(k), repeat=n), key=cost))
    g, best = list(M.argmin(1)), None                                # too many ways: change one after the other as long as it helps
    while best is None or cost(g) < best - 1e-9:
        best = cost(g)
        g = min((g[:i] + [j] + g[i + 1:] for i in range(n) for j in range(k)), key=cost)
    return g
