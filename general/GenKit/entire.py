"""Things that were cut out only in part: what has nearly the colour of the table is completed from its pieces, and what leans on something big in the picture is taken off it."""
import cv2
import numpy as np

disc = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * n + 1, 2 * n + 1))


def hull(m):
    y, x = np.nonzero(m)
    C = cv2.convexHull(np.int32(np.c_[x, y]))
    return cv2.fillConvexPoly(np.zeros(m.shape, np.uint8), C, 1) > 0


def weak(m):
    """No more than an outline, or a sliver."""
    n = int(m.sum())
    return n < 500 or hull(m).sum() > 2.6 * n


def grow(seed, rgb, see, others):
    """The whole thing that the pieces in seed belong to: all that is more like them than like the ground around."""
    m = seed.astype(np.uint8)
    y, x = np.nonzero(cv2.dilate(m, disc(56)))
    s = np.s_[y.min():y.max() + 1, x.min():x.max() + 1]
    G = np.full(m.shape, cv2.GC_BGD, np.uint8)
    G[cv2.dilate(m, disc(40)) > 0] = cv2.GC_PR_BGD
    G[cv2.dilate(hull(m).astype(np.uint8), disc(10)) > 0] = cv2.GC_PR_FGD
    G[~see | others] = cv2.GC_BGD
    G[seed] = cv2.GC_FGD
    g = G[s].copy()
    if (g == cv2.GC_PR_FGD).sum() < 30 or (g == cv2.GC_BGD).sum() < 30:
        return None
    cv2.setRNGSeed(0)
    cv2.grabCut(cv2.medianBlur(rgb, 3)[s].copy(), g, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
    M = np.zeros_like(m)
    M[s] = (g == cv2.GC_FGD) | (g == cv2.GC_PR_FGD)
    n, L = cv2.connectedComponents(cv2.morphologyEx(M, cv2.MORPH_OPEN, disc(2)))
    if n < 2:
        return None
    M = L == max(range(1, n), key=lambda k: ((L == k) & seed).sum())
    return M if (M & seed).sum() > .4 * seed.sum() else None


def shade(m, rgb, free):
    """The ground around, only darker."""
    ring = (cv2.dilate(m.astype(np.uint8), disc(20)) > 0) & (cv2.dilate(m.astype(np.uint8), disc(6)) == 0) & free
    if ring.sum() < 40:
        return False
    k = np.median(rgb[m].astype(float), 0) / np.maximum(np.median(rgb[ring].astype(float), 0), 8)
    return .35 < k.mean() < .95 and k[0] < .97 and k[0] >= k[1] - .03 and k[1] >= k[2] - .03 and np.ptp(k) < .36          # the light from around, that a shadow keeps, is a little bluer or redder


def complete(T, rgb, see):
    """The masks of weak pieces (things in T) made whole; pieces of the same thing go into the first of them, the others are left empty."""
    W = [t for t in T if weak(t.mask)]
    free = see & ~np.any([t.mask for t in T], 0) if T else see
    for o in W:
        if o.mask.any() and shade(o.mask, rgb, free):
            near = cv2.dilate(o.mask.astype(np.uint8), disc(24)) > 0
            if any((t.mask & near).any() for t in T if t is not o):
                o.mask = np.zeros_like(o.mask)
    W = [t for t in W if t.mask.any()]
    done, out = set(), []
    for t in W:
        if id(t) in done:
            continue
        group, m = [t], t.mask.copy()
        for _ in range(3):
            near = cv2.dilate(m.astype(np.uint8), disc(9)) > 0
            for o in W:
                if id(o) not in done and all(o is not q for q in group) and (o.mask & near).any():
                    y, x = np.nonzero(m | o.mask)
                    if max(np.ptp(x), np.ptp(y)) < 120:
                        group.append(o)
                        m |= o.mask
        others = np.any([o.mask for o in T if all(o is not q for q in group)], 0) if len(T) > len(group) else np.zeros_like(m)
        M = grow(m, rgb, see, others)
        done |= {id(q) for q in group}
        if M is None or M.sum() < 1.15 * m.sum():
            continue
        t.mask = M
        for q in group[1:]:
            q.mask = np.zeros_like(M)
        out.append(t)
    for t in out:                                                # its shadow, or a rest of it
        near = cv2.dilate(t.mask.astype(np.uint8), disc(6)) > 0
        for o in W:
            if all(o is not q for q in out) and o.mask.any() and (o.mask & near).sum() > .12 * o.mask.sum() and hull(o.mask).sum() < .8 * t.mask.sum():
                o.mask = np.zeros_like(o.mask)
    return out


def beside(mask, solid, least=150):
    """The parts of a mask that stick out of the outline of the big thing it was taken for."""
    rest = mask & ~(cv2.dilate(solid.astype(np.uint8), disc(5)) > 0)
    n, L, S, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(rest.astype(np.uint8), cv2.MORPH_OPEN, disc(3)))
    return [L == k for k in range(1, n) if S[k, cv2.CC_STAT_AREA] > least]
