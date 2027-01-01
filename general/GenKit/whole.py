"""Whole things on the table, whatever is printed on them: everything that does not look like the bare table, joined to closed outlines."""
import cv2
import numpy as np

from . import kin

TABLE = .765


def feats(rgb):
    """Colour that does not change with the light (two log ratios) and brightness."""
    a = cv2.GaussianBlur(np.asarray(rgb, np.float32), (3, 3), 0) + 6
    l = np.log(a)
    return np.dstack([l[..., 0] - l[..., 1], l[..., 1] - l[..., 2], l.mean(2)])


def table_area(shape, x=.54, y=(-.335, .40)):
    """Picture region of the table top, as far as the hands can reach."""
    P = np.array([[-x, y[0], TABLE], [x, y[0], TABLE], [x, y[1], TABLE], [-x, y[1], TABLE]])
    uv = kin.HEAD.project(P)[0] if isinstance(kin.HEAD.project(P), tuple) else kin.HEAD.project(P)
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillConvexPoly(m, np.round(np.asarray(uv)[:, :2]).astype(np.int32), 1)
    return m > 0


def unlike(rgb, area, see):
    """How unlike the bare table (what is seen in `area`) every pixel looks (1 = just noticeable)."""
    f = feats(rgb)
    ok = area & see
    lab = f[ok]
    if len(lab) < 500:
        return np.zeros(rgb.shape[:2], np.float32)
    cv2.setRNGSeed(1)
    s = lab[np.random.RandomState(0).choice(len(lab), min(len(lab), 6000), False)].astype(np.float32)
    _, k, c = cv2.kmeans((s * [1, 1, .5]).astype(np.float32), 6, None, (3, 30, 1e-3), 3, cv2.KMEANS_PP_CENTERS)
    n = np.bincount(k.ravel(), minlength=6)
    # the table is the look that is spread over the whole area: count in how many of the tiles each look appears
    yy, xx = np.nonzero(ok)
    d = ((lab[:, None] * [1, 1, .5] - c[None]) ** 2).sum(2).argmin(1)
    tile = (yy // 24) * 100 + xx // 24
    spread = np.array([len(np.unique(tile[d == i])) for i in range(6)]) / len(np.unique(tile))
    main = [i for i in range(6) if spread[i] > .55 * spread.max() and n[i] > .04 * n.sum()]
    # shades that shade into each other are one family; white boxes all over the place are still not the table
    fam = np.arange(6)
    for i in range(6):
        for j in range(i):
            if np.linalg.norm(c[i] - c[j]) < .30:
                fam[fam == fam[i]] = fam[j]
    wide = {q: len(np.unique(tile[np.isin(d, np.nonzero(fam == q)[0])])) for q in set(fam)}
    main = [i for i in main if wide[fam[i]] > .55 * max(wide.values())]
    # the light falls off towards the edges: a smooth surface through the brightness (and colour) of what looks like table
    H, W = rgb.shape[:2]
    X, Y = np.meshgrid(np.linspace(-1, 1, W), np.linspace(-1, 1, H))
    B = np.stack([np.ones_like(X), X, Y, X * X, X * Y, Y * Y], -1)
    q = np.isin(d, main)
    Bq, Lq = B[ok][q], lab[q]
    pick = np.random.RandomState(1).choice(len(Bq), min(len(Bq), 20000), False)
    Bq, Lq = Bq[pick], Lq[pick]
    w = np.ones(len(Bq))
    for _ in range(6):
        co = np.linalg.lstsq(Bq * w[:, None], Lq * w[:, None], rcond=None)[0]
        res = np.abs(Lq - Bq @ co)
        w = 1 / (1 + (res / np.maximum(1.5 * np.median(res, 0), 1e-3)).max(1) ** 2)
    f = f - B @ co + Bq.mean(0) @ co
    lab = f[ok]
    out = np.full(rgb.shape[:2], 9., np.float32)
    for i in main:
        g = lab[d == i]
        m, sd = np.median(g, 0), np.maximum(1.5 * np.median(np.abs(g - np.median(g, 0)), 0), [.035, .035, .10])
        e = (f - m) / sd
        dark = np.where(e[..., 2] < 0, .28, 1.) * e[..., 2]                  # a shadow makes it darker, but does not change its colour
        out = np.minimum(out, np.sqrt(e[..., 0] ** 2 + e[..., 1] ** 2 + dark ** 2) / 3.2)
    return out


def shaded(rgb, bare):
    """Where the picture shows the table itself in a shadow: every colour darker by about the same factor. bare: pixels of free table."""
    a = (cv2.GaussianBlur(rgb, (0, 0), 1.2).astype(np.float32) / 255) ** 2.2 + .002
    H, W = bare.shape
    X, Y = np.meshgrid(np.linspace(-1, 1, W), np.linspace(-1, 1, H))
    B = np.stack([np.ones_like(X), X, Y, X * X, X * Y, Y * Y], -1).astype(np.float32)
    i = np.flatnonzero(bare.ravel())
    if len(i) < 500:
        return np.zeros_like(bare)
    i = i[np.random.RandomState(1).choice(len(i), min(len(i), 15000), False)]
    L = np.log(a).reshape(-1, 3)
    co, *_ = np.linalg.lstsq(B.reshape(-1, 6)[i], L[i], rcond=None)
    d = L.reshape(H, W, 3) - B @ co
    noise = np.std((d - d.mean(2, keepdims=True))[bare], 0).max()
    k = d.mean(2)
    return (k < -.12) & (k > -2.2) & (np.abs(d - k[..., None]).max(2) < max(3 * noise, .10) + .13 * -k)


def across_edge(u, q, rim, border, wide):
    """Is this a large thing of clear shape that stands across the edge of the table? Light and floor fade out or follow the edge; a thing ends sharply all around."""
    if not .03 * wide.sum() < q.sum() < .3 * wide.sum() or (rim & border).sum() > .45 * rim.sum():
        return False
    if q.sum() < .85 * cv2.contourArea(cv2.convexHull(np.argwhere(q)[:, ::-1].astype(np.int32))):
        return False
    across_edge.sharp = crisp(u, q, rim, border, wide)
    return across_edge.sharp > .55


def compact(q):
    """The share of an outline that its largest inner circle fills: most of a pan with its handle, little of several things in a patch of light."""
    return float(np.pi * cv2.distanceTransform(np.pad(q, 1).astype(np.uint8), cv2.DIST_L2, 5).max() ** 2 / max(q.sum(), 1))


def crisp(u, q, rim, border, wide):
    """The share of an outline (away from the edge of the table) at which it ends sharply."""
    k, v = np.ones((5, 5), np.uint8), np.minimum(u, 9).astype(np.float32)
    n = np.maximum(cv2.boxFilter(q.astype(np.float32), -1, (9, 9), normalize=False), 1)
    inside = cv2.boxFilter(v * q, -1, (9, 9), normalize=False) / n
    out = wide & ~(cv2.dilate(q.astype(np.uint8), k) > 0)
    m = cv2.boxFilter(out.astype(np.float32), -1, (13, 13), normalize=False)
    beyond = cv2.boxFilter(v * out, -1, (13, 13), normalize=False) / np.maximum(m, 1)
    e = rim & ~(cv2.dilate(border.astype(np.uint8), k) > 0) & (m > 8)
    return float((inside - beyond > .9)[e].mean()) if e.sum() > 40 else 0.


def masks(rgb, see, area=None, small=60, thin=False):
    """Outlines of whole things. thin: also bands and rings that hardly differ from the table in colour (where the table has a pattern, bits of that come too); "shade": and small things in the shade of large ones."""
    area = table_area(rgb.shape) if area is None else area
    raw = unlike(rgb, area, see)
    u = cv2.medianBlur(np.minimum(raw, 9).astype(np.float32), 5)
    wide = table_area(rgb.shape, .58, (-.36, .50))
    border = wide & ~(cv2.erode(wide.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
    out, todo = [], [(see & wide, .9)]
    while todo:
        where, level = todo.pop()
        strong, weak = (u > 1.4 * level) & where, (u > level) & where
        m = cv2.morphologyEx(weak.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab = cv2.connectedComponents(m)
        keep = np.zeros(n, bool)
        keep[np.unique(lab[strong])] = True
        keep[0] = False
        m = cv2.morphologyEx(keep[lab].astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(m)
        for i in range(1, n):
            if st[i, 4] < small:
                continue
            q = lab == i
            rim = q & ~(cv2.erode(q.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
            ragged = q.sum() > .08 * wide.sum() and q.sum() < .75 * cv2.contourArea(cv2.convexHull(np.argwhere(q)[:, ::-1].astype(np.int32)))              # a patch of light with something in it
            if (rim & border).sum() > .22 * rim.sum() or q.sum() > .3 * wide.sum() or ragged:        # it hangs on to the edge of the table: light or floor, but something may stand in it
                pan = ragged and q.sum() < .2 * wide.sum() and (rim & border).sum() < .1 * rim.sum() and crisp(raw, q, rim, border, wide) > .75 and compact(q) > .43          # a large thing with a handle, not light
                if not pan and (ragged or not across_edge(raw, q, rim, border, wide)):
                    if level < 4:
                        todo.append((q, level * 1.45))
                    continue
            c, _ = cv2.findContours(q.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            h = np.zeros(q.shape, np.uint8)
            cv2.drawContours(h, c, -1, 1, -1)
            q = h > 0
            if (q & area).sum() > .3 * q.sum():
                out.append(q)
    bare = see & area & (u < .6)
    dark, new = shaded(rgb, bare), []
    for q in out:                                         # take the shadows off
        p = cv2.morphologyEx((q & ~dark).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        p = cv2.morphologyEx(p, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(p)
        good = [i for i in range(1, n) if st[i, 4] >= max(small, .12 * q.sum()) or st[i, 4] >= 150 and np.median(u[lab == i]) > 1.6]          # next to a big thing a small one is still a thing
        if not good or sum(st[i, 4] for i in good) < .4 * q.sum():
            new.append(q)
            continue
        for i in good:
            c, _ = cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            h = np.zeros(q.shape, np.uint8)
            cv2.drawContours(h, c, -1, 1, -1)
            new += apart(u, h > 0) if h.sum() > 4000 else [h > 0]
    if not thin:
        return new
    s = stands_out(rgb, bare)
    return with_thin(s, in_shade(s, new, see & area, bare, dark, small) if thin == "shade" else new, see & area, small)


def in_shade(u, M, where, bare, dark, small):
    """Something small in the shade of something large belongs to its outline: take it out if the ground all around it goes on, without an edge, to the free table."""
    n, lab = cv2.connectedComponents(cv2.erode(((u < 1.) & where).astype(np.uint8), np.ones((3, 3), np.uint8)))
    table = np.isin(lab, [i for i in range(1, n) if (bare & (lab == i)).sum() > .1 * bare.sum()])
    k = cv2.morphologyEx(((u > 1.5) & where).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(k, connectivity=8)
    out, size = list(M), [int(m.sum()) for m in M]
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < small or not 14 <= max(w, h) <= 64:
            continue
        q = lab == i
        big = [j for j, m in enumerate(M) if size[j] > 6 * a and (m & q).any()]
        if not big or sum((m & q).sum() for j, m in enumerate(M) if j not in big) > .3 * a:
            continue
        c, _ = cv2.findContours(q.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        f = np.zeros(q.shape, np.uint8)
        cv2.drawContours(f, c, -1, 1, -1)
        ring = (cv2.dilate(f, np.ones((13, 13), np.uint8)) > 0) & ~(cv2.dilate(f, np.ones((7, 7), np.uint8)) > 0)
        p = cv2.morphologyEx((q & ~dark).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        if table[ring].mean() < .8 or (q & ~dark).sum() < max(small, .3 * a) or np.median(u[q]) < 2.:
            continue
        z, lb, s2, _ = cv2.connectedComponentsWithStats(p, connectivity=8)
        c, _ = cv2.findContours(np.isin(lb, [j for j in range(1, z) if s2[j, 4] > 12]).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        g = np.zeros(q.shape, np.uint8)
        cv2.drawContours(g, [cv2.convexHull(np.concatenate(c))], -1, 1, -1)
        if np.median(u[g > 0]) < 2.1:                               # the edge of a shadow, a glint: hardly differs from the table inside
            continue
        for j in big:
            out[j] = out[j] & ~(cv2.dilate(f, np.ones((5, 5), np.uint8)) > 0)
        out.append(g > 0)
    return out


def apart(u, q):
    """A large outline that holds together only by what hardly differs from the table (its shade, light it throws on the table): the things in it one by one."""
    for level in (1.8, 2.4, 3.2, 4.2):
        p = cv2.morphologyEx((q & (u > level)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(p)
        good, small = [], []
        for i in range(1, n):
            if st[i, 4] < 150:
                continue
            c, _ = cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            h = np.zeros(q.shape, np.uint8)
            cv2.drawContours(h, c, -1, 1, -1)
            c = max(c, key=cv2.contourArea)
            good.append(h > 0)
            small.append(cv2.contourArea(c) / max(cv2.contourArea(cv2.convexHull(c)), 1.))
        good_ = [g for g, f in zip(good, small) if f > .8]
        if len(good_) < 2 or len(good_) < len(good):
            continue
        k = max(range(len(good_)), key=lambda i: good_[i].sum())
        rest = np.any([g for i, g in enumerate(good_) if i != k], 0)
        if good_[k].sum() > .5 * q.sum() and sum(g.sum() for g in good_) > .7 * q.sum() and not (cv2.dilate(good_[k].astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool) & rest).any():
            free = q & (u > 1.6) & ~(cv2.dilate(np.any(good_, 0).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)          # what is too thin for the wide brush is a thing as well
            n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(free.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))
            return good_ + [lab == i for i in range(1, n) if st[i, 4] >= 150 and max(st[i, 2:4]) >= 20 and np.median(u[lab == i]) > 2.]
    return [q]


def striking(rgb, see, M, area=None):
    """For each outline, how clearly it differs from the table: 1 for a thing, less for a dark streak in the wood."""
    u = np.minimum(unlike(rgb, table_area(np.shape(rgb)) if area is None else area, see), 9)
    return [float(np.clip((np.percentile(u[m], 80) - .8) / 1.6, .3, 1.)) if m.any() else .2 for m in M]


def stands_out(rgb, bare, r=25):
    """How much each pixel differs from its near surroundings, against the grain of the free table (1 = as much as the grain ever does)."""
    a = cv2.GaussianBlur(np.asarray(rgb, np.uint8), (3, 3), 0)
    d = np.stack([np.log(a[..., i].astype(np.float32) + 12) - np.log(cv2.medianBlur(a[..., i], r).astype(np.float32) + 12) for i in range(3)], -1)
    k = d.mean(2)
    c = np.dstack([d[..., 0] - d[..., 1], d[..., 1] - d[..., 2], k])
    if bare.sum() < 500:
        return np.zeros(k.shape, np.float32)
    s = np.maximum(np.percentile(np.abs(c[bare]), 99, 0), [.05, .05, .12])
    return np.minimum(np.abs(c / s).max(2), 9).astype(np.float32)


def with_thin(u, M, where, small):
    """Thin things (a band, a ring) get lost when the picture is smoothed: find them by how clearly they differ, and put together what they connect."""
    k = ((u > 1.5) & where).astype(np.uint8)
    k = cv2.morphologyEx(k, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(k, connectivity=8)
    M = list(M)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < small or max(w, h) < 14 or max(w, h) > 64:
            continue
        q = lab == i
        on = [m for m in M if (m & q).any()]
        if sum((m & q).sum() for m in on) > .75 * a and len(on) < 2:             # known already
            continue
        if np.median(u[q]) < 2. or any(m.sum() > 2.5 * cv2.contourArea(cv2.convexHull(np.argwhere(q)[:, ::-1].astype(np.int32))) for m in on):
            continue
        p = q | np.any(on, 0) if on else q
        c, _ = cv2.findContours(p.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        f = np.zeros(p.shape, np.uint8)
        cv2.drawContours(f, c, -1, 1, -1)
        if len(c) > 1 and len(on) > 1:
            z, lb = cv2.connectedComponents(f)
            if z > 2:
                continue
        M = [m for m in M if not any(m is o for o in on)] + [f > 0]
    return M


def lab_of(rgb):
    return cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)


def largest(rgb, see, within=None):
    """Outline of the one large thing on the table; what the table looks like is learned from the rim of the picture region around it."""
    ring = table_area(rgb.shape) & ~table_area(rgb.shape, .40, (-.45, .12))
    u = cv2.medianBlur(np.minimum(unlike(rgb, ring, see), 9).astype(np.float32), 5)
    zone = see & table_area(rgb.shape, .58, (-.42, .45)) & (True if within is None else within)
    best = None
    for level in (2.2, 1.5, 1.1):
        m = ((u > level) & zone).astype(np.uint8)
        m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, lab, st, mid = cv2.connectedComponentsWithStats(m)
        inner = table_area(rgb.shape, .42, (-.42, .25))
        S = [(st[i, 4], i) for i in range(1, n) if inner[lab == i].mean() > .9]
        if not S:
            continue
        a, i = max(S)
        c, _ = cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        h = np.zeros(m.shape, np.uint8)
        cv2.drawContours(h, c, -1, 1, -1)
        if best is None or h.sum() > 1.4 * best.sum():
            best = h > 0
    if best is not None:                                      # table that is closed in all around is still table: from where it is quite clear as far as it reaches
        k = lambda level: cv2.morphologyEx(((u < level) & best).astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(k(1.0))
        sure = np.isin(lab, [i for i in range(1, n) if st[i, 4] > .02 * best.sum()])
        gap = np.isin(m := cv2.connectedComponents(k(1.6))[1], np.setdiff1d(np.unique(m[sure]), [0]))
        if 0 < gap.sum() < .4 * best.sum():                   # (more than that: the thing itself looks like the table)
            best &= ~(cv2.dilate(gap.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    return best


def beside(rgb, see, area=None):
    """Large plain things right next to the table: dark or bright patches that touch its left or right edge."""
    area = table_area(rgb.shape) if area is None else area
    H, W = rgb.shape[:2]
    f, out = feats(rgb), []
    for side in (-1, 1):
        x = np.arange(W)[None].repeat(H, 0)
        mid = np.nonzero(area)[1].mean()
        z = ~area & see & ((x < mid) if side < 0 else (x > mid))
        z[:int(.2 * H)] = False
        if z.sum() < 2000:
            continue
        b = f[..., 2][z]
        for lo, hi in ((-9, np.log(26.)), (np.log(150.), 9)):
            m = z & (f[..., 2] > lo) & (f[..., 2] < hi)
            m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
            n, lab, st, _ = cv2.connectedComponentsWithStats(m)
            level = area.sum(1) > .3 * area.sum(1).max()              # next to the table, not in front of its edge where the arms stand
            out += [lab == i for i in range(1, n) if st[i, 4] > 3500 and level[np.nonzero(lab == i)[0]].mean() > .5]
    return out


def grow(cores, m):
    """Give every pixel of the outline to the core it is nearest to."""
    D = np.stack([cv2.distanceTransform((~c).astype(np.uint8), cv2.DIST_L2, 5) for c in cores])
    k = D.argmin(0)
    return [m & (k == i) for i in range(len(cores))]


def by_neck(m, small=60):
    """The outline cut at its necks: every way to fall into parts as it is worn down from outside."""
    d, out, n0 = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5), [], 1
    for r in np.arange(1.5, d.max(), .5):
        n, lab, st, _ = cv2.connectedComponentsWithStats((d > r).astype(np.uint8))
        cores = [lab == i for i in range(1, n) if st[i, 4] >= 6 and r < .72 * d[lab == i].max()]        # a real neck, much narrower than what it joins
        if len(cores) > n0 or len(cores) > 1 and not out:
            P = grow(cores, m)
            if min(p.sum() for p in P) >= small:
                out.append(P)
                n0 = len(cores)
    return out


def by_colour(rgb, m, small=60):
    """The outline cut into patches of one colour each, for things of plain but different colours that touch."""
    f = cv2.cvtColor(np.float32(cv2.bilateralFilter(rgb, 7, 25, 5)) / 255, cv2.COLOR_RGB2LAB) * np.float32([.5, 1, 1])
    out, q = [], f[m]
    for k in (2, 3, 4):
        if len(q) < k * small:
            break
        cv2.setRNGSeed(1)
        _, lab, _ = cv2.kmeans(q, k, None, (3, 30, .5), 3, cv2.KMEANS_PP_CENTERS)
        full = np.full(m.shape, -1)
        full[m] = lab[:, 0]
        cores = []
        for i in range(k):
            c = cv2.morphologyEx((full == i).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            n, l2, st, _ = cv2.connectedComponentsWithStats(c)
            cores += [l2 == j for j in range(1, n) if st[j, 4] >= max(small, .12 * m.sum())]
        mid = [np.median(f[c], 0) for c in cores]
        if len(cores) > 1 and min(np.linalg.norm(a - b) for i, a in enumerate(mid) for b in mid[:i]) > 16:
            out.append(grow(cores, m))
    return out


def of_tint(tint, m, small=60):
    """The patches of one wanted colour in an outline, each cut from the rest. tint: where the picture has that colour."""
    c = cv2.morphologyEx((tint & m).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    c = cv2.morphologyEx(c, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)) & m.astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(c)
    out = []
    for i in range(1, n):
        if st[i, 4] >= small and m.sum() - st[i, 4] >= small:
            p = np.zeros_like(c)
            cv2.drawContours(p, cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, 1, -1)
            p = (p > 0) & m
            k, l2, s2, _ = cv2.connectedComponentsWithStats((m & ~p).astype(np.uint8))
            rest = [l2 == j for j in range(1, k) if s2[j, 4] >= small]
            if rest:
                out.append([p, *rest])
    return out


def full(m):
    """How much of its own convex hull an outline fills."""
    c = max(cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
    return float(cv2.contourArea(c) / max(cv2.contourArea(cv2.convexHull(c)), 1.))


def by_notch(m, deep=5.):
    """Two things that touch leave inward corners where they meet: cut from one such corner to another, or straight across to the other side."""
    k = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    C = cv2.findContours(k, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    if not C:
        return []
    c = max(C, key=cv2.contourArea)
    if len(c) < 30:
        return []
    F = cv2.convexityDefects(c, cv2.convexHull(c, returnPoints=False))
    if F is None:
        return []
    N = [c[f[2], 0].astype(float) for f in sorted(F[:, 0], key=lambda f: -f[3]) if f[3] / 256. > deep][:6]
    E = c[:, 0].astype(float)
    pairs = [(a, b) for i, a in enumerate(N) for b in N[i + 1:]]
    for a in N:                                              # straight across: the nearest edge that is not next to it along the outline
        i = int(np.argmin(np.hypot(*(E - a).T)))
        away = np.abs((np.arange(len(E)) - i + len(E) // 2) % len(E) - len(E) // 2)
        far = away > .18 * len(E)
        pairs.append((a, E[far][np.argmin(np.hypot(*(E[far] - a).T))]))
    out, whole_ = [], full(k)
    for a, b in pairs:
        u = (b - a) / max(np.linalg.norm(b - a), 1e-6)
        q = k.copy()
        cv2.line(q, tuple(np.int32(np.round(a - 2 * u))), tuple(np.int32(np.round(b + 2 * u))), 0, 2)
        n, lab, st, _ = cv2.connectedComponentsWithStats(q, connectivity=4)
        big = [i for i in range(1, n) if st[i, 4] > .15 * k.sum()]
        if len(big) != 2:
            continue
        P = [lab == i for i in big]
        if min(full(p) for p in P) > max(.84, whole_ + .04):
            out.append(P)
    return out
