"""What is not table: the look of the bare table is learned from the picture itself (its commonest colour, how that changes over the picture), and everything else stands out."""
import cv2
import numpy as np

from . import whole


def features(rgb):
    f = (cv2.GaussianBlur(rgb, (3, 3), 0).astype(np.float32) / 255) ** 2.2 + .004
    l = np.log(f)
    return np.stack([l[..., 0] - l[..., 1], l[..., 1] - l[..., 2], l[..., 1]], -1)


def _basis(x, y, k):
    x, y = x / 320 - 1, y / 240 - 1
    return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y, x ** 3, x * x * y, x * y * y, y ** 3][:k], -1)


def _ridge(A, b):
    """Least squares; the bending terms only as far as the picture asks for them, so that nothing wild comes out where no bare table is seen."""
    w = np.r_[0, .003, .003, .02, .02, .02, .06, .06, .06, .06, np.zeros(A.shape[1] - 10)] * len(A)
    return np.linalg.solve(A.T @ A + np.diag(w), A.T @ b)


def table_model(F, see, step=3, cramped=False):
    """How far each pixel is from the look of the table there: (colour distance in spreads, log brightness against the table's)."""
    H, W = see.shape
    area = whole.table_area(see.shape) & see
    y, x = np.nonzero(area)
    y, x = y[::step], x[::step]
    f = F[y, x]
    h, ea, eb = np.histogram2d(f[:, 0], f[:, 1], bins=60, range=((-1.5, 3), (-1.5, 3)))
    n, near = np.zeros_like(h), np.zeros_like(h)                # in how many places of the table a colour is found: a large thing has many pixels, but the table is everywhere
    for t in np.unique(y // 20 * 100 + x // 20):
        q = f[y // 20 * 100 + x // 20 == t]
        g = np.histogram2d(q[:, 0], q[:, 1], bins=60, range=((-1.5, 3), (-1.5, 3)))[0]
        n += cv2.boxFilter(g, -1, (13, 13), normalize=False, borderType=cv2.BORDER_CONSTANT) > .5 * len(q)
        near += cv2.boxFilter(g, -1, (9, 9), normalize=False, borderType=cv2.BORDER_CONSTANT) > .5 * len(q)
    seeds = []
    for k, m in ((n, 1), (near, 3 * cramped)):                            # the commonest colour in a wide sense, which may lie halfway between the table and many grey things, and the commonest ones in a narrow sense
        g = cv2.GaussianBlur(k, (5, 5), 0) + 1e-6 * h
        for _ in range(m):
            i, j = np.unravel_index(g.argmax(), g.shape)
            seeds.append(np.array([ea[i] + .0375, eb[j] + .0375]))
            g[max(0, i - 5):i + 6, max(0, j - 5):j + 6] = 0
    yy, xx = np.mgrid[:H, :W].astype(np.float64)
    full = _basis(xx.ravel(), yy.ravel(), 10)
    A = _basis(x.astype(float), y.astype(float), 10)
    best = None
    for k, c in enumerate(seeds):
        if any(np.abs(c - o).max() < .3 for o in seeds[:k]):
            continue
        ok = np.abs(f[:, :2] - c).max(1) < .6
        for _ in range(6):                                      # brightness over the picture, then the colour, which changes a little with brightness
            if cramped and ok.sum() < 200:
                break
            cl = _ridge(A[ok], f[ok, 2])
            r = f[:, 2] - A @ cl
            s = max(1.48 * np.median(np.abs(r[ok] - np.median(r[ok]))), .06)
            B = np.c_[A, r, r * r]
            cc = _ridge(B[ok], f[ok, :2])
            d = f[:, :2] - B @ cc
            S = np.cov(d[ok].T) + np.eye(2) * 1e-3
            m = np.sqrt(np.einsum("ni,ij,nj->n", d, np.linalg.inv(S), d))
            ok = (m < 3) & (np.abs(r) < 3.5 * s)
        else:
            good = ok.mean() * max(np.log(.1 / (np.sqrt(np.linalg.det(S)) * s)), .1)          # much of the table, and all of it much alike
            if TELL is not None:
                TELL.append((c, good, ok.mean(), s))
            if best is None or good > 1.1 * best[0]:
                best = good, cl, cc, S, s
    _, cl, cc, S, s = best
    L = (F[..., 2].ravel() - full @ cl)
    k = np.clip(L, -3 * s, 3 * s)
    d = F[..., :2].reshape(-1, 2) - np.c_[full, k, k * k] @ cc
    m = np.sqrt(np.einsum("ni,ij,nj->n", d, np.linalg.inv(S), d))
    return m.reshape(H, W), (L / 1.).reshape(H, W), s, np.hypot(*d.T).reshape(H, W)


def stands_out(rgb, see, far=4.5, cramped=False):
    """Mask of everything that is not bare table (nor a mere shadow on it). cramped: large things stand on it and throw shadows and shine over the rest."""
    F = features(rgb)
    m, L, s, d = table_model(F, see, cramped=cramped)
    dark, light = L < -max(1.9, 7 * s), L > max(.75, 4 * s) + .5 * (m < 2)
    a = F[..., 0]
    red = float(np.median(a[(m < 2) & see]))                       # deep shadow keeps the table's tint, black things have none
    fg = (m > far) & (L > -max(1.6, 6 * s)) | dark & (np.abs(a) < .55 * abs(red) + .1 * (abs(red) < .2)) | light
    if cramped:
        fg |= (m > 2.5 * far) & (L < -1.2) & (np.abs(a) < .3 * abs(red))    # black beyond doubt, however uneven the light
        fg |= (L < -max(2.5, 9 * s)) & (F[..., 2] < -5.1)
    fg &= see
    # the shine of something next to it only tints the table: such a patch fades away, a thing has an edge
    sharp = np.abs(cv2.GaussianBlur(F, (0, 0), 1) - cv2.GaussianBlur(F, (0, 0), 3)).max(2)
    faint = fg & (d < .55) & ~(dark & (np.abs(a) < .3 * abs(red)))
    if cramped:
        faint |= fg & light & (m < 1.6 * far) & (sharp < .15) & (np.abs(a) > .5 * abs(red))
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(faint.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)), connectivity=4)
    bare = cv2.dilate((~fg & see).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    for i in range(1, n):
        if st[i, 4] < 25:
            continue
        q = lab == i
        e = q & bare
        if e.sum() > 6 and (TELL is None or TELL.append((st[i], float(np.median(sharp[e])), float(np.median(d[q])))) or True) and np.median(sharp[e]) < .12:
            fg &= ~q
    if not cramped:
        return fg, m, L
    # streaks of the grain that a shadow brings out: of the table's tint, wide and thin
    weak = (fg & (d < .9) & (m < 7.5) & (L < -.4)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(weak & ~cv2.morphologyEx(weak, cv2.MORPH_OPEN, np.ones((13, 1), np.uint8)), connectivity=8)
    for i in range(1, n):
        if st[i, 2] >= 14 and st[i, 2] > 2.5 * st[i, 3] and np.median(sharp[lab == i]) < .3:
            fg &= lab != i
    return fg, m, L


TELL = None


def drawn(rgb, see):
    """Thin lines: a pixel or two that differ in the same way from the table on both sides of them."""
    f = np.log((rgb.astype(np.float32) / 255) ** 2.2 + .004)
    F = np.stack([f[..., 0] - f[..., 1], f[..., 1] - f[..., 2], f[..., 1]], -1).astype(np.float32)
    out = np.zeros(see.shape, bool)
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        A, B = (np.roll(F, (k * dy, k * dx), (0, 1)) for k in (3, -3))
        d, e = np.minimum(np.abs(F - A), np.abs(F - B)) * (np.sign(F - A) == np.sign(F - B)), np.abs(A - B)
        out |= (d[..., 0] > .17) & (e[..., 0] < .5 * d[..., 0] + .06) & (F[..., 0] < A[..., 0])
    return out & see


def edge_strength(F, m):
    """How sharply a blob is set off from what is around it: difference in look between just inside and just outside, median along its border."""
    k = np.ones((3, 3), np.uint8)
    a = m.astype(np.uint8)
    inner = cv2.erode(a, k)
    rim = (a > 0) & (inner == 0)
    lo, hi = cv2.erode(F, np.ones((5, 5), np.uint8)), cv2.dilate(F, np.ones((5, 5), np.uint8))
    d = np.abs(hi - lo) * np.array([1., 1., .7], np.float32)
    return float(np.median(d.max(2)[rim])) if rim.any() else 0.


def tidy_edge(q, m):
    """A thing without the faint patches (shade, shine) that hang on it by a narrow link."""
    main = cv2.morphologyEx(q.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(main, connectivity=4)
    if n < 2 or not 350 < q.sum() < 12000 or _plain(q) > .9:
        return q
    k = 1 + int(st[1:, 4].argmax())
    main = lab == k
    level, q = np.median(m[main]), q.copy()
    n, lab, st, _ = cv2.connectedComponentsWithStats((q & ~(cv2.dilate(main.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)).astype(np.uint8), connectivity=8)
    for i in range(1, n):
        if st[i, 4] > 20 and np.median(m[lab == i]) < .75 * level:
            q &= lab != i
    return q


def things(rgb, see, least=45, cramped=False):
    """(masks of the separate things, mask of thin lines drawn on the table). cramped: see stands_out."""
    WHOLE.clear()
    fg, m, L = stands_out(rgb, see, cramped=cramped)
    F = features(rgb)
    tint = float(np.median(F[(m < 2) & see, 0])) if ((m < 2) & see).any() else 0.
    top = table_top(fg, see)
    fg = fg & top
    if cramped:
        dim = haze(F, m, fg, see & (m < 2))
        fg &= ~dim
    whole_ = fg.astype(np.uint8)
    solid = cv2.morphologyEx(whole_, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4, 4)))
    lines = np.zeros_like(fg)
    cand = drawn(rgb, see) & top & ~(cv2.dilate(solid, np.ones((3, 3), np.uint8)) > 0)
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)), connectivity=8)
    for i in range(1, n):
        if max(st[i, 2], st[i, 3]) >= 16 and st[i, 4] < 4 * (st[i, 2] + st[i, 3]):
            lines |= lab == i
    out = []
    back = whole_ & ~lines                                          # thin ends (a pen's tip, a brush) belong to the thing they touch
    n, lab, st, _ = cv2.connectedComponentsWithStats(back.astype(np.uint8), connectivity=8)
    for i in range(1, n):
        if st[i, 4] < least:
            continue
        q = lab == i
        if edge_strength(F, q) < .35:                                # shading of the table
            continue
        if cramped and st[i, 4] > 200 and np.median(m[q]) < 9 and np.median(L[q]) < -.5 and np.median(F[q], 0)[0] * tint > .6 * tint * tint > .04 and _plain(q) < .93:       # its grain, in the shade
            continue
        c, _ = cv2.findContours(q.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        h = np.zeros_like(whole_)
        cv2.drawContours(h, c, -1, 1, -1)                            # holes are filled, but not the bare table between large things that touch
        if not cramped:
            out += split(h > 0, F, top)
            continue
        own, rest_ = islands((h > 0) & ~dim, top)
        for q in own:
            out += [tidy_edge(o, m) for o in beside(q, F)]
        h = rest_.astype(np.uint8)
        n1, l1, s1, _ = cv2.connectedComponentsWithStats(((h > 0) & ~fg).astype(np.uint8), connectivity=4)
        for k in range(1, n1):
            if s1[k, 4] > 1200 and np.median(m[l1 == k]) < 2.5:
                h[l1 == k] = 0
        for q in split(h > 0, F, top, True):
            out += [tidy_edge(o, m) for o in beside(q, F)]
    return stacked(out, top, fg) if cramped else out, lines


def stacked(out, top, fg):
    """Parts of one irregular thing put together again: what goes on right above a low piece along the line of sight, and bits that are set into a larger piece."""
    from . import kin
    from .hands import TABLE
    rim = top & (cv2.erode(top.astype(np.uint8), np.ones((5, 5), np.uint8), borderValue=0) == 0)
    rim[int(np.nonzero(top)[0].min()) + 60:] = False                # at the far side
    out = list(out)
    side = lambda q: not (q & rim).any() and q.sum() < 9000
    def length(q):                                                  # how long it is towards the top, and how wide
        y, x = np.nonzero(q)
        k = y.argmax()
        u = upward((x[k], y[k]))
        return np.c_[x, y] @ u, np.c_[x, y] @ [-u[1], u[0]], u
    more = True
    while more:
        more = False
        for i, q in enumerate(out):
            if not side(q):
                continue
            d = cv2.dilate(q.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            free, far = fg & ~np.any(out, 0), d.copy()
            for _ in range(9 if q.sum() > 600 else 0):                  # thin limbs in between that no piece has
                far = far | (cv2.dilate(far.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & free
            far = cv2.dilate((far & (free | q)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            for j, o in enumerate(out):
                if i == j or not side(o) or not (far & o).any():
                    continue
                n = (d & o).sum() / 2
                inset = o.sum() < .45 * q.sum() and n > 1.3 * np.sqrt(o.sum()) and _plain(q) < (.95 if o.sum() > 300 else .9)
                a, b, u = length(q)
                y, x = np.nonzero(o)
                c, e = np.c_[x, y] @ u, np.c_[x, y] @ [-u[1], u[0]]
                above = np.ptp(a) < 1.6 * np.ptp(b) and min(_plain(q), _plain(o)) < .88 and min(q.sum(), o.sum()) > 300 and (n > .25 * np.sqrt(min(q.sum(), o.sum())) or (far & o).sum() > .25 * np.sqrt(min(q.sum(), o.sum())) and min(q.sum(), o.sum()) > 600) \
                    and c.min() > np.median(a) and np.median(b) - .8 * np.ptp(b) < np.median(e) < np.median(b) + .8 * np.ptp(b) and max(c.max(), a.max()) - a.min() < 4.5 * np.ptp(b)
                if inset or above:
                    if TELL is not None:
                        TELL.append(("stacked", int(q.sum()), int(o.sum()), bool(inset)))
                    out[i] = q | o | (far & free if not (d & o).any() else False)
                    del out[j]
                    more = True
                    break
            if more:
                break
    for i, q in enumerate(out):                                     # where it suddenly gets far wider on the way up something else begins behind it
        if not 900 < q.sum() < 4800 or _plain(q) > .85:
            continue
        a, b, u = length(q)
        r = np.round(a - a.min()).astype(int)
        w = np.array([np.ptp(b[r == k]) if (r == k).sum() > 2 else 0. for k in range(r.max() + 1)])
        y, x = np.nonzero(q)
        past = kin.unproject(np.c_[x, y].astype(float), TABLE)[:, 1].max() > .27
        wide = [k for k in range(45, len(w)) if w[k] > (1.12 if past else 1.35) * w[:k - 4].max() and w[:k - 4].max() > 30]
        if wide:
            y, x = np.nonzero(q)
            p = q.copy()
            p[y[r >= wide[0] - 1], x[r >= wide[0] - 1]] = False
            if p.sum() > max(800, .5 * q.sum()):
                out[i] = p
    return out


def table_top(fg, see):
    """The table in the picture: the hull of the bare part of it."""
    n, lab, st, _ = cv2.connectedComponentsWithStats((~fg & see).astype(np.uint8), connectivity=4)
    if n < 2:
        return see
    big = cv2.morphologyEx((lab == 1 + int(st[1:, 4].argmax())).astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    y, x = np.nonzero(big)
    m = np.zeros(see.shape, np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull(np.int32(np.c_[x, y])), 1)
    return ((cv2.erode(m, np.ones((5, 5), np.uint8), borderValue=1) > 0) | whole.table_area(see.shape, .57, (-.335, .32))) & see


def frames(lines, see):
    """Rectangles drawn on the table in thin lines (parts of them may be covered): [(corners on the table, 4 x 2; share of the sides that shows)]."""
    from . import kin
    from .hands import TABLE
    n, lab, st, _ = cv2.connectedComponentsWithStats(lines.astype(np.uint8), connectivity=8)
    P = []
    for i in range(1, n):
        y, x = np.nonzero(lab == i)
        p = kin.unproject(np.c_[x, y].astype(float), TABLE)[:, :2]
        if np.ptp(p, 0).max() > .02:
            P.append(p)
    best = []
    from itertools import combinations
    P = sorted(P, key=lambda p: -np.ptp(p, 0).max())[:7]
    for k in range(1, len(P) + 1):
        for c in combinations(range(len(P)), k):
            q = np.concatenate([P[i] for i in c])
            r = cv2.minAreaRect(np.float32(q * 1000))
            w, h = sorted(np.array(r[1]) / 1000)
            if w < .03 or h > .5:
                continue
            a = np.deg2rad(r[2])
            u = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
            v = np.abs((q - np.array(r[0]) / 1000) @ u.T)
            half = np.array(r[1]) / 2000
            off = np.abs(half - v).min(1)
            if (off < .005).mean() < .9:
                continue
            t = np.linspace(-1, 1, 30)                               # how much of the four sides is there
            S = np.concatenate([np.c_[t, np.ones(30) * e] for e in (1, -1)] + [np.c_[np.ones(30) * e, t] for e in (1, -1)]) * half
            z = (q - np.array(r[0]) / 1000) @ u.T
            d = np.linalg.norm(S[:, None] - z[None], axis=2).min(1)
            show = float((d < .012).mean())
            if show > .4:
                best.append((show * np.sqrt(w * h), cv2.boxPoints(r) / 1000, show))
    best.sort(key=lambda b: -b[0])
    return [b[1:] for b in best[:1]]


WHOLE = []          # (piece, the blob it was cut from) of the last look


def _plain(m):
    """Share of its hull that a mask fills."""
    c = np.concatenate([q[:, 0] for q in cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]])
    return float(m.sum() / max(cv2.contourArea(cv2.convexHull(c)), 1))


def haze(F, m, fg, bare):
    """Wide patches without any detail that keep something of the table's tint: shade and shine of something large."""
    t = np.median(F[bare], 0)
    if not bare.any() or abs(t[0]) < .2:
        return np.zeros_like(fg)
    a, b = cv2.GaussianBlur(F[..., 0], (5, 5), 0) / t[0], cv2.GaussianBlur(F[..., 1], (5, 5), 0) / (t[1] if abs(t[1]) > .1 else .1)
    sharp = np.abs(cv2.GaussianBlur(F, (0, 0), 1) - cv2.GaussianBlur(F, (0, 0), 3)).max(2)
    q = fg & (m < 10) & (a > .25) & (a < 1.25) & (b > .15) & (np.abs(a - b) < .45) & (sharp < .55)
    q = cv2.morphologyEx(q.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(q, connectivity=4)
    out = np.zeros_like(fg)
    for i in range(1, n):
        if st[i, 4] > 120 and np.median(sharp[lab == i]) < .2:
            out |= lab == i
    q = fg & (m < 10) & (F[..., 2] < t[2] - .7) & (a > 1.25) & (a < 2.4) & (b > 1.25) & (b < 3.2) & (np.abs(a - b) < .9) & (sharp < .2)          # where no light comes the table looks deeper in colour
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(q.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), connectivity=4)
    for i in range(1, n):
        if st[i, 4] > 60 and np.median(sharp[lab == i]) < .12:
            out |= lab == i
    return cv2.dilate(out.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0


def islands(m, top):
    """What hangs by a narrow link on something large that goes on beyond the table: ([pieces], the rest)."""
    rim = top & (cv2.erode(top.astype(np.uint8), np.ones((5, 5), np.uint8), borderValue=0) == 0)
    m, out = m.copy(), []
    while (m & rim).any():
        best = None
        for k in (3, 5, 7, 9, 12, 15, 19):                          # of all ways to cut it the one that takes off most
            n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))), connectivity=4)
            big = [i for i in range(1, n) if (rim & (lab == i)).any()]
            if not big or len(big) == n - 1:
                continue
            a, b = np.isin(lab, big), (lab > 0) & ~np.isin(lab, big)
            D = [cv2.distanceTransform((~q).astype(np.uint8), cv2.DIST_L2, 3) for q in (a, b)]
            off = m & (D[1] < D[0]) & (D[1] < k)
            n, lab, st, _ = cv2.connectedComponentsWithStats(off.astype(np.uint8), connectivity=8)
            for i in range(1, n):
                q = lab == i
                if best is not None and st[i, 4] <= best.sum() or m.sum() < 2.2 * st[i, 4] or st[i, 4] < 900 and not (st[i, 4] > 90 and _plain(q) > .85):
                    continue
                link = (cv2.dilate(q.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & m & ~q
                if link.sum() < (.5 if st[i, 4] > 900 else .35) * np.sqrt(st[i, 4]):
                    best = q
        if best is None:
            break
        out.append(best)
        m &= ~best
    i = 0
    while i < len(out):                                             # what was cut through on the way belongs together
        d = cv2.dilate(out[i].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        j = next((j for j in range(i + 1, len(out)) if (d & out[j]).any()), None)
        if j is None:
            i += 1
        else:
            out[i] = out[i] | out.pop(j)
    return out, m


def upward(at):
    """The direction in the picture in which something that stands there goes up."""
    from . import kin
    from .hands import TABLE
    p = kin.unproject(np.float64([at]), TABLE)[0]
    u = kin.HEAD.project(np.array([p, p + [0, 0, .08]]))
    return (u[1] - u[0]) / np.linalg.norm(u[1] - u[0])


def _sideways(a, b):
    """How much more sideways than upwards it goes from one point of the picture to another."""
    d, u = np.asarray(b, float) - a, upward(a)
    return abs(d[0] * u[1] - d[1] * u[0]) / max(abs(float(d @ u)), 1e-6)


def beside(m, F, link=(11, 17, 23, 29, 35)):
    """What stands next to another thing and only touches it at the side: a plain patch of another colour behind a narrow link."""
    ell = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))
    if _plain(m) > .89 and m.sum() > 1500 or m.sum() < 1000:
        return [m]
    n, lab, st, mid = cv2.connectedComponentsWithStats(cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, ell(link[0])), connectivity=4)
    last = len(link) == 1
    if n < 3:
        return [m] if last else beside(m, F, link[1:])
    D = np.stack([cv2.distanceTransform((lab != i).astype(np.uint8), cv2.DIST_L2, 3) for i in range(1, n)])
    own, rest, out = D.argmin(0) + 1, m.copy(), []
    for i in range(1, n):
        q = m & (own == i) & (D[i - 1] < .4 * link[0])
        if not 300 < q.sum() < .4 * m.sum() and not (q.sum() > 120 and _plain(q) > .95) or _plain(q) < .88:
            continue
        k, l, a, _ = cv2.connectedComponentsWithStats(((cv2.dilate(q.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & m & ~q).astype(np.uint8), connectivity=8)
        y, x = np.nonzero(l == 1 + int(a[1:, 4].argmax())) if k > 1 else ((), ())
        if q.sum() > 300 and np.nonzero(q)[0].max() > np.nonzero(m & ~q)[0].max() - 5:          # the lowest part is its foot
            continue
        c = [np.median(F[k], 0) for k in (lab == i, (lab > 0) & (lab != i))]
        if len(x) and len(x) < 1.1 * np.sqrt(q.sum()) and _sideways((x.mean(), y.mean()), mid[i]) > (1.5 if q.sum() > 300 else 1.) and np.abs(c[0] - c[1]).max() > .4:
            out.append(q)
            rest &= ~q
    if out:
        rest = cv2.morphologyEx(rest.astype(np.uint8), cv2.MORPH_OPEN, ell(5))
        n, lab, st, _ = cv2.connectedComponentsWithStats(rest, connectivity=8)
        rest = lab == 1 + int(st[1:, 4].argmax())
        out += [rest] if last else beside(rest, F, link[1:])
    return out or ([m] if last else beside(m, F, link[1:]))


def split(m, F, top, cramped=False):
    """Something very large that reaches over the edge of the table (a cabinet, a screen) and what stands in front of it or touches it: taken apart by brightness and by thin links."""
    from . import kin
    from .hands import TABLE
    y, x = np.nonzero(m)
    P = kin.unproject(np.c_[x, y].astype(float), TABLE)[:, :2]
    rim = top & (cv2.erode(top.astype(np.uint8), np.ones((5, 5), np.uint8), borderValue=0) == 0)
    if np.ptp(P, 0).max() < .30 or not (m & rim).any():
        return [m]
    b = F[..., 2]
    tint = np.abs(F[..., 0]) + np.abs(F[..., 1])
    kind = np.where(tint > .45, 3, np.where(b < -3.4, 0, np.where(b < -1.2, 1, 2)))             # coloured, black, grey, light
    ell = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))
    pieces = []
    sharp = np.abs(cv2.GaussianBlur(F, (0, 0), 1) - cv2.GaussianBlur(F, (0, 0), 3)).max(2) > .35
    hull = cv2.morphologyEx(top.astype(np.uint8), cv2.MORPH_CLOSE, ell(5)) > 0
    bare = np.median(F[hull & ~cv2.dilate(m.astype(np.uint8), ell(9)).astype(bool)], 0) if (hull & ~m).any() else np.zeros(3)
    ratio = bare[1] / bare[0] if abs(bare[0]) > .3 else None
    for groups in ((0,), (1, 2), (3,)):
        q = cv2.morphologyEx((m & np.isin(kind, groups) & ~sharp).astype(np.uint8), cv2.MORPH_OPEN, ell(5))
        n, lab, st, _ = cv2.connectedComponentsWithStats(q, connectivity=4)
        for i in range(1, n):
            if st[i, 4] < 90:
                continue
            p = lab == i
            c = np.median(F[p], 0)
            if ratio is not None and c[0] / bare[0] > .22 and abs(c[1] / c[0] - ratio) < .3 and c[2] > bare[2] - 2.2:        # the table itself, shone upon by what stands there
                continue
            pieces.append(p)
    if len(pieces) < 2:
        return [m]
    # what no even patch explains is a thing of many colours
    cover = cv2.dilate(np.any(pieces, 0).astype(np.uint8), ell(7)) > 0
    rest = cv2.morphologyEx((m & ~cover).astype(np.uint8), cv2.MORPH_CLOSE, ell(5))
    rest = cv2.morphologyEx(rest & m.astype(np.uint8), cv2.MORPH_OPEN, ell(4))
    n, lab, st, _ = cv2.connectedComponentsWithStats(rest, connectivity=8)
    for i in range(1, n):
        q = lab == i
        if st[i, 4] > 220 and (q & sharp).sum() > .3 * q.sum():
            pieces.append(q)
    big = [p for p in pieces if (p & rim).any() or p.sum() > .45 * m.sum()]
    small = [p for p in pieces if not any(p is q for q in big)]
    glue, used = [], [False] * len(small)                          # differently coloured parts of one thing lie against each other, and not against the big one alone
    for i, p in enumerate(small):
        if used[i]:
            continue
        used[i], g, more = True, p.copy(), True
        while more:
            more = False
            d = cv2.dilate(g.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            for j, o in enumerate(small):
                if not used[j] and (d & o).sum() > .12 * np.sqrt(o.sum()):
                    g |= o
                    used[j] = more = True
        glue.append(g)
    level = [float(np.median(b[p])) for p in big]                   # one large thing seen from two sides
    for i in range(len(big)):
        for j in range(i + 1, len(big)):
            if big[i] is not None and big[j] is not None and abs(level[i] - level[j]) < 1.4 and min(level[i], level[j]) > -3.4:
                if ((cv2.dilate(big[i].astype(np.uint8), ell(13)) > 0) & big[j]).sum() > 120:
                    big[j], big[i] = big[i] | big[j], None
    seeds = [p for p in big if p is not None] + glue
    D = np.stack([cv2.distanceTransform((~p).astype(np.uint8), cv2.DIST_L2, 3) for p in seeds])
    own = D.argmin(0)
    out = []
    for i in range(len(seeds)):
        q = m & (own == i) & (D[i] < 4)
        n, lab, st, _ = cv2.connectedComponentsWithStats(q.astype(np.uint8), connectivity=8)
        if n > 1:
            out.append(lab == 1 + int(st[1:, 4].argmax()))
    out = [q for q in out if q.sum() > 120]
    more = cramped
    while more:                                                     # what lies against another small one along a good part of its side is a part of it
        more = False
        for i, q in enumerate(out):
            for j, o in enumerate(out):
                if i == j or not q.sum() <= o.sum() < 6000 or ((q | o) & rim).any():
                    continue
                near = (cv2.dilate(q.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & o).sum()
                if near > (1.5 if q.sum() > 350 else 2.5) * np.sqrt(q.sum()) or q.sum() > 350 and near > 3 and min(_plain(q), _plain(o)) < .8:       # limbs hold on by little
                    out[j] = o | q
                    del out[i]
                    more = True
                    break
            if more:
                break
    for i, q in enumerate(out):                                     # a coloured head on a thin neck belongs to the body right below it
        if not cramped or q.sum() > 1500 or (q & rim).any() or np.median(tint[q]) < .3:
            continue
        x, y = np.nonzero(q)[1], np.nonzero(q)[0]
        d = cv2.dilate(q.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        for j, o in enumerate(out):
            if j != i and o is not None and not (o & rim).any() and q.sum() < o.sum() and (d & o).sum() > .2 * np.sqrt(q.sum()):
                v, u = np.nonzero(o)
                w = upward((u.mean(), v.mean()))
                a, c = np.c_[u, v] @ w, np.c_[u, v] @ [-w[1], w[0]]
                if c.min() < np.array([x.mean(), y.mean()]) @ [-w[1], w[0]] < c.max() and np.array([x.mean(), y.mean()]) @ w > a.max() - .35 * np.ptp(a):
                    out[j], out[i] = o | q, None
                    break
    out = [q for q in out if q is not None]
    WHOLE.extend((q, m) for q in out)
    return out
