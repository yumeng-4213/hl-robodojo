"""Flat things that stand on edge in a row, a box with openings in its top, and how to get the ones into the other.

Their places are found by comparing outlines drawn from a few numbers with one picture from the head and one from a hand above."""
import copy
import itertools

import cv2
import numpy as np

from . import kin
from .base import ARMS, ASIDE, SEEDS, grasp_R, grip, solve, together
from .claim import chains
from .lexicon import SIZES

TABLE = .765
Z = np.array([0, 0, 1.])
UNIT = np.array(list(itertools.product((-.5, .5), repeat=3)))


def corners(c, yaw, size, z0=0.):
    """8 corners of a box standing at height z0 over the table. c: (2,); size: along yaw, across, up."""
    p = UNIT * size
    s, k = np.sin(yaw), np.cos(yaw)
    return np.stack([c[0] + k * p[:, 0] - s * p[:, 1], c[1] + s * p[:, 0] + k * p[:, 1], TABLE + z0 + p[:, 2] + size[2] / 2], 1)


HAND = np.array(list(itertools.product((-.085, -.16), (-.06, .06), (-.035, .035))))            # corners of the hand's body, seen from the fingertips
STEP = .008, .008, .08, .004, .008, .003, .008, .008


class Crop:
    """A piece of a picture with its edges, to compare outlines with. mask: what belongs to the thing (None: unknown)."""

    def __init__(self, rgb, cam, window, mask=None, scale=1.):
        x0, y0, x1, y1 = [int(v) for v in window]
        self.cam, self.scale, self.shift = cam, scale, np.array([x0, y0])
        s = np.s_[max(y0, 0):y1, max(x0, 0):x1]
        self.shift = np.maximum(self.shift, 0)
        small = lambda a, how: cv2.resize(a, None, fx=scale, fy=scale, interpolation=how) if scale != 1 else a
        self.rgb = small(rgb[s], cv2.INTER_AREA)
        self.mask = None if mask is None else small(mask[s].astype(np.uint8), cv2.INTER_NEAREST) > 0
        g = cv2.GaussianBlur(self.rgb.astype(np.float32), (0, 0), .8)
        e = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)).max(2)
        top = np.percentile(e[self.mask], 90) if self.mask is not None and self.mask.any() else np.percentile(e, 95)
        self.edge = cv2.GaussianBlur(np.minimum(e / max(top, 1), 1), (0, 0), 1.)
        self.shape = self.edge.shape
        self.lab = cv2.cvtColor(self.rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    def px(self, P):
        return np.round(((self.cam.project(P) - self.shift + .5) * self.scale - .5) * 16).clip(-30000, 30000).astype(np.int32)

    def outline(self, P):
        """(filled, line) of the hull of points in space."""
        h = cv2.convexHull(self.px(P))
        o, r = np.zeros(self.shape, np.uint8), np.zeros(self.shape, np.uint8)
        cv2.fillConvexPoly(o, h, 1, cv2.LINE_8, 4)
        cv2.polylines(r, [h], True, 1, 1, cv2.LINE_8, 4)
        return o > 0, r > 0

    def sharp(self, line):
        return float(self.edge[line].mean()) if line.any() else 0.


def around(mask, pad=30):
    y, x = np.nonzero(mask)
    return x.min() - pad, y.min() - pad, x.max() + pad + 1, y.max() + pad + 1


def about(cam, P, pad=70, size=(640, 480)):
    u = cam.project(P)
    return (*np.maximum(u.min(0) - pad, 0), *np.minimum(u.max(0) + pad, size))


def overlap(a, b):
    i = (a & b).sum()
    return i / max(a.sum() + b.sum() - i, 1)


def climb(f, p, steps, rounds=4, tries=25):
    """Improve f(p) one number at a time, in smaller and smaller steps."""
    p, v = np.array(p, float), f(p)
    for r in range(rounds):
        for _ in range(tries):
            v0 = v
            for i, s in enumerate(steps):
                for d in (s, -s):
                    while True:
                        q = p.copy()
                        q[i] += d / 2 ** r
                        w = f(q)
                        if w <= v + 1e-7:
                            break
                        p, v = q, w
            if v <= v0 + 1e-6:
                break
    return p, v


def box(rgb, mask, size, more=(), best=1):
    """The box that stands where the outline is: dict(c, yaw, size=(long, short, high), score). size: roughly, long side first. more: [(picture, camera)] from close by, with a first guess in `size` as such a dict."""
    k = Crop(rgb, kin.HEAD, around(mask), mask)
    y, x = np.nonzero(mask)
    many = [size] if isinstance(size, dict) else size if isinstance(size, list) else []
    was = many[0] if many else None
    size = np.asarray(was["size"] if was else size, float)
    near = [Crop(v, cam, about(cam, corners(was["c"], was["yaw"], size)), None, .5) for v, cam in more]
    tab = table_near(rgb, mask)
    for q in near:
        q.table = like_table(q.lab, tab)

    def score(p):
        if min(p[3:]) < .02:
            return -9.
        P = corners(p[:2], p[2], p[3:])
        up = P[P[:, 2] > TABLE + p[5] / 2]
        o, r = k.outline(P)
        v = 4 * overlap(o, k.mask) + .7 * k.sharp(r) + .3 * k.sharp(k.outline(up)[1])
        for n in near:
            o, r = n.outline(P)
            v += .5 * n.sharp(r) + 1. * n.sharp(n.outline(up)[1])
            rim = (cv2.dilate(o.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & ~o
            if o.any() and rim.any():                                      # the table ends where the box begins
                v += 1.0 * n.table[rim].mean() - 2.0 * n.table[o].mean()
        return v - (.3 if was else .8) * float(np.abs(np.log(p[3:] / size)).mean())
    if was:
        S = []
        for w in many:
            for d, h, g in itertools.product(((0, 0), (.012, 0), (-.012, 0), (0, .015), (0, -.015)), (.88, 1., 1.12, 1.25), (1., .9)):
                p = np.r_[w["c"] + d, w["yaw"], w["size"] * [g, g, h]]
                S.append((score(p), p))
        S = sorted(S, key=lambda v: -v[0])[:12]
    else:
        S = []
        c0 = kin.unproject(np.array([[x.mean(), y.mean()]]), TABLE + size[2] / 2)[0][:2]
        for s, w, dx, dy in itertools.product((1., .8, 1.2), np.deg2rad(np.arange(0, 180, 15)), (-.02, .02), (-.02, .02)):
            p = np.r_[c0 + [dx, dy], w, size * s]
            S.append((score(p), p))
        S = sorted(S, key=lambda v: -v[0])[:6]
    out = []
    for p, v in sorted((climb(score, p, (.01, .01, .1, .012, .012, .012)) for _, p in S), key=lambda r: -r[1]):
        if p[4] > p[3]:
            p[2], p[3], p[4] = p[2] + np.pi / 2, p[4], p[3]
        if all(np.abs(np.r_[p[:2], p[3:]] - np.r_[b["c"], b["size"]]).max() > .004 for b in out):
            out.append(dict(c=p[:2], yaw=float((p[2] + np.pi / 2) % np.pi - np.pi / 2), size=p[3:], score=float(v)))
    return out[:best] if best > 1 else out[0]


def like_table(lab, tab):
    """Where a picture shows the table, in light or shadow. tab: its (a, b) colour, from 128."""
    ab = lab[..., 1:].astype(float) - 128
    c, t = np.linalg.norm(ab, axis=2), np.linalg.norm(tab)
    return (ab @ tab > .9 * c * t) & (c > max(.35 * t, 4))


def table_near(rgb, mask):
    """(a, b) colour of what is around a thing."""
    m = mask.astype(np.uint8)
    ring = (cv2.dilate(m, np.ones((25, 25), np.uint8)) > 0) & (cv2.dilate(m, np.ones((7, 7), np.uint8)) == 0)
    return np.median(cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[ring].astype(float), 0)[1:] - 128


def whole_of(rgb, mask):
    """The outline with those sides of the thing that were taken for a shadow."""
    m = (~like_table(cv2.cvtColor(cv2.GaussianBlur(rgb, (3, 3), 0), cv2.COLOR_RGB2LAB), table_near(rgb, mask)) | mask).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab = cv2.connectedComponents(m)
    k = np.bincount(lab[mask & (m > 0)], minlength=n)
    if k[1:].size == 0 or not k[1:].any():
        return mask
    q = (lab == 1 + int(k[1:].argmax())) | mask
    c, _ = cv2.findContours(q.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    q = cv2.drawContours(np.zeros(q.shape, np.uint8), c, -1, 1, -1) > 0
    return q if q.sum() < 2 * mask.sum() else mask


def find_box(rgb, mask, size, near, count):
    """box() with a picture (picture, camera) from close by, and the openings in its top: they lie evenly about its middle, which tells the right one of several."""
    mask = whole_of(rgb, mask)
    B = box(rgb, mask, box(rgb, mask, size, best=3), [near], best=8)
    G = [openings(top_view(*near, b), count) for b in B]
    value = lambda b, g: b["score"] + (-.3 if g is None else .2 * np.clip(g[0] / 200, -1, 1) - 20 * abs(np.mean(g[1])) - 5 * abs(g[3]))
    b, gap = max(zip(B, G), key=lambda v: value(*v))
    if gap is not None and abs(np.mean(gap[1])) > .003:                            # not even: the height was wrong
        gap = 0, gap[1] - np.mean(gap[1]), gap[2], gap[3]
    if gap is None:                                                        # not seen well: taken to lie evenly
        gap = 0, ((np.arange(count) + .5) / count - .5) * b["size"][1], None, 0.
    return b, gap


def plates(rgb, mask, size, more=(), first=None, counts=range(2, 7)):
    """Equal flat things standing on edge one behind the other: dict(c, yaw of their long side, step, count, size=(long, thick, high), z0, score).
    more: [(picture, camera)] from close by; first: what was found without them."""
    size = np.asarray(size, float)
    lab = lambda v: cv2.cvtColor(cv2.GaussianBlur(v, (3, 3), 0), cv2.COLOR_RGB2LAB).astype(np.float32)
    A = lab(rgb)
    X = A[mask]
    cv2.setRNGSeed(0)
    _, _, C = cv2.kmeans(X[::max(1, len(X) // 3000)], 5, None, (3, 20, .5), 2, cv2.KMEANS_PP_CENTERS)
    ring = (cv2.dilate(mask.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0) & ~mask
    tab = np.median(A[ring], 0)
    hue = lambda q: np.arctan2(q[..., 2] - 128, q[..., 1] - 128)
    shade = (C[:, 0] < tab[0] + 15) & (np.abs(np.angle(np.exp(1j * (hue(C) - hue(tab))))) < .45)           # a shadow is the table, only darker
    order = [i for i in np.argsort(-C[:, 2]) if not shade[i]]               # the most yellowish first
    of = lambda v: np.linalg.norm(lab(v)[:, :, None] - np.r_[C, tab[None]][None, None], axis=3).argmin(2)
    best = None
    for m0 in (1, 2, 3) if first is None else (first["body"],):
        if m0 > len(order):
            break
        body = np.isin(of(rgb), order[:m0]) & mask
        if body.sum() < 150:
            continue
        K = [Crop(rgb, kin.HEAD, around(mask), body)]
        for v, cam in more:
            w = about(cam, corners(first["c"], first["yaw"], (first["size"][0], first["size"][1] + first["step"] * (first["count"] - 1), first["size"][2]), first["z0"]))
            K.append(Crop(v, cam, w, np.isin(of(v), order[:m0]), .5))

        def score(p, n):
            x, y, w, s, L, T, H, z0 = p
            if s < T + .003 or T < .004 or z0 < 0 or L < .02 or H < .02:
                return -9.
            a, v = np.array([-np.sin(w), np.cos(w)]), 0.
            for k in K:
                o, r, tops, gaps = [np.zeros(k.shape, bool) for _ in range(4)]
                each = []
                for i in range(2 * n - 1):
                    P = corners(np.array([x, y]) + a * s * (i / 2 - (n - 1) / 2), w, (L, T if i % 2 == 0 else .6 * (s - T), H), z0)
                    up, line = k.outline(P[P[:, 2] > TABLE + z0 + H / 2])
                    if i % 2:
                        gaps |= up
                        continue
                    o |= k.outline(P)[0]
                    r |= line
                    tops |= up
                    each.append(k.lab[up].mean(0) if up.any() else k.lab.mean((0, 1)))
                gaps &= ~tops
                v += overlap(o, k.mask) + .5 * k.sharp(r)
                v -= .5 * min(float(np.linalg.norm(np.array(each) - np.median(each, 0), axis=1).max()) / 40, 1.)          # and like each other
                if tops.any() and gaps.any():                      # their upper edges look different from what is between them
                    v += .6 * min(float(np.linalg.norm(k.lab[tops].mean(0) - k.lab[gaps].mean(0))) / 40, 1.)
            return v / len(K) - .3 * abs(np.log(L / size[0])) - .1 * abs(np.log(H / size[2])) - .8 * abs(np.log(H / L * size[0] / size[2])) - .1 * abs(np.log(T / size[1])) - .1 * abs(z0 - .01)
        y, x = np.nonzero(body)
        c0 = kin.unproject(np.array([[x.mean(), y.mean()]]), TABLE + size[2] / 2)[0][:2]
        S = []
        turns = np.deg2rad(np.arange(0, 180, 10)) if first is None else first["yaw"] + np.deg2rad((-30, -20, -10, 0, 10, 20, 30, 70, 90, 110))
        for n, w, s, d in itertools.product(counts, turns, (.018, .022, .026, .032, .045), ((0, 0), (.012, 0), (-.012, 0))):
            p = np.r_[c0 + d, w, s, size, .01]
            S.append((score(p, n), n, p))
        S.sort(key=lambda v: -v[0])
        found = []
        for n in dict.fromkeys(v[1] for v in S[:40]):
            for _, _, p in [v for v in S if v[1] == n][:3]:
                found.append((*climb(lambda p: score(p, n), p, STEP, 3), n))
        if not found:
            continue
        p, v, n = max(found, key=lambda f: f[1])

        def recount(p, v, n):
            for _ in range(4):                                     # one more or one less, at either end
                D = [(m, e) for m in (n - 1, n + 1) if m > 1 for e in (-.5, .5)] + [(n, -1), (n, 1)]
                D = [(*climb(lambda q: score(q, m), np.r_[p[:2] + np.array([-np.sin(p[2]), np.cos(p[2])]) * p[3] * e, p[2:]], STEP, 3), m) for m, e in D]
                d = max(D, key=lambda f: f[1])
                if d[1] <= v + 1e-4:
                    break
                p, v, n = d
            return p, v, n
        p, v, n = recount(p, v, n)
        if first is not None:                                      # from close by it pays to be exact
            rng = np.random.default_rng(0)
            U = [p] + [p + rng.normal(0, .6, 8) * STEP for _ in range(6)]
            for h in (.0, .012, .024, .036, .05):                       # how high it stands shows least, so all heights are tried
                U.append(np.r_[p[:4], size, h])
            p, v = max((climb(lambda q: score(q, n), u, STEP, 5) for u in U), key=lambda f: f[1])
            for s, h in ((.022, .03), (.026, .03), (.030, .03)):
                d = recount(np.r_[p[:3], s, size, h], -9., n)
                if d[1] > v:
                    p, v, n = d
            p, v = climb(lambda q: score(q, n), p, STEP, 5)
            high = np.arange(0, .056, .007)                            # seen from above, different heights can look nearly the same: the likeliest middle of those, and how far they are apart
            N = [max((climb(lambda q: score(np.r_[q[:7], h], n), np.r_[p[:4], z, h], STEP, 4) for z in (p[4:7], size)), key=lambda f: f[1]) for h in high]
            w = np.exp((np.array([f[1] for f in N]) - v) / .02)
            m = float(w @ high / w.sum())
            loose = float(np.sqrt(w @ (high - m) ** 2 / w.sum()))
            if abs(p[7] - m) > .006:
                i = min((i for i in range(len(high)) if w[i] > .1 * w.max()), key=lambda i: abs(high[i] - m))
                p, v = np.r_[N[i][0][:7], high[i]], N[i][1]
        if best is None or v > best["score"]:
            best = dict(c=p[:2], yaw=float((p[2] + np.pi / 2) % np.pi - np.pi / 2), step=p[3], count=n, size=p[4:7], z0=p[7], score=float(v), body=m0, like=(C, tab, order[:m0]), loose=loose if first is not None else 0.)
    return best


def of_colour(rgb, like):
    """Where a picture has the colours of a thing seen before. like: (colours, the table's, which of them are its own)."""
    C, tab, own = like
    v = cv2.cvtColor(cv2.GaussianBlur(rgb, (3, 3), 0), cv2.COLOR_RGB2LAB).astype(np.float32)
    return np.isin(np.linalg.norm(v[:, :, None] - np.r_[C, tab[None]][None, None], axis=3).argmin(2), own)


def held(rgb, before, c, yaw, size, like, cam=kin.HEAD):
    """How far a flat thing in the hand is from where it should be, middle at c: (along yaw, up, score). before: the picture without it."""
    size = np.asarray(size, float)
    l = np.array([np.cos(yaw), np.sin(yaw)])
    P = corners(c[:2], yaw, size, c[2] - TABLE - size[2] / 2)
    new = np.abs(cv2.GaussianBlur(rgb, (3, 3), 0).astype(int) - cv2.GaussianBlur(before, (3, 3), 0)).max(2) > 25
    k = Crop(rgb, cam, about(cam, P, 60), of_colour(rgb, like) & new)

    def score(p):
        o, r = k.outline(corners(c[:2] + l * p[0], yaw, size, c[2] + p[1] - TABLE - size[2] / 2))
        return overlap(o, k.mask) + .5 * k.sharp(r) - 2 * float(np.abs(p).sum())
    if k.mask.sum() < 100:
        return 0., 0., 0.
    S = sorted(((score((a, b)), a, b) for a in np.arange(-.03, .031, .006) for b in np.arange(-.03, .031, .006)), reverse=True)[:4]
    p, v = max((climb(score, (a, b), (.004, .004)) for _, a, b in S), key=lambda f: f[1])
    return float(p[0]), float(p[1]), float(v)


def top_view(rgb, cam, b, mm=1.):
    """The upper side of a box, straightened: rows across (from -n to n), columns along; one pixel per mm."""
    L, W, H = b["size"]
    u, v = np.meshgrid(np.arange(-L / 2, L / 2, mm / 1000), np.arange(-W / 2, W / 2, mm / 1000))
    a, n = np.array([np.cos(b["yaw"]), np.sin(b["yaw"])]), np.array([-np.sin(b["yaw"]), np.cos(b["yaw"])])
    P = np.concatenate([b["c"] + u[..., None] * a + v[..., None] * n, np.full((*u.shape, 1), TABLE + H)], 2)
    q = cam.project(P).astype(np.float32)
    return cv2.remap(rgb, q[..., 0], q[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def openings(top, count):
    """Where the openings are in a top_view(): distances from its middle line to the middle of each, and their widths (metres); or None. They run along the box, side by side."""
    h, w = top.shape[:2]
    g = np.median(top[:, int(.36 * w):int(.64 * w)].astype(float).max(2), 1)
    g = cv2.GaussianBlur(g[:, None], (0, 0), 1.)[:, 0]
    best = None
    for t in np.percentile(g, np.arange(10, 80, 5)):
        d = np.r_[False, g < t, False].astype(int)
        a, b = np.flatnonzero(np.diff(d) == 1), np.flatnonzero(np.diff(d) == -1)
        R = [(i, j) for i, j in zip(a, b) if j - i >= 8 and i > 3 and j < h - 3]
        if len(R) != count:
            continue
        m, k = np.array([(i + j) / 2 - h / 2 for i, j in R]), np.array([j - i for i, j in R])
        edge = np.mean([abs(g[max(i - 2, 0)] - g[min(i + 2, h - 1)]) + abs(g[min(j + 2, h - 1)] - g[max(j - 3, 0)]) for i, j in R])
        v = edge - 3 * abs(m.mean()) - 2 * np.ptp(k)
        if best is None or v > best[0]:
            best = v, m / 1000, k / 1000, R
    if best is None:
        return None
    # lengthwise they are taken to lie in the middle of the top, so where they end tells where its middle is
    rows = np.concatenate([np.arange(i + (j - i) // 4, j - (j - i) // 4) for i, j in best[3]])
    f = cv2.GaussianBlur(np.median(top[rows].astype(float).max(2), 0)[None], (0, 0), 2.)[0]
    mid = f[int(.42 * w):int(.58 * w)].max()
    lim = (mid + np.percentile(f, 95)) / 2
    lo = next((i for i in range(w // 2, -1, -1) if f[i] > lim), None)
    hi = next((i for i in range(w // 2, w) if f[i] > lim), None)
    off = 0. if lo is None or hi is None or hi - lo < .3 * w or best[2].max() > 3 * best[2].min() else ((lo + hi) / 2 - w / 2) / 1000      # of very unequal width: not the openings
    return best[0], best[1], best[2], off


def front_view(rgb, b, end, n, mm=1.):
    u, v = np.meshgrid(np.arange(-b["size"][1] / 2, b["size"][1] / 2, mm / 1000), np.arange(0, b["size"][2], mm / 1000))
    q = kin.HEAD.project(np.r_[end[:2], TABLE] + u[..., None] * n + v[..., None] * Z).astype(np.float32)
    return cv2.remap(rgb, q[..., 0], q[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def slid(a, b):
    """Two front views, before and after something slid straight down: (how far, height of its upper edge now), metres; None when nothing has moved."""
    f = lambda v: cv2.GaussianBlur(v, (3, 3), 0).astype(int)
    a, b = f(a), f(b)
    C = np.abs(a - b).max(2) > 25
    if C.sum() < 60:
        return None
    best = 0, 0, None
    for d in range(5, 90):
        O = C[d:] | C[:-d]                                                 # its old place and its new one, d rows lower
        same = np.abs(a[d:] - b[:-d]).max(2)
        plain = np.minimum(np.abs(a[d:] - b[d:]).max(2), np.abs(a[:-d] - b[:-d]).max(2))           # but both have changed
        good = (same < 20) & (plain > 25)
        v = good.sum() - .3 * (O & (same > 40)).sum()
        if v > best[0]:
            best = v, d, good
    if best[2] is None:
        return None
    r = np.flatnonzero(cv2.morphologyEx(best[2].astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).sum(1) >= 6)
    return (best[1] / 1000, r[-1] / 1000) if len(r) else None


def filled(before, now, b, gaps, wide=.018):
    """How much has changed in and beside each opening in the top of a box: [(in it, beside it)], 0..1."""
    a, c = [cv2.GaussianBlur(top_view(v, kin.HEAD, b), (3, 3), 0).astype(int) for v in (before, now)]
    d = np.abs(a - c).max(2) > 30
    h, w = d.shape
    y = np.arange(h) - h / 2
    far = np.min([np.abs(y - 1000 * g) for g in gaps], 0) > 1000 * wide
    return [(d[np.abs(y - 1000 * g) < 1000 * wide / 2][:, int(.3 * w):int(.7 * w)].mean(), d[far][:, int(.2 * w):int(.8 * w)].mean()) for g in gaps]


class Slotter:
    def overlook(self, P, arms=ARMS, top=.12, apart=None):
        """Best (cost, arm, joints, camera) to see all points P at once with a hand camera from above, the fingers clear of a thing `top` high. apart: a place to keep well away from, for a second view."""
        c, best = P.mean(0), None
        for arm in arms:
            b = kin.BASE[arm][:2]
            f0 = np.arctan2(*(c[:2] - b)[::-1])
            C, M = [], []
            for turn, back, up, tilt, flip in itertools.product((0, -.6, .6, -1.2, 1.2, -1.8, 1.8, 2.4, -2.4, 3.1), (.0, .04, .08, .12), (.05, .09, .13, .17), np.deg2rad((0, 15, 30)), (1, -1)):
                f = np.array([np.cos(f0 + turn), np.sin(f0 + turn), 0.])
                R = grasp_R([-f[1], f[0], 0], f, tilt)
                C.append(np.r_[c[:2] - back * f[:2], TABLE + top + up])
                M.append(np.stack([R[:, 0], flip * R[:, 1], np.cross(R[:, 0], flip * R[:, 1])], 1))
            q, ok = solve(arm, C, M, [self.last()[0][arm]] + list(SEEDS))
            for i in np.flatnonzero(ok):
                cam = kin.wrist(arm, q[i])
                u, d = cam.project(P), cam.depth(P)
                out = np.maximum(0, np.maximum(np.r_[20 - u[:, 0], 20 - u[:, 1]], np.r_[u[:, 0] - 620, u[:, 1] - 400])).max()
                if d.min() < .08 or out > 60 or (apart is not None and np.linalg.norm(cam.pos - apart) < .13):
                    continue
                v = float(np.abs(q[i] - self.last()[0][arm]).max() + out / 8 + 3 * d.mean() + 12 * (1 - cam.R[2, 2]))
                if best is None or v < best[0]:
                    best = v, arm, q[i], cam
        return best

    def stare(self, P, top, arms=ARMS, apart=None):
        """Go there and take the picture: (rgb, camera) or None."""
        w = self.overlook(P, arms, top, apart)
        if w is None:
            return None
        _, arm, q, _ = w
        self.joints(arm, q, 1.)
        self.hold(arm, 1., 5)
        yield
        rgb = self.picture(f"cam_{arm}_wrist")
        q = np.asarray(self.obs["state"][f"{arm}_arm_joint_state"], float)
        if self.dump:
            np.savez_compressed(f"{self.dump}_t{self.t}_{arm}.npz", rgb=rgb, q=q)
        return rgb, kin.wrist(arm, q), arm

    def into_slots(self, a, T):
        """Flat things standing on edge in a row, to be put into a box with openings in its top. Returns False when the picture shows no such thing."""
        flat = lambda n: n.noun in SIZES and min(SIZES[n.noun]) < .25 * sorted(SIZES[n.noun])[1]
        if a.on is None or len(a.things) != 1 or not flat(a.things[0]):
            return False
        large = lambda T: sorted((t for t in T if t.mask is not None and t.base is None and t.mask.sum() > 800), key=lambda t: -t.mask.sum())[:4]
        W = large(T)
        if len(W) < 2:                                                     # both were taken for one thing: the parts it was made of
            W = [copy.copy(t) for t in large(self.pieces)]
            for t, u in zip(W, large(self.pieces)):
                t.mask = np.any([t.mask, *(o.mask for o in self.pieces if o.base is u and o.mask is not None)], 0)
            if len(W) < 2:
                return False
        s = np.array(sorted(SIZES[a.things[0].noun], reverse=True))[[0, 2, 1]]
        R = [(r, t) for t in W for r in [plates(self.first, t.mask, s)] if r]
        for r, t in R:
            self.log(event="upright", at=t.xy, count=r["count"], score=r["score"], size=r["size"], step=r["step"])
        r, t = max(R, key=lambda v: v[0]["score"], default=(None, None))
        if r is None or r["score"] < 1.:
            return False
        o = max((u for u in W if u is not t), key=lambda u: u.mask.sum())
        g = np.array(sorted(SIZES[a.on.noun][:2], reverse=True) + [SIZES[a.on.noun][2]]) if a.on.noun in SIZES else np.array([.25, .18, .15])
        b = box(self.first, o.mask, g)
        self.log(event="slots", things=r, box=b)
        first, near = self.first, r
        P = corners(r["c"], r["yaw"], (r["size"][0], r["count"] * r["step"], r["size"][2]), r["z0"])
        va = yield from self.stare(P[P[:, 2] > TABLE + r["z0"] + r["size"][2] / 2], r["size"][2] + r["z0"] + .01)
        if va:
            self.joints(va[2], ASIDE[va[2]], 1.)
        Q = corners(b["c"], b["yaw"], b["size"])
        Q = Q[Q[:, 2] > TABLE + b["size"][2] / 2]
        vb = None
        for room in (.2, .1, 0.):                                          # with some room: its place is only roughly known
            vb = vb or (yield from self.stare(Q + room * (Q - Q.mean(0)), b["size"][2]))
        if vb:
            self.joints(vb[2], ASIDE[vb[2]], 1.)
        yield
        want = a.things[0].count or 1
        if va:
            for k in (r["body"], *(m for m in (1, 2, 3) if m != r["body"])):              # which colours belong to it may have been guessed wrong
                q = plates(first, t.mask, s, [va[:2]], dict(r, body=k))
                if q and (k == r["body"] or q["score"] > near["score"]):
                    near = q
                if q and near["score"] > 1.2:
                    break
            if near.get("loose", 0) > .006:                                # how high it stands does not show from there: from another side too
                P = corners(near["c"], near["yaw"], (near["size"][0], near["count"] * near["step"], near["size"][2]), near["z0"])
                more = yield from self.stare(P[P[:, 2] > TABLE + near["z0"] + near["size"][2] / 2], near["size"][2] + near["z0"] + .02, apart=va[1].pos)
                self.log(event="second_look", loose=near["loose"], z0=near["z0"], c=near["c"], seen=bool(more))
                if more:
                    self.joints(more[2], ASIDE[more[2]], 1.)
                    near = plates(first, t.mask, s, [va[:2], more[:2]], near) or near
            r = near
        if vb:
            b, gap = find_box(first, o.mask, g, vb[:2], want)
        else:                                                              # taken to lie evenly
            gap = 0, ((np.arange(want) + .5) / want - .5) * b["size"][1], None, 0.
        self.log(event="slots", things=r, box=b, openings=gap[1], wide=gap[2], sure=gap[0], off=gap[3])
        b = dict(b, c=b["c"] + gap[3] * np.array([np.cos(b["yaw"]), np.sin(b["yaw"])]), size=b["size"] - [2 * abs(gap[3]), 0, 0])           # one end was right, the other too far out
        self.slotted = b
        left = [0, r["count"] - 1] if want > 1 and r["count"] > 1 else [0 if r["count"] == 1 else r["count"] - 1]
        left += [i for i in range(r["count"]) if i not in left]
        free = list(gap[1])
        for i in left[:want + 2]:
            if not free:
                break
            way = self.slot_way(r, i, b, free)
            if way is None:
                self.log(event="no_plan", do="slot", piece=i)
                continue
            if (yield from self.slot_go(way, r)):
                free.remove(way["free"])
        self.home()
        yield
        return True

    def slot_way(self, r, i, b, free):
        """How to bring plate i of the row r into one of the openings of the box b: with one hand, or from hand to hand."""
        L, D, H = r["size"]
        along = lambda w: np.array([np.cos(w), np.sin(w), 0.])
        l0, l1 = along(r["yaw"]), along(b["yaw"])
        n0, n1 = np.cross(Z, l0), np.cross(Z, l1)
        l0s, l1s = l0 * np.sign(l0[1] or 1), l1 * np.sign(l1[1] or 1)          # away from the robot: the hand comes from its side
        c = np.r_[r["c"], TABLE + r["z0"] + H / 2] + n0 * r["step"] * (i - (r["count"] - 1) / 2)
        top = TABLE + b["size"][2]
        half = max(L, H) / 2
        reach = lambda f: min(half / max(np.cos(f), np.sin(f)), 1.23 * half) - .022                # from the middle back to the fingertips, which take the last two centimetres
        hand = lambda l, f, sg: np.stack([np.cos(f) * l - np.sin(f) * Z, sg * np.cross(Z, l), np.cross(np.cos(f) * l - np.sin(f) * Z, sg * np.cross(Z, l))], 1)
        lift = Z * max(.06, top + .05 - (c[2] - H / 2))
        F, q0 = np.deg2rad((45, 60, 35, 27, 72)), self.last()[0]
        # Rolled half over on the way, a hand that points down by f turns the plate by twice that in its own plane: level again only at 45 degrees, its length upright then
        level = lambda f, s0, s1: s0 == s1 or abs(f - np.pi / 4) < .01 and abs(L - H) < .015
        best = None

        def take(M, f):
            k = M[:, 0] * reach(f)
            return [c - k - M[:, 0] * .06, c - k, c - k + lift], [M] * 3

        def put(M, f, d):
            k = M[:, 0] * reach(f)
            e = np.r_[(b["c"] + n1[:2] * d), top + H / 2]
            return [e - k + Z * .045, e - k - Z * .45 * H, e - k - Z * .45 * H - M[:, 0] * .07 + Z * .02], [M] * 3
        for arm in ARMS:
            C, K = [], []
            for f, s0, s1, d in itertools.product(F, (1, -1), (1, -1), free):
                if not level(f, s0, s1):
                    continue
                A, B = hand(l0s, f, s0), hand(l1s, f, s1)
                p, m = take(A, f)
                P, M = put(B, f, d)
                C.append((p + P, m + M))
                K.append((f, d))
            Q, ok, far = chains(arm, np.array([v[0] for v in C]), np.array([v[1] for v in C]), q0[arm], 1.8, (3,))
            for j in np.flatnonzero(ok):
                v = far[j] + .5 * abs(K[j][0] - np.pi / 4)
                if best is None or v < best["cost"]:
                    best = dict(cost=v, arm=arm, P=C[j][0], M=C[j][1], Q=Q[j], free=K[j][1], n=3)
        if best and best["cost"] < 9:
            self.log(event="slot_way", piece=i, at=c, **{k: best[k] for k in ("cost", "arm", "free")})
            return best
        one = "left" if c[0] < b["c"][0] else "right"
        two = "right" if one == "left" else "left"
        mids = [(np.array([x, y, 1.0]), np.array([np.cos(w), np.sin(w), 0.])) for x in (0, -.06, .06, .12, -.12) for y in (-.12, -.05, -.20) for w in np.deg2rad((0, 25, 50, -25, 180, 205, 230, 155))]
        C, K = [], []
        for (j, (m, d)), f, s0, s1 in itertools.product(enumerate(mids), F, (1, -1), (1, -1)):
            if not level(f, s0, s1):
                continue
            p, m0 = take(hand(l0s, f, s0), f)
            B = hand(d, f, s1)
            C.append((p + [m - B[:, 0] * reach(f)], m0 + [B]))
            K.append((j, f))
        QA, okA, fA = chains(one, np.array([v[0] for v in C]), np.array([v[1] for v in C]), q0[one], 1.8, (3,))
        D, J = [], []
        for (j, (m, d)), f, s0, s1, o in itertools.product(enumerate(mids), F, (1, -1), (1, -1), free):
            if not level(f, s0, s1):
                continue
            B = hand(-d, f, s0)
            g = m - B[:, 0] * reach(f)
            P, M = put(hand(l1s, f, s1), f, o)
            D.append(([g - B[:, 0] * .07, g, *P], [B, B, *M]))
            J.append((j, f, o))
        QB, okB, fB = chains(two, np.array([v[0] for v in D]), np.array([v[1] for v in D]), q0[two], 1.8, (2,))
        a1, b1 = {}, {}
        for K_, ok, f, out in ((K, okA, fA, a1), (J, okB, fB, b1)):
            for v in np.flatnonzero(ok):
                j, w = K_[v][0], f[v] + .5 * abs(K_[v][1] - np.pi / 4)
                if j not in out or w < out[j][0]:
                    out[j] = w, v
        j = min(a1.keys() & b1.keys(), key=lambda j: a1[j][0] + b1[j][0], default=None)
        if j is None:
            return best
        x, y = a1[j][1], b1[j][1]
        pair = dict(cost=a1[j][0] + b1[j][0], arm=one, other=two, P=C[x][0], M=C[x][1], Q=QA[x], P2=D[y][0], M2=D[y][1], Q2=QB[y], free=J[y][2], n=4)
        if best and best["cost"] < pair["cost"] + 2:
            pair = best
        self.log(event="slot_way", piece=i, at=c, **{k: pair[k] for k in ("cost", "arm", "free", "other") if k in pair})
        return pair

    def slot_go(self, w, r):
        """Fetch it, see whether the hand holds something, and bring it there."""
        arm, P, M, Q = w["arm"], w["P"], w["M"], w["Q"]
        D = r["size"][1]
        wide, loose = grip(.5 * min(r["step"], D + .010)), grip(D / 2 + .013)
        for o in ARMS:                                        # the other hand out of the way
            if o != arm and np.abs(self.last()[0][o] - ASIDE[o]).max() > .05:
                self.joints(o, ASIDE[o], 1.)
        self.joints(arm, Q[0], wide)
        self.hold(arm, wide, 2)
        self.line(arm, P[1], M[1], wide, .009)
        self.hold(arm, wide, 2)
        self.close(arm, wide)
        self.line(arm, P[2], M[2], 0., .012)
        yield
        if not self.holds(arm, .004):
            self.log(event="slipped", arm=arm)
            self.hold(arm, 1., 3)
            self.joints(arm, ASIDE[arm], 1.)
            return False
        if "other" in w:
            two, P2, M2, Q2 = w["other"], w["P2"], w["M2"], w["Q2"]
            together(self, lambda: (self.joints(arm, Q[3], 0., .09), self.hold(arm, 0., 3)), arm, lambda: self.joints(two, Q2[0], loose), two)
            self.line(two, P2[1], M2[1], loose, .009)
            self.hold(two, loose, 2)
            self.close(two, loose)
            for g in np.linspace(0, loose, 4)[1:]:
                self.hold(arm, float(g), 1)
            self.hold(arm, loose, 1)
            self.line(arm, P[3] - M[3][:, 0] * .07, M[3], loose, .012)
            p, m = P2[2:], M2[2:]
            self.line(two, P2[1] + Z * .04, M2[1], 0., .010)
            together(self, lambda: self.joints(two, Q2[2], 0., .055), two, lambda: self.joints(arm, ASIDE[arm], 1.), arm)
            arm = two
        else:
            p, m = P[3:], M[3:]
            self.joints(arm, Q[3], 0., .07)
        self.hold(arm, 0., 2)
        self.line(arm, p[1], m[1], 0., .008)
        self.hold(arm, 0., 3)
        for g in np.linspace(0, loose, 4)[1:]:
            self.hold(arm, float(g), 1)
        self.hold(arm, loose, 2)
        self.line(arm, p[2], m[2], loose, .014)
        yield
        return True

    def close(self, arm, g):
        for v in np.linspace(g, 0, 5)[1:]:
            self.hold(arm, float(v), 1)
        self.hold(arm, 0., 3)

    def lever_ways(self, end, l, n, top, out):
        """Ways to come down along the end of a box with closed fingers, the best first: (cost, arm, hand, places, joints)."""
        W, low, e = [], TABLE + .035, end - l * out
        for room in (.006, -.012):
            C, K = [], []
            for dip, side, roll in itertools.product(np.deg2rad((18, 25, 33, 40, 48)), np.deg2rad((0, 20, -20, 40, -40, 60, -60, 75, -75)), np.deg2rad((0, 180, 90, -90, 45, -45, 135, -135))):
                f = np.cos(side) * l + np.sin(side) * n
                a, u = np.cos(dip) * f - np.sin(dip) * Z, np.cross(Z, f)
                u = np.cos(roll) * u + np.sin(roll) * np.cross(a, u)
                M = np.stack([a, u, np.cross(a, u)], 1)
                H = np.r_[e[:2], low] + HAND @ M.T                             # the wide part of the hand must pass the box and stay off the table
                if (H[:, 2] < TABLE + .01).any() or ((H - end) @ l > -room)[H[:, 2] < top + .01].any():
                    continue
                C.append(([e - l * .06 + Z * (top + .03), e + Z * (top - .005), e + Z * (top - .06), e + Z * low, e - l * .07 + Z * (TABLE + .09)], M))
                K.append(4 * abs(dip - .65) + 2.5 * abs(side) + 1.5 * abs(np.sin(roll)))
            for arm in ARMS if C else ():
                Q, ok, far = chains(arm, np.array([c[0] for c in C]), np.array([[c[1]] * 5 for c in C]), self.last()[0][arm])
                W += [(far[m] + K[m], arm, C[m][1], C[m][0], Q[m]) for m in np.flatnonzero(ok)]
            if W:
                break
        out, seen = [], []
        for w in sorted(W, key=lambda w: w[0]):                            # each direction once
            if all(np.dot(w[2][:, 0], v) < .999 for v in seen):
                seen.append(w[2][:, 0])
                out.append(w)
        return out

    def push_lever(self, b):
        """A lever on the end of a box that points to the robot: push it down with closed fingers, each time a little deeper than the picture has shown it to follow, until a deeper push moves it no further. (Deeper at once, and the finger slips past it and throws it up again.)"""
        l = np.array([np.cos(b["yaw"]), np.sin(b["yaw"]), 0.])
        l = l * np.sign(l[1] or 1)
        n, top = np.cross(Z, l), TABLE + b["size"][2]
        end = np.r_[b["c"], 0] - l * b["size"][0] / 2
        self.clear_arms()
        yield
        before, out, best, depth, k = self.face(b, end, n), .014, 0., top - .101, 0
        tried, unseen, free, had = [], 0, None, 0.
        for _ in range(8):
            W = self.lever_ways(end + n * (0, .009, -.009)[k % 3], l, n, top, out)
            if not W:
                self.log(event="no_plan", do="lever", out=out)
                out += .003
                k += 1
                continue
            _, arm, M, P, Q = min(W, key=lambda w: w[0] + 6 * max([w[2][:, 0] @ v for v in tried], default=0.))         # where something was in the way: from another side
            other = "right" if arm == "left" else "left"
            if np.abs(self.last()[0][other] - ASIDE[other]).max() > .05:
                self.joints(other, ASIDE[other], 1.)
            self.joints(arm, Q[0], 0.)
            self.line(arm, P[1], M, 0., .010)
            self.hold(arm, 0., 3)
            yield
            place = lambda: kin.fk(arm, np.asarray(self.obs["state"][f"{arm}_arm_joint_state"], float))[0]
            z, low, lag, e, shift, end_of_it = P[1][2], [], [], P[1].copy(), [.004, .008, .012, -.003], ""
            push = 1.                                                      # how hard it presses: how far ahead of the finger the place is that it is told to go to
            if free and free[0] == k and z > free[1]:                      # the way is known to be free down to here: quickly
                z = free[1]
                self.line(arm, np.r_[e[:2] + .006 * l[:2], z], M, 0., .007)
                self.hold(arm, 0., 2)
                yield
            for _ in range(200):
                now = place()[2]
                low.append(now)
                lag.append(now - z)
                deep = now < top - .047                                    # below the edge of the box, on the lever: lightly, or the finger slips under it and lifts it again
                if now < max(depth, TABLE + .024):
                    end_of_it = "deep"
                    break
                stuck = len(low) > 5 and low[-5] - now < .001 and lag[-1] > (.008 if deep else .016) * push
                if stuck and push < 4. and (deep or not shift):            # a lever that has begun to go down can be stiff: harder. Higher up the finger has met an edge: farther out first
                    push += 1.
                    low, lag = [], []
                    stuck = False
                if stuck and (not shift or self.t > 1250 or now < top - .07):
                    end_of_it = "stuck"
                    break
                if stuck:                                                  # up a little, and down again a little nearer or farther
                    e[2] = now + .012
                    self.line(arm, e, M, 0., .006)
                    e[:2] = (P[1] - l * shift.pop(0))[:2]
                    self.line(arm, e, M, 0., .006)
                    self.hold(arm, 0., 3)
                    yield
                    z, low, lag = e[2], [], []
                    continue
                z = max(z - (.007 if not deep else .004 if now > top - .09 else .003), now - (.010 if deep else .02) * push, depth - .014 * push)
                p = np.r_[e[:2] + min(.006, max(top - .03 - z, 0)) * l[:2], z]             # once past the edge closer to the wall: a lever may be short
                n0 = len(self.queue)
                self.line(arm, p, M, 0., .0025)
                self.hold(arm, 0., max(0, 5 - len(self.queue) + n0))
                yield
            p = place()
            foot = p[2]
            self.line(arm, p, M, 0., .004)
            self.line(arm, p - M[:, 0] * .08, M, 0., .008)                 # out along the finger itself: that lifts nothing, whether it is above or below the lever
            self.home()                                                    # every press may have been the last one needed: the hands go back as if it was, and only then look again
            yield
            if self.t > 1345:                                              # no time for another
                break
            self.clear_arms()
            yield
            now = self.face(b, end, n)
            at = slid(before, now)
            self.log(event="lever", arm=arm, out=out, push=push, low=foot, top=top, why=end_of_it, depth=depth, side=k % 3, lag=lag[-1:], at=at)
            d = at[0] if at else 0.
            unseen += not d and end_of_it == "deep"
            free = (k, foot + .012) if end_of_it == "deep" else None
            if unseen > 2:                                                 # the picture does not tell: from another side
                unseen, k = 0, k + 1
            if end_of_it != "deep":
                tried.append(M[:, 0])
            if d > best + .003:                                            # it has followed: deeper, or, where something is in the way, beside that
                best, had = d, foot if end_of_it != "deep" else 9.
                if end_of_it == "deep":
                    depth -= .008
                else:
                    k += 1
            elif end_of_it == "deep" and best and d > best - .005:         # deeper than before (well deeper, if something was in the way then), and it has not followed: that is the end of its way
                if foot < had - .006:
                    break
                depth -= .008
            elif end_of_it == "deep" and best and d:                       # drawn up again on the way out: from another side
                tried.append(M[:, 0])
                k += 1
            elif end_of_it != "deep" and best and k >= 3:                  # nowhere any deeper
                break
            elif not best or end_of_it != "deep":                          # not met at all, or something in the way
                k += 1
                if not d and end_of_it == "deep":
                    out = max(out - .003, .005)
        self.home()
        yield

    def face(self, b, end, n, mm=1.):
        """The end of a box that points to the robot, straightened: row 0 is the table, one pixel per mm."""
        rgb = self.picture().copy()
        if self.dump:
            np.savez_compressed(f"{self.dump}_t{self.t}_head.npz".replace("wrist_", "head_"), rgb=rgb)
        return front_view(rgb, b, end - .014 * np.cross(n, Z), n, mm)

    def clear_arms(self):
        A = [a for a in ARMS if np.abs(self.last()[0][a] - ASIDE[a]).max() > .05]
        if len(A) == 2:
            together(self, lambda: self.joints(A[0], ASIDE[A[0]], 1.), A[0], lambda: self.joints(A[1], ASIDE[A[1]], 1.), A[1])
        elif A:
            self.joints(A[0], ASIDE[A[0]], 1.)
