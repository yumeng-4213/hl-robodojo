"""A structure from boxes and boards: find the single parts, fit a box to each outline, think out what carries what, and build it from below.

Nothing here knows how many parts there are or how the result should look: long boards lie on pairs of equal supports, the longest at the bottom;
what is left over goes on top in the middle, the flattest first.
"""
import copy
import itertools
import time

import cv2
import numpy as np
from scipy.optimize import minimize

from . import kin
from .hands import Solid
from .base import ARMS

TABLE = .765


def pieces(rgb, m):
    """The single things in an outline: without shadow (the colour of the table, only darker), and apart where the colour changes."""
    lab = cv2.cvtColor(cv2.GaussianBlur(rgb, (3, 3), 0).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    ring = (cv2.dilate(m.astype(np.uint8), np.ones((21, 21))) > 0) & ~(cv2.dilate(m.astype(np.uint8), np.ones((5, 5))) > 0)
    f = rgb.astype(float) + 4
    ch = np.dstack([np.log(f[..., 0] / f[..., 1]), np.log(f[..., 2] / f[..., 1])])
    t, L = np.median(ch[ring], 0), np.percentile(lab[..., 0][ring], 75)
    table = (np.linalg.norm(ch - t, axis=2) < .30) & (lab[..., 0] < L + 6)
    solid = cv2.morphologyEx((m & ~table).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    if solid.sum() < 40:
        return [m]
    tone = own_tone(ch, lab[..., 0], m, solid > 0, t)
    if tone is not None:                                       # a side in the shade is nearer to the thing's own tone than to the table's
        solid = cv2.morphologyEx((m & (~table | tone)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    step = np.zeros(m.shape, np.float32)                       # where the colour, not the brightness, changes
    for c in range(2):
        g = cv2.GaussianBlur(ch[..., c].astype(np.float32), (3, 3), 0)
        step += np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1))
    core = (solid > 0) & (step < .9)
    n, lab_, st, _ = cv2.connectedComponentsWithStats(core.astype(np.uint8), connectivity=4)
    keep = [i for i in range(1, n) if st[i, 4] > 40]
    if not keep:
        return [solid > 0]
    near = np.stack([cv2.distanceTransform((lab_ != i).astype(np.uint8), cv2.DIST_L2, 3) for i in keep])
    who, d = near.argmin(0), near.min(0)
    look = [(float(np.median(lab[..., 0][lab_ == i])), np.median(ch[lab_ == i], 0)) for i in keep]
    shade = [k for k, (l, c) in enumerate(look) if l < np.median(lab[..., 0][ring]) - 5 and c @ t > .96 * np.linalg.norm(c) * np.linalg.norm(t) and np.linalg.norm(c) > .85 * np.linalg.norm(t)
             and any(o > l + 15 for o, _ in look)]               # the table's tone, only darker, beside something brighter: its shadow
    who[np.isin(who, shade)] = -1
    out = [(solid > 0) & (who == k) & (d < 5) for k in range(len(keep))]
    return [o for o in out if o.sum() > 50]


def own_tone(ch, light, m, solid, t):
    """Where an outline has the tone of the thing next to it rather than that of the table (t)."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(solid.astype(np.uint8), connectivity=4)
    keep = [i for i in range(1, n) if st[i, 4] > 40]
    if not keep:
        return None
    near = np.stack([cv2.distanceTransform((lab != i).astype(np.uint8), cv2.DIST_L2, 3) for i in keep])
    who, out = near.argmin(0), np.zeros(m.shape, bool)
    off = np.linalg.norm(ch - t, axis=2)
    for k, i in enumerate(keep):
        c = np.median(ch[(lab == i) & (light >= np.median(light[lab == i]))], 0)
        if np.linalg.norm(c - t) > .15:                        # (else the two cannot be told apart by tone)
            d = np.linalg.norm(ch - c, axis=2)
            out |= m & (who == k) & (near[k] < 20) & (d < .67 * off)
    return out


def draw(p, size, S=2, at=(0, 0)):
    x, y, w, l, b, h = p
    c, s = np.cos(w), np.sin(w)
    q = np.array([[l, b], [-l, b], [-l, -b], [l, -b]]) / 2 @ np.array([[c, s], [-s, c]]) + [x, y]
    uv = kin.HEAD.project(np.r_[np.c_[q, np.full(4, TABLE)], np.c_[q, np.full(4, TABLE + h)]]) - at
    m = np.zeros((size[0] * S, size[1] * S), np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull(np.round(((uv + .5) * S - .5) * 16).astype(np.int32)), 1, cv2.LINE_8, 4)
    return m > 0


def fit_box(mask):
    """(x, y, yaw of the long side, length, width, height), share: the box on the table whose picture covers the outline best."""
    y, x = np.nonzero(mask)
    a, b = max(y.min() - 12, 0), max(x.min() - 12, 0)
    mask = mask[a:y.max() + 13, b:x.max() + 13]                # (only this part of the picture)
    at = np.array([b, a], float)
    S = 2
    big = cv2.resize(mask.astype(np.uint8), None, fx=S, fy=S, interpolation=cv2.INTER_NEAREST) > 0
    P = kin.unproject(np.c_[x, y].astype(float), TABLE + .01)[:, :2]
    c = P.mean(0)
    (_, (l, w), an) = cv2.minAreaRect(np.float32((P - c) * 1000))
    l, w, an = l / 1000, w / 1000, np.deg2rad(an)
    if w > l:
        l, w, an = w, l, an + np.pi / 2

    def cost(p):
        if min(p[3:]) < .004 or max(p[3:]) > .6:
            return 2.
        d = draw(p, mask.shape, S, at)
        return 1 - (d & big).sum() / max((d | big).sum(), 1)
    best = None
    for h in (.012, .03, .05):
        for da in (0, .35, -.35):
            p0 = np.array([*c, an + da, max(l - .6 * h, .015), max(w - .6 * h, .012), h])
            T = np.diag([.008, .008, .15, .012, .012, .012])
            r = minimize(cost, p0, method="Nelder-Mead", options=dict(initial_simplex=np.vstack([p0, p0 + T]), maxiter=260, xatol=2e-4, fatol=4e-4))
            if best is None or r.fun < best.fun:
                best = r
    r = minimize(cost, best.x, method="Nelder-Mead", options=dict(initial_simplex=np.vstack([best.x, best.x + np.diag([.003, .003, .05, .004, .004, -.005])]), maxiter=300, xatol=1e-4, fatol=2e-4))
    x, y, w, l, b, h = r.x
    if b > l:
        l, b, w = b, l, w + np.pi / 2
    return np.array([x, y, (w + np.pi / 2) % np.pi - np.pi / 2, l, b, h]), 1 - r.fun


def fit_two(mask):
    """Two boxes that touch in the picture: [(box, share of its own outline, outline)] * 2 and how well both together cover the outline; None if that makes no sense."""
    y, x = np.nonzero(mask)
    uv = np.c_[x, y].astype(np.float32)
    P = kin.unproject(uv.astype(float), TABLE + .01)[:, :2]
    c = P - P.mean(0)
    a, b = max(y.min() - 12, 0), max(x.min() - 12, 0)
    m, at = mask[a:y.max() + 13, b:x.max() + 13], np.array([b, a], float)
    big = cv2.resize(m.astype(np.uint8), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST) > 0
    share = lambda d: (d & big).sum() / max((d | big).sum(), 1)
    best = None
    long = np.linalg.svd(c[::3], full_matrices=False)[2][0]
    for turn in (0, .5, -.5):                                  # cut across its length, straight or askew
        k = c @ (np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]]) @ long)
        H = np.histogram(k, np.linspace(*np.percentile(k, [25, 75]), 12))
        cut = H[1][H[0].argmin()] + .5 * (H[1][1] - H[1][0])   # where it is narrowest
        boxes = []
        for half in (k < cut, k >= cut):
            one = np.zeros(mask.shape, bool)
            one[y[half], x[half]] = True
            if one.sum() < 60:
                break
            boxes.append(fit_box(one)[0])
        if len(boxes) < 2:
            continue
        for _ in range(2):                                     # each in turn with the other one in place: one may hide a part of the other
            for i in (0, 1):
                rest = draw(boxes[1 - i], m.shape, 2, at)
                cost = lambda p: 2. if min(p[3:]) < .004 or max(p[3:]) > .6 else 1 - share(draw(p, m.shape, 2, at) | rest)
                p0 = boxes[i]
                boxes[i] = minimize(cost, p0, method="Nelder-Mead", options=dict(initial_simplex=np.vstack([p0, p0 + np.diag([.004, .004, .1, .006, .006, .006])]), maxiter=220, xatol=2e-4, fatol=4e-4)).x
        d = [draw(p, m.shape, 2, at) for p in boxes]
        q = share(d[0] | d[1])
        if min((d[0] & ~d[1]).sum(), (d[1] & ~d[0]).sum()) > .25 * big.sum() and min(min(p[3:5]) for p in boxes) > .015 and min(p[5] for p in boxes) > .008 and (best is None or q > best[1]):
            best = boxes, q
    if best is None:
        return None
    out = []
    for p in best[0]:
        x, y, w, l, e, h = p
        if e > l:
            l, e, w = e, l, w + np.pi / 2
        p = np.array([x, y, (w + np.pi / 2) % np.pi - np.pi / 2, l, e, h])
        o = mask & draw(p, mask.shape, 1)
        out.append([o, p, best[1]])
    return out, best[1]


def draw_roof(p, size, S=2, at=(0, 0)):
    """A thing with two slopes that meet in a ridge along its length."""
    x, y, w, l, b, h = p
    c, s = np.cos(w), np.sin(w)
    q = np.array([[l, b], [-l, b], [-l, -b], [l, -b], [l, 0], [-l, 0]]) / 2 @ np.array([[c, s], [-s, c]]) + [x, y]
    uv = kin.HEAD.project(np.c_[q, [TABLE] * 4 + [TABLE + h] * 2]) - at
    m = np.zeros((size[0] * S, size[1] * S), np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull(np.round(((uv + .5) * S - .5) * 16).astype(np.int32)), 1, cv2.LINE_8, 4)
    return m > 0


def fit_roof(mask, box):
    """Like fit_box, for two slopes with a ridge."""
    y, x = np.nonzero(mask)
    a, b = max(y.min() - 12, 0), max(x.min() - 12, 0)
    m = mask[a:y.max() + 13, b:x.max() + 13]
    big = cv2.resize(m.astype(np.uint8), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST) > 0

    def cost(p):
        if min(p[3:]) < .012 or max(p[3:]) > .2 or p[5] > 1.2 * p[4]:
            return 2.
        d = draw_roof(p, m.shape, 2, np.array([b, a], float))
        return 1 - (d & big).sum() / max((d | big).sum(), 1)
    best = None
    for turn, h, da in [(t, h, d) for t in (0, 1) for h in (.02, .035) for d in (0, .35, -.35)]:
        l, w = (box[3], box[4]) if not turn else (box[4], box[3])
        p0 = np.array([box[0], box[1], box[2] + turn * np.pi / 2 + da, l + .01, w + .01, h])
        q = minimize(cost, p0, method="Nelder-Mead", options=dict(initial_simplex=np.vstack([p0, p0 + np.diag([.008, .008, .15, .012, .012, .012])]), maxiter=300, xatol=2e-4, fatol=4e-4))
        if best is None or q.fun < best.fun:
            best = q
    return best.x, 1 - best.fun


def by_hue(rgb, p):
    """The outline completed by hue: a face in the shade keeps it, a shadow on the table does not have it."""
    n = np.float32(rgb) + 1
    n = n / n.sum(2, keepdims=True)
    c = np.median(n[cv2.erode(p.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0], 0)
    ring = (cv2.dilate(p.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0) & ~(cv2.dilate(p.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0)
    far = float(np.median(np.linalg.norm(n[ring] - c, axis=1))) if ring.any() else 0.
    if far < .05:                                               # hardly another colour than the table
        return p
    m = (cv2.dilate(p.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0) & (np.linalg.norm(n - c, axis=2) < .5 * far)
    k, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=4)
    if k < 2:
        return p
    m = lab == 1 + int(np.argmax(np.bincount(lab[p & m], minlength=k)[1:]))
    return m if .7 * p.sum() < m.sum() < 1.5 * p.sum() else p


def sloped(rgb, p, b, q):
    """[outline, box, share, direction of the ridge] if two slopes explain a piece better than a box does."""
    if b[3] > .12 or min(b[3:5]) < .015 or q > .945:
        return None
    m = by_hue(rgb, p)
    b0, q0 = (b, q) if m is p else fit_box(m)
    r, s = fit_roof(m, b0)
    if s < max(q, q0, .90) + .003 or not .4 < r[5] / max(min(r[3:5]), .01) < 1.3:
        return None
    x, y, w, l, d, h = r
    way = np.array([np.cos(w), np.sin(w)])
    if d > l:
        r = np.array([x, y, (w + np.pi) % np.pi - np.pi / 2, d, l, h])
    return [m, r, s, way]


def parts(rgb, masks, log=None):
    """[(box, share, mask)] of all single things; slivers are either a side face that belongs to its neighbour, or a shadow."""
    P = [[p, *fit_box(p)] for m in masks for p in pieces(rgb, m)]
    roofs = [r for r in (sloped(rgb, *p) for p in P) if r is not None]
    P = [p for p in P if not any((p[0] & r[0]).sum() > .5 * p[0].sum() for r in roofs)]
    for p in [p for p in P if p[2] < .95 and p[0].sum() > 300]:        # no box explains it: two that touch?
        two = fit_two(p[0])
        if two is not None and two[1] > max(.945, p[2] + .028):
            P = [o for o in P if o is not p] + two[0]
    good = [p for p in P if p[1][4] > .02 and p[2] > .85]
    for p in P:
        if any(p is g for g in good):
            continue
        near = cv2.dilate(p[0].astype(np.uint8), np.ones((7, 7))) > 0
        g = max(good, key=lambda g: (near & g[0]).sum(), default=None)
        if g is not None and (near & g[0]).sum() > 20:
            both = cv2.morphologyEx((g[0] | p[0]).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
            b, q = fit_box(both)
            if q > g[2] + .003 or q > .94 and q > g[2] - .004:
                g[:] = [both, b, q]
    for p in good:                                             # what no box explains well may have slopes
        p.append(None)
        if p[1][3] < .12 and p[2] < .945:
            b, q = fit_roof(p[0], p[1])
            if q > p[2] + .003:
                x, y, w, l, d, h = b
                if d > l:
                    b = np.array([x, y, (w + np.pi) % np.pi - np.pi / 2, d, l, h])
                p[1:] = [b, q, np.array([np.cos(w), np.sin(w)])]
    good += roofs
    if log:
        log(event="parts", boxes=[(p[1], p[2]) for p in good], ridges=[p[3] for p in good if p[3] is not None])
    return good


def solid(b, q, ridge=None):
    x, y, w, l, d, h = b
    X, Y = np.meshgrid(np.arange(-l / 2 + .00075, l / 2, .0015), np.arange(-d / 2 + .00075, d / 2, .0015))
    c, s = np.cos(w), np.sin(w)
    S = Solid(np.array([x, y]), np.c_[X.ravel(), Y.ravel()] @ np.array([[c, s], [-s, c]]), float(h))
    S.size, S.yaw, S.fit = (float(l), float(d)), float(w), .9
    S.slab = ridge is None and h < .4 * l
    if ridge is not None:
        S.ridge = ridge
    return S


def design(S):
    """[(thing, along, across, height, yaw)] from below upwards, relative to the middle of the site; the long side of the boards is "along"."""
    boards = sorted((s for s in S if not hasattr(s, "ridge") and s.size[0] > 2.5 * s.size[1] and s.size[0] > 4 * s.height), key=lambda s: -s.size[0])
    rest = [s for s in S if not any(s is b for b in boards)]
    like = lambda a, b: hasattr(a, "ridge") == hasattr(b, "ridge") and abs(np.log(a.size[0] / b.size[0])) < .16 and abs(np.log(a.size[1] / b.size[1])) < .2 and abs(a.height - b.height) < .008
    groups = []
    for s in sorted(rest, key=lambda s: -s.height):
        g = next((g for g in groups if like(g[0], s)), None)
        g.append(s) if g else groups.append([s])
    near = lambda a, b: abs(np.log(a.size[0] / b.size[0])) / .22 + abs(np.log(a.size[1] / b.size[1])) / .35 + min(abs(a.height - b.height) / .016, .8)          # (the height shows worst)
    for g in sorted(groups, key=len, reverse=True):               # supports come in pairs: an odd number of equal things and one that is nearly like them belong together
        if len(g) > 1 and len(g) % 2 and len(boards) * 2 > len(g):
            m = copy.copy(g[0])
            m.height, m.size = float(np.median([s.height for s in g])), tuple(np.median([s.size for s in g], 0))
            alone = [h for h in groups if len(h) == 1 and not hasattr(h[0], "ridge") and near(m, h[0]) < 1.8]
            if alone:
                h = min(alone, key=lambda h: near(m, h[0]))
                g.append(h[0])
                groups = [x for x in groups if x is not h]
    for g in groups:                                          # equal things: the middle of what was measured
        if len(g) > 1:
            h, l, d = np.median([(s.height, *s.size) for s in g], 0)
            for s in g:
                s.height, s.size = float(h), (float(l), float(d))
    if len(boards) > 1:
        t = float(np.median([b.height for b in boards]))
        for b in boards:
            b.height = t
    pillars = [s for g in groups if len(g) > 1 for s in g[:len(g) // 2 * 2]]
    plan, z, used = [], 0., []
    for b in boards:
        free = [s for s in pillars if not any(s is u for u in used)]
        g = next((g for g in groups if sum(any(s is f for f in free) for s in g) > 1), None)
        if g:
            two = sorted((s for s in g if any(s is f for f in free)), key=lambda s: s.xy[0])
            two = [two[0], two[-1]]
            used += two
            a = .5 * min(b.size[0], *(o.size[0] for o in boards)) - .5 * two[0].size[1] - .02
            across = two[0].size[0] <= b.size[1] * 1.25       # their long side across the board, if it is wide enough
            for s, k in zip(two, (-1, 1)):
                plan.append((s, k * a, 0., z, np.pi / 2 if across else 0.))
            z += two[0].height
        plan.append((b, 0., 0., z, 0.))
        z += b.height
    top = [s for s in rest if not any(s is u for u in used)]
    for s in sorted(top, key=lambda s: (hasattr(s, "ridge"), -round(np.log(s.size[0] * s.size[1]) / .4), s.height)):          # wide below, small above
        plan.append((s, 0., 0., z, None))
        z += s.height
    return plan


def corners(xy, w, l, d):
    c, s = np.cos(w), np.sin(w)
    return np.float32(np.array([[l, d], [-l, d], [-l, -d], [l, -d]]) / 2 @ np.array([[c, s], [-s, c]]) + xy)


def gap(A, B):
    """Distance between two four-cornered footprints."""
    if cv2.intersectConvexConvex(A, B)[0] > 0:
        return 0.
    return min(abs(cv2.pointPolygonTest(Q.reshape(-1, 1, 2), (float(p[0]), float(p[1])), True)) for P, Q in ((A, B), (B, A)) for p in P)


class Builder:
    @staticmethod
    def turns(s, w):
        """By how much this thing may be turned to stand right, the least first. A corner to the front never matters, a long side does."""
        a = -s.yaw if w is None else w - s.yaw
        half = np.pi / 2 if w is None and s.size[0] <= 1.4 * s.size[1] and not hasattr(s, "ridge") else np.pi
        a = (a + half / 2) % half - half / 2
        return [a, a - np.sign(a) * half] if half == np.pi else [a]

    @staticmethod
    def same_make(a, b):
        return np.abs(np.r_[a.size, a.height] - np.r_[b.size, b.height]).max() <= .006 and hasattr(a, "ridge") == hasattr(b, "ridge")

    def first_out(self, plan, site, long, deep):
        """Of parts that are alike and go to the same side, those come first that lie where the long board is going to hang over them."""
        B, plan = corners(site, 0., long, deep), list(plan)
        room = [gap(corners(s.xy, s.yaw, *s.size), B) for s, *_ in plan]
        for i, j in itertools.combinations(range(len(plan)), 2):
            if plan[i][1] * plan[j][1] > 0 and room[j] < min(room[i], .055) - .004 and self.same_make(plan[i][0], plan[j][0]):
                plan[i], plan[j], room[i], room[j] = (plan[j][0], *plan[i][1:]), (plan[i][0], *plan[j][1:]), room[j], room[i]
        return plan

    def reachable(self, sites):
        """The best site from which every part that goes up can be put in its place."""
        began, best, log, self.log_f = time.time(), None, self.log_f, None
        bad = []                                                     # which of them could not be put there last time: tried first at the next place
        self.exact = []                                              # (held as it will be held later)
        def goes(s, to, w, z):
            for self.swerve in ((0.,), (.07, -.07)):
                if any(self.plan(s, to, t, z + .002, low=True, rise=e) for t in self.turns(s, w) for e in ((.05, None) if z > .06 else (None,))):
                    return True
            return False
        try:
            for c, x, y, plan in sorted(sites, key=lambda v: v[:3]):
                n, high = 0, sorted((p for p in plan[::-1] if p[3] > .02), key=lambda p: not any(p[0] is b for b in bad[-2:]))
                for p in high:
                    s, u, v, z, w = p
                    if not goes(s, np.array([x + u, y + v]), w, z):
                        n += 1
                        bad.append(s)
                        if best is not None and n >= best[2]:
                            break
                if best is None or n < best[2]:
                    best = np.array([x, y]), c, n, plan
                if n == 0 or time.time() - began > 60:
                    break
        finally:
            self.exact, self.swerve = None, (0.,)
            self.log_f = log
        return best

    def do_build(self, a, T, acts):
        T = yield from self.scene()
        P = parts(self.first, [t.mask for t in T if t.mask is not None], self.log)
        S = [solid(b, q, e) for _, b, q, e in P]
        plan = design(S)
        self.log(event="design", parts=[dict(at=s.xy, size=s.size, height=s.height, to=(x, y, z), yaw=w) for s, x, y, z, w in plan])
        if len(plan) < 2:
            self.log(event="cannot", do="build")
            return
        long = max((s.size[0] for s, *_ in plan), default=.1)
        deep = max(s.size[1] for s, *_ in plan)
        feet = [(x, s.size) for s, x, y, z, w in plan if z == 0]
        sites = []
        for y in np.arange(-.22, .021, .01):
            for x in np.arange(-.08, .081, .02):
                c = .6 * np.hypot(x, y + .11)
                P = self.first_out(plan, np.array([x, y]), long, deep)
                for s, *_, z0, _ in P:
                    B = corners(s.xy, s.yaw, *s.size)
                    c += sum(30 * max(0, .025 - gap(corners(np.array([x + f, y]), np.pi / 2, *z), B)) for f, z in feet)       # room for what stands on the table
                    if s.size[0] < .8 * min(long, .2) and z0 > 0:                          # and nothing under the overhang that has to be fetched later
                        c += 10 * max(0, .055 - gap(corners(np.array([x, y]), 0., long, deep), B))
                sites.append((c, x, y, P))
        site, cost, lacks, plan = self.reachable(sites)
        self.log(event="site", at=site, cost=cost, lacks=lacks)
        done, usual = [], self.MARGIN
        self.clutter = [c for c in self.clutter if all(np.linalg.norm(c[0] - p) > c[1] + r for s in S for p, r, _ in self.stakes(s))]          # (the parts themselves count with their outlines)

        def put(s, i, easy=False):
            """Part s goes where the plan has its i-th. easy: only if hardly anything is touched on the way."""
            _, x, y, z, w = plan[i]
            rest = [o for o, *_ in plan[i:] if o is not s]
            self.exact = rest + done
            for room, k, turn in [(m, k, t) for m, k in ((usual, 1), (.009, 1), (.006, 1), (usual, 0), (.006, 0))[:1 if easy else 5] for t in self.turns(s, w)]:       # where it is known so well, the fingers may open less to fit between neighbours
                self.MARGIN = room
                if self.move(s, site + [x, y], turn, z + .002 * (z > 0), near=rest + (done if k else []), near1=rest, **(dict(_relay=True, easy=.006) if easy else {} if k else dict(_relay=True))):
                    return turn
            return None
        for i in range(len(plan)):
            s, x, y, z, w = plan[i]
            for j, easy in [(j, e) for e in (True, False) for j in range(i, len(plan))]:                       # hemmed in: another one just like it does as well, and leaves room for this one
                o = plan[j][0]
                if j > i and (not self.same_make(o, s) or easy and plan[i][1] * plan[j][1] < 0):          # (not so that both arms have to reach across)
                    continue
                turn = put(o, i, easy)
                if turn is not None:
                    if j > i:
                        self.log(event="instead", of=s.xy, at=o.xy)
                        plan[i], plan[j] = (o, *plan[i][1:]), (s, *plan[j][1:])
                    s = o
                    break
            else:
                self.MARGIN = usual
                self.log(event="left_out", at=s.xy)
                self.exact = None
                return
            to = site + [x, y]
            self.MARGIN = usual
            yield
            s.pts = s.pts @ np.array([[np.cos(turn), np.sin(turn)], [-np.sin(turn), np.cos(turn)]])
            s.xy, s.z0, s.yaw, s.stands = np.array(to, float), float(z), s.yaw + turn, True
            done.append(s)
        self.exact = None
        self.home()
        yield
