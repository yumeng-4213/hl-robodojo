"""A thing with a bow (headphones and the like) onto a stand with a rest on a post: find the way its bow points, take one side of the bow, turn it upright,
bring it over the rest from the front and let it down until it bears."""
import itertools

import cv2
import numpy as np

from . import bows as shapes
from . import kin, whole
from .base import ARMS, SEEDS, TABLE, grip

BOWED = {"headphone", "headset", "earphone", "earmuff"}
STANDS = {"stand", "hook", "holder", "hanger", "rack", "rest"}
Z = np.array([0, 0, 1.])
NADIR = kin.HEAD.project(np.r_[kin.HEAD.pos[:2] + [0, 1e-4], 0.])          # where all upright lines meet in the head picture


def unshade(rgb, m):
    """An outline without the shadow and the table seen through it: what keeps to the table's colours, darker or as bright."""
    g = np.log(cv2.GaussianBlur(rgb, (0, 0), 1.).astype(float) + 4)
    c, light = g[..., :2] - g[..., 1:], g.mean(2)
    grow = lambda k: cv2.dilate(m.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    ring = grow(41) & ~grow(5)
    k = ring.copy()
    for _ in range(4):                                              # the table's colour changes a little with its brightness
        w = np.linalg.lstsq(np.c_[light[k], np.ones(k.sum())], c[k], rcond=None)[0]
        e = np.abs(c - (light[..., None] * w[0] + w[1])).max(2)
        s = max(1.5 * np.median(e[k]), .03)
        k = ring & (e < 3 * s)
    out = m & ~((e < 3 * s) & (light < np.percentile(light[ring], 70)))
    n, q, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(out.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))
    return np.isin(q, [i for i in range(1, n) if st[i, 4] > .02 * m.sum()])


def groups(rgb, m):
    """What of an outline may be one thing: all of it, its parts that lie close together; without the shadow, or only without thin tails."""
    out = []
    for v in (unshade(rgb, m), cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0):
        out.append(v)
        for link in (7, 3, 1):
            n, q = cv2.connectedComponents(cv2.dilate(v.astype(np.uint8), np.ones((link, link), np.uint8)))
            out += [v & (q == i) for i in range(1, n)] if n > 2 else []
    return out


def without(m, other):
    """An outline without what another thing covers: the largest part that is left."""
    y, x = np.nonzero(other)
    hull = np.zeros(m.shape, np.uint8)
    cv2.fillConvexPoly(hull, cv2.convexHull(np.int32(np.c_[x, y])), 1)
    if not (m & (hull > 0)).any():
        return m
    n, q, st, _ = cv2.connectedComponentsWithStats((m & (cv2.dilate(hull, np.ones((9, 9), np.uint8)) == 0)).astype(np.uint8))
    return q == 1 + int(st[1:, 4].argmax()) if n > 1 else m & False


def bow(mask, z=.02, cell=.002):
    """A lying thing whose two ends are bent towards each other: dict(foot: middle of the gap between the ends, way: from there to the crown of the bow,
    across, high: distance foot - crown, side: function(share of the height, -1 | 1) -> distance of the outer edge from the axis, score) or None."""
    y, x = np.nonzero(mask)
    if len(y) < 300:
        return None
    P = kin.unproject(np.c_[x, y].astype(float), TABLE + z)[:, :2]
    lo = P.min(0) - .03
    n = ((P.max(0) + .03 - lo) / cell).astype(int)
    gx, gy = np.meshgrid(lo[0] + np.arange(n[0]) * cell, lo[1] + np.arange(n[1]) * cell)
    uv = kin.HEAD.project(np.stack([gx, gy, np.full(gx.shape, TABLE + z)], -1)).astype(np.float32)
    m = cv2.remap(mask.astype(np.float32), uv[..., 0], uv[..., 1], cv2.INTER_LINEAR) > .5
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    c = [v[:, 0] for v in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0] if cv2.contourArea(v) > 20]
    if not c:
        return None
    c = np.concatenate(c).astype(float)
    H = cv2.convexHull(np.float32(c))[:, 0]
    full = np.zeros(m.shape, np.uint8)
    cv2.fillConvexPoly(full, H.astype(np.int32), 1)
    (hy, hx), (my, mx) = np.nonzero(full), np.nonzero(m & full)
    light = np.array([hx.mean() - mx.mean(), hy.mean() - my.mean()])         # the ends are the heavy part, the bow is mostly air
    light /= max(np.linalg.norm(light), 1e-6)
    C = []
    for a, b in zip(H, np.roll(H, -1, 0)):
        L = np.linalg.norm(b - a)
        if L * cell < .03:
            continue
        t, mid = (b - a) / L, (a + b) / 2
        v = np.array([-t[1], t[0]])
        v = v * np.sign((c.mean(0) - mid) @ v)
        k = (c - a) @ t
        D = [((c[np.abs(k - q * L) < 2] - a) @ v).min() for q in (.4, .5, .6) if (np.abs(k - q * L) < 2).any()]
        best = (0., v, mid)
        for w, off in itertools.product(np.deg2rad(np.arange(-24, 25, 3)), np.arange(-10, 11, 2)):           # alike on both sides of the axis
            d = np.array([v[0] * np.cos(w) - v[1] * np.sin(w), v[0] * np.sin(w) + v[1] * np.cos(w)])
            R, p = 2 * np.outer(d, d) - np.eye(2), mid + off * t
            r = cv2.warpAffine(full, np.float32(np.c_[R, p - R @ p]), full.shape[::-1])
            iou = (r & full).sum() / (r | full).sum()
            if iou > best[0]:
                best = (iou, d, p)
        C.append((best[0] + 3 * float(np.clip(np.median(D) * cell if D else 0, 0, .03)) + .15 * float(best[1] @ light), best[1], best[2]))
    if not C:
        return None
    s, u, p = max(C, key=lambda v: v[0])
    W, p = lo + c * cell, lo + p * cell
    ax = np.array([u[1], -u[0]])
    v, w = (W - p) @ u, (W - p) @ ax
    high = float(np.percentile(v, 98))

    def side(share, e):
        k = np.abs(v - share * high) < .003
        return float((e * w[k]).max()) if k.any() else None
    return dict(foot=p, way=u, across=ax, high=high, side=side, score=s, outline=W)


def near_edge(rgb, post):
    """The near lower edge of the plate a post stands on, as a line in the picture (something may lie against it): (point, direction along) or None.
    Below it the table, above it the plate's front, which is darker, above that its lit upper face."""
    g = cv2.GaussianBlur(rgb, (0, 0), 1.).astype(float).mean(2)
    lit = lambda P, z: g[tuple(np.clip(np.round(kin.HEAD.project(np.concatenate([P, np.full((*P.shape[:-1], 1), TABLE + z)], -1))).astype(int), 0, (639, 479))[..., ::-1].transpose(-1, *range(P.ndim - 1)))]
    a, D, h = (v.ravel() for v in np.meshgrid(np.deg2rad(np.arange(-40, 41, 2)), np.arange(.07, .145, .0025), (.015, .02, .025, .03), indexing="ij"))
    n = np.stack([np.sin(a), -np.cos(a)], 1)                                  # it faces the robot more or less
    d = np.stack([-n[:, 1], n[:, 0]], 1)
    t = np.linspace(-.048, .048, 17)
    P = lambda k: post + (n * (D + k)[:, None])[:, None] + t[None, :, None] * d[:, None]
    low = np.clip((lit(P(.006), 0.) - lit(P(0.), .006)) / 25, -.5, 1)           # table against front
    up = np.zeros(low.shape)
    for z in np.unique(h):
        up[h == z] = lit(P(-.008)[h == z], z)
    top = np.clip((up - lit(P(0.), .010)) / 40, -.5, 1)
    v = low.mean(1) + top.mean(1)
    i = int(v.argmax())
    return (post + n[i] * D[i], d[i], float(v[i])) if v[i] > .8 else None


def thin_post(g):
    """The longest thin dark line that stands upright, whatever the outlines say: (length, first and last distance from the point under the camera, direction) or None."""
    dark = (cv2.GaussianBlur(g, (0, 0), .8).max(2) < 75)
    A, r = np.deg2rad(np.arange(-180, 180, .2)), np.arange(60, 640)
    at = lambda w: dark[np.clip(np.round(NADIR[1] + r * np.sin(A[:, None]) + w * np.cos(A[:, None])).astype(int), 0, 479), np.clip(np.round(NADIR[0] + r * np.cos(A[:, None]) - w * np.sin(A[:, None])).astype(int), 0, 639)]
    x, y = NADIR[0] + r * np.cos(A[:, None]), NADIR[1] + r * np.sin(A[:, None])
    ok = at(0) & ~at(9) & ~at(-9) & (x > 12) & (x < 627) & (y > 12) & (y < 340)
    c = np.zeros(len(A), int)
    best = (0, 0, 0)
    for j in range(len(r)):
        c = np.where(ok[:, j], c + 1, 0)
        i = int(c.argmax())
        if c[i] > best[0]:
            best = (int(c[i]), i, j)
    n, i, j = best
    if n < 35:
        return None
    k = [i]                                                                  # the middle of the lines that show it as well
    k += [m for m in range(max(i - 15, 0), min(i + 16, len(A))) if ok[m, j - n + 1:j + 1].mean() > .9]
    a = A[int(round(np.mean(k)))]
    return n, float(r[j - n + 1]), float(r[j]), np.array([np.cos(a), np.sin(a)])


def post_of(rgb, masks):
    """A stand: a thin upright post, its foot plate in front of it and a rest on top. dict(post, middle, along: the plate's long side, top) or None."""
    g, best = cv2.GaussianBlur(rgb, (0, 0), .8).astype(float), None
    at = lambda p: g[np.clip(np.round(p[:, 1]).astype(int), 0, 479), np.clip(np.round(p[:, 0]).astype(int), 0, 639)]
    for i, m in enumerate(masks):
        y, x = np.nonzero(m)
        if not 80 < len(y) < 6000:
            continue
        d = np.c_[x, y] - NADIR
        a, r, dark = np.arctan2(d[:, 1], d[:, 0]), np.hypot(*d.T), g[y, x].max(1) < 60
        if dark.sum() < 40:
            continue
        a0 = np.median(a[dark])
        k = dark & (np.abs(a - a0) * r < 8)
        if k.sum() < .6 * dark.sum():
            continue
        u, s = np.array([np.cos(a0), np.sin(a0)]), np.arange(r[k].min() - 60, r[k].max() + 90)
        v = at(NADIR + s[:, None] * u).max(1)
        lo = hi = int(np.median(r[k]) - s[0])
        while lo > 0 and v[lo - 1] < 75:
            lo -= 1
        while hi < len(s) - 1 and v[hi + 1] < 75:
            hi += 1
        if hi - lo > 25 and (best is None or hi - lo > best[0]):
            best = (hi - lo, i, s[lo], s[hi], u)
    if best is None:
        k = thin_post(g)
        if k is None:
            return None
        best = (k[0], -1, *k[1:])
    _, i, r0, r1, u = best
    post = kin.unproject((NADIR + r0 * u)[None], TABLE + .025)[0, :2]
    F = []                                                          # the near edge of the plate
    for j, m in enumerate(masks):
        if j != i and m.sum() < 8000:
            c = np.flatnonzero(m.sum(0) > 0)
            b = np.array([np.flatnonzero(m[:, k])[-1] for k in c])
            E = kin.unproject(np.c_[c, b].astype(float), TABLE)[:, :2]
            e = np.linalg.norm(E.mean(0) - post)
            if e < .16 and len(c) > 25:
                F.append((e, E))
    L = near_edge(rgb, post)
    if L:
        n = np.array([-L[1][1], L[1][0]])
        L = L[0] + .005 * n * np.sign((L[0] - post) @ n), L[1], L[2]         # an outline takes the shadow in as well
    if F:
        E = min(F, key=lambda f: f[0])[1]
        E = E[len(E) // 8: len(E) - len(E) // 8]
        d, q = cv2.fitLine(np.float32(E * 1000), cv2.DIST_HUBER, 0, .01, .01).ravel().reshape(2, 2)
        q = q / 1000
    if L and (not F or np.linalg.norm((L[0] - q) @ np.array([-d[1], d[0]])) > .02 or abs(d @ L[1]) < .97):          # something else lies in or against the outline
        q, d, _ = L
    elif not F:
        return None
    n = np.array([-d[1], d[0]])
    n = n * np.sign((q - post) @ n)                                 # from the post to the near edge
    post = post - n * .005                                          # its near face was seen
    middle = post + n * ((q - post) @ n) * .37                      # what hangs there is meant to hang over the plate, whose near edge is seen with its shadow; the rest begins at the post
    v = cv2.GaussianBlur(rgb, (0, 0), 1.).astype(float)             # the far end of the rest: the strongest change on the way on
    s = np.arange(r1 + 28, r1 + 70)
    p = NADIR + s[:, None] * u
    v = v[np.clip(np.round(p[:, 1]).astype(int), 0, 479), np.clip(np.round(p[:, 0]).astype(int), 0, 639)]
    r2 = s[3 + int(np.linalg.norm(v[6:] - v[:-6], axis=1).argmax())]
    ray = kin.unproject((NADIR + (r1 + .6 * (r2 - r1)) * u)[None], TABLE)[0] - kin.HEAD.pos
    k = (np.r_[middle, 0] - kin.HEAD.pos)[:2] @ n / (ray[:2] @ n)
    return dict(post=post, middle=middle, along=d.astype(float), top=float(kin.HEAD.pos[2] + k * ray[2]), px=(r0, r1, r2))


def find(rgb, see):
    """The stand and what may be the thing with a bow, best first: (stand, [(score, bow, outline)])."""
    masks = whole.masks(rgb, see)
    S = post_of(rgb, masks)
    B = sorted(Desk.bows(rgb, masks, S), key=lambda v: -v[0])
    if not B or B[0][0] < 1.06:                                              # no clear outline: the picture itself
        T = post_of(rgb, [without(m, B[0][2]) for m in masks]) or S if B else S
        away = [(*(T["middle"] * (1 - k) + T["post"] * k), .10) for k in (0, 1)] if T else []
        W = shapes.seek(rgb, away)
        if W:
            v, b = W[0]
            near = [k for k in B if np.linalg.norm((k[1]["foot"] + k[1]["way"] * k[1]["high"] / 2) - (b["foot"] + b["way"] * b["high"] / 2)) < .05 and k[1]["way"] @ b["way"] > .9]
            if near:                                                         # both say the same: the outline is measured, the other a general shape
                B = near[:1]
            elif v > .75:
                m = np.zeros(rgb.shape[:2], np.uint8)
                cv2.fillConvexPoly(m, cv2.convexHull(np.int32(np.round(kin.HEAD.project(np.c_[b["outline"], np.full(len(b["outline"]), TABLE + .015)])))), 1)
                B = [(v, b, m > 0)]
    if B:
        S = post_of(rgb, [without(m, B[0][2]) for m in masks]) or S
    return S, B


class Desk:
    DROOP = np.deg2rad(16)
    CLEAR = .036                    # how far above the rest the bow comes in
    WRIST = 3.12                                                  # the wrist ends there

    def hang_bow(self, a, T):
        """Up to three goes: what slipped out of the hand is looked for again."""
        used = []
        for go in range(3):
            if go:
                T = yield from self.scene()
            v = yield from self.hang_once(T, used)
            if v is None:
                return go > 0 or getattr(self, "no_way", False)              # then the time is better spent on what else is asked
            if v:
                return True
        return True

    def hang_once(self, T, used):
        """True: it hangs; False: it was not held; None: no way."""
        rgb = self.first
        S, B = find(rgb, self.see)
        self.log(event="bow", stand=S and {k: S[k] for k in ("post", "middle", "along", "top", "px")}, found=[[s, *b["foot"], *b["way"], b["high"]] for s, b, _ in B])
        S = self.rest_seen = S or getattr(self, "rest_seen", None)           # what fell may lie in front of it
        if S is None or not B:
            return None
        b = max(B, key=lambda v: v[0])[1]
        g = self.bow_way(b, S, used)
        far = g is not None and abs(S["middle"][0]) > .12 and (S["middle"][0] < 0) != (g["arm"] == "left")
        if (g is None or far) and (yield from self.bring_near(b, S)):    # the arm from the other side has to reach across to the rest: better laid nearer for the other one
            return False                                                # the next go
        if g is None:
            self.log(event="no_plan", do="hang")
            self.no_way = True                                          # seen, but out of reach
            return None
        used.append((g["arm"], g["side"], g["lean"]))
        self.log(event="hang", arm=g["arm"], side=g["side"], src=g["src"], to=g["to"], cost=g["cost"], lean=g["lean"])
        if not (yield from self.hang_it(g)):
            return False
        x, y = np.int32(kin.HEAD.project(np.r_[S["middle"], S["top"]]))      # what hangs there covers the rest: does the picture show anything new
        a, b = (v[max(y - 20, 0):y + 20, max(x - 20, 0):x + 20].astype(float) for v in (rgb, self.picture()))
        new = float((np.abs(a - b).max(2) > 25).mean()) if a.size else 1.
        self.log(event="hangs", new=new)
        if new < .12:
            self.laden, self.pole = [], None
            return False
        return True

    @staticmethod
    def bows(rgb, masks, S):
        """What may be a lying thing with a bow: [(score, bow, outline)]. In a large outline, where a shadow joins it to its neighbours, only if nothing is found without."""
        for lo, hi in ((1000, 14000), (14000, 40000)):
            B = []
            for m in masks:
                for u in groups(rgb, m) if lo < m.sum() < hi else ():
                    b = bow(u) if 800 < u.sum() < 14000 else None
                    if b is not None and .10 < b["high"] < .30 and (S is None or np.linalg.norm(b["foot"] + b["way"] * b["high"] / 2 - S["middle"]) > .10):
                        B.append((b["score"] - 4 * abs(b["high"] - .19), b, u))
            if any(k[0] > .75 for k in B):
                break
        return [k for k in B if k[0] > .75]

    def bow_way(self, b, S, used=()):
        """The cheapest way to take one side of the bow, stand it up and hang it on the rest from the front."""
        u, ax, best = np.r_[b["way"], 0], np.r_[b["across"], 0], None
        share = .64
        for e in (1, -1):
            w = b["side"](share, e)
            if w is None:
                continue
            off = w - .009
            w0, w1 = b["side"](share - .07, e), b["side"](share + .07, e)
            k = float(np.clip((w1 - w0) / (.14 * b["high"]), -.7, .3)) if w0 and w1 else 0.
            o, ul = (e * ax - k * u) / np.hypot(1, k), (u + k * e * ax) / np.hypot(1, k)          # the fingers close square to the bow, else it turns in the hand
            src = np.r_[b["foot"] + b["way"] * share * b["high"] + e * b["across"] * off, TABLE + .016]
            drop = b["high"] - .012 - share * b["high"]                          # from the hand up to the underside of the crown
            for sg in (1, -1):
                al = np.r_[S["along"], 0] * sg
                fr = np.cross(al, Z)                                            # where the thing's upper face looks when it hangs
                if fr[1] > -.3:
                    continue
                sink = cv2.Rodrigues(np.cross(u, Z) / np.linalg.norm(np.cross(u, Z)) @ o * o * self.DROOP)[0]        # lifted by one side its heavy end sinks a little, about the line between the fingers
                R = np.stack([al, Z, fr], 1) @ np.stack([ax, u, Z], 1).T @ sink.T                        # turned back by that it hangs upright
                to = np.r_[S["middle"], S["top"]] + al * e * off - Z * drop - fr * .015                 # rather close to the post: on the near side it slides off the end
                for lean, f, up in itertools.product(np.deg2rad((0, 15, 30, -15)), (1, -1), (.05, -.04)):       # up: it hangs askew until it is turned, and low it would catch on the stand's foot
                    ap = -np.cos(lean) * Z + np.sin(lean) * ul
                    M0 = np.stack([ap, f * o, np.cross(ap, f * o)], 1)
                    M1 = R @ M0
                    mid = np.r_[(src[:2] + 2 * to[:2]) / 3 + fr[:2] * .10, max(TABLE + .20, to[2] + up)]
                    mid[:2] += fr[:2] * max(0., .19 - (mid - to)[:2] @ fr[:2])             # it turns upright here: well in front of the stand
                    way = [(src + Z * .08, M0), (src, M0), (src + Z * .09, M0), (mid, M1), (to + fr * .11 + Z * self.CLEAR, M1), (to + Z * self.CLEAR, M1), (to - Z * .02, M1), (to - Z * .01 + fr * .09, M1)]
                    for arm in ARMS:
                        for q0 in (self.last()[0][arm], *SEEDS):
                            q, Q, ok = q0, [], True
                            for p, M in way:
                                q, ep, er = kin.ik(arm, p, M, q)
                                if ep > .004 or er > .05 or abs(q[5]) > self.WRIST:
                                    ok = False
                                    break
                                Q.append(q)
                            if ok:
                                hop = np.abs(np.diff(np.array(Q), axis=0)).max(1)
                                if hop[2] > 2.6 or hop[3:].max() > 1.3:
                                    continue
                                c = hop.sum() + .5 * np.abs(Q[0] - self.last()[0][arm]).max() + .3 * abs(lean + np.deg2rad(15)) + .6 * (up < 0) + .3 * np.abs(np.array(Q)[:, 5]).max() + 1.5 * ((arm, e, float(np.rad2deg(lean))) in used)
                                if best is None or c < best["cost"]:
                                    best = dict(cost=float(c), rest=(S["middle"], S["top"]), arm=arm, side=e, way=way, Q=Q, src=src, to=to, fr=fr, lean=float(np.rad2deg(lean)))
                                break
        return best

    def bring_near(self, b, S):
        """No arm reaches both the thing and the rest: one that reaches the thing carries it, lying as it lies, to where it can be hung from. Returns whether it did."""
        if getattr(self, "bow_moved", False):
            return False
        to = np.sign(S["middle"][0] - b["foot"][0])
        u, ax, best = np.r_[b["way"], 0], np.r_[b["across"], 0], None
        for far, dy in ((.12, 0.), (.18, 0.), (.24, 0.), (.30, 0.), (.18, -.03), (.26, -.03)):
            d = np.array([to * far, dy])
            g = self.bow_way(dict(b, foot=b["foot"] + d), S)
            if g is None:
                continue
            for e, share, f, lean, arm in itertools.product((1, -1), (.64, .56), (1, -1), np.deg2rad((0, 15, -15)), ARMS):
                w = b["side"](share, e)
                if w is None:
                    continue
                src = np.r_[b["foot"] + b["way"] * share * b["high"] + e * b["across"] * (w - .009), TABLE + .016]
                ap, y = -np.cos(lean) * Z + np.sin(lean) * u, f * e * ax
                M = np.stack([ap, y, np.cross(ap, y)], 1)
                D = np.r_[d, 0]
                way = [src + Z * .08, src, src + Z * .07, src + D + Z * .07, src + D + Z * .004, src + D + Z * .09]
                for q0 in (self.last()[0][arm], *SEEDS):
                    q, Q = q0, []
                    for p in way:
                        q, ep, er = kin.ik(arm, p, M, q)
                        if ep > .004 or er > .05 or abs(q[5]) > self.WRIST:
                            break
                        Q.append(q)
                    if len(Q) == len(way) and np.abs(np.diff(np.array(Q), axis=0)).max() < 1.3:
                        c = np.abs(np.diff(np.array(Q), axis=0)).max(1).sum() + .5 * np.abs(Q[0] - self.last()[0][arm]).max() + g["cost"]
                        if best is None or c < best[0]:
                            best = float(c), arm, way, M, Q[0], d, g["cost"]
                        break
            if best and best[6] < 5:
                break
        self.log(event="bring_near", arm=best and best[1], by=best and best[5], cost=best and best[0])
        if best is None:
            return False
        self.bow_moved = True
        _, arm, way, M, q0, _, _ = best
        og = grip(.022)
        self.aside(ARMS[1 - ARMS.index(arm)])
        self.joints(arm, q0, og, .12)
        self.line(arm, way[1], M, og, .012)
        self.hold(arm, 0., 7)
        self.line(arm, way[2], M, 0., .012, ease=2)
        yield
        self.log(event="bow_held", width=float(np.ravel(self.obs["state"][f"{arm}_ee_joint_state"])[0]))
        self.line(arm, way[3], M, 0., .015, ease=3)
        self.line(arm, way[4], M, 0., .010, ease=2)
        self.hold(arm, og, 4)
        self.line(arm, way[5], M, og, .015)
        self.home()
        yield
        return True

    def hang_it(self, g):
        arm, W, Q, og = g["arm"], g["way"], g["Q"], grip(.022)
        o = ARMS[1 - ARMS.index(arm)]
        self.aside(o)                                                # at rest its fingers stick out into the way of what is carried across
        self.joints(arm, Q[0], og, .12)
        self.line(arm, W[1][0], W[1][1], og, .012)
        self.hold(arm, og, 1)
        yield
        if self.dump:
            np.savez_compressed(f"{self.dump}_t{self.t}_{arm}_bow.npz", rgb=self.picture(f"cam_{arm}_wrist"), head=self.picture(), q=np.asarray(self.obs["state"][f"{arm}_arm_joint_state"], float))
        self.hold(arm, 0., 8)
        self.line(arm, W[2][0], W[2][1], 0., .010, ease=2)
        yield
        held = float(np.ravel(self.obs["state"][f"{arm}_ee_joint_state"])[0])
        self.log(event="bow_held", width=held)
        if held < .002:
            self.home()
            yield
            return False
        self.line(arm, W[3][0], W[3][1], 0., .018, ease=3)
        self.hold(arm, 0., 2)                                        # it swings when the hand turns back towards the rest, and slips out if that goes fast
        self.line(arm, W[4][0], W[4][1], 0., .010, ease=4)
        yield
        if float(np.ravel(self.obs["state"][f"{arm}_ee_joint_state"])[0]) < .002:      # lost on the way
            self.log(event="bow_lost")
            self.home()
            yield
            return False
        self.hold(arm, 0., 3)
        self.line(arm, W[5][0], W[5][1], 0., .007, ease=2)
        self.hold(arm, 0., 3)
        yield
        off = lambda: kin.fk(arm, np.asarray(self.obs["state"][f"{arm}_arm_joint_state"], float))[0] - kin.fk(arm, self.last()[0][arm])[0]
        rest, down, lag = off(), 0., np.zeros(3)
        while down < self.CLEAR + .030:                              # let it down until the rest bears it
            down += .004
            self.line(arm, W[5][0] - Z * down, W[5][1], 0., .002)
            self.hold(arm, 0., 1)
            yield
            lag = off() - rest
            if lag[2] > .002:
                break
        self.log(event="bears", down=down, lag=lag, rest=rest)
        if lag[2] <= .002:                                           # nothing bears it: it is beside the rest, and would fall
            self.log(event="beside")
            self.line(arm, W[5][0], W[5][1], 0., .012)
            self.line(arm, W[4][0], W[4][1], 0., .012, ease=2)
            self.line(arm, W[3][0], W[3][1], 0., .018, ease=2)
            self.line(arm, np.r_[W[3][0][:2], TABLE + .15], W[3][1], 0., .012, ease=2)
            self.hold(arm, grip(.040), 5)
            self.line(arm, W[3][0], W[3][1], grip(.040), .018)
            self.home()
            yield
            return False
        if self.dump:
            np.savez_compressed(f"{self.dump}_t{self.t}_hung.npz", rgb=self.picture())
        og = grip(.040)
        for w in np.linspace(.1, og, 40):                      # slowly: it swings upright between the fingers, and does not swing off
            self.hold(arm, float(w), 1)
        self.hold(arm, og, 5)
        p = W[5][0] - Z * down
        self.line(arm, p + g["fr"] * .04, W[5][1], og, .005)
        self.line(arm, p + g["fr"] * .16, W[5][1], og, .010)
        self.laden = [kin.HEAD.project(np.r_[g["rest"][0], z]) for z in (g["rest"][1], TABLE + .10, TABLE)]             # this stand is taken
        e, n = np.cross(Z, g["fr"]), g["fr"]
        m = np.r_[g["rest"][0], 0.]                                  # the hand held it by one side: it hangs about the middle of the rest
        self.pole = np.array([[*(m + e * a + n * b)[:2], 0.] for a in (-.09, -.045, 0, .045, .09) for b in (-.025, .03)]), float(g["rest"][1] + .03)          # about as wide as what hangs there
        self.home()
        yield
        return True
