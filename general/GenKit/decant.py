"""Several pours in one sentence: who pours into what is settled for all of them together, everything is measured in one picture, and all pours are planned before the first one starts.

The arms share the work: while one still pours or puts back, the other may fetch what comes next, as long as the two keep clear of each other.
"""
import itertools

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment, minimize

from . import eyes, kin, shape, whole
from .base import ARMS, HOME, UP, grip
from .reach import QMAX, QMIN, SIDE_SEEDS, Path, about, frame

TABLE = .765
Z = np.array([0, 0, 1.])
W24 = np.linspace(0, 2 * np.pi, 24, endpoint=False)
RING = np.c_[np.cos(W24), np.sin(W24)]
ROOM = .006                      # the balls are rounder than the hand: so deep is not a touch yet
LIMIT = 780                     # all of it should be over by then


class Flask:
    """Something upright and round: where it stands, its height, and its radius at any height."""

    def __init__(self, xy, z, r, fit):
        self.xy, self.z, self.r, self.fit = np.asarray(xy, float), np.asarray(z, float), np.asarray(r, float), fit
        self.height, self.lip, self.wide = float(self.z[-1]), float(self.r[-1]), float(self.r.max())

    def at(self, z):
        return np.interp(z, self.z, self.r)

    def hold(self):
        """Where to take it: by a straight neck long enough for the fingers, a good way up, else around its body above the middle."""
        H, z = self.height, np.arange(.03, self.height - .02, .003)
        r = self.at(z)
        room = lambda q: self.at(np.arange(q - .016, q + .017, .004))
        ok = [q for q, s in zip(z, r) if s < .037 and np.ptp(room(q)) < .12 * s + .0015]
        neck = [q for q in ok if self.at(q) < .6 * self.wide and q > .5 * H]
        if neck:
            return float(neck[0] + .35 * (neck[-1] - neck[0]))
        return float(min(ok, key=lambda q: abs(q - .6 * H))) if ok else None


def _pix(P):
    return kin.HEAD.project(P)


def unshade(rgb, m, others=None):
    """The outline without the shadow and the shine it throws on the table: what is there has the tint of the table, not that of the thing. others: everything that is not table."""
    lab = cv2.cvtColor(np.float32(cv2.GaussianBlur(rgb, (0, 0), .8)) / 255, cv2.COLOR_RGB2LAB)
    core = cv2.erode(m.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    if core.sum() < 100:
        return m
    near = (cv2.dilate(m.astype(np.uint8), np.ones((61, 61), np.uint8)) > 0) & ~(cv2.dilate((m if others is None else m | others).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
    if near.sum() < 100:
        return m
    cv2.setRNGSeed(1)
    pal = [cv2.kmeans(lab[q][:, 1:].reshape(-1, 2).copy(), k, None, (3, 30, .3), 2, cv2.KMEANS_PP_CENTERS)[2] for q, k in ((core, 2), (near, 3))]
    d = [np.linalg.norm(lab[..., None, 1:] - p[None, None], axis=3).min(2) for p in pal]
    if min(np.linalg.norm(a - b) for a in pal[0] for b in pal[1]) < 9:             # much the same tint: no telling
        return m
    out = m & (d[0] < 1.3 * d[1])
    out = cv2.morphologyEx(out.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, l, st, _ = cv2.connectedComponentsWithStats(out)
    if n < 2:
        return m
    i = 1 + int(st[1:, 4].argmax())
    c = np.zeros_like(out)
    cv2.drawContours(c, cv2.findContours((l == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, 1, -1)
    return (c > 0) & m if c.sum() > .6 * m.sum() else m


def stand_fit(m, see, usual=None):
    """The round standing thing whose picture this outline is (head camera): foot, height, radii. An outline spoiled by a shadow at the foot does little harm: nothing that stands tapers to a point there."""
    y, x = np.nonzero(m)
    P = kin.unproject(np.c_[x, y].astype(float), TABLE)[:, :2]
    d = P.mean(0) - [0, -.41]
    d /= np.linalg.norm(d)
    u = P @ d
    foot = P[u < np.percentile(u, 6)].mean(0) + .03 * d
    top = 1.35 * usual[2] if usual is not None else .32
    b = shape.turned([shape.View(kin.HEAD, m, see)], foot, reach=.045, top=float(np.clip(top, .08, .36)), wide=.065)
    if b is None:
        return None
    x0, y0, x1, y1 = x.min() - 12, y.min() - 12, x.max() + 13, y.max() + 13
    M, V = [np.pad(a.astype(np.uint8), 20)[y0 + 20:y1 + 20, x0 + 20:x1 + 20] > 0 for a in (m, see)]
    n, F = M.sum(), np.array([0, .12, .3, .45, .55, .65, .75, .85, 1.])

    def cost(p):
        c, H, r = p[:2] / 100, p[2] / 100, np.maximum(p[3:] / 100, .002)
        if not .03 < H < .4:
            return 9.
        Q = np.concatenate([np.repeat((c + RING * r[:, None, None]), 1, 0), np.broadcast_to((TABLE + F * H)[:, None, None], (len(F), 24, 1))], 2)
        q = _pix(Q.reshape(-1, 3)).reshape(len(F), 24, 2) - (x0, y0)
        a = np.zeros(M.shape, np.uint8)
        for i in range(len(F) - 1):
            cv2.fillConvexPoly(a, cv2.convexHull(np.float32(np.r_[q[i], q[i + 1]]) * 8).round().astype(np.int32), 1, shift=3)
        a = (a > 0) & V
        i = (a & M).sum()
        big = r[:5].max()
        return 1 - i / max(n + a.sum() - i, 1) + .5 * max(0, .92 - r[0] / big) + .3 * max(0, .92 - r[1] / big) + .01 * np.abs(np.diff(r, 2)).sum() / big

    best = None
    z, r = b[3], b[2]
    for q in ([1., 1.], [.94, 1.], [.88, 1.]):
        H = float(z[-1]) * q[0]
        c = b[1] + d * float(z[-1] - H) * np.linalg.norm(b[1] - [0, -.41]) / .5          # lower and further back looks much the same
        R = np.interp(F * z[-1], z, r)
        R[:3] = np.maximum(R[:3], .9 * R[:5].max())
        p0 = np.r_[c * 100, H * 100, R * 100]
        s = minimize(cost, p0, method="Nelder-Mead", options=dict(maxfev=900, initial_simplex=np.vstack([p0, p0 + np.diag(np.r_[.8, .8, 1., np.full(len(F), .35)])])))
        s = minimize(cost, s.x, method="Nelder-Mead", options=dict(maxfev=500, initial_simplex=np.vstack([s.x, s.x - np.diag(np.r_[.4, .4, .6, np.full(len(F), .2)])])))
        if best is None or s.fun < best.fun:
            best = s
    p = best.x / 100
    return Flask(p[:2], F * p[2], np.maximum(p[3:], .002), 1 - best.fun)


def rim_fit(m, see, slope, ratio):
    """An open low vessel from above: its rim is a real edge all the way round. ratio: usual height to radius, for from here a higher one looks like a larger one further off. Returns (share on an edge, xy, radius, height)."""
    y, x = np.nonzero(m)
    r, w = .05, np.linspace(0, 2 * np.pi, 72, endpoint=False)
    ring = np.c_[np.cos(w), np.sin(w)]
    for _ in range(4):
        P = kin.unproject(np.c_[x, y].astype(float), TABLE + ratio * r)[:, :2]
        c, r = np.median(P, 0), float(np.sqrt(cv2.contourArea(cv2.convexHull(np.float32(P * 1000))) / np.pi) / 1000)

    def score(Q):
        P = np.concatenate([Q[:, None, :2] + Q[:, 2, None, None] * ring, np.repeat(TABLE + ratio * Q[:, 2, None, None], 72, 1)], 2)
        u = _pix(P.reshape(-1, 3)).reshape(len(Q), 72, 2)
        t = np.roll(u, -1, 1) - np.roll(u, 1, 1)
        nrm = np.stack([t[..., 1], -t[..., 0]], -1) / np.maximum(np.linalg.norm(t, axis=-1, keepdims=True), 1e-6)
        i = u.round().astype(int).clip(0, [639, 479])
        ok = see[i[..., 1], i[..., 0]]
        e = np.minimum(np.abs((slope[i[..., 1], i[..., 0]] * nrm).sum(-1)), 1.) * ok
        v = _pix(np.concatenate([Q[:, None, :2] + .88 * Q[:, 2, None, None] * ring, P[..., 2:]], 2).reshape(-1, 3)).reshape(len(Q), 72, 2).round().astype(int).clip(0, [639, 479])
        inside = m[v[..., 1], v[..., 0]].mean(1)                       # just inside the rim everything belongs to the outline
        return e.sum(1) / np.maximum(ok.sum(1), 24) + .6 * inside + 1.5 * np.minimum(Q[:, 2] / r - 1, 0)

    rng = np.random.default_rng(0)
    Q = np.r_[[[*c, r]], np.c_[c + rng.uniform(-.035, .035, (6000, 2)), r * rng.uniform(.72, 1.06, 6000)]]
    s = score(Q)
    top = Q[np.argsort(-s)[:16]]
    for k in (.006, .003, .0015, .0007):
        N = np.r_[top, np.repeat(top, 50, 0) + rng.normal(0, k, (800, 3))]
        s = score(N)
        top = N[np.argsort(-s)[:16]]
    b = top[0]
    return float(score(b[None])[0]), b[:2].copy(), float(b[2]), float(ratio * b[2])


def _smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


class Tip:
    """One pour with one arm: take the vessel from the side, tip it about the hand's own direction with its lip kept over one point, stand it back where it was.

    d: horizontal direction of the hand; turn: how far the hand turns on the way over; dip: its slope downwards; sg: to which side it tips; face: how the hand is rolled about its own direction. Its camera sticks out on one side: upside down at first it is out of the way when the vessel is tipped, but the wrist reaches that only nearly."""
    LIFT, AWAY, DEEP, NEAR, BACK, CLEAR = .055, .09, .010, .03, .006, .055
    TILTS = ((60, 104, 4.), (104, 150, 1.5))

    def __init__(self, arm, f, hold, dst, top, d, turn, dip, sg, face=0.):
        self.arm, self.f, self.hold, self.dst, self.top, self.turn, self.sg, self.roll = arm, f, hold, np.asarray(dst, float), top, turn, sg, face
        self.up, self.down = f.height - hold, hold
        self.side = np.array([d[1], -d[0], 0]) * sg
        self.a = np.cos(dip) * d - np.sin(dip) * Z
        self.M = about(self.a, face) @ frame(self.a, self.side)
        self.G = np.r_[f.xy, TABLE + hold] + self.DEEP * self.a
        self.og = grip(float(f.at(hold)) + .016)
        s1 = kin.rot(2, turn) @ self.side
        self.p0 = f.xy + f.lip * self.side[:2]
        self.p1 = self.dst - self.BACK * s1[:2]
        self.axis = self.M.T @ Z                             # the vessel's direction in the hand

    def low(self, th, spare=0.):
        """Lowest lip that keeps the foot well off the table."""
        return TABLE + self.CLEAR + spare + (self.up + self.down) * np.cos(th) + max(0., float(self.f.r[0]) - self.f.lip) * np.sin(th)

    def height(self, th, spare=0.):
        return max(self.top + self.NEAR, self.low(th, spare))

    def hand(self, xy, th, lipz, yaw=1.):
        """Hand pose with the lip at (xy, lipz), the vessel tipped by th and the hand turned by this share of its turn."""
        Q = kin.rot(2, self.turn * yaw)
        s = Q @ self.side
        T = about(np.cross(Z, s), th)
        E = T @ Q @ self.M
        return np.r_[xy, lipz] - T @ (self.f.lip * s + self.up * Z) + self.DEEP * E[:, 0], E

    def keys(self):
        """The poses that decide whether it can be done at all."""
        H = [(self.G - self.AWAY * self.a, self.M), (self.G, self.M), (self.G + [0, 0, self.LIFT], self.M)]
        z0 = TABLE + self.f.height + self.LIFT
        th0 = np.deg2rad(self.TILTS[0][0])
        H.append(self.hand((self.p0 + self.p1) / 2, th0 / 2, max((z0 + self.height(th0)) / 2, self.low(th0 / 2)), .5))
        return H + [self.hand(self.p1, np.deg2rad(t), self.height(np.deg2rad(t))) for t in (60, 82, 104, 127, 150)]

    def path(self, q0, wait):
        """All of it from the place in front of the vessel on. Marks: lifted, over (about to flow), upright (flow over), end."""
        p = Path(self.arm, q0, self.og)
        M, G, f = self.M, self.G, self.f
        th0, z0 = np.deg2rad(self.TILTS[0][0]), TABLE + f.height + self.LIFT
        p.line(G, M, self.og, .012).hold(2).hold(5, 0.).hold(2)
        p.line(G + [0, 0, self.LIFT], M, 0., .010)
        self.lifted = len(p)
        n = int(1.3 * (max(np.linalg.norm(self.p1 - self.p0) / .013, th0 / .055, abs(self.height(th0) - z0) / .012, abs(self.turn) / .06, 1) + 1))

        def across(I):
            for i in I:
                v = _smooth(i / n)
                if p.ok:
                    p.pose(*self.hand(self.p0 + (self.p1 - self.p0) * v, th0 * v, max((1 - v) * z0 + v * self.height(th0), self.low(th0 * v)), v), 0.)
        across(range(1, n + 1))
        self.over = len(p)
        for lo, hi, st in self.TILTS:
            for t in np.deg2rad(np.arange(lo, hi, st)):
                if p.ok:
                    p.pose(*self.hand(self.p1, t, self.height(t)), 0.)
        self.waits = len(p)
        p.hold(wait)
        for t in np.deg2rad(np.arange(self.TILTS[-1][1], self.TILTS[0][0], -5.)):
            if p.ok:
                p.pose(*self.hand(self.p1, t, self.height(t, .014)), 0.)
        a = len(p)
        across(range(n - 1, -1, -1))
        self.upright = a + int(.6 * n)                       # well under thirty degrees by then
        self.free = len(p)
        p.line(G, M, 0., .008).hold(4).hold(5, self.og).hold(2)
        p.line(G - self.AWAY * self.a, M, self.og, .014)
        return p

    def balls(self):
        """The vessel as balls in the hand's own directions: (centre, radius)."""
        h = np.linspace(.012, self.f.height - .006, 9)
        r = np.maximum(self.f.at(h), .008)
        return np.array([self.axis * (z - self.hold) for z in h]) - [self.DEEP, 0, 0], r


def body(arm, out, tip=None):
    """The arm, its fingers and what it holds as balls at every step: centres (steps, balls, 3) and radii (steps, balls)."""
    Q, g = np.array([s[0] for s in out]), np.array([s[1] for s in out])
    p, w, t, R = kin.chains(arm, Q)
    half = (np.maximum(0., .054 * g - .01) + .006)[:, None]
    f = [t - R[:, :, 0] * b + R[:, :, 1] * e * half for b in (0., .03, .05) for e in (1, -1)]
    X, r = np.concatenate([p[:, :7], p[:, 9:], np.stack(f, 1)], 1), np.r_[w[:7], w[9:], np.full(6, .010)]
    r = np.tile(r, (len(Q), 1))
    if tip is not None:
        c, b = tip.balls()
        X = np.concatenate([X, t[:, None] + np.einsum("nij,kj->nki", R, c)], 1)
        r = np.concatenate([r, np.where((g < .05)[:, None], b[None], -9.)], 1)
    return X, r


def into(B, things, margin=.004):
    """How deep (metres) these balls get into standing things (x, y, radius, height), per step."""
    X, r = B
    if not len(things):
        return np.zeros(len(X))
    C = np.asarray(things, float)
    side = C[:, 2] + r[..., None] - np.hypot(X[..., None, 0] - C[:, 0], X[..., None, 1] - C[:, 1])
    over = TABLE + C[:, 3] + r[..., None] - X[..., None, 2]
    return np.maximum(0., np.minimum(side, over).reshape(len(X), -1).max(1) + margin)


def between(A, B):
    """How deep two arms get into each other, per step (both given for the same steps, or one of them for a single step)."""
    d = np.linalg.norm(A[0][:, :, None] - B[0][:, None], axis=3)
    return np.maximum(0., (A[1][:, :, None] + B[1][:, None] - d).reshape(len(d), -1).max(1))


class Decanter:
    def decants(self, acts):
        """The pours of a sentence that names several of them, each with its own source."""
        P = [a for a in acts if a.do == "pour"]
        if len(P) < 2 or any(a.source is None or a.on is None or a.source.many or a.on.many for a in P) or any(a.do not in ("pour", "reset", "home") for a in acts):
            return None
        return P

    # ---------- who is who ----------
    def parties(self, P):
        """[(source, goal)] outlines for all the pours, settled together: one thing plays one part. None if something is missing."""
        rgb, see = self.picture(), self.see
        self.survey()
        v = self.head.v
        key = lambda n: (str(n.noun), str(n.color), tuple(str(w) for w in n.words))
        N = {}
        for a in P:
            N.setdefault(key(a.source), (a.source, True))
            N.setdefault(key(a.on), (a.on, False))
        names = list(N.values())

        def judge(M):
            T = [eyes.thing_of(m, see, v) for m in M]
            if len(T) < len(names):
                return -99., None, T
            W = np.maximum(np.array([[self.fits_word(n, t, mv) for t in T] for n, mv in names]), 1e-4)
            r, c = linear_sum_assignment(-np.log(W))
            return float(np.log(W[r, c]).sum()), (W, list(c)), T
        M = [m for m in whole.masks(rgb, see) if m.sum() > 150]
        best = (*judge(M), M)
        for _ in range(3):                                   # two things that touch in the picture
            more = []
            for i, m in enumerate(best[3]):
                if m.sum() > 1500:
                    for C in [*whole.by_colour(rgb, m), *whole.by_neck(m)]:
                        N2 = best[3][:i] + best[3][i + 1:] + [c for c in C if c.sum() > 150]
                        more.append((*judge(N2), N2))
            top = max(more, key=lambda b: b[0], default=best)
            if top[0] < best[0] + 1.:
                break
            best = top
        s, A, T, M = best
        if A is None:
            self.log(event="parties", found=len(T), wanted=len(names))
            return None
        W, c = A
        self.log(event="parties", score=s, parts=[dict(word=f"{n.color} {n.noun}", at=T[i].xy, fit=W[k, i]) for k, ((n, _), i) in enumerate(zip(names, c))])
        at = dict(zip(N, c))
        self.crowd = [(M[i], None) for i in range(len(M)) if i not in c]
        if min(W[k, i] for k, i in enumerate(c)) < .02:
            return None
        return [(M[at[key(a.source)]], M[at[key(a.on)]]) for a in P], np.any(M, 0), rgb

    def alike(self, F, M, rgb):
        """Like things have one size: with the middle one of all measures, only the places are looked for again. A shadow makes an outline larger, hardly ever smaller."""
        H = np.array([f.height for f in F])
        if len(F) < 2 or np.ptp(H) > .2 * np.median(H):
            return F
        u = np.linspace(0, 1, 15)
        h = float(np.median(H)) if len(F) > 2 else float(H.min())
        r = np.median([f.at(u * f.height) for f in F], 0)
        out = []
        for f, m in zip(F, M):
            y, x = np.nonzero(m)
            o = np.array([x.min() - 12, y.min() - 12])
            V = self.see[max(o[1], 0):y.max() + 13, max(o[0], 0):x.max() + 13]
            o = np.maximum(o, 0)
            K = m[o[1]:o[1] + V.shape[0], o[0]:o[0] + V.shape[1]]

            def cost(c):
                Q = np.concatenate([np.asarray(c) / 100 + RING * r[:, None, None], np.broadcast_to((TABLE + u * h)[:, None, None], (15, 24, 1))], 2)
                q = _pix(Q.reshape(-1, 3)).reshape(15, 24, 2) - o
                a = np.zeros(K.shape, np.uint8)
                for i in range(14):
                    cv2.fillConvexPoly(a, cv2.convexHull(np.float32(np.r_[q[i], q[i + 1]]) * 8).round().astype(np.int32), 1, shift=3)
                a = (a > 0) & V
                return float((a & ~K).sum() + .35 * (K & ~a).sum()) / max(K.sum(), 1)
            best = min((minimize(cost, np.asarray(f.xy) * 100 + d, method="Nelder-Mead", options=dict(maxfev=120, initial_simplex=[np.asarray(f.xy) * 100 + d + e for e in ([0, 0], [.8, 0], [0, .8])])) for d in ([0, 0], [0, 1.5], [0, -1.5])), key=lambda s: s.fun)
            g = Flask(best.x / 100, u * h, r, 1 - best.fun)
            self.log(event="alike", was=[*f.xy, f.height], now=[*g.xy, h], cost=best.fun)
            out.append(g)
        return out

    def mouth_into(self, n, m, everything, rgb):
        """(place, radius, height) of the mouth to pour into, and the Flask if it is a tall thing."""
        size = self.usual(n)
        y, x = np.nonzero(m)
        P = kin.unproject(np.c_[x, y].astype(float), TABLE)[:, :2]
        d = P.mean(0) - [0, -.41]
        d /= np.linalg.norm(d)
        long, wide = np.ptp(P @ d), np.ptp(P @ [-d[1], d[0]])
        if size is not None and size[2] > .8 * min(size[:2]) or size is None and long > 1.35 * wide:
            f = stand_fit(unshade(rgb, m, everything), self.see, size)
            if f is not None and f.fit > .8:
                self.log(event="goal_stands", xy=f.xy, height=f.height, radii=f.r, fit=f.fit)
                return f.xy, f.lip, f.height
        ratio = .85 * size[2] / (min(size[:2]) / 2) if size is not None else .8
        s, xy, r, h = rim_fit(m, self.see, self.head.slope, ratio)
        self.log(event="goal_rim", xy=xy, radius=r, height=h, score=s)
        return xy, r, h

    # ---------- how ----------
    def tip_ways(self, arm, f, goal, things, src, dips=(0,)):
        """The best few ways for one arm to do one pour, by reach first, then by what they touch: [(cost, Tip, joints in front of the vessel)]."""
        hold = f.hold()
        if hold is None:
            return []
        xy, r, top = goal
        T = []
        base = np.arctan2(*(f.xy - kin.BASE[arm][:2])[::-1])
        for a, turn, dip, sg, face in itertools.product(np.deg2rad(np.arange(-75, 76, 15)), np.deg2rad((0, 25, -25, 50, -50)), np.deg2rad(dips), (1, -1), np.deg2rad((0, 175, -175))):
            d = np.array([np.cos(base + a), np.sin(base + a), 0])
            T.append(Tip(arm, f, hold, xy, TABLE + top, d, turn, dip, sg, face))
        K = [t.keys() for t in T]
        n = len(T)
        rest = body("right" if arm == "left" else "left", [(HOME, 1.)])
        others = [o for k, o in enumerate(things) if k != src]
        best = np.full(n, 99.), np.zeros((n, 6))
        c, R = np.array([k[0][0] for k in K]), np.array([k[0][1] for k in K])
        for s, roll in itertools.product(SIDE_SEEDS[:3], (0, 2.8, -2.8)):
            q = np.tile(s, (n, 1))
            q[:, 0] = np.clip(np.arctan2(-(c[:, 0] - kin.BASE[arm][0]), c[:, 1] - kin.BASE[arm][1]), -2.4, 2.4)
            q[:, 5] = roll
            q, ep, er = kin.ik_batch(arm, c, R, q, 40)
            q[:, 3:] = (q[:, 3:] + np.pi) % (2 * np.pi) - np.pi
            I = np.flatnonzero((ep < .004) & (er < .04) & (q > QMIN).all(1) & (q < QMAX).all(1))
            q = q[I]
            way, cost = [q], .2 * np.abs(q).max(1) if len(I) else np.zeros(0)
            for j in range(1, len(K[0])):
                if not len(I):
                    break
                was = way[-1]
                q, ep, er = kin.ik_batch(arm, np.array([K[i][j][0] for i in I]), np.array([K[i][j][1] for i in I]), was, 25)
                step = np.abs(q - was).max(1)
                good = (ep < .004) & (er < .04) & (q > QMIN).all(1) & (q < QMAX).all(1) & (step < 1.7)
                cost = (cost + step + .15 * np.maximum(0, 1 - np.minimum((q - QMIN)[:, 3:].min(1), (QMAX - q)[:, 3:].min(1)) / .3))[good]
                I, way = I[good], [w[good] for w in (*way, q)]
            for m, i in enumerate(I):                        # what it would touch in these poses
                if cost[m] >= best[0][i]:
                    continue
                B = body(arm, [(w[m], T[i].og if j < 2 else 0.) for j, w in enumerate(way)], T[i])
                v = cost[m] + 60 * max(0, into(B, others).max() - ROOM) + 40 * max(0, between(B, rest).max() - .01) + 60 * max(0, self.sunk(B).max() - .002)
                if v < best[0][i]:
                    best[0][i], best[1][i] = v, way[0][m]
        out, seen = [], 0
        for i in np.argsort(best[0]):
            if best[0][i] > 90 or seen >= 14:
                break
            t = T[i]
            p = t.path(best[1][i], 20)
            if not p.ok:
                continue
            B = body(arm, p.out, t)
            seen += 1
            deep, floor = into(B, others), self.sunk(B)
            c = len(p) / 100 + .1 * best[0][i] + 60 * max(0, deep.max() - ROOM) + 8 * deep.max() + .05 * (deep > ROOM).sum() + 60 * floor.max() + 40 * max(0, between(B, rest).max() - .01) - .3 * min(p.slack, .3)
            out.append((float(c), t, best[1][i], float(deep.max()), float(floor.max())))
            if sum(w[3] < ROOM and w[4] < .003 for w in out) > 2:
                break
        if dips == (0,) and not any(w[3] < ROOM and w[4] < .004 for w in out):
            out += self.tip_ways(arm, f, goal, things, src, (12, 24))
        return sorted(out, key=lambda w: w[0])[:2]

    @staticmethod
    def sunk(B):
        """How deep hand and fingers get into the table, per step."""
        return np.maximum(0., TABLE + .003 + B[1] - B[0][..., 2])[:, 7:21].max(1)

    def leg(self, arm, q0, g0, q1, g1, things):
        """Joint move that brushes nothing: straight, or over a raised point."""
        best = None
        for via in ([], [UP[arm]], [(q0 + q1) / 2 + [0, -.25, .1, 0, 0, 0]], [(q0 + q1) / 2 + [0, -.5, .2, 0, 0, 0]]):
            p = Path(arm, q0, g0)
            for q in (*via, q1):
                p.joints(q, g1, .16)
            if not p.ok and via:
                continue
            c = len(p) / 100 + 60 * into(body(arm, p.out), things).max()
            if best is None or c < best[0] - .02:
                best = c, p.out
        return best[1]

    def timetable(self, arms, W, things, wait):
        """One way of sharing the pours between the arms, as early as the order and the other arm allow: (steps, joints per arm, marks) or None."""
        now = {a: (HOME, 1.) for a in ARMS}
        line = {a: [] for a in ARMS}
        shape_ = {a: None for a in ARMS}                     # the same as balls
        upright, marks = 0, []
        for k, arm in enumerate(arms):
            _, tip, q1 = W[k][arm][:3]
            o = "right" if arm == "left" else "left"
            p = tip.path(q1, wait)
            if not p.ok:
                return None
            a = self.leg(arm, *now[arm], q1, tip.og, things)
            tail = []
            if k + 1 == len(arms) or arms[k + 1] != arm:
                tail = self.leg(arm, p.q, p.g, HOME, 1., things)
            out = a + p.out + tail
            B = body(arm, out, tip)
            n0, c, over, up = len(line[arm]), len(a) + tip.lifted, len(a) + tip.over, len(a) + tip.upright
            other = shape_[o] if shape_[o] is not None else body(o, [(HOME, 1.)], tip)
            m = len(other[0])
            found = None
            for late in range(0, 400, 5):                    # start later, or wait with the vessel lifted
                for pause in ((0,) if late else range(0, 260, 5)):
                    if n0 + late + over + pause < upright:
                        continue
                    i = np.r_[np.arange(c), np.full(pause, c - 1), np.arange(c, len(out))]
                    t = np.minimum(np.arange(len(i)) + n0 + late, m - 1)
                    if between((B[0][i], B[1][i]), (other[0][t], other[1][t])).max() < .012:
                        end = n0 + late + len(i)
                        if found is None or end < found[0] - 3:
                            found = end, late, pause, i
                        break
                if found is not None and late > 40:
                    break
                if found is not None and found[0] <= n0 + late + len(out):
                    break
            if found is None:
                return None
            _, late, pause, i = found
            still = [now[arm]] * late
            line[arm] += still + [out[j] for j in i]
            X = body(arm, [now[arm]], tip)
            S = (np.concatenate([np.repeat(X[0], late, 0), B[0][i]]), np.concatenate([np.repeat(X[1], late, 0), B[1][i]]))
            old = shape_[arm]
            if old is not None:
                S = np.concatenate([old[0], S[0]]), np.concatenate([old[1], S[1]])
            shape_[arm] = S
            now[arm] = line[arm][-1]
            marks.append(dict(arm=arm, start=n0 + late, lifted=n0 + late + c, over=n0 + late + over + pause, upright=n0 + late + up + pause, end=n0 + late + len(i)))
            upright = marks[-1]["upright"] + 3
        return max(len(v) for v in line.values()), line, marks

    def do_decant(self, P, acts):
        """False: it could not be planned as a whole."""
        got = None
        for k in range(2):
            if k:
                self.aside()
                yield
                self.see = self.clear if self.clear is not None else self.see
            got = self.parties(P)
            if got is not None:
                break
        if got is None:
            return False
        pairs, everything, rgb = got
        src = {}
        for m, _ in pairs:
            src.setdefault(id(m), m)
        masks = [unshade(rgb, m, everything) for m in src.values()]
        noun = {id(m): a.source for (m, _), a in zip(pairs, P)}
        F = [stand_fit(m, self.see, self.usual(noun[i])) for m, i in zip(masks, src)]
        if any(f is None for f in F):
            return False
        for f in F:
            self.log(event="stands", xy=f.xy, height=f.height, radii=f.r, fit=f.fit, hold=f.hold())
        if len({str(a.source.noun) for a in P}) == 1:
            F = self.alike(F, masks, rgb)
        F = dict(zip(src, F))
        G = {}
        for (_, m), a in zip(pairs, P):
            if id(m) not in G:
                G[id(m)] = self.mouth_into(a.on, m, everything, rgb)
        order = list(F)
        things = [(*f.xy, f.wide, f.height) for f in F.values()] + [(*xy, r, h) for xy, r, h in G.values()]
        W = []
        for (s, g), a in zip(pairs, P):
            i = order.index(id(s))
            w = {arm: self.tip_ways(arm, F[id(s)], G[id(g)], things, i) for arm in ARMS}
            W.append({arm: v[0] for arm, v in w.items() if v})
            self.log(event="ways", source=F[id(s)].xy, into=G[id(g)][0], **{arm: [[*q[:1], *q[3:], np.rad2deg(q[1].turn), *q[1].a, q[1].sg, np.rad2deg(q[1].roll)] for q in v] for arm, v in w.items() if v})
            if not W[-1]:
                self.log(event="no_plan", src=F[id(s)].xy, dst=G[id(g)][0])
                return False
        best, left = None, LIMIT - self.t
        for wait in (60, 48, 36, 26, 18):                    # as long over the goal as the time allows
            for arms in itertools.product(*[list(w) for w in W]):
                t = self.timetable(arms, W, things, wait)
                if t is not None:
                    bad = sum(60 * (max(0, w[a][3] - ROOM) + w[a][4]) for w, a in zip(W, arms))
                    if best is None or t[0] + 100 * bad < best[0]:
                        best = t[0] + 100 * bad, t, wait, arms
            if best is not None and best[1][0] < left:
                break
            if wait != 18:
                keep, best = best, None
                if keep is None:
                    break
        if best is None:
            return False
        n, line, marks = best[1]
        self.log(event="decant", steps=n, wait=best[2], arms=best[3], marks=marks)
        for a in ARMS:
            line[a] += [line[a][-1] if line[a] else (HOME, 1.)] * (n - len(line[a]))
        stops = sorted([(min(5 * (m["lifted"] // 5 + 1), n), k) for k, m in enumerate(marks)] + [(n, None)], key=lambda v: v[0])
        i = 0
        for j, k in stops:
            self.queue += [({a: line[a][q][0] for a in ARMS}, {a: line[a][q][1] for a in ARMS}) for q in range(i, j)]
            i = j
            if not self.queue:
                continue
            yield
            if k is None:
                break
            arm, wide = marks[k]["arm"], float(np.ravel(self.obs["state"][f"{marks[k]['arm']}_ee_joint_state"])[0]) * .088
            want = 2 * float(W[k][arm][1].f.at(W[k][arm][1].hold))
            self.log(event="held", arm=arm, width=wide, want=want)
            if wide < .4 * want:                             # it slipped away: the other hand ends what it is doing, then all that is left is planned again
                o = "right" if arm == "left" else "left"
                end = next((m["end"] for m in marks[:k] if m["arm"] == o and m["end"] > j), None)
                n1 = len(self.queue)
                self.hold(arm, W[k][arm][1].og, 3)
                q, _ = (v[arm] for v in self.last())
                p, M = kin.fk(arm, q)[:2]
                self.line(arm, p - M[:, 0] * .09, M, W[k][arm][1].og, .014)
                self.home(arm)
                rest = [v[0][arm] for v in self.queue[n1:]], [v[1][arm] for v in self.queue[n1:]]
                self.queue = self.queue[:n1]
                for q in range(max(len(rest[0]), (end or j) - j)):
                    u, v = min(q, len(rest[0]) - 1), line[o][min(j + q, (end or j) - 1)] if end else (self.last()[0][o], self.last()[1][o])
                    self.queue.append(({arm: rest[0][u], o: v[0]}, {arm: rest[1][u], o: v[1]}))
                self.home()
                yield
                if self.t < LIMIT - 200:
                    again = yield from self.do_decant(P[k:], acts)
                    self.log(event="tried_again", worked=bool(again))
                return True
        self.home()
        return True
