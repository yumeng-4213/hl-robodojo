"""Long things that lie on the table are stood up in a tall narrow container (pens in a cup)."""
import itertools
import re
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from . import cutout, inside, kin, words
from .base import ARMS, ASIDE, HOME, TABLE, expm, grasp_R, grip, solve
from .lexicon import SIZES


class Rod:
    """A long thing on the table: middle, direction, length, half width along it; `down` is the direction of the end that should point down."""

    def __init__(self, mask, rgb, thick=.007):
        mask = self.trim(mask, rgb)
        y, x = np.nonzero(mask)
        self.mask = mask
        z = TABLE + thick
        P = kin.unproject(np.c_[x, y].astype(float), z)[:, :2]
        (cx, cy), (a, b), w = cv2.minAreaRect(np.float32(P * 1000))
        w = np.deg2rad(w + (0 if a >= b else 90))
        d = np.array([np.cos(w), np.sin(w)])
        n = np.array([-d[1], d[0]])
        c = np.array([cx, cy]) / 1000
        s, v = (P - c) @ d, (P - c) @ n
        self.length = float(np.ptp(np.percentile(s, (.3, 99.7)))) + .0015
        s = s - (np.percentile(s, .3) + np.percentile(s, 99.7)) / 2
        self.c = c + d * float((np.percentile((P - c) @ d, .3) + np.percentile((P - c) @ d, 99.7)) / 2)
        self.d, self.n, self.z = d, n, z
        m = 24
        k = np.clip(((s / self.length + .5) * m).astype(int), 0, m - 1)
        F = cutout.features(rgb)[y, x]
        cell = np.abs(np.linalg.det(np.stack([kin.unproject(np.array([[x.mean() + 1, y.mean()]]), z)[0, :2] - kin.unproject(np.array([[x.mean(), y.mean()]]), z)[0, :2],
                                              kin.unproject(np.array([[x.mean(), y.mean() + 1]]), z)[0, :2] - kin.unproject(np.array([[x.mean(), y.mean()]]), z)[0, :2]])))
        self.wide = np.array([(k == i).sum() for i in range(m)]) * cell / (self.length / m)
        self.off = np.array([v[k == i].mean() if (k == i).any() else 0. for i in range(m)])
        body = np.median(F, 0)
        far = np.linalg.norm((F - body) * [1, 1, .35], axis=1)
        self.odd = np.array([far[k == i].mean() if (k == i).any() else 0. for i in range(m)])
        self.width = float(np.percentile(self.wide, 80))
        lum = np.log(rgb[y, x].astype(float).mean(1) + 12)
        q = np.abs(v - self.off[k]) < .25 * self.width
        self.print = np.array([lum[q & (k == i)].std() if (q & (k == i)).sum() > 2 else 0. for i in range(m)])          # writing on it
        self.light = float(np.median(lum))
        self.ends(rgb)

    @staticmethod
    def trim(mask, rgb):
        """Without its shadow: that has the tint of the table beside it."""
        F = cutout.features(rgb)
        near = (cv2.dilate(mask.astype(np.uint8), np.ones((13, 13))) > 0) & (cv2.dilate(mask.astype(np.uint8), np.ones((5, 5))) == 0)
        top, body = np.median(F[near], 0)[:2], np.median(F[mask], 0)[:2]
        a, b = np.linalg.norm(F[..., :2] - top, axis=2), np.linalg.norm(F[..., :2] - body, axis=2)
        m = cv2.morphologyEx((mask & ((a > .38) | (b < .25))).astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2)))
        n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5))), connectivity=8)
        if n < 2:
            return mask
        k = 1 + int(st[1:, 4].argmax())
        m = (lab == k) & mask
        if n > 2 and m.sum() > 40:                                         # another piece in line with it, joined by something thin (a neck, a stem): up to its end all of it belongs to it
            y, x = np.nonzero(m)
            c = np.array([x.mean(), y.mean()])
            e = np.linalg.svd(np.c_[x, y] - c, full_matrices=False)[2][0]
            y0, x0 = np.nonzero(mask)
            s, a, q = (np.c_[x0, y0] - c) @ e, (np.c_[x, y] - c) @ e, np.abs((np.c_[x0, y0] - c) @ np.array([-e[1], e[0]]))
            for i in range(1, n):
                o = (lab[y0, x0] == i)
                if i == k or o.sum() < 10 or q[o].mean() > .12 * np.ptp(a) + 2:
                    continue
                if s[o].min() > a.max() - 1 or s[o].max() < a.min() + 1:
                    more = (s > a.max()) & (s <= s[o].max()) if s[o].min() > a.max() - 1 else (s < a.min()) & (s >= s[o].min())
                    m[y0[more], x0[more]] = True
        return m if m.sum() > .5 * mask.sum() else mask

    def ends(self, rgb):
        """Which end goes down: the one that runs out to a point; if there is none, the one away from the cap: a cap end is narrower at its shoulders, or carries a clip and rings in another colour."""
        w, o = self.wide / self.width, self.odd
        tip = [np.mean(w[:3]), np.mean(w[::-1][:3])]                         # the last eighth
        self.why = ""
        grows = [all(e[j + 1] > e[j] - .15 for j in range(5)) for e in (w, w[::-1])]
        i = int(np.argmin(tip))
        if not grows[i] and grows[1 - i] and tip[1 - i] < .75 and self.width < .016:            # what looks thin there is a clip, not a point
            i = 1 - i
            tip[1 - i] = 1.
        band = [max(e[1:5]) > .6 and e[0] < .6 * max(e[1:5]) and max(e[1:5]) > 2.5 * np.median(e) for e in (o, o[::-1])]
        if band[i] and not band[1 - i] and self.width < .022:              # a ring near the end and the colour of the rest beyond it: no point, that is where it is held
            self.down, self.why, self.sure = (1 if i == 0 else -1) * self.d, "ring", 1.
        elif tip[i] < .72 and tip[1 - i] - tip[i] > .2 and self.width < .016:
            self.down, self.why = (-1 if i == 0 else 1) * self.d, "point"
            self.sure = 1.
        else:
            shoulder = np.mean(w[1:6]) - np.mean(w[::-1][1:6])               # > 0: the end at -d is the wider one
            extra = np.mean(o[2:9]) - np.mean(o[::-1][2:9])
            v = shoulder / .15 - extra / .08
            if self.width > .024:                                          # a thick one
                g = np.log(self.marks(rgb))
                g = g - g[::-1]                                            # the barrel is written on nearly up to its end; the cap is blank, and a line runs across where it ends
                v, extra = 1.1 * g[1] - 1.7 * g[2], float(g[1])
            self.down, self.why = (-self.d if v > 0 else self.d), f"cap {shoulder:.3f} odd {extra:.3f}"
            self.sure = float(min(1, abs(v)))
            if self.width < .022 and abs(tip[0] - tip[1]) > .08:           # no fine point, but one end is thinner than the other
                self.down, self.why, self.sure = self.d * (-1 if tip[0] < tip[1] else 1), f"thin end {tip[0] - tip[1]:.2f}", 1.
        if self.width < .022:
            ring = self.ring()
            if ring:                                                       # the lip of a cap, all the way round: the cap is the shorter part
                self.down, self.why, self.sure = self.d * (1 if ring > 0 else -1), f"lip {ring:.2f}", 1.
            elif self.why.startswith("cap") and abs(shoulder) > .15 and np.median(o) < .25:           # plain, and one half gets thinner all the way
                self.down, self.why, self.sure = self.d * (1 if shoulder > 0 else -1), f"taper {shoulder:.3f}", 1.
        self.tips = tip

    def ring(self):
        """How far from the middle (half lengths, towards -d positive) the lip of a cap stands out all round; 0 if none does."""
        w, best = self.wide / self.width, (0., 0.)
        for i in range(7, 17):
            out = w[i] - max(np.median(w[i - 5:i - 1]), np.median(w[i + 2:i + 6]))
            if w[i] > 1.15 and w[i] >= max(w[i - 1], w[i + 1]) and out > max(.18, best[0]):
                best = out, (11.5 - i) / 12
        return best[1] if .08 < abs(best[1]) < .26 else 0.

    def marks(self, rgb):
        """How much changes along it, in twelfths of its length from the end at -d: writing, lines across; not its edges, which run along it."""
        lum = np.log(rgb.astype(np.float32).mean(2) + 12)
        s, v = np.linspace(-.5, .5, 97) * self.length, np.linspace(-.3, .3, 9) * self.width
        m = len(self.off)
        P = self.c + s[:, None, None] * self.d + (v[None] + np.interp(s, ((np.arange(m) + .5) / m - .5) * self.length, self.off)[:, None])[..., None] * self.n
        uv = np.float32(kin.HEAD.project(np.c_[P.reshape(-1, 2), np.full(P.shape[0] * P.shape[1], self.z)])).reshape(97, 9, 2)
        g = cv2.remap(lum, uv[..., 0], uv[..., 1], cv2.INTER_CUBIC)
        g = np.abs(g - cv2.GaussianBlur(g, (1, 13), sigmaX=.01, sigmaY=2.5)).mean(1)
        return np.array([g[i:i + 8].mean() for i in range(0, 96, 8)]) + 1e-4


def cup(mask, r0=.04, h0=.12):
    """(centre, radius, height) of an upright round container from its outline in the head picture."""
    y, x = np.nonzero(mask)
    low = kin.unproject(np.array([[x[y > np.percentile(y, 90)].mean(), y.max()]]), TABLE)[0, :2]
    u0, v0 = x.min() - 12, y.min() - 12
    size = (int(np.ptp(y)) + 24, int(np.ptp(x)) + 24)
    M = mask[max(v0, 0):v0 + size[0], max(u0, 0):u0 + size[1]]
    u0, v0 = max(u0, 0), max(v0, 0)
    f = np.linspace(0, 2 * np.pi, 25)[:-1]
    ring = np.c_[np.cos(f), np.sin(f)]

    def score(p):
        cx, cy, r, h = p
        W = np.r_[np.c_[ring * r + [cx, cy], np.full(24, TABLE)], np.c_[ring * r + [cx, cy], np.full(24, TABLE + h)]]
        uv = np.float32(kin.HEAD.project(W) - [u0, v0])
        o = np.zeros(M.shape, np.uint8)
        cv2.fillConvexPoly(o, np.int32(cv2.convexHull(uv) * 16), 1, shift=4)
        return (M & (o > 0)).sum() / max((M | (o > 0)).sum(), 1)
    p = np.array([low[0], low[1] + r0, r0, h0])
    best = score(p)
    for st in (.02, .01, .005, .0025, .0012):
        for _ in range(12):
            Q = [p + st * np.array(k) for k in itertools.product((-1, 0, 1), repeat=4) if any(k)]
            S = [score(q) if .012 < q[2] < .1 and .02 < q[3] < .3 else 0 for q in Q]
            i = int(np.argmax(S))
            if S[i] <= best + 1e-6:
                break
            best, p = S[i], Q[i]
    return p[:2], float(p[2]), float(p[3]), best


def tones(f, m):
    """The colours of a thing: up to four kinds of them (middle, spread)."""
    X = np.float32(f[m])
    X = X[::max(1, len(X) // 1500)] * [1, 1, .5]
    _, lab, C = cv2.kmeans(np.float32(X), min(4, len(X)), None, (3, 20, .01), 2, cv2.KMEANS_PP_CENTERS)
    return [(C[k], max(.10, float(np.sqrt(((X[lab[:, 0] == k] - C[k]) ** 2).sum(1).mean())))) for k in range(len(C)) if (lab == k).mean() > .12]


def cup_at(f, see, kinds, p, r, h, reach=.09):
    """Where a container of known size and colours stands now, near p: (place, how well it fits), going by what is not hidden."""
    F = f * np.float32([1, 1, .5])
    like = np.max([np.exp(-.5 * ((F - c) ** 2).sum(-1) / (1.5 * w) ** 2) for c, w in kinds], 0)
    a = np.linspace(0, 2 * np.pi, 25)[:-1]
    ring = np.c_[np.cos(a), np.sin(a)] * r

    def score(q):
        W = np.r_[np.c_[ring + q, np.full(24, TABLE)], np.c_[ring + q, np.full(24, TABLE + h)]]
        uv = np.float32(kin.HEAD.project(W))
        c = cv2.convexHull(uv)
        m = c.mean(0)
        o = [cv2.fillConvexPoly(np.zeros(see.shape, np.uint8), np.int32((m + (c - m) * k) * 16), 1, shift=4) > 0 for k in (1., 1.3)]
        i, e = o[0] & see, o[1] & ~o[0] & see
        return -1. if i.sum() < 80 else float(like[i].mean() - like[e].mean()) * min(1., i.sum() / (.35 * o[0].sum()))
    p = np.array(p, float)
    near = score(p)
    G = [p + [x, y] for x in np.arange(-reach, reach + .001, .015) for y in np.arange(-reach, reach + .001, .015)]
    S = [score(q) - .3 * np.linalg.norm(q - p) for q in G]
    q = G[int(np.argmax(S))]
    if score(q) < near:
        q = p
    b = score(q)
    for st in (.008, .004, .002):
        for _ in range(10):
            Q = [q + st * np.array(k) for k in itertools.product((-1, 0, 1), repeat=2) if any(k)]
            S = [score(k) for k in Q]
            i = int(np.argmax(S))
            if S[i] <= b + 1e-4:
                break
            b, q = S[i], Q[i]
    return q, b, near


def segment(p, a, b):
    d = b - a
    return float(np.linalg.norm(p - a - np.clip((p - a) @ d / max(d @ d, 1e-9), 0, 1) * d))


def rot(k, a):
    return expm(np.asarray(k, float) * a)


class Upender:
    rolls = (0.,)
    BACKS = (.032, .026, .040)      # a wide one is held this far from its upper end
    LEAN = .10          # how far from upright it is let go, its upper end away from the hand
    LEAD = -.002         # its lower end is this far ahead of the hand: it sags in the fingers on the way
    RISE = .045         # the hand lets go this high above the rim

    def fill_upright(self, acts, text):
        """The act that puts long thin things into something, or None: (act, what it is put into)."""
        for a in acts:
            if a.do != "place" or not a.things or a.on is None:
                continue
            s = SIZES.get(a.things[0].noun)
            if s and s[0] > 5 * s[1] and s[0] < .3:
                on = a.on
                if on.noun is None and on.ref:                               # "hold the X ..., place the pens into it"
                    m = re.search(r"\b(?:hold|steady|take|grab|grasp|pick up|lift)\s+(?:up\s+)?((?:the|a|an)\s+[a-z ]+?)(?=\s+(?:with|in|by|using|and|still|steady|upright)\b|[,.;])", text.lower())
                    n = words.read("place the pen into " + m.group(1)) if m else []
                    if n and n[0].on is not None and n[0].on.noun:
                        on = n[0].on
                if on.noun is not None:
                    return a, on, bool(re.search(r"\b(?:hold|steady|grab|grasp|grip)\w*\s+(?:up\s+)?(?:the|a|an|it)\b", text.lower()))
        return None

    def rods_and_cup(self):
        rgb = self.first
        M, _ = cutout.things(rgb, self.see)
        rods, best = [], None
        for m in M:
            if m.sum() < 60:
                continue
            r = Rod(m, rgb)
            r = Rod(m, rgb, thick=float(np.clip(.36 * r.width, .005, .012)))
            if abs(r.c[0]) > .6 or not -.40 < r.c[1] < .27 or self.keeps is not None and np.linalg.norm(r.c - self.cup_[0]) < self.cup_[1] + .02:
                continue
            c = cup(m) if m.sum() > 500 and r.width > .028 else None
            if c is not None and c[3] > .75 and c[2] > 1.9 * c[1] and c[2] > .06 and c[1] > .022:
                s = c[3] * min(c[2], .2)
                if best is None or s > best[0]:
                    best = s, c
                    self.cup_m_ = m
                continue
            if r.length > .085 and r.length > 2.9 * r.width and r.width < .05:
                rods.append(r)
                old = next((o for o in self.known if np.linalg.norm(o[0] - r.c) < .02 and abs(o[1] @ r.d) > .97), None)          # what several looks say about its ends counts together
                v = (1 if r.down @ r.d > 0 else -1) * r.sure * (2.5 if r.why == "point" or r.why == "ring" or r.why.startswith("lip") else 1)
                if old is None:
                    self.known.append([r.c, r.d, v])
                else:
                    old[2] += v * np.sign(old[1] @ r.d)
                    r.down = r.d * (1 if old[2] * np.sign(old[1] @ r.d) > 0 else -1)
        rods = [r for r in rods if not any(o is not r and r.width < .38 * o.width and r.length < 1.1 * o.length and abs(r.d @ o.d) > .9 and abs((r.c - o.c) @ o.n) < 1.8 * o.width and abs((r.c - o.c) @ o.d) < .4 * o.length
                                           and r.light < np.log(np.median(rgb[250:330, 100:540].astype(float).mean(2)) + 12) - .2 for o in rods)]          # the shadow beside a thick one
        self.log(event="rods", at=[dict(c=r.c, down=r.down, l=r.length, w=r.width, why=r.why) for r in rods], cup=best and best[1])
        return rods, best and best[1]

    def do_upright(self, a, on, steady=False):
        self.stood, self.first_way, lost, self.known, self.fetched, self.keeps, self.there_, self.cup_loose, was_ = [], None, 0, [], 0, None, [], False, None
        self.empty_, again, shaken, freed, last_ = {}, False, False, False, []
        n = 0
        while self.t < 1000 and n < 12:
            n += 1
            if not getattr(self, "looked_", False):
                yield from self.go_aside()
            self.survey()
            self.see = self.clear if self.clear is not None else self.see
            if self.keeps_count():
                if self.keeps is not None:
                    self.see = self.see & ~self.arm_shade(self.keeps)
                q, fit, was = cup_at(cutout.features(self.first), self.see, self.kinds_, *self.cup_[:3])
                if self.keeps is not None and fit < .25:                       # is it there at all?
                    q0, fit0, _ = cup_at(cutout.features(self.first), self.see, self.kinds_, *self.cup_[:3], reach=.3)
                    if fit0 > .25 and fit0 - fit > .12 and np.linalg.norm(q0 - self.cup_[0]) > .05:                    # it stayed behind: the hand holds nothing
                        self.log(event="cup_left_behind", at=q0, fit=(fit0, fit))
                        self.let_go()
                        self.cup_, steady, again = (q0, *self.cup_[1:]), not again, True
                        yield
                        continue
                if fit > .29 and fit - was > .12:                          # it has shifted in the hand, or while it was taken hold of
                    self.log(event="cup_shifted", at=self.cup_[0], to=q, fit=(fit, was))
                    self.cup_ = (q, *self.cup_[1:])
            rods, c = self.rods_and_cup()
            if c is not None and not self.keeps_count():
                self.cup_ = c
            if self.keeps_count() and self.keeps is not None:
                rods = self.not_arm(rods)
            if not rods and self.keeps is None and self.cup_loose and last_ and not shaken and self.t < 850 and self.steady_cup(last_):     # hidden by the cup, or taken for a part of it
                self.cup_loose = False
                yield
                continue
            if not rods and self.keeps is not None and not (shaken and freed) and self.t < (900 if shaken else 1000):
                if not shaken:
                    shaken = True                                          # one may hang on the others: let it drop; one may lie behind the cup: that goes elsewhere. Then look again
                    self.shake()
                else:
                    freed = self.cup_loose = True                          # or it lies behind the arm
                    was_ = None
                    self.let_go()
                yield
                continue
            last_ = rods or last_
            if not rods or not hasattr(self, "cup_"):
                if lost or not hasattr(self, "cup_"):
                    break
                lost += 1
                if not rods:
                    break
                continue
            if len(rods) < getattr(self, "n_rods", 99) or not self.stood:
                self.n_rods = len(rods)
            if self.keeps_count():
                self.take_stock(rods)
                if self.cup_loose and rods and self.steady_cup(rods, was_ and next(k for k in ARMS if k != was_)):     # the other hand holds it now
                    self.cup_loose = False
                    yield
                    continue
            elif not hasattr(self, "shares") or not self.stood:
                self.rod_places(rods[:6])
            if steady and self.keeps is None and c is not None and rods:
                steady = False
                self.first_ = [q.c.copy() for q in rods]
                self.mine_ = [dict(c=q.c, length=q.length, t=self.body(q)[0], w=self.body(q)[1], width=q.width, tone=np.median(cutout.features(self.first)[q.mask], 0), kinds=tones(cutout.features(self.first), q.mask), put=False) for q in rods]
                self.kinds_ = tones(cutout.features(self.first), self.cup_m_)
                if self.steady_cup(rods):
                    yield
                    continue                                              # look where it stands now
            got = 0
            while rods:
                best = self.try_leaning(lambda: self.upright_plan(rods), lambda b: b["bad"])
                if best is None:
                    self.log(event="no_upright_plan", left=len(rods))
                    b2 = self.try_leaning(lambda: self.draw_near(rods), lambda b: b["cost"])
                    if b2 is not None and self.fetched < 3:                 # too far away to be turned upright: lay it down nearer first
                        self.fetched += 1
                        self.stow_go(b2)
                        self.log(event="nearer", arm=b2["arm"], cost=b2["cost"], at=b2["t"].rod.c, to=b2["to"])
                        got, was_ = got + 1, None
                        yield
                    elif self.keeps is not None and self.stood:             # the free hand gets to none of them: the other one lets go and helps
                        self.log(event="cup_let_go", arm=self.keeps)
                        was_, self.cup_loose = self.keeps, True
                        self.let_go()
                        got += 1
                        yield
                    break
                self.set_upright(best)
                rods = [r for r in rods if r is not best["rod"]]
                got += 1
                yield
                if got == 1:                                               # look again now and then
                    break
            if not got:
                break
        if self.keeps is not None:
            self.let_go()
        self.home()
        yield

    # ---------- the other hand holds what is filled ----------
    def steady_cup(self, rods, arm=None):
        """The hand on the far side from the rods takes hold of the cup, sets it where the other one reaches it with every rod, and keeps holding it."""
        c, r, h, _ = self.cup_
        c = np.array(c, float)
        if r > .0415:
            return False
        arm = arm or self.cup_holder(rods)
        out = 1. if arm == "right" else -1.                                    # this hand comes from there
        z = TABLE + float(np.clip(.38 * h, .03, .06))
        G = []
        for az, tilt, on in itertools.product(np.deg2rad(np.arange(-60, 76, 15)), np.deg2rad([55, 65, 75, 82]), (.014, .006)):
            lean = np.array([-out * np.cos(az), np.sin(az), 0])                # az > 0: from the robot's side
            M = grasp_R(np.array([-lean[1], lean[0], 0]), lean, tilt)
            G.append((M, lean, on, .3 * abs(az - .4) + .5 * (1.3 - tilt) + 4 * abs(on - .014)))
        G += [(np.stack([M[:, 0], -M[:, 1], -M[:, 2]], 1), l, o, v + .01) for M, l, o, v in G]
        spots = [c] + [np.array([x, y]) for x, y in itertools.product(out * np.array([0., .06, .12, .18]), (-.14, -.07, 0.))]
        far = lambda p: min(segment(p, q.c - q.d * q.length / 2, q.c + q.d * q.length / 2) - q.width / 2 for q in rods) - r
        spots = [p for p in spots if far(p) > (.030 if p is not c else -1)]
        P = lambda p, g, back=0., up=0.: np.r_[p + g[1][:2] * g[2], z + up] - g[0][:, 0] * back
        q0, ok = solve(arm, [P(c, g) for g in G], [g[0] for g in G])
        q1, ok1 = solve(arm, [P(c, g, .10) for g in G], [g[0] for g in G], [q0])
        ok &= ok1 & (np.abs(q1 - q0).max(1) < 1.4)
        rest, keep = [], self.cup_
        for j, p in enumerate(spots):
            q2, a = solve(arm, [P(p, g) for g in G], [g[0] for g in G], [q0])
            q3, b = solve(arm, [P(p, g, 0, .03) for g in G], [g[0] for g in G], [q2])
            a &= b & ok & (np.abs(q2 - q0).max(1) < 2.2)
            if a.any():
                k = int(np.where(a, [g[3] + .15 * np.abs(q2[i] - q0[i]).max() for i, g in enumerate(G)], 99).argmin())
                rest.append((p, k))
        best = None
        self.keeps = arm
        for p, k in rest:
            self.cup_ = (p, r, h, 1.)
            self.pose_ = solve(arm, [P(p, G[k])], [G[k][0]], [q0[k:k + 1]])[0][0]
            easy = self.upright_plan(rods, only=True)
            v = sum(min(easy.get(id(q), 4.), 4.) for q in rods) + 1.2 * np.linalg.norm(p - c) + G[k][3]
            if best is None or v < best[0]:
                best = v, p, k, len(easy)
        self.cup_, self.keeps = keep, None
        self.log(event="steady_ways", arm=arm, spots=len(spots), reach=len(rest), grips=int(ok.sum()), best=best and [best[0], best[1], best[3]])
        if best is None:
            return False
        _, p, k, _ = best
        g, M = G[k], G[k][0]
        n0 = len(self.queue)
        ready = P(c, g, .10)
        up, good = solve(arm, [ready + [0, 0, .12]], [M], [q1[k:k + 1]])
        if good[0]:
            self.joints(arm, up[0], 1.)
        self.joints(arm, q1[k], 1.)
        self.line(arm, P(c, g), M, 1., .010)
        self.hold(arm, 1., 3)
        for f in np.linspace(1., .3, 8)[1:]:
            self.hold(arm, float(f), 1)
        self.hold(arm, .3, 5)
        if np.linalg.norm(p - c) > .01:
            self.line(arm, P(c, g, 0, .025), M, .3, .008)
            self.line(arm, P(p, g, 0, .025), M, .3, .008)
            self.line(arm, P(p, g, 0, .001), M, .3, .006)
            self.hold(arm, .3, 4)
        self.keeps, self.cup_, self.kept_, self.first_way = arm, (np.array(p), r, h, 1.), (P(p, g), M), None
        self.pose_ = self.last()[0][arm].copy()
        self.from_ = c.copy()
        self.log(event="steady", arm=arm, at=c, to=p, steps=len(self.queue) - n0, hand=M[:, 0])
        return True

    def tops(self):
        """The upper ends of what stands in the cup, as posts (place, radius, height, sure)."""
        c, _, h, _ = self.cup_
        return [(np.asarray(c, float)[:2] + o.at(.6 * o.top(h)), .8 * min(o.t, o.w), h + o.top(h), True) for o in getattr(self, "there_", None) or [] if self.keeps_count() and o.fit > .2]

    def keeps_count(self):
        """Whether it keeps count of what stands in the cup: from when a hand has held it."""
        return self.keeps is not None or getattr(self, "cup_loose", False)

    def try_leaning(self, plan, bad):
        """The plan; where there is none without a flaw, also with the hand leaning over the rod to one side or the other: it reaches further then."""
        a = plan()
        if a is not None and bad(a) < 1.:
            return a
        self.rolls = (.22, -.22, .38, -.38)
        b = plan()
        self.rolls = (0.,)
        self.log(event="leaning", without=a and bad(a), leaning=b and bad(b))
        return min((k for k in (a, b) if k is not None), key=bad, default=None)

    def cup_round(self, far, n=10):
        """Joints of the hand that holds the cup, moved in a small circle."""
        p, M = self.kept_
        a = 2 * np.pi * np.arange(n) / n
        q, ok = solve(self.keeps, p + far * np.c_[np.cos(a), np.sin(a), 0 * a], np.array([M] * n), [np.array([self.pose_] * n)])
        ok &= np.abs(q - self.pose_).max(1) < .3
        return np.where(ok[:, None], q, self.pose_)

    def jiggle(self, arm, i0):
        """While one comes down into the cup, the cup goes round a little: what its end stands on gives way."""
        if self.keeps is None or self.keeps == arm:
            return
        Q, m = self.cup_round(.005), len(self.queue)
        for i in range(i0, m):
            k = min(1., (i - i0) / 5, (m - 1 - i) / 3)
            q = dict(self.queue[i][0])
            q[self.keeps] = self.pose_ + k * (Q[i % len(Q)] - self.pose_)
            self.queue[i] = (q, *self.queue[i][1:])

    def shake(self):
        """The cup is moved round quickly and set down again a little nearer: what hangs in it drops, and what lies behind it is seen."""
        arm, (p, M) = self.keeps, self.kept_
        for up in (.0, .012):
            for q in self.cup_round(.011, 8):
                self.joints(arm, q, .3)
            self.line(arm, p + [0, 0, up], M, .3, .02)
        for d in ((0, -.09), (0, -.06), (.06, -.03), (-.06, -.03)):
            to = p + np.r_[d, 0]
            q, ok = solve(arm, np.array([p + [0, 0, .025], to + [0, 0, .025], to]), np.array([M] * 3), [np.array([self.pose_] * 3)])
            if ok.all() and np.abs(q - self.pose_).max() < .8 and to[1] > -.33:
                self.line(arm, p + [0, 0, .025], M, .3, .012)
                self.line(arm, to + [0, 0, .025], M, .3, .012)
                self.line(arm, to, M, .3, .010)
                self.kept_, self.cup_, p = (to, M), (np.asarray(self.cup_[0]) + d, *self.cup_[1:]), to
                break
        else:
            self.line(arm, p, M, .3, .02)
        self.hold(arm, .3, 6)
        self.pose_ = self.last()[0][arm].copy()
        self.log(event="shake", to=self.cup_[0])

    def cup_holder(self, rods):
        """The hand that would hold the cup: the one on the far side from the rods."""
        return "right" if np.mean([q.c[0] for q in rods]) < self.cup_[0][0] else "left"

    def let_go(self):
        arm, (p, M) = self.keeps, self.kept_
        self.hold(arm, .3, 2)
        self.hold(arm, 1., 6)
        self.line(arm, p - M[:, 0] * .11, M, 1., .010)
        self.keeps = None

    def between(self, arm, Q):
        """How deep this arm gets into the one that holds still."""
        a, w, _, _ = kin.chains(self.keeps, self.pose_[None])
        b, v, _, _ = kin.chains(arm, np.asarray(Q))
        d = np.linalg.norm(b[:, :, None] - a[0][None, None], axis=3) - v[None, :, None] - w[None, None]
        return np.maximum(0, .006 - d.reshape(len(d), -1).min(1))

    def not_arm(self, rods):
        """Without what is a piece of the arm that holds still: in the picture it lies along that arm, and it was not there before."""
        near = cv2.dilate(self.arm_shade(self.keeps).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=14) > 0
        out = []
        for q in rods:
            pts = np.c_[q.c + np.linspace(-.5, .5, 9)[:, None] * q.length * q.d, np.full(9, TABLE + .01)]
            uv = np.round(kin.HEAD.project(pts)).astype(int)
            by = np.mean([0 <= v < near.shape[0] and 0 <= u < near.shape[1] and near[v, u] for u, v in uv])
            if by < .3 or any(np.linalg.norm(o - q.c) < .025 for o in self.first_):
                out.append(q)
        if len(out) > len(self.first_):                                    # they do not become more
            far = lambda q: min(np.linalg.norm(o - q.c) for o in self.first_)
            keep = sorted(out, key=far)[:len(self.first_)]
            out = [q for q in out if any(q is k for k in keep)]
        if len(out) < len(rods):
            self.log(event="not_rods", at=[q.c for q in rods if not any(q is o for o in out)])
        return out

    def take_stock(self, rods):
        """Which of them stand in the cup now, and how: what was put there and lies on the table again does not."""
        f = cutout.features(self.first)
        W = np.array([[np.linalg.norm((np.median(f[q.mask], 0) - k["tone"]) * [1, 1, .35]) + 12 * abs(q.length - k["length"]) + 25 * abs(q.width - k["width"]) + (.35 if k["put"] else min(.3, 3 * np.linalg.norm(q.c - k["c"])))
                       for k in self.mine_] for q in rods]).reshape(len(rods), len(self.mine_))
        for i, j in zip(*linear_sum_assignment(W)):
            rods[i].who = j
            if self.mine_[j]["put"]:
                self.log(event="missed_the_cup", at=rods[i].c, unlike=W[i, j])
            self.mine_[j].update(put=False, c=rods[i].c)
        c, r, h, _ = self.cup_
        put = [k for k in self.mine_ if k["put"]]
        self.there_ = inside.look(f, self.see, c, r, h, self.kinds_, put)
        self.stood = [(*o.p, o.t, o.w) for o in self.there_]
        if not put:
            self.shares, self.first_way = [(p, b, False) for p, b, _ in self.shares], None
        self.log(event="in_the_cup", at=[[*o.p, *o.g] for o in self.there_], fit=[o.fit for o in self.there_])

    def arm_shade(self, arm):
        """Where the arm that holds still is in the head picture."""
        P, w, _, _ = kin.chains(arm, self.pose_[None])
        P, w = P[0], w * 1.25
        I = np.zeros(self.see.shape, np.uint8)
        a = np.concatenate([P[i] + (P[i + 1] - P[i]) * np.linspace(0, 1, 9)[:, None] for i in range(10)] + [P[11:]])
        v = np.concatenate([np.linspace(w[i], w[i + 1], 9) for i in range(10)] + [w[11:]])
        uv, e = kin.HEAD.project(a), kin.HEAD.project(a + [.01, 0, 0])
        for (x, y), k, ra in zip(uv, np.linalg.norm(e - uv, axis=1) / .01, v):
            if abs(x) < 2000 and abs(y) < 2000:
                cv2.circle(I, (int(x), int(y)), int(np.ceil(k * ra)) + 2, 1, -1)
        return I > 0

    def draw_near(self, rods):
        """A way to lay one of the rods down nearer to the robot, the end that goes down towards the robot."""
        c, r, h, _ = self.cup_
        a, z = np.meshgrid(np.linspace(0, 2 * np.pi, 16), np.linspace(0, h + .05, 9))
        self.wall = np.c_[(c[0] + r * np.cos(a)).ravel(), (c[1] + r * np.sin(a)).ravel(), (TABLE + z).ravel()]
        self.laid = []
        return self.stow_plan((c[0], c[1] - .04, 0., .08, .08, h), [SimpleNamespace(rod=q, front=q.down) for q in rods], np.array([0., -1.]), nearer=.04)

    def go_aside(self):
        self.aside(*[a for a in ARMS if a != self.keeps])
        yield

    def rod_places(self, rods):
        """Where in the cup each rod will stand, in the frame of the first hand's direction: side by side, all as near the middle as they can be, wide ones further on."""
        r = np.random.RandomState(1)
        B = np.array(sorted((self.body(q) for q in rods), key=lambda b: -b[0] * b[1]))
        P = r.uniform(-.019, .019, (60000, len(B), 2))
        cost = np.hypot(np.abs(P[..., 0]) + B[:, 0], np.abs(P[..., 1]) + B[:, 1])
        cost = 1.5 * cost.max(1) + .2 * cost.mean(1) + .5 * np.hypot(P[..., 0], P[..., 1]).max(1)
        for i, j in itertools.combinations(range(len(B)), 2):
            cost += 6 * np.maximum(0, np.minimum(B[i, 0] + B[j, 0] - np.abs(P[:, i, 0] - P[:, j, 0]), B[i, 1] + B[j, 1] - np.abs(P[:, i, 1] - P[:, j, 1])))
            cost += .15 * np.maximum(0, P[:, j, 0] - P[:, i, 0])
        k = int(cost.argmin())
        self.shares = [(P[k, i], B[i], False) for i in range(len(B))]
        self.log(event="rod_places", at=[[*p, *b] for p, b, _ in self.shares])

    def rod_slots(self, rod, way):
        """Free places for this rod, relative to the middle of the cup."""
        t, w = self.body(rod)
        if self.keeps_count():
            c, r, h, _ = self.cup_
            key = (round(t, 4), round(w, 4), round(way, 3), round(r, 4))
            if self.there_ or key not in self.empty_:
                S = inside.places(cutout.features(self.first), self.see, c, r, h, self.kinds_, self.there_, t, w, way)
                S = [(k, p, (*p, lean), lean) for k, p, lean in S]
                if self.there_:
                    return S
                self.empty_[key] = S
            return self.empty_[key]
        W = way if self.first_way is None else self.first_way
        e, n, f = np.array([np.cos(W), np.sin(W)]), np.array([-np.sin(W), np.cos(W)]), np.array([np.cos(way), np.sin(way)])
        S = [(float(5 * abs(b[0] + b[1] - t - w) + 1.5 * max(0, .012 - (p[0] * e + p[1] * n) @ f)), p[0] * e + p[1] * n, i) for i, (p, b, full) in enumerate(self.shares) if not full]
        return sorted(S, key=lambda v: v[0])[:2] if S else self.gaps(rod, way)

    def gaps(self, rod, way):
        """Free places in the cup for this rod, relative to its middle; the far side is filled first, so that the hand never comes over what stands there."""
        c, r, h, _ = self.cup_
        r = r - .0065
        t, w = self.body(rod)
        A = np.arange(-.026, .0261, .003)
        out = []
        for a, b in itertools.product(A, A):
            hit = max(0., np.hypot(abs(a) + t, abs(b) + w) - r - .002)
            for a1, b1, t1, w1 in self.stood:
                hit += max(0., min(t + t1 - abs(a - a1), w + w1 - abs(b - b1)))
                hit += .5 * max(0., a - a1 - .004) * (abs(b - b1) < w + w1)            # what stands there should be further on than the new one
            out.append((float(40 * hit - 4 * a + 1.5 * abs(b)), np.array([a, b])))
        out.sort(key=lambda v: v[0])
        e, n = np.array([np.cos(way), np.sin(way)]), np.array([-np.sin(way), np.cos(way)])
        return [(v, p[0] * e + p[1] * n, p) for v, p in (out[0], next((o for o in out if np.linalg.norm(o[1] - out[0][1]) > .008), out[1]))]

    @staticmethod
    def body(rod):
        """Half thickness and half width of a rod in the hand: flat ones lie on their flat side and are gripped across their width."""
        w = rod.width / 2
        return (min(w, .0105), w * .9) if w > .012 else (w, w)

    def upright_plan(self, rods, free=0, only=False):
        c, rad, high_, _ = self.cup_
        rim = TABLE + high_
        C = []
        for rod in rods:
            u = -np.r_[rod.down, 0]                                         # towards the end that will be up
            d = -u
            half = rod.width / 2
            thin = rod.width < .024
            S = {way: self.rod_slots(rod, way) for way in np.arange(-np.pi, np.pi, np.pi / 8)}
            up = expm(np.cross(d, [0, 0, -1.]) * np.pi / 2)                   # its lower end down
            backs = (.42 * rod.length, .34 * rod.length, .26 * rod.length) if thin else self.BACKS
            for back, sg, tilt, roll in itertools.product(backs[:2] if only else backs, (1, -1), np.deg2rad([0, 30, -15, -30] if only else [0, 15, 30, 45, -15, -30, -42]), self.rolls):
                axis = np.r_[rod.c, rod.z] + u * (rod.length / 2 - back)
                g = axis - [0, 0, min(.006, max(axis[2] - TABLE - .005, 0))]
                o = sg * np.array([-d[1], d[0], 0])
                M0 = expm(d * roll) @ grasp_R(o, d * (1 if tilt >= 0 else -1), abs(tilt))
                rise = .11 * np.sin(max(-tilt, 0))                        # the palm is then lower than the fingers
                op = min(half + (.007 if roll else .012), .043)
                if roll:                                                  # the fingers close through its middle line, the lower one just off the table
                    g[2] = axis[2] - .001
                    if g[2] - op * np.sin(abs(roll)) < TABLE + .001:
                        continue
                tips = [g[:2] + k * (op + .006) * o[:2] for k in (1, -1)]
                room = min([.05] + [segment(t, q.c - q.d * q.length / 2, q.c + q.d * q.length / 2) - q.width / 2 - .004 for q in rods if q is not rod for t in tips])
                room = min([room] + [np.linalg.norm(t - c) - rad - .008 for t in tips])
                if room < 0:
                    continue
                f = up @ M0[:, 0]
                for way in np.arange(-np.pi, np.pi, np.pi / 8):
                    if only and np.cos(way - (0 if self.keeps == "right" else np.pi)) < -.3:
                        continue
                    if self.first_way is not None and np.cos(way - self.first_way) < (.8, .5, -.1, -2.)[free] and self.stood and not self.keeps_count():
                        continue
                    Q = expm(np.array([0, 0, 1.]) * ((way - np.arctan2(f[1], f[0]) + np.pi) % (2 * np.pi) - np.pi)) @ up
                    M1, off = Q @ M0, Q @ (g - axis)
                    for k, (bad, p, at, *slant) in enumerate(S[way]):
                        e = np.array([np.cos(way), np.sin(way), 0])
                        below = rod.length - back                               # from the hand to the lower end
                        free_ = max(.014, self.RISE - .11 * np.sin(max(tilt, 0)))
                        lean = np.array([np.cos(way), np.sin(way), 0]) * (slant[0] if slant else self.LEAN) + [0, 0, 1.]      # it comes to rest against the far side, not back towards the hand
                        lean /= np.linalg.norm(lean)
                        T = expm(np.cross([0, 0, 1.], lean) / max(np.linalg.norm(np.cross([0, 0, 1.], lean)), 1e-9) * np.arccos(lean[2]))
                        M1, off = T @ Q @ M0, T @ Q @ (g - axis)
                        foot = np.r_[c + p - self.LEAD * (not thin) * e[:2], rim]                              # where its middle line passes the rim
                        low = foot + lean * (max(rim + free_ + rise, TABLE + .004 + below) - rim) + off
                        over = max([.022] + [o.top(high_) + .014 for o in self.there_ if self.keeps_count() and min(segment(o.at(z), p - .10 * e[:2], p) for z in (.01, .6 * o.top(high_), o.top(high_))) < .013 + .5 * (min(o.t, o.w) + half)])          # over the ends of what stands in its way
                        above = foot + lean * max(over + below, free_ + rise) + off
                        side = above - .10 * e
                        C.append(dict(rod=rod, g=g, M0=M0, M1=M1, op=op, path=[(g - M0[:, 0] * .07, M0), (g, M0), (g + [0, 0, .10], M0), (side, M1), (above, M1), (low, M1), (low - .09 * e + [0, 0, .02], M1)],
                                      way=way, slot=at, cost=bad + .15 * k + .25 * abs(tilt) + .2 * abs(roll) + .2 * (tilt < 0) + 6 * max(0, .01 - room) + .1 * (back != backs[0]) + .9 * thin + 8 * max(0, free_ + rise - max(below - high_, 0) - .012)))
        if not C:
            return {} if only else self.upright_plan(rods, free + 1) if free < (2 if self.keeps is None else 3) and self.stood else None
        best, why = [], []
        for arm in ARMS:
            if arm == self.keeps:
                continue
            b = np.array([-.3 if arm == "left" else .3, -.45])
            D = []
            for x in C:
                e = np.array([np.cos(x["way"]), np.sin(x["way"])])
                v = c - b
                if e @ v < .25 * np.linalg.norm(v):                             # the hand would have to come from behind
                    continue
                D.append(x)
            if not D:
                continue
            ok, q = np.ones(len(D), bool), None
            stages = [arm, len(D)]
            why.append(stages)
            cost = np.array([x["cost"] for x in D])
            qs = []
            for k in range(7):
                P, M = np.array([x["path"][k][0] for x in D]), np.array([x["path"][k][1] for x in D])
                s, good = solve(arm, P, M, *([] if q is None else [[q]]))
                if q is not None and (~good & ok).any() and k in (3,):                      # the long way over: any posture will do
                    s2, g2 = solve(arm, P, M)
                    s[~good], good = s2[~good], good | g2
                ok &= good
                if q is not None:
                    j = np.abs(s - q).max(1)
                    ok &= j < (2.6 if k == 3 else 1.2)
                    cost = cost + .12 * j
                q = np.where(good[:, None], s, 0 if q is None else q)
                qs.append(q)
                cost = cost + .1 * np.abs(q[:, 5]) * (np.abs(q[:, 5]) > 2.4)
                stages.append(int(ok.sum()))
                if not ok.any():
                    break
            else:
                far = self.arm is not None and arm != self.arm
                for i in self.several(np.where(ok, cost, 99), [id(x["rod"]) for x in D]):
                    if ok[i]:
                        best.append((cost[i] + .15 * far, arm, D[i], [z[i] for z in qs]))
        best.sort(key=lambda v: v[0])
        if self.keeps is not None:
            hit = [sum(float(self.between(b[1], b[3][k][None])[0]) for k in (3, 4, 5, 6)) for b in best]
            best = sorted([(b[0] + 40 * h_, *b[1:]) for b, h_ in zip(best, hit)], key=lambda v: v[0])
        if only:
            out = {}
            for b in best:
                out.setdefault(id(b[2]["rod"]), b[0])
            return out
        self.log(event="upright", stages=why, tried=len(C), good=len(best), best=best[0][0] if best else None)
        least = None
        for cost, arm, x, qs in best[:45]:                                     # does the way hold together, step by step?
            state = list(self.queue), self.arm, self.miss
            log, self.log_f = self.log_f, None
            self.upright_go(arm, x, qs)
            knock = self.reach_in(self.queue[len(state[0]):self.mark], [(self.cup_[0], self.cup_[1], self.cup_[2], True)] + self.tops())         # does the hand knock against the cup, or what stands in it?
            v = cost + 60 * max(0, knock - .003) + 2 * (self.miss > state[2])
            if self.keeps is not None:
                v += 60 * max(0, float(self.between(arm, [m[0][arm] for m in self.queue[len(state[0]):]][::2]).max()) - .004)
            bad = v > cost
            if least is None or v < least[0]:
                least = v, dict(x, arm=arm, qs=qs, bad=v - cost)
            self.queue, self.arm, self.miss = state
            self.log_f = log
            if not bad:
                return dict(x, arm=arm, qs=qs, bad=0.)
        if free < (2 if self.keeps is None else 3) and self.stood:
            return self.upright_plan(rods, free + 1)
        return least and least[1]

    @staticmethod
    def several(cost, kinds, n=14):
        """The best few of each kind."""
        out, have = [], {}
        for i in np.argsort(cost):
            have[kinds[i]] = have.get(kinds[i], 0) + 1
            if have[kinds[i]] <= n:
                out.append(i)
            if len(out) > 6 * n or cost[i] > 98:
                break
        return out

    def upright_go(self, arm, x, qs):
        P, op = x["path"], grip(x["op"])
        self.joints(arm, qs[0], op)
        self.line(arm, *P[1], op, .012)
        self.hold(arm, op, 2)
        for f in np.linspace(op, 0, 6)[1:]:
            self.hold(arm, float(f), 1)
        self.hold(arm, 0., 3)
        self.line(arm, *P[2], 0., .014)
        self.line(arm, *P[3], 0., .016)
        self.mark = len(self.queue)
        self.line(arm, *P[4], 0., .012)
        self.hold(arm, 0., 2)
        a, b = P[4][0], P[5][0]
        n = max(12, int(np.linalg.norm(b - a) / .006))
        for i in range(1, n + 1):                                               # with small circles, so that the lower end finds its way
            w, f = 2 * np.pi * i / 9, .004 * np.sin(np.pi * i / n)
            self.line(arm, a + (b - a) * i / n + f * np.array([np.cos(w), np.sin(w), 0]), P[5][1], 0., .012)
        self.hold(arm, 0., 6 if self.keeps is not None else 2)
        self.jiggle(arm, self.mark + 4)
        out = grip(min(x["op"], .026))
        self.hold(arm, out, 5)
        self.line(arm, *P[6], out, .014)
        self.line(arm, P[6][0] + [0, 0, .06], P[6][1], op, .02)

    def set_upright(self, x):
        arm = x["arm"]
        self.log(event="stand_up", arm=arm, at=x["g"], down=x["rod"].down, way=x["way"], slot=x["slot"], hand=x["M0"][:, 0], length=x["rod"].length, width=x["rod"].width)
        o = "right" if arm == "left" else "left"
        if o != self.keeps and np.abs(self.last()[0][o] - HOME).max() > .05 and np.abs(self.last()[0][o] - ASIDE[o]).max() > .05:
            self.aside(o)
        self.upright_go(arm, x, x["qs"])
        self.arm = arm
        self.first_way = x["way"] if self.first_way is None else self.first_way
        if isinstance(x["slot"], int):
            p, b, _ = self.shares[x["slot"]]
            self.shares[x["slot"]] = (p, b, True)
            self.stood.append((*p, *b))
        else:
            self.stood.append((*x["slot"][:2], *self.body(x["rod"])))
        if self.keeps_count() and hasattr(x["rod"], "who"):
            self.mine_[x["rod"].who]["put"] = True
