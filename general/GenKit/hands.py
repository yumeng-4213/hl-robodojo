"""Moves for things of any shape: find a grip on a measured footprint, carry, press, and hold a wrist camera over a spot."""
import copy
import itertools
from dataclasses import dataclass

import cv2
import numpy as np

from . import kin
from .base import ARMS, ASIDE, HOME, UP, Base, grasp_R, grip, park, solve, together

TABLE = .765
PAD = .012          # finger thickness, and half width of the finger pad's contact strip x2
HALF = .0125        # half breadth of a finger
WIDEST = .077       # largest thing the fingers can close on


@dataclass(eq=False)
class Solid:
    """What the hands need to know about a thing."""
    xy: np.ndarray           # centre
    pts: np.ndarray          # footprint points, N x 2, relative to the centre
    height: float
    z0: float = 0.           # height of what it stands on, above the table

    def turned(self, a):
        c, s = np.cos(a), np.sin(a)
        return self.pts @ np.array([[c, s], [-s, c]])


def high(n):
    """Height of its top; the measured height of something round-headed is only that of its body."""
    h, size = max(getattr(n, "top", 0.), n.height), getattr(n, "size", None)
    if size is not None and max(size) > 1.8 * min(size) and max(size) > .06 and h > 1.25 * n.height:            # it lies: no higher than it is wide
        h = max(n.height, min(h, 1.1 * float(min(size))))
    return h


def grips(pts, step=15):
    """[(cost, offset from the centre, opening direction angle, width)] for closing two flat fingers on this footprint."""
    out = []
    m0 = pts.mean(0)                                                      # the middle of the footprint: held there, a thing does not turn
    pts = pts - m0
    reach = np.abs(pts).max()
    (_, _), (_, _), w0 = cv2.minAreaRect(np.float32(pts * 1000))          # straight sides: close exactly square on them, or the thing turns in the hand
    side = np.deg2rad(np.array([w0, w0 + 90]) % 180)
    A = np.deg2rad(np.arange(0, 180, step / 2))
    A = np.r_[side, A[np.abs((A[:, None] - side + np.pi / 2) % np.pi - np.pi / 2).min(1) > np.deg2rad(9)]]
    for a in A:
        o, s = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
        u, v = pts @ o, pts @ s
        for t in np.arange(-.03, .031, .01):
            if abs(t) > reach:
                continue
            ends = []
            for k in (-.007, -.0035, 0, .0035, .007):
                m = np.abs(v - t - k) < .0025
                if m.sum() < 3:
                    break
                w = np.sort(u[m])
                if len(w) > 1 and np.diff(w).max() > .006:   # a gap: the fingers would meet something else first
                    break
                ends.append((w[0], w[-1]))
            if len(ends) < 5:
                continue
            e = np.array(ends)
            tilt = np.abs(np.polyfit([-7, -3.5, 0, 3.5, 7], e * 1000, 1)[0]).sum()           # how far the two contact lines are from square
            lo, hi = e[:, 0].min(), e[:, 1].max()
            side_by = pts[np.abs(v - t) < HALF] @ o                      # the whole breadth of the fingers has to come down beside it
            if ((side_by < lo - .003) & (side_by > lo - .026) | (side_by > hi + .003) & (side_by < hi + .026)).sum() > 3:
                continue
            if hi - lo > WIDEST:
                continue
            mid = (lo + hi) / 2
            point = max(0, np.ptp(e[:, 0]) - .0025) + max(0, np.ptp(e[:, 1]) - .0025)         # closing on a corner or a step: the thing turns in the hand
            out.append((1. * max(0, tilt - .06) + 200 * point + 12 * np.hypot(t, mid) + 4 * (hi - lo), m0 + t * s + mid * o, a, hi - lo))
    return sorted(out, key=lambda g: g[0])


class Hands(Base):
    TIP, DROP, MARGIN, BACK, SPEED = .012, .003, .014, .07, .019
    unseen_from = ()                   # (place, direction to the camera) of looks that did not show enough
    shy = 1.                       # how much a way is avoided that was refused or blocked before
    exact = None                   # (while something is built from parts) all the other parts: each counts with its true outline
    swerve = (0.,)                 # by how much a thing may end turned beside what was asked, where no arm can do it otherwise
    lower_ = []                    # (place, by how much): what slid out of the fingers there is held lower

    def __init__(self, log=None):
        super().__init__(log)
        self.pile = []                                      # (centre, radius, top) of what is being built
        self.arm = None
        self.clutter = []           # (centre, radius, height) of everything on a crowded table: the whole arm should pass clear of it
        self.built = []             # (centre, radius, top) of what this program has put down
        self.refused = []           # (place, hand) of grasps that ran into something
        self.tall = []              # (centre, radius, height) of things that stand high: the open hand must stay clear of them while looking

    def bumps(self, p, a):
        """Would an open hand with its fingertips at p (height above the table), pointing along a, touch something tall?"""
        for back in (0., .03, .06, .09, .12):
            c = p - back * a
            if any(c[2] < h + .02 and np.linalg.norm(c[:2] - xy) < r + .055 for xy, r, h in self.tall):
                return True
        return False

    upright = False

    def brush(self, arm, Q, keep=(), more=(), back=0., open_=False, each=False):
        """How deep (m) the arm would reach into things on a crowded table in any of the poses Q; keep: places it has to go to."""
        C = []
        for xy, r, h in [*self.clutter, *more]:
            r1 = min([r] + [np.linalg.norm(xy - k) - .012 for k in keep])         # a place it has to go to is free, whatever the circle says
            if r1 > .3 * r:
                C.append((xy, r1, h))
        if not C:
            return np.zeros(len(Q)) if each else 0.
        xy, r, h = np.array([c[0] for c in C]), np.array([c[1] for c in C]), np.array([c[2] for c in C])
        worst = np.zeros(len(Q))
        P, w0, tip, R = kin.chains(arm, Q)
        if open_:                                             # the open fingers count too
            P = np.concatenate([P] + [(tip - R[:, :, 0] * b + R[:, :, 1] * e * .05)[:, None] for b in (0., .04) for e in (1, -1)], 1)
            w0 = np.r_[w0, np.full(4, .012)]
        A = [(i, p, w0) for i, p in enumerate(P)]
        if back:                                              # the first pose is also reached from behind
            i, p, w = A[0]
            A.append((0, p - (p[7] - p[8]) / .03 * back, w))
        for i, p, w in A:
            side = np.linalg.norm(p[:, None, :2] - xy[None], axis=2) - r[None] - w[:, None]
            above = p[:, None, 2] - w[:, None] - TABLE - h[None]
            worst[i] = max(worst[i], float(-np.maximum(side, above).min()))
        return worst if each else float(worst.max())

    def lower(self, arm, q, g=1.):
        """Go to a looking pose; near tall things come down on it from above."""
        if self.clutter or not self.tall:
            return self.over(arm, q, g)
        p, M = kin.fk(arm, q)[:2]
        for up in (.10, .06):
            q1, e, w = kin.ik(arm, p + [0, 0, up], M, q)
            if e < .004:
                self.joints(arm, q1, g)
                self.line(arm, p, M, g, .02)
                return
        self.joints(arm, q, g)

    def up_first(self, arm):
        """On a crowded table: straight up before going anywhere sideways."""
        q, g = (v[arm] for v in self.last())
        p, M = kin.fk(arm, q)[:2]
        if self.clutter and np.abs(q - HOME).max() > .05 and p[2] < TABLE + .30:
            for u in (.14, .08):
                q1, e, _ = kin.ik(arm, p + [0, 0, u], M, q)
                if e < .004:
                    self.joints(arm, q1, g)
                    return

    def aside(self, *arms, g=1.):
        for a in arms or ARMS:
            self.up_first(a)
        super().aside(*arms, g=g)

    def go_past(self, arm, act, goal=None):
        """Run a queued motion of one arm; if it would sweep over something this program has put down, back off or rise first."""
        n, (Q, G) = len(self.queue), self.last()
        act()
        things = [(np.asarray(b[0], float), b[1] + .004, b[2] + .008, True) for b in self.built if goal is None or np.linalg.norm(np.asarray(b[0])[:2] - goal) > .06]
        if not getattr(self, "cramped", False) or not things:
            return
        q = Q[arm]
        each = lambda m: self.reach_in([(Q, G)] + m, things, each=True)
        n0 = each([({**Q, arm: q + 1e-3}, G)])                              # the one just let go must not hide another
        deep = lambda: float(np.maximum(0., each(self.queue[n:]) - n0).max())
        best = deep(), self.queue[n:], 0
        if best[0] < .004:
            return
        was, (p, M) = best[0], kin.fk(arm, q)[:2]
        H = [v[0] for b, u in ((.08, 0.), (.14, 0.), (0., .08), (.08, .08), (.14, .08), (0., .15), (.14, .15), (.20, .05)) for v in [kin.ik(arm, p - M[:, 0] * [b, b, 0] + [0, 0, u], M, q)] if v[1] < .006]
        for i, w in enumerate([[h] for h in H] + [[UP[arm]]] + [[h, UP[arm]] for h in H]):
            self.queue = self.queue[:n]
            for b in w:
                self.joints(arm, b, G[arm])
            act()
            d = deep() + .0003 * (i + 1)
            if d < best[0] - .002:
                best = d, self.queue[n:], i + 1
            if d < .004:
                break
        self.queue = self.queue[:n] + best[1]
        self.log(event="way_past", arm=arm, direct=was, taken=best[0], way=best[2], steps=len(best[1]))

    def over(self, arm, q, g):
        """As reach_over, but past what was put down before."""
        self.go_past(arm, lambda: self.reach_over(arm, q, g), kin.fk(arm, q)[0][:2])

    def reach_over(self, arm, q, g):
        """Joint move to q; with tall things about, first to a point above them all, then straight down."""
        if self.tall and not self.clutter:
            p, M = kin.fk(arm, q)[:2]
            up = TABLE + max(h for *_, h in self.tall) + .035 - p[2]
            if up > .01:
                for u in (up, .6 * up):
                    q1, e, _ = kin.ik(arm, p + [0, 0, u], M, q)
                    if e < .004:
                        self.joints(arm, q1, g)
                        self.line(arm, p, M, g, .02)
                        return
        elif self.clutter:                                    # the way there that keeps clearest of what stands around
            p, M = kin.fk(arm, q)[:2]
            q0, high_ = self.last()[0][arm], [v[0] for u in (.08, .15, .22) for v in [kin.ik(arm, p + [0, 0, u], M, q)] if v[1] < .004]
            ways = [[q]] + [[h, q] for h in high_] + [[UP[arm], h, q] for h in high_] + [[UP[arm], q]]
            def depth(way):
                P, a = [], q0
                for b in way:
                    n = max(7, int(np.abs(b - a).max() / .08))
                    P += [a + (b - a) * k / n for k in range(1, n + 1)]
                    a = b
                d = np.maximum(0., self.brush(arm, P, (p[:2],), open_=True, each=True) - .004)
                return float(d[:-3].max()) + .25 * float(d.sum())             # how deep, and for how much of the way: the last bit is the same for all
            D = [depth(w) + .001 * i for i, w in enumerate(ways)]
            best = ways[int(np.argmin(D))]
            if len(best) > 1:
                self.log(event="detour", direct=D[0], taken=min(D), stops=len(best) - 1)
            for b in best:
                self.joints(arm, b, g)
            return
        self.joints(arm, q, g)

    def home(self, *arms, g=1.):
        """Back to rest, on a way that does not touch what was built."""
        if getattr(self, "varied", False) and self.tall:
            for arm in arms or ARMS:
                self.home_past(arm, g)
            self.hold((arms or ARMS)[-1], g, 3)
            return
        for arm in arms or ARMS:
            Q, G = self.last()
            if self.built and np.abs(Q[arm] - HOME).max() > .05:
                p, M = kin.fk(arm, Q[arm])[:2]
                high_ = [v[0] for u in (.06, .12) for v in [kin.ik(arm, p + [0, 0, u], M, Q[arm])] if v[1] < .004]
                ways = [[HOME]] + [[h, HOME] for h in high_] + [[UP[arm], HOME]] + [[h, UP[arm], HOME] for h in high_]
                D = [max(0., self.reach_in([({**Q, arm: b}, {**G, arm: g}) for b in [Q[arm], *w]], [(b[0], b[1] + .004, b[2] + .012, True) for b in self.built]) - .003) + .001 * i for i, w in enumerate(ways)]
                i = int(np.argmin(D))
                if i:
                    self.log(event="way_home", direct=D[0], taken=D[i])
                for b in ways[i][:-1]:
                    self.joints(arm, b, g)
        super().home(*arms, g=g)

    def home_past(self, arm, g):
        """Back to rest among standing things: over them, and where one stands in the way of the resting hand, wait above."""
        Q, G = self.last()
        if np.abs(Q[arm] - HOME).max() < .05:
            return
        things = [(np.asarray(b[0], float), b[1] + .004, b[2] + .012, True) for b in [*self.built, *self.tall]]
        deep = lambda way: max(0., self.reach_in([({**Q, arm: b}, {**G, arm: g}) for b in [Q[arm], *way]], things) - .003)
        p, M = kin.fk(arm, Q[arm])[:2]
        high_ = [v[0] for u in (.06, .12, .18) for v in [kin.ik(arm, p + [0, 0, u], M, Q[arm])] if v[1] < .004]
        ways = [w + e for e in ([HOME], [UP[arm], HOME], [UP[arm]]) for w in [[]] + [[h] for h in high_]]
        now = deep([Q[arm] + 1e-3])                          # touching something already: only what comes on top of that counts
        D = [max(0., deep(w) - now) + .001 * i for i, w in enumerate(ways)]
        if getattr(self, "cramped", False) and things:       # thing by thing: the one just let go must not hide another, and from a narrow place straight back first
            each = lambda way: np.maximum(0., self.reach_in([({**Q, arm: b}, {**G, arm: g}) for b in [Q[arm], *way]], things, each=True) - .003)
            back = [v[0] for b, u in ((.08, 0.), (.14, 0.), (.08, .06), (.14, .06), (.20, .03)) for v in [kin.ik(arm, p - M[:, 0] * [b, b, 0] + [0, 0, u], M, Q[arm])] if v[1] < .006]
            ways += [[b, *e] for e in ([HOME], [UP[arm], HOME]) for b in back]
            n0 = each([Q[arm] + 1e-3])
            D = [float(np.maximum(0., each(w) - n0).max()) + .001 * i for i, w in enumerate(ways)]
        i = int(np.argmin(D))
        if i:
            self.log(event="way_home", direct=D[0], taken=D[i], waits_above=bool(ways[i][-1] is UP[arm]))
        for b in ways[i]:
            self.joints(arm, b, g)

    def resting(self, xy, r, top):
        """How deep a hand at rest would be in something that stands here."""
        return max(0., self.reach_in([({a: HOME + e for a in ARMS}, {a: 1. for a in ARMS}) for e in (0., .001)], [(np.asarray(xy, float), r + .008, top + .02, True)]))

    def off(self, arm):
        """Leave upwards until above everything tall."""
        if self.tall:
            q, g = (v[arm] for v in self.last())
            p, M = kin.fk(arm, q)[:2]
            up = TABLE + max(h for *_, h in self.tall) + .035 - p[2]
            for u in (up, .6 * up):
                if u > .01 and kin.ik(arm, p + [0, 0, u], M, q)[1] < .004:
                    self.line(arm, p + [0, 0, u], M, g, .02)
                    return

    def moved(self, a, b, r=None, h=None):
        """Something that stood at a now stands at b (or was measured to stand there)."""
        near = [i for i, t in enumerate(self.tall) if np.linalg.norm(t[0] - a) < .06]
        if near:
            i = min(near, key=lambda i: np.linalg.norm(self.tall[i][0] - a))
            self.tall[i] = (np.array(b, float), r or self.tall[i][1], h or self.tall[i][2])
        elif h and h > .05:
            self.tall.append((np.array(b, float), r, h))

    def rise(self, arm, up=.08):
        q, g = (v[arm] for v in self.last())
        p, M = kin.fk(arm, q)[:2]
        if self.tall and p[2] < TABLE + .22 and kin.ik(arm, p + [0, 0, up], M, q)[1] < .004:
            self.line(arm, p + [0, 0, up], M, g, .02)

    # ---------- wrist camera ----------
    def watch(self, xy, z=.02, arms=ARMS, busy=(), need=0.):
        """Best (cost, arm, joints) to see this spot from close by with a wrist camera, the open fingers out of the way."""
        best = None
        before = [v for x, v in self.unseen_from if np.linalg.norm(x - np.asarray(xy)[:2]) < .05]           # from there it did not show what was looked for
        for arm, round_ in itertools.product(arms, np.deg2rad((0, 50, -50, 100, -100)) if before else (0.,)):
            b = kin.BASE[arm][:2]
            fwd = kin.rot(2, round_) @ np.r_[(np.asarray(xy) - b) / np.linalg.norm(np.asarray(xy) - b), 0]
            P, M = [], []
            high = (.20, .24) if self.tall else ()
            for back, up, tilt in itertools.product((.02, .05, .08, .11), (.10, .13, .16, *high), np.deg2rad((0, 15, 30, 45))):
                R = grasp_R([-fwd[1], fwd[0], 0], fwd, tilt)
                R = R if (R[:, 2] @ np.array([0, 0, 1])) > 0 or tilt == 0 else R
                for flip in (1, -1):
                    R2 = np.stack([R[:, 0], flip * R[:, 1], np.cross(R[:, 0], flip * R[:, 1])], 1)
                    if self.tall and self.bumps(np.r_[np.asarray(xy) - back * fwd[:2], up], R2[:, 0]):
                        continue
                    P.append(np.r_[np.asarray(xy) - back * fwd[:2], TABLE + up])
                    M.append(R2)
            if not P:
                continue
            P, M = np.array(P), np.array(M)
            q, ok = solve(arm, P, M, [self.last()[0][arm]] + _seeds())
            for i in np.flatnonzero(ok):
                cam = kin.wrist(arm, q[i])
                p = np.r_[xy, TABLE + z]
                u, d = cam.project(p), cam.depth(p)
                if not .09 < d < (.42 if self.tall else .32) or abs(u[0] - 320) > 60 or abs(u[1] - 215) > 90:
                    continue
                look = cam.R[:, 2] @ np.array([0, 0, 1.])            # 1 = straight down
                c = np.abs(q[i] - self.last()[0][arm]).max() + np.hypot(u[0] - 320, u[1] - 200) / 200 + 2 * max(0, d - max(.22, need)) + 5 * max(0, need - d) + abs(look - .75) + (.6 if arm in busy else 0)
                if self.clutter:
                    c += 25 * max(0., self.brush(arm, [q[i]], open_=True) - .004)
                if before:
                    v = (cam.pos - p) / np.linalg.norm(cam.pos - p)
                    c += 12 * max(0., max(float(v @ w) for w in before) - .75)
                if best is None or c < best[0]:
                    best = (float(c), arm, q[i])
        return best

    # ---------- carrying ----------
    fences = []                     # (left, right, front, top) of the boxes that stand on the table

    def into_walls(self, arm, Q):
        """How deep (m) the hand reaches into the boxes in each of the poses Q."""
        out = np.zeros(len(Q))
        p, r = kin.chains(arm, Q)[:2]
        for x0, x1, y0, top in self.fences:
            d = np.minimum.reduce([p[..., 0] - x0, x1 - p[..., 0], p[..., 1] - y0, TABLE + top - p[..., 2]]) + r
            out = np.maximum(out, d.max(1))
        return out

    def plan_drop(self, thing, dst, z1=0., near=(), near1=(), arms=ARMS, lift=.05):
        """Something low that goes into a box: how it lands does not matter. So take it with an upright hand, the fingertips close to the table, and lean the hand only while it rises, as far as the way over the rim needs."""
        h, size = high(thing), getattr(thing, "size", None)
        G = grips(thing.pts)
        slid = getattr(thing, "slid", ())
        if slid:
            G = [c for c in G if all(abs(np.cos(c[2]) * d[0] + np.sin(c[2]) * d[1]) < .94 for d in slid)] or G
        G = G[:10]
        if not G:
            return None
        low = .004 if h < .03 else .007
        if h > .025 and sum(t < .013 and np.linalg.norm(p - thing.xy) < .05 for p, t in getattr(self, "void_", ())) % 2:          # nothing between the fingers down there: it stands on legs, or gets narrow at its foot
            low = .5 * h
        others = _all_points([(n.xy + n.pts, n.z0 + high(n)) for n in near], thing.xy, thing.pts)
        axis = None
        if size is not None and max(size) > 1.8 * min(size) and max(size) > .06:
            (_, _), (e0, e1), e2 = cv2.minAreaRect(np.float32(thing.pts * 1000))
            e2 = np.deg2rad(e2 + (90 if e1 > e0 else 0))
            axis = np.array([np.cos(e2), np.sin(e2), 0.])
        rim = max([z1] + [n.height + n.z0 for n in near1])
        up = TABLE + max(rim, thing.z0) + low + lift
        dst = np.asarray(dst, float)
        W = []                                                               # how the hand may be turned above the box
        for t in np.deg2rad((15, 30, 45)):
            for y in np.deg2rad(np.arange(0, 360, 20)):
                o = np.array([np.cos(y), np.sin(y), 0.])
                for sg in (1, -1):
                    W.append(grasp_R(o, sg * np.array([-o[1], o[0], 0.]), t))
        W, out = np.array(W), []
        for arm in arms:
            b, other = kin.BASE[arm][:2], park("right" if arm == "left" else "left")[:2]
            if max(np.linalg.norm(thing.xy - b), np.linalg.norm(dst - b)) > .74:
                continue
            qd, o1 = solve(arm, np.repeat(np.r_[dst, up][None], len(W), 0), W)
            qs, o2 = solve(arm, np.repeat(np.r_[thing.xy, up][None], len(W), 0), W, [qd])
            J = np.flatnonzero(o1 & o2 & (np.abs(qs - qd)[:, :5].max(1) < 2.2))
            if not len(J):
                continue
            base = .4 * (min(np.linalg.norm(thing.xy - other), np.linalg.norm(dst - other)) < .16) + .3 * (self.arm is not None and self.arm != arm)
            fwd, C = (thing.xy - b) / np.linalg.norm(thing.xy - b), []
            for (c, off, a, w), side, tilt, sg in itertools.product(G, (0, np.pi), np.deg2rad((0, 15, 30)), (1, -1)):
                if tilt == 0 and sg < 0:
                    continue
                o = np.array([np.cos(a + side), np.sin(a + side), 0])
                lean = sg * np.array([-o[1], o[0], 0])
                tip = max(low, HALF * np.sin(tilt) + .001, h - .047)          # the lower corner of a leaning finger just clears the table
                clear = _room(thing.xy + off, o, w / 2 + self.MARGIN, others, thing.z0 + tip)
                if clear < .002 or tilt and tip > max(.6 * h, .0055):       # leaning, the fingertips would close above the middle of it
                    continue
                M0 = grasp_R(o, lean, tilt)
                C.append((base + c + 8 * max(0., w - .055) + np.linalg.norm(thing.xy - dst) + (1.2 if h < .03 else .8) * tilt + (.3 * max(0, -lean[:2] @ fwd) if tilt else 0) + 5 * max(0, .010 - clear) * 10, thing.xy + off, M0, w, tilt, tip))
            if not C:
                continue
            M0 = np.array([c[2] for c in C])
            at = np.array([np.r_[c[1], TABLE + thing.z0 + c[5]] for c in C])
            qa, ok = solve(arm, at, M0)
            wall = 25. * np.maximum(self.into_walls(arm, qa) - .003, 0.) if ok.any() else np.zeros(len(C))
            K = []
            for i in np.flatnonzero(ok):
                turn = np.arccos(np.clip((np.einsum("jab,ab->j", W[J], M0[i]) - 1) / 2, -1, 1))
                d = np.abs(qs[J] - qa[i])
                v = .22 * turn + .12 * d[:, :5].max(1) + .12 * d[:, 5] + .15 * np.abs(qd[J][:, 5]) + 9. * ((d[:, :5].max(1) > 2.) | (d[:, 5] > 2.6) | (turn > 2.))
                if axis is not None:                                         # something long goes in along the box
                    v = v + 2.5 * max(size) * np.abs(np.einsum("jab,b->ja", W[J], M0[i].T @ axis)[:, 1])
                for j in np.argsort(v)[:2]:
                    if v[j] < 5:
                        again = sum(np.linalg.norm(C[i][1] - p) < .02 and M0[i][:, 0] @ R[:, 0] > .9 and abs(M0[i][:, 1] @ R[:, 1]) > .9 for p, R in self.refused)
                        again += sum(np.linalg.norm(C[i][1] - p) < .05 and M0[i][:, 0] @ e > .6 and C[i][4] > .1 for p, e in getattr(self, "stops", ()))
                        K.append((C[i][0] + float(v[j] + wall[i]) + 1. * again, i, int(J[j])))
            for v, i, j in sorted(K)[:14]:
                e, src, M, w, tilt, tip = C[i]
                q1, g1 = solve(arm, [np.r_[src, up]], W[j][None], [qa[i], qs[j]])
                if g1[0]:
                    out.append(dict(cost=float(v), long=float(max(size)) if size is not None else 0., arm=arm, src=src, dst=dst, M0=M, M1=W[j], width=w, qa=qa[i], tip=tip, up=up, up0=up, z0=thing.z0, z1=z1, hits=0., qm=qd[j], stands=h, turns=True))
        if not out:
            return None
        out = sorted(out, key=lambda g: g["cost"])
        return {**out[0], "more": out[1:]}

    def plan(self, thing, dst, dyaw=0., z1=0., near=(), near1=(), arms=ARMS, lift=.05, tilts=(0, 15, 30, 45), free_turn=False, share=None, low=False, rise=None):
        """Cheapest reachable way to take `thing` to dst, turned by dyaw, standing at height z1. near: other footprints (Solid) to keep the fingers out of."""
        if self.fences and free_turn and getattr(self, "toss", None) is not None and any(t > .03 and np.linalg.norm(p - thing.xy) < .07 for p, t in getattr(self, "void_", ())):          # the hand closed on nothing up there: it is low
            thing = copy.copy(thing)
            thing.height, thing.top = min(thing.height, .04), 0.
        flat = bool(self.fences) and getattr(self, "toss", None) is not None and high(thing) <= .075 and not getattr(thing, "rim", False)
        if flat and free_turn and z1 > .05:
            return self.plan_drop(thing, dst, z1, near, near1, arms, lift)           # (what one hand cannot do like this is handed over to the other)
        tall = thing.height > .06                   # hold tall things around the middle, or they swing
        tip = (max(.5 * high(thing), .55 * thing.height) if tall else min(self.TIP, thing.height * .6)) if share is None else share * thing.height
        if getattr(self, "varied", False) and (thing.height < .03 or getattr(thing, "slab", False)) and share is None:             # how high a low thing is shows badly: rather hold it low
            tip = min(tip, .007)
        if self.upright and (thing.height > .06 or high(thing) > .08) and share is None:          # something that stands: hold it above its middle, it hangs still then
            tall, tip = True, max(.62 * high(thing), .6 * thing.height)
        if getattr(thing, "hold", 0) and share is None:
            tall, tip = True, thing.hold
        if flat and share is None:                              # low and on its way to a box: laid down for the other hand
            tall, tip, tilts = False, .006, (0, 15)
        if self.upright and share is None and tall and hasattr(thing, "profile") and high(thing) > .15:
            z, r = thing.profile                              # where the side is straight: further up it slides out of the fingers
            wide_ = r > .93 * np.percentile(r, 80)
            ok = [q for q in np.arange(tip, .38 * high(thing), -.005) if (z >= q).any() and wide_[(z > q - .018) & (z < q + .024)].all()]
            tip = float(ok[0]) if ok else tip
        if share is None and tall:
            tip = max(tip - sum(d for p, d in self.lower_ if np.linalg.norm(p - thing.xy) < .025), min(tip, .35 * max(high(thing), thing.height)))
        if self.upright and share is None and max(high(thing), thing.height) < .088:              # not tall enough to swing: low, where it does not get narrower
            tip = min(tip, .4 * max(high(thing), thing.height))
        wide, size = None, getattr(thing, "size", None)
        lies = self.upright and size is not None and max(size) > 1.8 * min(size) and max(size) > .1 and high(thing) < 1.3 * min(size)          # it lies on its side
        if tall and share is None and hasattr(thing, "size") and min(thing.size) > .070:                # too wide around the middle: hold it by its head
            wide, tip = cv2.minAreaRect(np.float32(thing.pts * 1000)), getattr(thing, "hold", 0) or (max(.66 * high(thing), .85 * thing.height) if self.upright else max(.7 * high(thing), .95 * thing.height))
        if wide is not None and lies:                                              # nothing to hold it by further up: around its middle, however wide it looks
            tip = max(self.TIP, min(high(thing) - .049, .45 * high(thing)))
        a0, ab = thing.xy, np.asarray(dst, float) - thing.xy
        off = lambda p: np.linalg.norm(p - a0 - np.clip((p - a0) @ ab / max(ab @ ab, 1e-9), 0, 1) * ab)                  # distance from the way there
        cross = [high(n) + n.z0 for n in near if not low and n.height > .045 and off(n.xy) < .10 + np.abs(n.pts).max()]
        up = TABLE + max(thing.z0, z1, max([n.height + n.z0 for n in near1], default=0) if not low else 0, max(cross, default=0)) + tip + lift
        up0 = up if rise is None else min(up, TABLE + thing.z0 + tip + rise)          # rise: only so far straight up, the rest on the way
        ridge, face = getattr(thing, "ridge", None), getattr(thing, "face", None)
        best, more = None, []
        length = None
        if lies:
            (_, _), (e0, e1), e2 = cv2.minAreaRect(np.float32(thing.pts * 1000))
            e2 = np.deg2rad(e2 + (90 if e1 > e0 else 0))
            length = np.array([np.cos(e2), np.sin(e2)])
            tilts = tuple(dict.fromkeys((*tilts, 60, 75, 90)))
            if share is None and high(thing) - tip > .049:                                # room for the palm over its back, the fingers still below its middle
                tip, up = tip + (d := max(0, min(high(thing) - .049, .45 * high(thing)) - tip)), up + d
                up0 = up0 + d
        above = (high(thing) if length is not None else max(high(thing), getattr(thing, "top", 0.) or 0.)) - tip              # what reaches up from the fingers must go past the palm: from above only if it is short
        if self.upright and above > .055:
            tilts = tuple(t for t in (*tilts, 60, 75, 90) if t > 40)
            palm = lambda u, half: u > .9 or above < .052 / np.cos(u) - half * np.tan(u)         # does what stands above the fingers pass the palm, or would the palm push it over?
        else:
            palm = None
        if getattr(self, "careful", False) and tip < .03:                             # a hand that lies that low pushes it away instead
            tilts = tuple(t for t in tilts if t <= 60) or tilts
        G, slid = grips(thing.pts), getattr(thing, "slid", ())
        along = lambda c, d: abs(np.cos(c[2]) * d[0] + np.sin(c[2]) * d[1])
        if ridge is not None:
            G = [c for c in G if along(c, ridge) > .96] or G
        elif slid:                                            # held so it slipped away: across its other side, however wide
            G = [c for c in G if all(along(c, d) < .8 for d in slid)] or G
        if self.exact is not None:
            G = self.squarely(thing.pts, G, high(thing) < .03 or getattr(thing, "slab", False))
        G = G[:14]
        turns_ = {c[2]: self.askew(thing.pts, c[2]) if self.exact is not None and wide is None else 0. for c in G}
        if wide is not None:
            a = np.deg2rad(wide[2] + (90 if wide[1][0] > wide[1][1] else 0))                  # across its narrower side
            G = [(.1 + .01 * abs(d), np.zeros(2), a + np.deg2rad(d), .076) for d in (0, -12, 12, -25, 25)]
        others = _all_points([(n.xy + n.pts, n.z0 + high(n)) for n in near], thing.xy, thing.pts)
        others1 = _all_points([(n.xy + n.pts, n.z0 + high(n)) for n in near1], np.asarray(dst, float)[:2], thing.pts)
        for arm in arms:
            b, other = kin.BASE[arm][:2], park("right" if arm == "left" else "left")[:2]
            if max(np.linalg.norm(thing.xy - b), np.linalg.norm(np.asarray(dst) - b)) > .74:
                continue
            C = []
            base = .4 * (min(np.linalg.norm(thing.xy - other), np.linalg.norm(np.asarray(dst) - other)) < .16) + .3 * (self.arm is not None and self.arm != arm)
            fwd = (thing.xy - b) / np.linalg.norm(thing.xy - b)
            for (g, off, a, w), side, tilt, sg, dy in itertools.product(G, (0, np.pi), np.deg2rad(tilts), (1, -1), np.deg2rad((0, 90, 180, 270)) if free_turn else self.swerve):
                if tilt == 0 and sg < 0:
                    continue
                o = np.array([np.cos(a + side), np.sin(a + side), 0])
                if ridge is not None and abs(o[:2] @ ridge) < .96:              # slopes: the fingers would slide off upwards
                    continue
                s = np.array([-o[1], o[0], 0])
                turn = dyaw + dy - turns_.get(a, 0.)
                src = thing.xy + off
                D = np.asarray(dst) + kin.rot(2, turn)[:2, :2] @ off
                R1 = kin.rot(2, turn)
                if palm is not None and not palm(tilt, w / 2):
                    continue
                if palm is not None:                                             # the pads around its middle, not just the tips on its near side
                    ahead = grasp_R(o, sg * s, tilt)[:2, 0]
                    src, D = src + .010 * ahead / np.linalg.norm(ahead), D + .010 * R1[:2, :2] @ ahead / np.linalg.norm(ahead)
                elif tilt > 0 and getattr(thing, "deep", 0.):                    # something irregular: the fingers reach well past its middle
                    ahead = grasp_R(o, sg * s, tilt)[:2, 0]
                    src, D = src + thing.deep * ahead / np.linalg.norm(ahead), D + thing.deep * R1[:2, :2] @ ahead / np.linalg.norm(ahead)
                clear = min(_room(src, o, w / 2 + self.MARGIN, others, thing.z0 + tip), _room(D, R1 @ o, w / 2 + self.MARGIN, others1, z1 + tip))
                if clear < .002:
                    continue
                lean = sg * s
                if self.upright and not tall:                                  # a long thing lying: towards its ends it is narrow and turns away
                    g = g + 2. * max(0, np.hypot(*off) - .03)
                if tall and wide is None:                                      # a tall thing held beside its middle, or by its thin neck, tips over
                    g = g + 30 * max(0, np.hypot(*off) - .006) + 1.5 * max(0, .6 - w / (np.ptp(thing.pts, 0).mean() + 1e-6))
                cost = base + g + np.linalg.norm(src - D) + (1.6 if self.upright and tall else .8 if wide is not None else .35 if thing.height > .045 else .7) * tilt + (.3 * max(0, -lean[:2] @ fwd) if tilt else 0) + 5 * max(0, .012 - clear) + (4 * max(0, .03 - clear) if self.tall else 0) + .05 * abs(turn) + (2.5 * abs(dy) if len(self.swerve) > 1 else 0.)
                if face is not None:                                           # over the edge of what it goes onto: the hand keeps on this side of it
                    cost += .9 * max(0, .9 - float(lean[:2] @ face))
                M0 = grasp_R(o, lean, tilt)
                if length is not None:                                         # taken from its end it slides out: its end is round
                    cost += .9 * max(0, tilt - .5) * abs(lean[:2] @ length)
                cost += sum(1.5 for d in getattr(thing, "slid", ()) if abs(d[:2] @ o[:2]) > .8)          # it slid out of the fingers when held this way: its sides may slope
                C.append((cost, src, D, M0, R1 @ M0, w, tilt))
            C = sorted(C, key=lambda c: c[0])
            n = 160 if length is None else 600
            if len(C) > n:                                                    # something round can be held in so many ways that the upright ones fill the list: the best of every lean gets its turn, high up only those reach
                seen = {}
                for c in C[n:]:
                    seen.setdefault(c[6], []).append(c)
                C = C[:n] + [c for t in sorted(seen) for c in seen[t][:max(0, 48 - sum(q[6] == t for q in C[:n]))]]
            if not C:
                continue
            M0, M1 = np.array([c[3] for c in C]), np.array([c[4] for c in C])
            at = lambda k, z: np.array([np.r_[c[k], z] for c in C])
            qa, ok = solve(arm, at(1, TABLE + thing.z0 + tip), M0)
            ql, o1 = solve(arm, at(1, up0), M0, [qa])
            six = np.eye(6)[5]
            qm, o2 = solve(arm, at(2, up), M1, [ql, ql + np.pi * six, ql - np.pi * six])
            qb, o3 = solve(arm, at(2, TABLE + z1 + tip + self.DROP), M1, [qm])
            ok = ok & o1 & o2 & o3 & (np.abs(qm - ql)[:, :5].max(1) < 2.2)
            hits = np.zeros(len(C))
            stopped = np.array([sum(np.linalg.norm(c[1] - p) < .05 and c[3][:, 0] @ d > .6 for p, d in getattr(self, "stops", ())) for c in C])
            again = stopped + np.array([sum(np.linalg.norm(c[1] - p) < .02 and c[3][:, 0] @ R[:, 0] > .9 and abs(c[3][:, 1] @ R[:, 1]) > .9 for p, R in self.refused) for c in C])
            tot = np.where(ok, self.shy * again + np.array([c[0] for c in C]) + .1 * np.abs(qa[:, 5]) + .15 * np.abs(qm[:, 5] - ql[:, 5]), np.inf)
            tall_ones = [(n.xy, max(n.size) / 2 + .01 * self.upright, n.z0 + high(n)) for n in (*near, *near1) if n.z0 + n.height > .045 and hasattr(n, "size")]
            if self.exact is not None:
                tall_ones = [p for n in self.exact for p in self.stakes(n) if p[2] > .045]
            pile = [p for p in self.pile if .02 < np.linalg.norm(p[0] - thing.xy) < .22 and p[2] > .045]
            if (self.clutter or tall_ones or pile) and ok.any():
                for i in np.argsort(tot)[:48]:
                    if not ok[i]:
                        break
                    d = self.brush(arm, [qa[i], ql[i], (2 * ql[i] + qm[i]) / 3, (ql[i] + 2 * qm[i]) / 3, qm[i], qb[i]], (thing.xy, np.asarray(dst)), tall_ones, self.BACK if tall_ones else 0.)
                    if pile:                                 # what was built so far stands close to where this one is fetched
                        d = max(d, self.brush(arm, [qa[i], ql[i]], (thing.xy,), pile, self.BACK, open_=True))
                    hits[i] = max(0., d - .004)
                    tot[i] += (.5 + 30 * hits[i]) * (hits[i] > 0)
                    if hits[i] == 0:
                        break
            for n, i in enumerate(np.argsort(tot)[:12]):
                if not ok[i]:
                    break
                c = C[i]
                g = dict(cost=float(tot[i]), deep=getattr(thing, "deep", 0.), long=float(np.ptp(thing.pts @ thing.pts[np.abs(thing.pts).sum(1).argmax()] / max(np.linalg.norm(thing.pts[np.abs(thing.pts).sum(1).argmax()]), 1e-6))), arm=arm, src=c[1], dst=c[2], M0=c[3], M1=c[4], width=c[5], qa=qa[i], tip=tip, up=up, up0=up0, z0=thing.z0, z1=z1, hits=float(hits[i]), qm=qm[i], stands=max(high(thing), getattr(thing, "top", 0.) or 0.))
                if getattr(thing, "via", None) is not None:
                    g["via"] = [np.asarray(v, float) + c[2] - np.asarray(dst, float) for v in thing.via]
                more.append(g)
                if n == 0 and (best is None or g["cost"] < best["cost"]):
                    best = g
        if best is None and cross:                            # out of reach that high up: pass lower
            return self.plan(thing, dst, dyaw, z1, near, near1, arms, lift, tilts, free_turn, share, True)
        if best is not None:
            best["more"] = sorted((g for g in more if g is not best), key=lambda g: g["cost"])
        return best

    # ---------- going through a motion in the mind ----------
    def reach_in(self, motion, others, held=None, keep=(), each=False):
        """How deep (m) a hand, an arm or the held thing (arm, radius, height, grip height) gets into any of the others (xy, radius, top) during a queued motion."""
        C = []
        for xy, r, h, sure in others:
            r1 = r if sure else min([r] + [np.linalg.norm(xy - k) - .012 for k in keep])
            if r1 > .3 * r:
                C.append((*xy, r1, h))
        if not C or not motion:
            return np.zeros(1) if each else 0.
        C, worst = np.array(C), np.zeros(len(C))
        for a in ARMS:
            Q, g = np.array([m[0][a] for m in motion]), np.array([m[1][a] for m in motion])
            if np.ptp(Q, 0).max() < 1e-6:
                continue
            u = np.r_[0, np.cumsum(np.maximum(np.abs(np.diff(Q, axis=0)).max(1), 1e-6))]                 # evenly along the way, however fast it goes
            v = np.linspace(0, u[-1], int(u[-1] / .035) + 2)
            Q, g = np.stack([np.interp(v, u, q) for q in Q.T], 1), np.interp(v, u, g)
            p, w, tip, R = kin.chains(a, Q)
            half = (np.maximum(0., .054 * g - .01) + PAD / 2)[:, None]                                    # where the two fingers are
            f = np.stack([tip - R[:, :, 0] * b + R[:, :, 1] * e * half for b in (0., .03, .05) for e in (1, -1)], 1)
            p, w = np.concatenate([p[:, :7], p[:, 9:], f], 1), np.r_[w[:7], w[9:], np.full(6, .010)]
            side = C[:, 2] + w[:, None] - np.hypot(p[..., None, 0] - C[:, 0], p[..., None, 1] - C[:, 1])
            below = TABLE + C[:, 3] - (p[..., None, 2] - w[:, None])
            worst = np.maximum(worst, np.minimum(side, below).reshape(-1, len(C)).max(0))
            if held is not None and held[0] == a and (g < .05).any():
                t = tip[g < .05]
                if len(held) > 4:                         # its own outline, turned and leaning as the hand is; on the way it may sag a little, at its place it rests on others
                    w = t[:, None] + np.einsum("nab,mb->nma", R[g < .05], held[4])
                    side = C[:, 2] + held[1] - np.hypot(w[..., None, 0] - C[:, 0], w[..., None, 1] - C[:, 1])
                    below = TABLE + C[:, 3] + .015 * (np.hypot(*(t[:, :2] - held[5]).T) > .01)[:, None, None] - w[..., None, 2]
                    worst = np.maximum(worst, np.minimum(side, below).reshape(-1, len(C)).max(0))
                    continue
                side = C[:, 2] + held[1] - np.hypot(t[:, None, 0] - C[:, 0], t[:, None, 1] - C[:, 1])
                below = TABLE + C[:, 3] + .012 - (t[:, None, 2] - held[3])          # what hangs in the fingers sags and swings a little
                worst = np.maximum(worst, np.minimum(side, below).reshape(-1, len(C)).max(0))
        return worst if each else float(worst.max())

    def girth(self, n):
        """Half its width; a round thing standing up can be wider higher up than where it was measured."""
        r = max(n.size) / 2 if hasattr(n, "size") else np.hypot(*n.pts.T).max()
        t = getattr(n, "thing", None)
        if self.upright and t is not None and t.mask is not None:
            r = max(r, min(self.stature(t)[0], 1.25 * r))
        return r

    def stakes(self, n, room=0.):
        """What a thing covers as a row of round posts (centre, radius, top): a long board is no disc. room: to keep from what stands already, where the least touch spoils it."""
        (x, y), (e0, e1), w = cv2.minAreaRect(np.float32(n.pts * 1000))
        l, b, w = max(e0, e1) / 1000, max(min(e0, e1), 1.) / 1000, np.deg2rad(w + (90 if e1 > e0 else 0))
        u = np.linspace(-.5, .5, int(np.ceil(2.5 * (l - b) / b)) + 1) * (l - b) if l > 1.1 * b else [0.]
        return [(n.xy + np.array([x, y]) / 1000 + t * np.array([np.cos(w), np.sin(w)]), .54 * b + (room if getattr(n, "stands", False) else .3 * room), n.z0 + high(n)) for t in u]

    @staticmethod
    def askew(pts, a):
        """By how much a thing with straight sides turns when flat fingers close on it in this direction: nearly until it is square between them."""
        w = np.deg2rad(cv2.minAreaRect(np.float32(pts * 1000))[2])
        return .85 * ((a - w + np.pi / 4) % (np.pi / 2) - np.pi / 4)

    def squarely(self, pts, G, flat):
        """Grips for a part that has to end level and straight: held beside its middle a board hangs down on one side, held askew it turns."""
        m = pts.mean(0)
        return sorted(((c + (60 if flat else 30) * max(0., np.hypot(*(off - m)) - .004) + 4 * abs(self.askew(pts, a)), off, a, w) for c, off, a, w in G), key=lambda g: g[0])

    def rehearse(self, thing, G, near):
        """The first of these ways to carry `thing` that touches nothing from beginning to end, or the one that touches least."""
        others = [(n.xy, self.girth(n) + .007 * (high(n) > .045), n.z0 + high(n), True) for n in near] + [(*c, False) for c in self.clutter]
        if self.exact is not None:
            others = [(*p, True) for n in self.exact for p in self.stakes(n, .010)] + [(*c, False) for c in self.clutter]
        if not others or not G:
            return G[0] if G else None
        log, state, best = self.log_f, (list(self.queue), self.arm, self.miss), None
        self.log_f = None
        r = self.girth(thing)
        foot = [p for p, *_ in self.stakes(thing)] if self.exact is not None else ()
        try:
            for k, g in enumerate(G):
                self.queue, self.arm = list(state[0]), state[1]
                n = len(self.queue)
                self.carry(g)
                held = (g["arm"], r, high(thing), g["tip"])
                if len(foot):
                    held = (g["arm"], 1.12 * self.stakes(thing)[0][1], *held[2:], (np.c_[np.array(foot), np.full(len(foot), TABLE + thing.z0)] - np.r_[g["src"], TABLE + g["z0"] + g["tip"]]) @ g["M0"], np.asarray(g["dst"], float)[:2])
                D = np.maximum(0., self.reach_in(self.queue[n:], others, held, (thing.xy, g["dst"]), each=True) - .003)
                d = float(D.max())
                harm = ((1. if self.upright else .5) + 30 * float(D.sum())) * (d > 0)          # every thing touched counts, and one that stands falls over
                v = g["cost"] + harm + .002 * (len(self.queue) - n) + .3 * (self.miss - state[2])
                self.miss = state[2]
                if best is None or v < best[0]:
                    best = (v, {**g, "hits": d, "harm": harm}, k)
                if d == 0 and v < g["cost"] + .5:
                    break
        finally:
            self.log_f, (self.queue, self.arm, self.miss) = log, state
        if best[2] or best[1]["hits"]:
            self.log(event="rehearsed", tried=k + 1, chosen=best[2], depth=best[1]["hits"])
        return best[1]

    def around(self, G):
        """The same carries, but coming to the place from another side than straight from where the thing stands."""
        out = []
        for g in G:
            a, b = np.asarray(g["src"], float), np.asarray(g["dst"], float)
            W = [[b + .11 * np.array([np.cos(t), np.sin(t)])] for t in np.arange(8) * np.pi / 4]
            W += [[np.array([a[0], b[1] + e]), np.array([b[0], b[1] + e])] for e in (.13, -.13)]
            for w in W:
                P = [a, *w, b]
                if all(-.34 < p[1] < .14 and abs(p[0]) < .5 for p in w):
                    out.append((g["cost"] + sum(np.linalg.norm(q - p) for p, q in zip(P, P[1:])) - np.linalg.norm(b - a), {**g, "via": w}))
        return [g for _, g in sorted(out, key=lambda v: v[0])]

    def out(self, arm):
        """The other arm, if it is neither at home nor swung aside."""
        o = "right" if arm == "left" else "left"
        q = self.last()[0][o]
        return o if min(np.abs(q - HOME).max(), np.abs(q - ASIDE[o]).max()) > .05 else None

    def carry(self, g):
        arm = g["arm"]
        self.log(event="carry", **{k: g[k] for k in ("arm", "src", "dst", "width", "cost", "tip", "up", "z1")}, hand=g["M0"][:, 0], open_dir=g["M0"][:, 1])
        go = lambda: self._carry(arm, g)
        old = self.out(arm)
        o = "right" if arm == "left" else "left"
        W = [np.asarray(p, float)[:2] for p in (g["src"], *g.get("via", ()), g["dst"])]
        W = [a + (b - a) * u for a, b in zip(W, W[1:]) for u in (np.linspace(0, 1, 9) if g.get("via") else (0, 1))]            # a detour may lead past it
        near = min(np.linalg.norm(p - park(o)[:2]) for p in W) < (.24 if getattr(self, "careful", False) else .17)
        if near and not old and np.abs(self.last()[0][o] - HOME).max() < .05:        # the other hand rests just there: take it away meanwhile
            together(self, lambda: self.aside(o), o, lambda: (self.hold(arm, self.last()[1][arm], 8), go()), arm)
        elif old:
            wait = 5 if np.linalg.norm(kin.fk(old, self.last()[0][old])[0][:2] - g["src"]) > .2 else 14      # until the other hand is out of the way
            together(self, lambda: self.aside(old) if near and (self.tall or getattr(self, "careful", False)) else self.home(old), old, lambda: (self.hold(arm, self.last()[1][arm], wait), go()), arm)
        else:
            go()
        self.arm = arm

    def last_z(self, arm):
        return float(kin.fk(arm, self.last()[0][arm])[0][2])

    def overlap(self, n0, n1, a, b, apart=.22):
        """Two motions one after the other in the queue, the first of arm a, the second of arm b: let them run at the same time as far as the hands stay well apart."""
        A, B = self.queue[n0:n1], self.queue[n1:]
        start = self.queue[n0 - 1] if n0 else (self.q, self.g)
        get = lambda L, k: [(np.asarray(x[0][k]), x[1][k]) for x in L]
        def busy(tr, first):                          # from the first to the last step in which it moves
            p, idx = first, []
            for i, v in enumerate(tr):
                if np.abs(v[0] - p[0]).max() > 1e-6 or abs(v[1] - p[1]) > 1e-6:
                    idx.append(i)
                p = v
            return tr[idx[0]:idx[-1] + 1] if idx else []
        s = {k: (np.asarray(start[0][k]), start[1][k]) for k in (a, b)}
        A_a = get(A, a)
        B_a = busy(get(B, a), A_a[-1] if A_a else s[a])
        A_b = busy(get(A, b), s[b])
        B_b = busy(get(B, b), A_b[-1] if A_b else s[b])
        if not A_a or not B_b:
            return 0
        ta, side = A_a + B_a, 1 if b == "right" else -1
        tip = lambda k, v: kin.fk(k, v[0])[0][0]
        xa = [tip(a, v) for v in ta]
        for wait in range(0, max(len(ta) - len(A_b), 1), 5):
            tb = A_b + [A_b[-1] if A_b else s[b]] * wait + B_b
            if len(tb) >= len(A) + len(B) - 8:
                break
            xb = [tip(b, v) for v in tb]
            n = max(len(ta), len(tb))
            both = range(len(A_b) + wait, len(ta))           # (before and after that everything is as it would have been one after the other)
            if all(side * (xb[min(i, len(xb) - 1)] - xa[i]) > apart for i in both):
                new = [({a: ta[min(i, len(ta) - 1)][0], b: tb[min(i, len(tb) - 1)][0]}, {a: ta[min(i, len(ta) - 1)][1], b: tb[min(i, len(tb) - 1)][1]}) for i in range(n)]
                self.queue = self.queue[:n0] + new
                self.log(event="both_at_once", saved=len(A) + len(B) - n, wait=wait)
                return len(A) + len(B) - n
        self.log(event="one_by_one", first=len(A), second=len(B))
        return 0

    def come_to(self, arm, pre, og, g):
        """To the place from where the hand moves in. Something that stands high must not be swept over on the way there."""
        n, high_ = len(self.queue), max(g.get("stands", 0.), g["tip"] + .02)
        self.over(arm, pre, og)
        if self.exact is None and (not (self.upright or g.get("deep")) or high_ < .09 or g["tip"] < .03):
            return
        it = [(np.asarray(g["src"], float)[:2], g["width"] / 2 + .006, g["z0"] + high_, True)] if self.exact is None else [(*p, True) for n_ in self.exact for p in self.stakes(n_, .010)]
        best = self.reach_in(self.queue[n:], it), self.queue[n:], None
        if best[0] < .002:
            return
        was, start = best[0], self.queue[:n]
        q0 = start[-1][0][arm] if start else self.q[arm]
        (p0, R0), (p1, R1) = kin.fk(arm, q0)[:2], kin.fk(arm, pre)[:2]
        away = p0[:2] - it[0][0]
        away = away / max(np.linalg.norm(away), 1e-6)
        first = [None] + [p0 + [0, 0, u] for u in (.08, .15)] + [p0 + np.r_[.08 * away, u] for u in (0., .08)]
        last = [None] + [p1 + [0, 0, u] for u in (.08, .15)] + [p1 - R1[:, 0] * .07]
        for a in first:
            for b in last:
                if a is None and b is None:
                    continue
                self.queue, q, ok = list(start), q0, True
                for p, M in ((a, R0), (b, R1)):
                    if p is not None:
                        q, e, _ = kin.ik(arm, p, M, q if p is a else pre)
                        ok = ok and e < .006
                        if ok:
                            self.joints(arm, q, og)
                if not ok:
                    continue
                self.joints(arm, pre, og)
                d = self.reach_in(self.queue[n:], it) + .0002 * (len(self.queue) - n)
                if d < best[0]:
                    best = d, self.queue[n:], (a is not None, b is not None)
        self.queue = start + best[1]
        if best[2] is not None:
            self.log(event="not_through_it", at=it[0][0], was=was, now=best[0], steps=len(best[1]))

    def _carry(self, arm, g):
        og, sq = grip(g["width"] / 2 + self.MARGIN), 0.
        deep = bool(g.get("deep"))
        swings = (self.tall or deep) and g["tip"] > .015              # what is held low or lies flat may go faster
        M0, M1, up = g["M0"], g["M1"], g["up"]
        grab, put = np.r_[g["src"], TABLE + g["z0"] + g["tip"]], np.r_[g["dst"], TABLE + g["z1"] + g["tip"] + self.DROP]
        for back in (.13, .10, self.BACK) if (self.upright or deep) and g["tip"] > .10 else (self.BACK,):          # what stands high is easily knocked over by a hand that swings in close by
            pre, ep, _ = kin.ik(arm, grab - M0[:, 0] * back, M0, g["qa"])
            if ep < .004:
                break
        pre = pre if ep < .004 else g["qa"]
        if abs(pre[5]) > 3.1:                                 # the same place, with the wrist turned the other way round
            pre = np.r_[pre[:5], pre[5] - 2 * np.pi * np.sign(pre[5])]
        toss = getattr(self, "toss", None) is not None and np.linalg.norm(np.asarray(g["dst"]) - self.toss) < .08         # it is thrown away: how it lands does not matter
        rough = toss or getattr(self, "brisk", False) or getattr(self, "toss", None) is not None or any(np.linalg.norm(np.asarray(g["dst"])[:2] - p) < r for p, r in getattr(self, "bins", ()))
        care = getattr(self, "careful", False)                # what slips or flies out on the way spoils the order
        self.come_to(arm, pre, og, g)
        self.line(arm, grab, M0, og, .016 if toss else .013 if rough and not swings else .010)
        self.hold(arm, og, 2)
        for f in np.linspace(og, sq, 6)[1:]:
            self.hold(arm, float(f), 1)
        self.hold(arm, sq, 7 if deep else 4)                  # a firm grip before lifting, or the thing slides between the fingers
        if getattr(self, "sliding", False):                   # "push": along the table, not through the air
            up = grab[2]
        else:
            self.line(arm, grab + [0, 0, .008], M0, sq, .004)
            if g.get("turns"):                                # upright until it is clear of the table, then the hand leans for the way over the rim
                self.line(arm, grab + [0, 0, .03], M0, sq, .02)
            self.line(arm, np.r_[g["src"], g.get("up0", up)], M1 if g.get("turns") else M0, sq, .018 if toss and care else .03 if toss else .012 if swings else .024 if rough else .018, ease=2 if swings else 0)
        speed = .026 if toss and care else .034 if toss and g.get("turns") else .050 if toss else (.018 if rough else .0115) if swings else .032 if rough else self.SPEED                 # what stands high swings in the fingers
        n = len(self.queue)
        def across(long=False):
            for p in g.get("via", ()):
                self.line(arm, np.r_[p, up], M1, sq, speed, long, ease=6 if swings else 3)
            self.line(arm, np.r_[g["dst"], up], M1, sq, speed, long and not g.get("via"), ease=(6 if toss else 9) if swings else 8 if care else 4)
        across()
        if "qm" in g and np.abs(self.last()[0][arm] - g["qm"]).max() > .6:       # it turned the way that runs into the end of the wrist's range
            self.queue = self.queue[:n]
            across(True)
            off = np.abs(self.last()[0][arm] - g["qm"]).max()
            self.log(event="other_way_round", off=off)
            if off > .6:                                      # neither way: let every joint go straight to its place
                self.miss += 2 * bool(g.get("turns"))         # (another grip may do without)
                self.queue = self.queue[:n]
                q0 = self.last()[0][arm]
                k = int(max(1.3 * np.linalg.norm(g["dst"] - g["src"]) / self.SPEED, 1.5 * np.abs(g["qm"] - q0).max() / .1)) + 2
                for i in range(1, k + 1):
                    s = i / k
                    self.push(arm, q0 + (g["qm"] - q0) * s * s * (3 - 2 * s), sq)
        self.hold(arm, sq, 1 if toss else 2)
        if toss:
            low = TABLE + (1.05 if self.fences else .78) * g["z1"] + g["tip"]          # (where the rim has been measured: just above it, or something long jams between the walls)
            if g.get("long", 0.) > .10 and g["z1"] > .07 and self.last_z(arm) - low > .02:          # something long hits the rim and flies off again: do not let it fall far
                self.line(arm, np.r_[g["dst"], low], M1, sq, .02)
                self.hold(arm, sq, 1)
            if care:                                          # at rest, wide open, and out before the fingers close again
                self.hold(arm, sq, 3)
                for f in (.15, .3, .5, .75):                  # not so suddenly: what is light flies off a finger that springs open
                    self.hold(arm, f, 1)
                self.hold(arm, 1., 4)
                p, M = kin.fk(arm, self.last()[0][arm])[:2]
                for u in (.08, .05, .03):
                    if kin.ik(arm, p + [0, 0, u], M, self.last()[0][arm])[1] < .004:
                        self.line(arm, p + [0, 0, u], M, 1., .02)
                        break
                self.off(arm)
                return
            self.hold(arm, og, 4)
            self.off(arm)
            return
        slow = .012 if rough else .007 if swings or g["z1"] > .004 else .009
        if up - put[2] > .035:
            self.line(arm, put + [0, 0, .02], M1, sq, 2 * slow)
        self.line(arm, put, M1, sq, slow)
        self.hold(arm, sq, 2 if rough else 4)
        if deep:                                              # nothing of it may stay caught between the fingers
            og = grip(.045)
        self.hold(arm, og, 5 if rough else 9 if deep else 6)
        self.line(arm, put - M1[:, 0] * self.BACK, M1, og, .008 if deep else .012 if swings else .02)
        above = g.get("stands", 0.) - g["tip"]
        if above > .06 and not getattr(self, "sliding", False):       # its neck reaches higher than the hand: up along it before turning away
            b = put - M1[:, 0] * self.BACK
            self.line(arm, np.r_[b[:2], min(b[2] + above, TABLE + .30)], M1, og, .02)
        self.off(arm)

    # ---------- bowls: one finger inside, one outside ----------
    RIM, INSET, WIDE = .024, .009, .028        # fingertips below the rim, wall lean there, half opening

    def plan_rim(self, thing, dst, z1=0., near=(), near1=(), arms=ARMS, over=.0):
        """A bowl held by its rim hangs a little; going into another one it must first pass over that one's whole height."""
        high = self._plan_rim(thing, dst, z1, near, near1, arms, over, .8 * thing.height) if z1 + over > .004 else None
        return high or self._plan_rim(thing, dst, z1, near, near1, arms, over, 0.)

    def _plan_rim(self, thing, dst, z1, near, near1, arms, over, extra):
        """Like plan(), for a round open thing that is too wide for the hand. over: height of what stands at dst."""
        best, h, r = None, thing.height, min(thing.size) / 2
        up = TABLE + max(z1 + over + extra, max([n.height for n in near1], default=0)) + h + .05
        for arm in arms:
            b, other = kin.BASE[arm][:2], park("right" if arm == "left" else "left")[:2]
            if max(np.linalg.norm(thing.xy - b), np.linalg.norm(np.asarray(dst) - b)) > .78:
                continue
            bear = np.arctan2(*(thing.xy - b)[::-1])
            C = []
            for d, tilt, flip in itertools.product(np.deg2rad(np.arange(-180, 180, 15)), (.25, .43, .6), (1, -1)):
                u = np.array([np.cos(bear + d), np.sin(bear + d), 0])       # from the rim point to the middle
                z = np.array([0, 0, 1.])
                a, o = -np.cos(tilt) * z + np.sin(tilt) * u, np.cos(tilt) * u + np.sin(tilt) * z
                M = np.stack([a, flip * o, np.cross(a, flip * o)], 1)
                rim = np.r_[-(r - self.INSET) * u[:2], h - min(self.RIM, .5 * h)]
                out = thing.xy - u[:2] * (r + self.WIDE + .02)
                clear = min([np.linalg.norm(out - n.xy) - max(n.size) / 2 for n in near] + [9])
                if clear < .008:
                    continue
                cost = np.linalg.norm(thing.xy - dst) + .15 * abs(d) + 1. * (tilt - .25) + .3 * (self.arm is not None and arm != self.arm) + 5 * max(0, .02 - clear)
                cost += 2. * (min(np.linalg.norm(thing.xy - other), np.linalg.norm(np.asarray(dst) - other)) < .14)
                C.append((cost, rim, M))
            if not C:
                continue
            C = sorted(C, key=lambda c: c[0])[:120]
            M, rim = np.array([c[2] for c in C]), np.array([c[1] for c in C])
            at = lambda xy, z: rim + np.r_[xy, z]
            qa, ok = solve(arm, at(thing.xy, TABLE), M)
            ql, o1 = solve(arm, at(thing.xy, up - h), M, [qa])
            qm, o2 = solve(arm, at(dst, up - h), M, [ql])
            qb, o3 = solve(arm, at(dst, TABLE + z1 + over), M, [qm])
            tot = np.where(ok & o1 & o2 & o3 & (np.abs(qm - ql).max(1) < 2.2), [c[0] for c in C], np.inf)
            i = int(tot.argmin())
            if np.isfinite(tot[i]) and (best is None or tot[i] < best["cost"]):
                best = dict(cost=float(tot[i]), arm=arm, src=thing.xy + rim[i][:2], dst=np.asarray(dst) + rim[i][:2], M0=M[i], M1=M[i], width=2 * self.WIDE - 2 * self.MARGIN, qa=qa[i], tip=float(rim[i][2]), up=up - h + float(rim[i][2]), z0=0., z1=z1 + over)
        return best

    # ---------- pushing with a long tool ----------
    def sweep(self, c, yaw, end, half, travel, reach, step=.007, lean=np.deg2rad(25), low=.012, rest=3, arms=None, calm=False):
        """Closed hands behind a long tool lying at c push it sideways by `travel`, turning it from yaw to end. reach: hands' distance from
        its middle (0 = one hand). calm: so slowly that the thing does not glide on. Returns the queue of joint targets, or None if some point is out of reach."""
        ax = lambda w: (np.array([np.cos(w), np.sin(w)]), np.array([-np.sin(w), np.cos(w)]))
        n = max(12, int(np.ceil(travel / (.0045 if calm else step))))
        S = np.linspace(0, 1, n + 1)[1:]
        way = [(0, .03 - .01 * f, .092 - (.092 - low) * f) for f in np.linspace(0, 1, 9)] + [(s * s * (3 - 2 * s) if calm else s * (2 - s) if travel > .03 else s, 0, low) for s in S] + [(1, 0, low)] * rest + [(1, .02, low + .01), (1, .04, .052), (1, .05, .092)]
        arms = ARMS if reach else arms or [min(ARMS, key=lambda a: np.linalg.norm(c - kin.BASE[a][:2]))]
        best = None
        for flip in (1, -1):
            path = {}
            for arm in arms:
                P, M = [], []
                for s, back, z in way:
                    w = yaw + (end - yaw) * min(1, s / .6)
                    u, m = ax(w)
                    p = c + ax(end)[1] * travel * s + u * reach * (1 if arm == "right" else -1) * (1 if u[0] > 0 else -1) - m * (half + PAD + back)
                    a = np.r_[np.sin(lean) * m, -np.cos(lean)]
                    y = np.r_[u * flip, 0]
                    P.append(np.r_[p, TABLE + z]), M.append(np.stack([a, y, np.cross(a, y)], 1))
                q, ok = solve(arm, P[:1], M[:1])
                Q = [q[0]] if ok[0] else []
                for p, m in zip(P[1:], M[1:]):
                    if not Q:
                        break
                    x, ep, er = kin.ik(arm, p, m, Q[-1])
                    if ep > .006 or np.abs(x - Q[-1]).max() > .5:
                        Q = []
                        break
                    Q.append(x)
                if not Q:
                    break
                path[arm] = Q
            if len(path) == len(arms):
                cost = max(np.abs(Q[0] - self.last()[0][a]).max() for a, Q in path.items())
                if best is None or cost < best[0]:
                    best = cost, path
        return best and best[1]

    def follow(self, path, g=0., even=False):
        """Run joint paths of one or two arms side by side. even: the hand that is there first waits for the other."""
        if even and len(path) == 2:
            n = {a: max(2, int(np.ceil(1.5 * np.abs(Q[0] - self.last()[0][a]).max() / .12))) for a, Q in path.items()}
            path = {a: [Q[0]] * (1 + max(n.values()) - n[a]) + list(Q[1:]) for a, Q in path.items()}
        f = {a: (lambda a=a, Q=Q: (self.joints(a, Q[0], g, .12), [self.push(a, q, g) for q in Q[1:]])) for a, Q in path.items()}
        if len(f) == 2:
            together(self, f["left"], "left", f["right"], "right")
        else:
            [v() for v in f.values()]
        self.arm = list(path)[0] if len(path) == 1 else None

    # ---------- pressing ----------
    def press(self, arm, xy, top, n, travel=.035):
        """Push down n times on something whose upper face is at height `top` above the table, with closed fingers."""
        M = grasp_R([-1., 0, 0])
        hi, rel, low = (np.r_[xy, TABLE + z] for z in (max(top, .03) + travel, max(top, .03) + .014, max(.38 * top, .012)))     # wide enough a stroke for a height that is a bit off
        old = self.out(arm)
        if old:
            together(self, lambda: self.home(old), old, lambda: (self.hold(arm, 0., 14), self.above(arm, hi, M, 0., 0.)), arm)
        else:
            self.above(arm, hi, M, 0., 0.)
        self.arm = arm
        self.line(arm, rel, M, 0., .008)
        for _ in range(n):
            self.hold(arm, 0., 3)
            self.line(arm, low, M, 0., .005)
            self.hold(arm, 0., 3)
            self.line(arm, rel, M, 0., .005)
        self.hold(arm, 0., 3)
        self.line(arm, hi, M, 0., .01)


def _seeds():
    from .base import SEEDS
    return list(SEEDS)


def _room(p, o, opening, others, z):
    """Free space between the open fingers at p and the other footprints that reach this height (others: _all_points())."""
    P, top = others
    v = P[top >= z - .004] - p
    if not len(v):
        return 9.
    u, s = v @ o[:2], np.abs(v @ np.array([-o[1], o[0]])) - PAD
    return min(9., float(np.maximum(np.minimum(np.abs(u - opening - PAD), np.abs(u + opening + PAD)) - PAD, s).min()))


def _all_points(others, at, pts):
    """[(points, top)] as one array of points and the top of each; only those that fingers holding something of this outline there could come near."""
    if not others:
        return np.zeros((0, 2)), np.zeros(0)
    P, top = np.concatenate([P for P, _ in others]), np.concatenate([np.full(len(P), top) for P, top in others])
    close = np.hypot(*(P - at).T) < .2 + np.hypot(*pts.T).max()
    return P[close], top[close]
