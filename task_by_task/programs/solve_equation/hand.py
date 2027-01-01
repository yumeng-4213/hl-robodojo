"""Pick and place of objects of any known shape: grips found from the surface points, then arm, tilt and way chosen by reach."""
import itertools

import numpy as np

from . import kin
from .base import ARMS, Base, grasp_R, grip, park, solve, together

TABLE = .765
FT, FW = .011, .012      # finger half size along the opening direction and across it


def grips(P, zt, yaws=np.deg2rad(np.arange(0, 180, 15)), off=np.arange(-.03, .031, .006), wmax=.078, wmin=.0, reach=.035, centre=None, slope=1., far=6.):
    """Ways to pinch a thing given by surface points P (world, N x 3) with fingertips at height zt.
    Returns a list of (cost, centre xy, opening direction, width)."""
    Q = P[(P[:, 2] > zt - .002) & (P[:, 2] < zt + reach)]
    c0 = P[:, :2].mean(0) if centre is None else np.asarray(centre)[:2]
    out = []
    if len(Q) < 20:
        return out
    for w in yaws:
        o = np.array([np.cos(w), np.sin(w)])
        s = np.array([-o[1], o[0]])
        a, b = (Q[:, :2] - c0) @ o, (Q[:, :2] - c0) @ s
        for d in off:
            k = np.abs(b - d) < .009
            if k.sum() < 12:
                continue
            u, v = a[k], b[k] - d
            lo, hi = u.min(), u.max()
            if not wmin <= hi - lo <= wmax:
                continue
            sl = 0.
            L, H = v < -.002, v > .002
            if min(L.sum(), H.sum()) < 4:
                sl = 1.
            else:
                # how much the sides run apart or lean over the width of a finger, both sides
                e = np.array([u[L].min() - u[H].min(), u[L].max() - u[H].max()]) / .009
                sl = max(abs(e[0]), abs(e[1])) * .5 + .5 * abs(e[0] - e[1])
            cost = slope * min(sl, 1.5) + far * abs(d) + 1.5 * (hi - lo) + 2 * abs((lo + hi) / 2) * (far / 6)
            out.append((float(cost), c0 + o * (lo + hi) / 2 + s * d, o, float(hi - lo)))
    return sorted(out, key=lambda v: v[0])


def free(p, o, half, near, ft=FT, fw=FW, gap=.003):
    """Smallest room between the two open fingers at p (distance `half` from the middle to the inner finger face) and the points `near` (N x 2). Negative: touching."""
    if near is None or len(near) == 0:
        return .05
    s = np.array([-o[1], o[0]])
    d = near[:, :2] - p
    a, b = d @ o[:2], np.abs(d @ s) - fw
    r = [np.maximum(np.abs(a - e * (half + ft)) - ft, b).min() for e in (1, -1)]
    return float(min(min(r), .05)) - gap


class Hand(Base):
    MARGIN = .014     # extra opening on each side when approaching
    TIGHT = .006      # the same where there is less room
    OUT = .012        # extra opening on each side when letting go
    DROP = .002
    SPEED = .015
    BACK = .07
    DOWN = .007
    HANDS = .16
    WAIT = 14
    LEAN = .15
    HOLD = (2, 6, 1, 2, 5)     # before closing, closing, above the goal, before opening, opening
    REACH = .74

    FAST = 1.         # factor on the speed of free motions

    def joints(self, arm, q, g, vmax=.09):
        super().joints(arm, q, g, vmax * self.FAST)

    def __init__(self, log=None):
        super().__init__(log)
        self.arm = None      # arm that worked last
        self.out = set()     # arms that are not at home

    def plan(self, G, zt, t0, goals, up, tilts=(0, 15, 30, 45), arms=ARMS, near0=None, near1=None, prev=None, top=14, wrist=.1, park_cost=2., up0=None):
        """G: grips (cost, xy, o, width); zt fingertip height; t0: object origin (world). goals: list of (turn about z, new origin (3), cost).
        up: fingertip height while travelling (up0: height right after picking up, if different). near0/near1: points (x, y) of things beside the object / beside the goal.
        Returns the cheapest plan or None."""
        best = None
        t0 = np.asarray(t0, float)
        for arm in arms:
            b, other = kin.BASE[arm][:2], park("right" if arm == "left" else "left")[:2]
            C = []
            for cost, p, o, w in G[:top]:
                half = w / 2 + self.MARGIN
                r0 = free(p, o, half, near0)
                if r0 < 0:
                    half = w / 2 + self.TIGHT
                    r0 = free(p, o, half, near0)
                    if r0 < 0:
                        continue
                if np.linalg.norm(p - b) > self.REACH:
                    continue
                fwd = (p - b) / np.linalg.norm(p - b)
                for turn, t1, gc in goals:
                    Q = kin.rot(2, turn)
                    p1 = np.asarray(t1, float) + Q @ (np.r_[p, zt] - t0)
                    if np.linalg.norm(p1[:2] - b) > self.REACH:
                        continue
                    r1 = free(p1[:2], Q[:2, :2] @ o, w / 2 + self.OUT, near1)
                    if r1 < 0:
                        continue
                    base = cost + gc + .15 * (prev is not None and prev != arm) + 5 * max(0, .008 - r0) + 5 * max(0, .006 - r1) + .05 * abs(turn) + np.linalg.norm(p1[:2] - p) * .5
                    if park_cost:
                        base += park_cost * (min(np.linalg.norm(p - other), np.linalg.norm(p1[:2] - other)) < self.HANDS)
                    for sgn, tilt, sg in itertools.product((1, -1), np.deg2rad(tilts), (1, -1)):
                        if tilt == 0 and sg < 0:
                            continue
                        oo = np.r_[sgn * o, 0]
                        lean = sg * np.array([-oo[1], oo[0], 0])
                        M0 = grasp_R(oo, lean, tilt)
                        c = base + self.LEAN * tilt + (.3 * max(0, -lean[:2] @ fwd) if tilt else 0)
                        C.append((c, np.r_[p, zt], p1, M0, Q @ M0, w, half, turn))
            if not C:
                continue
            C.sort(key=lambda v: v[0])
            for part in (C[:120], C[120:500]):
                if not part or (best and best["cost"] < part[0][0]):
                    break
                A0, A1 = np.array([c[1] for c in part]), np.array([c[2] for c in part])
                M0, M1 = np.array([c[3] for c in part]), np.array([c[4] for c in part])
                T = np.array([c[7] for c in part])[:, None] * np.eye(6)[5]
                lift = lambda A, up=up: np.c_[A[:, :2], np.maximum(A[:, 2], up)]
                qa, ok = solve(arm, A0, M0)
                ql, o1 = solve(arm, lift(A0, up0 or up), M0, [qa])
                qm, o2 = solve(arm, lift(A1), M1, [ql, ql + T, ql - T] if np.abs(T).max() > .5 else [ql])
                qb, o3 = solve(arm, A1 + [0, 0, self.DROP], M1, [qm])
                ok = ok & o1 & o2 & o3 & (np.abs(qm - ql)[:, :5].max(1) < 2.4)
                tot = np.where(ok, np.array([c[0] for c in part]) + wrist * np.maximum(np.abs(qa[:, 5]), np.abs(qb[:, 5])), np.inf)
                i = int(tot.argmin())
                if ok[i] and (best is None or tot[i] < best["cost"]):
                    best = dict(cost=float(tot[i]), arm=arm, p0=A0[i], p1=A1[i], M0=M0[i], M1=M1[i], q=qa[i], w=part[i][5], half=part[i][6], turn=part[i][7], up=up, up0=up0 or up, ql=ql[i], qm=qm[i])
        return best

    def do(self, g, squeeze=0., **k):
        """Queue the planned motion. If the other arm worked last, it goes home at the same time."""
        arm = g["arm"]
        self.log(event="move", arm=arm, src=g["p0"], to=g["p1"], hand=g["M0"][:, 0], open_dir=g["M0"][:, 1], width=g["w"], turn=g["turn"], cost=g["cost"])
        go = lambda: self._do(g, squeeze, **k)
        old = "left" if arm == "right" else "right"
        if old in self.out:

            def late():
                self.hold(arm, self.last()[1][arm], self.WAIT)
                go()
            together(self, lambda: self.home(old), old, late, arm)
        else:
            go()
        self.arm, self.out = arm, {arm}

    def both(self, g, h):
        """Two planned motions at the same time, one for each arm."""
        for v in (g, h):
            self.log(event="move", arm=v["arm"], src=v["p0"], to=v["p1"], hand=v["M0"][:, 0], open_dir=v["M0"][:, 1], width=v["w"], turn=v["turn"], cost=v["cost"])
        together(self, lambda: self._do(g), g["arm"], lambda: self._do(h), h["arm"])
        self.arm, self.out = None, {"left", "right"}

    def take(self, g, squeeze=0.):
        """Go to the grip, close and lift."""
        arm, M0, p0 = g["arm"], g["M0"], g["p0"]
        og = grip(g["half"])
        pre, ep, _ = kin.ik(arm, p0 - M0[:, 0] * self.BACK, M0, g["q"])
        self.joints(arm, pre if ep < .004 else g["q"], og)
        self.line(arm, p0, M0, og, .009)
        self.hold(arm, og, self.HOLD[0])
        self.hold(arm, squeeze, self.HOLD[1])
        self.line(arm, np.r_[p0[:2], max(p0[2], g["up0"])], M0, squeeze, .012)

    def _do(self, g, squeeze=0., back=None):
        arm, M0, M1, p1 = g["arm"], g["M0"], g["M1"], g["p1"] + [0, 0, self.DROP]
        self.take(g, squeeze)
        a, b = self.last()[0][arm], g["qm"]
        top = np.r_[p1[:2], max(p1[2], g["up"])]
        if abs(g["turn"]) > 1.2 or np.abs(b - a)[:5].max() > 1.2:
            self.joints(arm, b, squeeze, .07)
        else:
            self.line(arm, top, M1, squeeze, self.SPEED)
        self.hold(arm, squeeze, self.HOLD[2])
        self.line(arm, p1, M1, squeeze, self.DOWN)
        self.hold(arm, squeeze, self.HOLD[3])
        og = grip(g["w"] / 2 + self.OUT)
        self.hold(arm, og, self.HOLD[4])
        self.line(arm, p1 - M1[:, 0] * (back or self.BACK), M1, og, .014)

    def finish(self):
        """Bring home whatever is not there yet."""
        o = sorted(self.out)
        if len(o) == 2:
            together(self, lambda: self.home(o[0]), o[0], lambda: self.home(o[1]), o[1])
        elif o:
            self.home(o[0])
        self.arm, self.out = None, set()


def solid(G, skin, zt, keep=40, top=200, need=.93):
    """Reorder grips by what the finger pads really touch: the outermost surface on both sides should face the pads squarely
    (a dome or a slanted side squeezes the thing out), at the same height, over some length. skin: (points, directions) in the world."""
    P, N = skin
    k = (P[:, 2] > zt - .001) & (P[:, 2] < zt + .034)
    P, N = P[k], N[k]
    out = []
    for g in G[:top]:
        cost, p, o, w = g[:4]
        s = np.array([-o[1], o[0]])
        a, b = (P[:, :2] - p) @ o, (P[:, :2] - p) @ s
        i = np.abs(b) < .007
        if w:
            i &= np.abs(a) < w / 2 + .008
        if i.sum() < 6:
            continue
        a, z, n = a[i], P[i, 2], np.abs(N[i, :2] @ o)
        up = N[i, 2] * np.sign(N[i, :2] @ o) * np.sign(a - (a.max() + a.min()) / 2)      # facing up where it is touched
        c, h, m = [], [], []
        for e in (1, -1):
            t = e * a > (e * a).max() - .0012
            c.append(n[t].mean() - .3 * max(0, up[t].mean()))
            h.append(z[t].mean())
            m.append(t.sum())
        q = min(c)
        cost = cost + 2.5 * max(0, need - q) + 5 * max(0, abs(h[0] - h[1]) - .004) + .25 * (min(m) < 5)
        u = (a.max() + a.min()) / 2
        out.append((float(cost), p + o * u, o, float(a.max() - a.min()), float(q)))
    out.sort(key=lambda v: v[0])
    return out[:keep]
