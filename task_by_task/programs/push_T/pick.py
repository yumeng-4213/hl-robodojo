"""Pick-and-place of a box: search over arm, grip direction and hand tilt, then the motion."""
import itertools

import numpy as np

from . import kin
from .base import ARMS, Base, grasp_R, grip, park, solve, together

FINGER = .012


class Picker(Base):
    TIP = .012       # fingertip height above the bottom of the held object
    DROP = .003      # height above the support at release
    MARGIN = .016    # extra opening on each side when approaching
    CARRY = .05
    SPEED = .015     # metres per step while carrying
    BACK = .08
    HANDS = .17
    HOLD = (3, 7, 3, 5, 6)   # waits: before closing, closing, above the goal, before opening, opening
    AVOID = False    # True: on the way to the next box, go around or over the last placed one
    placed = None    # (x, y, half size, top) of the last placed box
    via = ()         # corners of the way at carrying height
    WAIT = 14        # steps the new arm waits while the other one leaves

    def __init__(self, log=None):
        super().__init__(log)
        self.arm = None

    def grasp(self, src, yaw, z0, dst, z1, side, up, near=(), prev=None, tilts=(0, 15, 30, 45), turns=(0,), arms=ARMS, quarter=(0, 1, 2, 3), near1=(), every=False, cost_of=None):
        """Cheapest reachable way to carry a box from src (support height z0) to dst (support height z1), travelling with the fingertips at height up.
        near: centres and half sizes (x, y, h) of things beside the box. turns: extra yaw at the destination, any is fine. quarter: which quarter turns of the hand to try.
        near1: things beside the destination. cost_of(points Nx2): extra cost of fingers standing there. Returns (cost, arm, M0, M1, joints, turn) or None; every=True: all, best first."""
        best, found = None, []
        opening = side / 2 + self.MARGIN
        for arm in arms:
            b, other = kin.BASE[arm][:2], park("right" if arm == "left" else "left")[:2]
            if max(np.linalg.norm(src - b), np.linalg.norm(dst - b)) > .74:
                continue
            base = 2. * (min(np.linalg.norm(src - other), np.linalg.norm(dst - other)) < self.HANDS) + .15 * (prev is not None and prev != arm)
            fwd, C = (src - b) / np.linalg.norm(src - b), []
            for k, tilt, sg, tr in itertools.product(quarter, np.deg2rad(tilts), (1, -1), turns):
                if tilt == 0 and sg < 0:
                    continue
                w = yaw + k * np.pi / 2
                o = np.array([np.cos(w), np.sin(w), 0])
                s = np.array([-o[1], o[0], 0])
                clear = min(self.room(src, o, opening, near), self.room(dst, kin.rot(2, tr) @ o, opening, near1))
                if clear < .003:
                    continue
                lean = sg * s
                cost = base + np.linalg.norm(src - dst) + .15 * tilt + (.3 * max(0, -lean[:2] @ fwd) if tilt else 0) + 5 * max(0, .012 - clear) + .05 * abs(tr)
                if cost_of:
                    cost += cost_of(np.array([src + e * (opening + FINGER) * o[:2] for e in (1, -1)])) + .5 * cost_of(np.array([dst + e * (opening + FINGER) * o[:2] for e in (1, -1)]))
                M0 = grasp_R(o, lean, tilt)
                C.append((cost, arm, M0, kin.rot(2, tr) @ M0, tr))
            if not C:
                continue
            M0, M1 = np.array([c[2] for c in C]), np.array([c[3] for c in C])
            P = lambda p, z: np.tile(np.r_[p, z], (len(C), 1))
            qa, ok = solve(arm, P(src, z0 + self.TIP), M0)
            ql, o1 = solve(arm, P(src, up), M0, [qa])
            T6 = np.array([c[4] for c in C])[:, None] * np.eye(6)[5]
            qm, o2 = solve(arm, P(dst, up), M1, [ql, ql + T6, ql - T6] if np.abs(T6).max() > .5 else [ql])
            qb, o3 = solve(arm, P(dst, z1 + self.TIP + self.DROP), M1, [qm])
            ok = ok & o1 & o2 & o3 & (np.abs(qm - ql)[:, :5].max(1) < 2.2)
            tot = np.where(ok, np.array([c[0] for c in C]) + .1 * np.abs(qa[:, 5]), np.inf)
            found += [(float(tot[i]), arm, M0[i], M1[i], qa[i], C[i][4]) for i in np.flatnonzero(ok)] if every else []
            i = int(tot.argmin())
            if ok[i] and (best is None or tot[i] < best[0]):
                best = (float(tot[i]), arm, M0[i], M1[i], qa[i], C[i][4])
        return sorted(found, key=lambda v: v[0]) if every else best

    @staticmethod
    def room(p, o, opening, near):
        """Free space between the open fingers at p and the things beside it."""
        clear, s = 9., np.array([-o[1], o[0]])
        for x, y, h in near:
            v = np.array([x, y]) - p
            for e in (1, -1):
                clear = min(clear, max(abs(v @ o[:2] - e * (opening + FINGER)) - h - FINGER, abs(v @ s) - h - FINGER))
        return clear

    def carry(self, g, src, z0, dst, z1, side, up, squeeze=0.):
        """Queue the motion found by grasp(). If the other arm worked last, it goes home at the same time."""
        _, arm, M0, M1, qa, turn = g
        self.log(event="move", src=src, to=dst, arm=arm, hand=M0[:, 0], open_dir=M0[:, 1], cost=g[0])
        go = lambda: self._carry(arm, M0, M1, qa, src, z0, dst, z1, side, up, squeeze, turn)
        if self.arm and self.arm != arm:
            old = self.arm

            def late():
                self.hold(arm, self.last()[1][arm], self.WAIT)
                go()
            together(self, lambda: self.home(old), old, late, arm)
        else:
            go()
        self.arm = arm

    def hits(self, arm, qs, og):
        """Does the hand touch the last placed box on a joint path through qs?"""
        x, y, h, top = self.placed
        q0, w = self.last()[0][arm], .054 * og - .01 + FINGER
        for q1 in qs:
            for s in np.linspace(0, 1, 15):
                p, R = kin.fk(arm, q0 + s * (q1 - q0))
                for b, e, r in ((0., w, .012), (0., -w, .012), (.04, w, .012), (.04, -w, .012), (.08, 0., .03), (.12, 0., .045)):
                    c = p - R[:, 0] * b + R[:, 1] * e
                    if np.hypot(c[0] - x, c[1] - y) < h * 1.25 + r and c[2] - r < top + .008:
                        return True
            q0 = q1
        return False

    def approach(self, arm, q, og):
        """Joint move to q; if that would brush the last placed box, first go up."""
        ways = [[]]
        if self.AVOID and self.placed and self.hits(arm, [q], og):
            up = lambda j, dz: (lambda p, R: kin.ik(arm, p + [0, 0, dz], R, j))(*kin.fk(arm, j))
            a = [r[0] for r in (up(self.last()[0][arm], dz) for dz in (.05, .09)) if r[1] < .004]
            b = [r[0] for r in (up(q, dz) for dz in (.05, .09, .13)) if r[1] < .004]
            ways += [[k] for k in a + b] + [[k, m] for k in a for m in b]
            free = [w for w in ways if not self.hits(arm, w + [q], og)]
            self.log(event="detour", found=len(free))
            ways = sorted(free, key=lambda w: sum(np.abs(v - u).max() for u, v in zip([self.last()[0][arm]] + w, w + [q]))) or [[]]
        for k in ways[0]:
            self.joints(arm, k, og, .12)
        self.joints(arm, q, og)

    def _carry(self, arm, M0, M1, qa, src, z0, dst, z1, side, up, squeeze, turn=0.):
        og = grip(side / 2 + self.MARGIN)
        grab, put = np.r_[src, z0 + self.TIP], np.r_[dst, z1 + self.TIP + self.DROP]
        pre, ep, er = kin.ik(arm, grab - M0[:, 0] * min(.07, self.BACK), M0, qa)
        self.approach(arm, pre if ep < .004 else qa, og)
        self.placed = (*dst, side / 2, z1 + side)
        self.line(arm, grab, M0, og, .009)
        self.hold(arm, og, self.HOLD[0])
        self.hold(arm, squeeze, self.HOLD[1])
        self.line(arm, np.r_[src, up], M0, squeeze, .012)
        if abs(turn) > 1.:  # large turns in two halves, so that the hand turns the way that was planned
            self.line(arm, np.r_[(np.asarray(src) + dst) / 2, up], kin.rot(2, turn / 2) @ M0, squeeze, self.SPEED)
        for v in self.via:
            self.line(arm, np.r_[v, up], M0, squeeze, self.SPEED)
        self.line(arm, np.r_[dst, up], M1, squeeze, self.SPEED)
        self.hold(arm, squeeze, self.HOLD[2])
        self.line(arm, put, M1, squeeze, .006)
        self.hold(arm, squeeze, self.HOLD[3])
        self.hold(arm, og, self.HOLD[4])
        self.line(arm, put - M1[:, 0] * self.BACK, M1, og, .012)
