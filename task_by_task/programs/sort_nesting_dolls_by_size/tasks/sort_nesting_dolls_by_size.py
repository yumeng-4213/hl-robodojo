"""sort_nesting_dolls_by_size: five upright dolls, put in a row with the smallest at the left.

Both arms swing out of the picture first, so the camera sees every doll. The row is built on the empty back part of the table.
Dolls are held at the neck. Every motion is tried in the head first and rejected if the hand or the held doll would touch another doll.
"""
import numpy as np

from .. import dolls, kin
from ..base import ARMS, ASIDE, HOME, TABLE, UP, grip, solve, together
from ..pick import Picker

ROW_Y = .03
SLOT = {4: -.25, 3: -.15, 2: -.03, 1: .10, 0: .25}          # x of each size, 0 = largest
NECK = {0: (.65, .0315), 1: (.68, .0290), 2: (.70, .0368)}  # grip height as a share of the doll height, half width there (largest size)
RAD = (.037, .037, .055)
LONG = 830   # steps: a longer plan leaves no time for the second look
SPOTS = [(x, y) for y in (-.05, -.13, .03) for x in (0., -.07, .07)]


UPRIGHT, STEEP = (0, 15, 30, 45), (60, 72)


class Policy(Picker):
    DROP, HANDS, CARRY = .002, 0., .025
    final = False
    goal = None        # (kind, places) after the queued moves
    tilts = (0, 15, 30, 45)
    gap = .010         # free space between the moving hand or doll and a standing doll
    steep = False      # use steep hands freely: they tip the doll a little
    thorough = False   # after a dead end: try many more grips and routes

    def home(self, *arms, g=1.):
        super().home(*arms, g=g) if self.final else self.aside(*arms, g=g)

    def decide(self, obs):
        if self.t == 0:
            self.looks = 0
            self.aside()
            return
        if self.final:
            self.done = True
            return
        kind, P, q = dolls.find_aside(np.asarray(obs["vision"]["cam_head"]["color"]).astype(np.uint8), self.goal)
        self.looks += 1
        self.log(event="see", kind=kind, dolls=[P[r] for r in range(5)] if len(P) == 5 else [], fit=[q[r] for r in range(5)] if len(P) == 5 else [])
        if len(P) == 5 and self.looks <= 3 and self.t < 700:
            self.plan(kind, P)
            self.goal = kind, self.after
        moved = bool(self.queue)
        self.arm = self.arm if moved else None
        if moved:
            self.leave(kind, self.after)  # look again at the result
            self.arm = None
            return
        self.final = True
        for arms in (("left",), ("right",)):
            pass
        together(self, lambda: (self.joints("left", UP["left"], 1.), self.joints("left", HOME, 1.), self.hold("left", 1., 4)), "left",
                 lambda: (self.joints("right", UP["right"], 1.), self.joints("right", HOME, 1.), self.hold("right", 1., 4)), "right")

    def plan(self, kind, P):
        """Queue moves until the row is right. After a dead end, start again and move the stuck doll first."""
        start, tries, urgent = (list(self.queue), self.arm), [], []
        # a slow carry first: small dolls swing in the fingers
        for n, (self.gap, self.steep, self.thorough, self.SPEED) in enumerate(((.010, False, False, .010), (.010, False, False, .015), (.010, True, False, .015), (.010, True, True, .015), (.004, True, True, .015), (.002, True, True, .015), (.002, True, True, .015))):
            Q, (self.queue, self.arm) = dict(P), (list(start[0]), start[1])
            stuck, most = None, LONG if n else 640  # slow only if there is time left for a repair
            for step in range(9):
                if self.sorted_now(Q):
                    break
                if not self.move(kind, Q, urgent):
                    stuck = [r for r in range(5) if np.hypot(Q[r][0] - SLOT[r], Q[r][1] - ROW_Y) > .012]
                    break
            done = self.sorted_now(Q)
            tries.append((int(not done), max(0, len(self.queue) - len(start[0]) - most), n, self.queue, self.arm, Q))
            if done and len(self.queue) - len(start[0]) < most:
                break
            urgent = (stuck or []) + [r for r in urgent if r not in (stuck or [])]
        self.queue, self.arm, self.after = min(tries, key=lambda v: v[:3])[3:]
        self.log(event="plan", ok=not min(tries, key=lambda v: v[:3])[0], tries=len(tries), steps=len(self.queue))
        return not min(tries, key=lambda v: v[:3])[0]

    def leave(self, kind, P):
        """Take the last arm out of the picture on a way that touches no doll."""
        a, n = self.arm, len(self.queue)
        others = np.array([(*P[k][:2], RAD[kind] * dolls.SCALE[k], TABLE + dolls.HEIGHT * dolls.SCALE[k]) for k in P])
        p, R = kin.fk(a, self.last()[0][a])
        ways = [()]
        for dz, back in ((.05, 0.), (.10, 0.), (0., .06), (.05, .06), (.05, .12), (.12, .06)):
            q, ep, _ = kin.ik(a, p + [0, 0, dz] - R[:, 0] * back, R, self.last()[0][a])
            if ep < .004:
                ways.append((q,))
        ways += [w + (UP[a],) for w in list(ways)]
        for w in ways:
            for q in w:
                self.joints(a, q, 1.)
            self.aside(a)
            if not self.touches(self.queue[n:], a, others, 0., p, p):
                self.log(event="leave", ways=len(w))
                return
            self.queue = self.queue[:n]
        self.log(event="leave", ways=-1)
        self.aside(a)

    @staticmethod
    def sorted_now(P):
        x, y = np.array([P[r][0] for r in (4, 3, 2, 1, 0)]), np.array([P[r][1] for r in range(5)])
        return bool((np.diff(x) > .05).all() and np.ptp(y) < .022)

    def move(self, kind, P, urgent=()):
        """Queue the cheapest safe move of one doll. Direct moves to the row first, else to a spot both arms reach."""
        todo = [r for r in range(5) if np.hypot(P[r][0] - SLOT[r], P[r][1] - ROW_Y) > .012]
        best = None
        direct, detour = [(r, (SLOT[r], ROW_Y)) for r in todo], [(r, s) for r in todo for s in SPOTS]
        for self.tilts, dsts in ((UPRIGHT + STEEP, direct), (UPRIGHT + STEEP, detour)) if self.steep else ((UPRIGHT, direct), (UPRIGHT, detour), (STEEP, direct), (STEEP, detour)):  # a steep hand tips the doll: last resort
            for r, d in dsts:
                if any(np.hypot(P[k][0] - d[0], P[k][1] - d[1]) < RAD[kind] * (dolls.SCALE[k] + dolls.SCALE[r]) + .015 for k in P if k != r):
                    continue
                if d[1] != ROW_Y or d[0] != SLOT[r]:
                    if best or any(np.hypot(P[r][0] - s[0], P[r][1] - s[1]) < .02 for s in SPOTS):
                        continue
                m = self.option(kind, P, r, np.array(d))
                if m and (best is None or len(m[0]) - 500 * (r in urgent) < len(best[0]) - 500 * (best[2] in urgent)):
                    best = (*m, r, d)
            if best:
                break
        if best is None:
            self.log(event="no_move", left=todo)
            return False
        motion, arm, r, d = best
        self.log(event="move", size=r, src=P[r][:2], to=d, arm=arm, steps=len(motion))
        self.queue += motion
        self.arm = arm
        P[r] = (float(d[0]), float(d[1]))
        return True

    def option(self, kind, P, r, d):
        """A collision-free motion for one doll: (queue items, arm)."""
        sc, (share, half) = dolls.SCALE[r], NECK[kind]
        self.TIP = share * dolls.HEIGHT * sc
        side = 2 * half * sc
        self.MARGIN = min(.012, .0438 - side / 2)
        self.BACK = .07
        src = np.array(P[r][:2])
        others = np.array([(*P[k][:2], RAD[kind] * dolls.SCALE[k], TABLE + dolls.HEIGHT * dolls.SCALE[k]) for k in P if k != r])
        me = RAD[kind] * sc
        G = []
        for yaw, quarter in (((0., (0, 2)),) if kind == 2 else ((0., (0, 1, 2, 3)), (np.pi / 4, (0, 1, 2, 3)))):
            for lift in (self.CARRY, .07):
                for g in self.grasp(src, yaw, TABLE, d, TABLE, side, TABLE + self.TIP + lift, prev=self.arm, tilts=self.tilts, quarter=quarter, every=True):
                    G.append((g[0] + lift, g, lift))
        ways = [(), ((d[0], -.12),), ((d[0], -.07),), ((src[0], -.05),), ((d[0], src[1]),), ((src[0], -.12), (d[0], -.12))]
        good = []
        for cost, g, lift in sorted(G, key=lambda v: v[0]):
            for w in ways:
                w = tuple(np.array(v) for v in w)
                pts = [src, *w, d]
                if self.clear_way(pts, g[2], lift, others, me):
                    good.append((cost + sum(np.linalg.norm(b - a) for a, b in zip(pts, pts[1:])), g, lift, w))
                    break
            if len(good) >= (24 if self.thorough else 6):
                break
        good = sorted(good, key=lambda v: v[0])
        for (_, g, lift, w), detour in [(v, False) for v in good[:4]] + ([(v, True) for v in good] if self.thorough else []):
            keep, n, arm0, log, miss = self.queue, len(self.queue), self.arm, self.log, self.miss
            self.queue, self.log, self.via = list(keep), lambda **k: None, w
            if detour and self.arm:  # the way from the last place is blocked: go back beside the base first
                self.aside(self.arm)
            self.carry(g, src, TABLE, d, TABLE, side, TABLE + self.TIP + lift)
            new, missed = self.queue[n:], self.miss > miss
            self.queue, self.log, self.arm, self.via, self.miss = keep, log, arm0, (), miss
            if not missed and not self.touches(new, g[1], others, me, src, d):
                return new, g[1]
        return None

    @staticmethod
    def hand(P, R):
        """Points of the hand and their radii for many poses: (n x k x 3, k)."""
        K = [(s, e * w, r) for s, w, r in ((0., .045, .010), (.03, .045, .010), (.07, .045, .012), (.11, .03, .04), (.16, 0., .045), (.22, 0., .045)) for e in ((1, -1) if w else (1,))]
        S, W, r = np.array(K).T
        return P[:, None] - R[:, None, :, 0] * S[None, :, None] + R[:, None, :, 1] * W[None, :, None], r

    def bump(self, P, R, others):
        C, r = self.hand(P, R)
        d = np.linalg.norm(C[:, :, None, :2] - others[None, None, :, :2], axis=3)
        return ((d < others[:, 2] + r[None, :, None] + self.gap) & (C[:, :, 2:3] - r[None, :, None] < others[:, 3])).any((1, 2))

    def knock(self, P, others, me):
        """Would the doll held at fingertip position P touch another one?"""
        d = np.linalg.norm(P[:, None, :2] - others[None, :, :2], axis=2)
        return ((d < me + others[:, 2] + max(self.gap, .006)) & (P[:, 2:3] - self.TIP < others[:, 3] + .004)).any(1)

    def clear_way(self, pts, M, lift, others, me):
        P = np.vstack([a + (b - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(b - a) / .012)))[:, None] for a, b in zip(pts, pts[1:])])
        P = np.c_[P, np.full(len(P), TABLE + self.TIP + lift)]
        P = np.vstack([P, np.r_[pts[0], TABLE + self.TIP], np.r_[pts[-1], TABLE + self.TIP]])
        return not self.knock(P, others, me).any() and not self.bump(P, np.broadcast_to(M, (len(P), 3, 3)), others).any()

    def _carry(self, arm, M0, M1, qa, src, z0, dst, z1, side, up, squeeze, turn=0.):
        a = self.last()[0][arm]
        if np.abs(a - ASIDE[arm]).max() < .05:  # come in high, turned towards the doll
            pre, ep, _ = kin.ik(arm, np.r_[src, z0 + self.TIP + .11] - M0[:, 0] * .05, M0, qa)
            if ep < .004:
                self.joints(arm, pre, grip(side / 2 + self.MARGIN), .11)
        super()._carry(arm, M0, M1, qa, src, z0, dst, z1, side, up, squeeze, turn)
        top, ep, _ = kin.ik(arm, np.r_[dst, z1 + self.TIP + .11] - M1[:, 0] * .05, M1, self.last()[0][arm])
        if ep < .004:
            self.joints(arm, top, 1. if self.MARGIN < .01 else grip(side / 2 + self.MARGIN), .11)

    def touches(self, motion, arm, others, me, src, dst):
        """Would a hand or the held doll touch a standing doll during this motion?"""
        for a in ARMS:
            Q = np.array([m[0][a] for m in motion])
            if np.ptp(Q, 0).max() < 1e-6:
                continue
            F = [kin.fk(a, q) for q in Q[::2]]
            P, R, g = np.array([f[0] for f in F]), np.array([f[1] for f in F]), np.array([m[1][a] for m in motion])[::2]
            if self.bump(P, R, others).any():
                return True
            if a == arm and self.knock(P[g < .05], others, me).any():
                return True
        return False
