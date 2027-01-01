"""insert_tubes: grip each lying tube across its body near the cap, turn it upright and lower it into a hole of the front row."""
import itertools

import cv2
import numpy as np

from .. import kin, shape
from ..base import ARMS, TABLE, Base, grasp_R, grip, together
from ..plan import choose

TUBE_Z, RISE = .781, np.deg2rad(2.1)      # centre height of a lying tube; its cap end lies a little higher
HALF, R_BODY = .0585, .0142
RACK_Z = TABLE + .030
TOP = TABLE + .060
HOLES = np.array([[x, y] for y in (-.018, .018) for x in (-.072, -.036, 0., .036, .072)])
R_REST = kin.rot(0, RISE)


def see(rgb, aside=True):
    """Rack (x, y, yaw) and tubes [(x, y, yaw, score)]; the cap lies in the tube's own +y direction."""
    fg, vis = shape.foreground(rgb, aside, 20, True)
    a = rgb.astype(float)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    blue = fg & (b > 1.25 * r) & (b > 90)
    m, u, v, _ = shape.blobs(blue, 200)[0]
    q, x, y, w = shape.fit(blue, vis, "rack_top", *shape.Head.unproject(np.array([u, v]), TOP)[:2], RACK_Z, np.deg2rad([-15, 0, 15]), end=.0004)
    ref = (shape._REF_ASIDE if aside else shape._REF)[..., 2::-1].astype(float)
    sat = lambda c: 1 - c.min(2) / np.maximum(c.max(2), 1)
    S = sat(a)
    m0 = np.zeros(blue.shape, np.uint8)
    out = shape.Head.project(np.concatenate([np.array([[i, j, 0] for i in (-.105, .105) for j in (-.05, .05)]) @ kin.rot(2, w).T + [x, y, z] for z in (TABLE, TOP + .001)]))
    rack = cv2.dilate(cv2.fillConvexPoly(m0, cv2.convexHull(np.int32(np.round(out))), 1), np.ones((3, 3))) > 0
    tube = ((np.abs(a - ref).max(2) > 14) | ~vis) & ~rack & ((S < .62 * sat(ref)) & (a.max(2) > 60) | (r > 1.2 * g) & (g > 1.15 * b) & (a.max(2) > ref.max(2) + 25))
    tube = cv2.morphologyEx(tube.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3))) > 0
    V, F = shape.shape("tube")
    T = []
    left = tube.copy()
    for _ in range(4):
        best = None
        for m, u, v, n in shape.blobs(left, 120)[:6]:
            yy, xx = np.nonzero(m)
            p = shape.Head.unproject(np.array([u, v]), TUBE_Z)[:2]
            if not (abs(p[0]) < .52 and -.36 < p[1] < .12):
                continue
            f = shape.fit(left, vis, "tube", *p, TUBE_Z, np.deg2rad(np.arange(-90, 90, 15)), R_REST, up=1, step=.02, keep=3, end=.0021)
            if best is None or f[0] > best[0]:
                best = f
        if best is None or best[0] < .35:
            break
        best = max(shape.fit(left, vis, "tube", *best[1:3], TUBE_Z, [best[3] + k], R_REST, step=.003, dstep=.03) for k in (0, np.pi))
        # the orange cap tells the two ends apart
        d = np.array([-np.sin(best[3]), np.cos(best[3])])
        n = np.argwhere(shape.draw(V @ (kin.rot(2, best[3]) @ R_REST).T + [*best[1:3], TUBE_Z], F, shape.Head) > 0)
        k = (shape.Head.unproject(n[:, ::-1], TUBE_Z)[:, :2] - best[1:3]) @ d
        e = [S[n[s, 0], n[s, 1]].mean() if s.sum() else 0 for s in ((k > .043) & (k < .057), (k < -.043) & (k > -.057))]
        yaw = best[3] + (np.pi if e[1] > e[0] else 0)
        if e[1] > e[0]:
            best = shape.fit(left, vis, "tube", *best[1:3], TUBE_Z, [yaw], R_REST, step=.004, dstep=.03)
        T.append((best[1], best[2], best[3], best[0], *map(float, e)))
        left &= cv2.dilate(shape.draw(V @ (kin.rot(2, best[3]) @ R_REST).T + [*best[1:3], TUBE_Z], F, shape.Head), np.ones((5, 5))) == 0
    T = sorted(T, key=lambda t: -t[3])[:3]
    return (x, y, w, q), T


def seg_gap(p, a, b):
    """Distance from points p (N x 2) to the segment a-b."""
    d = b - a
    s = np.clip(((p - a) @ d) / (d @ d), 0, 1)
    return np.linalg.norm(p - a - s[:, None] * d, axis=1)


class Policy(Base):
    looked = False
    arm = None

    def decide(self, obs):
        if not self.looked:
            self.looked = True
            self.aside()
            return
        rack, T = see(np.asarray(obs["vision"]["cam_head"]["color"]).astype(np.uint8))
        self.log(event="see", rack=rack, tubes=T)
        self.done, self.rack = True, rack
        R = kin.rot(2, rack[2])[:2, :2]
        self.holes = (HOLES - [0, .0012]) @ R.T + rack[:2]       # tubes arrive a little too far back without the shift
        T = [np.array(t) for t in T]
        T.sort(key=lambda t: t[0])
        names = {0: (2,), 1: (1, 3), 2: (0, 2, 4)}.get(len(T) - 1, (2,))
        for self.quick in (1., 1.35):                                          # empty hands hurry when the time is short
            for order in list(itertools.permutations(names))[:4] + [names]:  # other tubes for the holes if some tube has no way
                self.queue.clear()
                self.arm = None
                if self.fill(list(zip(T, order)), rack):
                    break
            if self.quick == 1.:
                self.log(event="length", steps=len(self.queue))
            if self.t + len(self.queue) < 455:
                break
        self.home(*[a for a in ARMS if np.abs(self.last()[0][a]).max() > .02] or ["left"])

    def fill(self, jobs, rack):
        self.used = []
        while jobs:
            # the tube that is easiest to grip next
            best = None
            for j, (t, h) in enumerate(jobs):
                b = self.plan(t, h, [k for i, (k, _) in enumerate(jobs) if i != j], rack)
                if b and (best is None or b[0] < best[0]):
                    best, take = b, j
            if best is None:                                            # any other hole that leaves room for the fingers
                for j, (t, h) in enumerate(jobs):
                    taken = self.used + [k for i, (_, k) in enumerate(jobs) if i != j]
                    for k in range(10):
                        if all(np.hypot(*(HOLES[k] - HOLES[i])) > .06 for i in taken):
                            b = self.plan(t, k, [u for i, (u, _) in enumerate(jobs) if i != j], rack, [0, 7.5, 15, 30, 45, 60], True)
                            if b and (best is None or b[0] < best[0]):
                                best, take = b, j
            if best is None:
                self.log(event="no_plan", left=len(jobs))
                return False
            self.used.append(best[3][3])
            jobs.pop(take)
            self.run(best)
        return True

    def plan(self, t, hole, others, rack, tilts=(0, 15, 30), wide=False):
        """Cheapest reachable way to carry tube t into a hole."""
        c, yaw = np.array([t[0], t[1], TUBE_Z]), t[2]
        ax = kin.rot(2, yaw) @ R_REST @ np.array([0, 1., 0])
        dh = np.array([-np.sin(yaw), np.cos(yaw), 0])
        k = np.cross(ax, [0, 0, 1.])
        up = _turn(k / np.linalg.norm(k), np.arccos(ax[2]))              # turns the tube upright, cap up
        H = np.r_[self.holes[hole], 0]
        C = []
        for arm, s, sg, tilt, lean, psi in itertools.product(ARMS, (.028, .018, .005), (1, -1), np.deg2rad(tilts), (1, -1), np.deg2rad([0, 25, -25, 50, -50] + [75, -75, 100, -100] * wide)):
            if tilt == 0 and lean < 0:
                continue
            o = sg * np.array([-dh[1], dh[0], 0])
            M0 = grasp_R(o, lean * dh, tilt)
            off = s * ax - [0, 0, .009]
            f = up @ M0[:, 0]
            z = kin.rot(2, np.pi / 2 - psi - np.arctan2(f[1], f[0]))
            Q = z @ up
            M1 = Q @ M0
            if abs(M1[2, 2]) < .5:                                        # the flat side of the hand must be up or down
                continue
            tips = np.array([c[:2] + off[:2] + e * (R_BODY + .012 + .004) * o[:2] for e in (1, -1)])
            gap = min([seg_gap(tips, u[:2] - .0585 * np.array([-np.sin(u[2]), np.cos(u[2])]), u[:2] + .0585 * np.array([-np.sin(u[2]), np.cos(u[2])])).min() - .0165 for u in others] + [.05])
            if gap < .002:
                continue
            o1 = Q @ off
            at = lambda b: H + [0, 0, b + HALF] + o1                        # hand place when the tube's lower end is at height b
            if hole > 4 and at(TOP - .052)[2] - .10 * M1[2, 0] - .034 < TOP:   # the hand would sit on the rack
                continue
            g = c + off
            side = np.r_[.55 * (c[:2] + off[:2]) + .45 * H[:2], 0]
            side[1] = min(side[1], self.holes[2][1] - .13)
            P = [(g - M0[:, 0] * .07, M0), (g, M0), (g + [0, 0, .12], M0), (side + [0, 0, at(TOP + .030)[2]], M1), (at(TOP + .015), M1), (at(TOP - .052), M1), (at(TOP - .052) - M1[:, 0] * .07, M1), (at(TOP + .02) - M1[:, 0] * .08, M1)]
            cost = .25 * tilt + .3 * abs(psi) + 8 * max(0, .012 - gap) + 6 * (.028 - s) + .25 * (self.arm is not None and arm != self.arm) + .4 * (arm == "left") * (c[0] > .1) + .4 * (arm == "right") * (c[0] < -.1) + .5 * max(0, -z[0, 0]) + .6 * (M1[2, 2] < 0) + 1.5 * max(0, M1[2, 0])
            C.append((cost, arm, P, (M0, M1, P, hole)))
        return choose(C, self.last()[0], 3.7 if wide else 2.6, wide=wide) if C else None

    def run(self, best):
        cost, arm, q, (M0, M1, P, _) = best
        self.log(event="plan", arm=arm, at=P[1][0], hand=M0[:, 0], to=P[5][0], cost=cost)
        go = lambda: self.carry(arm, q, M0, M1, [p for p, _ in P])
        if self.arm and self.arm != arm:
            old = self.arm

            def late():
                self.hold(arm, self.last()[1][arm], 12)
                go()
            together(self, lambda: self.home(old), old, late, arm)
        else:
            go()
        self.arm = arm

    def room(self, arm, qs, high=.905):
        """Smallest distance of the open hand from the rack and the standing tubes along a joint path."""
        low, c, s = .05, np.cos(self.rack[2]), np.sin(self.rack[2])
        for a, b in zip(qs[:-1], qs[1:]):
            for u in np.linspace(0, 1, 16):
                p, M = kin.fk(arm, a + u * (b - a))
                for k, w in ((0, .035), (0, -.035), (.04, .035), (.04, -.035), (.08, .085), (.08, -.085), (.13, .04), (.13, -.04)):
                    d = p - k * M[:, 0] + w * M[:, 1]
                    x, y = d[:2] - self.rack[:2]
                    e = np.array([abs(c * x + s * y) - .11, abs(c * y - s * x) - .045, d[2] - high])
                    low = min(low, np.linalg.norm(np.maximum(e, 0)))
        return low

    def swing(self, arm, q1, g, high=.905, v=.13):
        """Joint move to the next tube, drawn in first if the straight one passes over the rack."""
        q0 = self.last()[0][arm]
        ways = [[q0, q1]]
        if np.abs(q0).max() > .05:
            for f in (.3, .6, .9):
                m = q0 * [1, 1 - f, 1 - f, 1, 1, 1]
                ways += [[q0, m, q1], [q0, m, q1 * [1, 1 - f, 1 - f, 1, 1, 1], q1]]
        room = [min(self.room(arm, w, high), .03) - (.002 if high < 1 else .006) * len(w) for w in ways]
        w = ways[int(np.argmax(room))]
        self.log(event="swing", room=room)
        for q in w[1:]:
            self.joints(arm, q, g, v * (1.46 if g > 0 and self.quick > 1 else 1.))

    def carry(self, arm, q, M0, M1, P):
        op = grip(R_BODY + .012)
        self.swing(arm, q[0], op)
        self.line(arm, P[1], M0, op, .018 * self.quick)
        self.hold(arm, op, 2)
        for f in np.linspace(op, 0, 5)[1:]:
            self.hold(arm, float(f), 1)
        self.hold(arm, 0., 4 if self.quick == 1. else 2)
        self.line(arm, P[2], M0, 0., .022 * self.quick)
        n = len(self.queue)
        self.reach(arm, P[3], M1, 0., .022 * self.quick, q[3], .12 * self.quick)
        if np.abs(self.last()[0][arm] - q[3]).max() < 1e-6:                  # no straight way: turn the tube well clear of the rack
            del self.queue[n:]
            self.swing(arm, q[3], 0., 1.0, .17 if self.quick == 1. else .2)
        self.line(arm, P[4], M1, 0., .020 * self.quick)
        self.hold(arm, 0., 3 if self.quick == 1. else 1)
        # through the lower plate with small circles, so that the round end finds its hole
        mid = P[4] + (P[5] - P[4]) * .45
        self.line(arm, mid, M1, 0., .010 * self.quick)
        for i in range(1, 15):
            w = 2 * np.pi * i / 6
            self.line(arm, mid + (P[5] - mid) * i / 14 + .0016 * min(1, (14 - i) / 3) * np.array([np.cos(w), np.sin(w), 0]), M1, 0., .007)
        self.hold(arm, 0., 2)
        self.hold(arm, op + .04, 4 if self.quick == 1. else 3)
        self.line(arm, P[6], M1, op + .04, .016 * self.quick)
        self.line(arm, P[7], M1, op + .04, .026 * self.quick)


def _turn(k, a):
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K
