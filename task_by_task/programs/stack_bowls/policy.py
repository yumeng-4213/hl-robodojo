"""Hand-written stack_bowls policy: look once, choose a base bowl, pinch the other two by the rim and nest them.

No neural network, no demonstrations. Every number below was set by reasoning or by watching failures on layout seeds 1 and 2.
"""
import itertools
import json
import os

import numpy as np

from . import kin
from .vision import TABLE, find_bowls, find_stacks

HOME = np.zeros(6)
DEPTH = .028      # how far the fingertips reach below the rim
INSET = {.055: .0065, .06: .011, .07: .007, .08: .014}  # wall position at DEPTH, inward from the rim, by rim radius (measured)
GAP = {.055: .023, .06: .021, .07: .029, .08: .021}  # rise of the stack per nested bowl, by rim radius (measured)
DROP = .006       # clearance between the fingertips and the rim below at release
OPEN_PICK = .030  # finger half-opening when approaching a rim
LIFT = .10        # height of the held bowl's bottom above the table while carrying
QMIN = np.array([-2.6, -.05, -.05, -1.6, -1.6, -2.9])
QMAX = np.array([2.6, 3.5, 3.2, 1.6, 1.6, 2.9])
SEEDS = [np.array(s, float) for s in ((0, 1.2, 1.2, .5, 0, 0), (0, 1.8, 1.4, .8, 0, 0), (0, 1.0, 1.6, 1.2, 0, 0), (0, 2.2, 1.6, .4, 0, 0))]

if os.environ.get("HL_PARAMS"):  # experiments only: HL_PARAMS='{"DEPTH": 0.02}'
    globals().update(json.loads(os.environ["HL_PARAMS"]))


def grip(half_opening):
    """Metres of finger half-opening -> the simulator's 0..1 gripper command."""
    return float(np.clip((half_opening + .01) / .054, 0, 1))


def grasp_R(phi, tilt, flip):
    """Tool frame for a rim pinch. phi: horizontal direction from the rim point to the bowl centre."""
    u, z = np.array([np.cos(phi), np.sin(phi), 0]), np.array([0, 0, 1.])
    a = -np.cos(tilt) * z + np.sin(tilt) * u     # approach: down, leaning along the bowl wall
    o = np.cos(tilt) * u + np.sin(tilt) * z      # opening direction, across the wall
    y = -o if flip else o
    return np.stack([a, y, np.cross(a, y)], 1)


def solve(arm, p, R, seeds):
    for s in seeds:
        q, ep, er = kin.ik(arm, p, R, s)
        if ep < .002 and er < .02 and (q > QMIN).all() and (q < QMAX).all():
            return q
    return None


def solve_batch(arm, P, M, seeds):
    """solve() for many poses at once; each seed is one start or one start per pose. Returns (joints, reachable)."""
    out, ok = np.zeros((len(P), 6)), np.zeros(len(P), bool)
    for s in seeds:
        q, ep, er = kin.ik_batch(arm, P, M, np.broadcast_to(s, (len(P), 6)))
        good = ~ok & (ep < .002) & (er < .02) & (q > QMIN).all(1) & (q < QMAX).all(1)
        out[good], ok = q[good], ok | good
    return out, ok


class StackBowls:
    def __init__(self, log=None):
        self.log_f, self.queue, self.q, self.g = log, [], None, None
        self.stage, self.t, self.t_end = "look", 0, 0
        self.size, self.tried, self.failed = None, [], []

    def log(self, **k):
        if self.log_f:
            self.log_f.write(json.dumps({"t": self.t, **k}, default=lambda v: np.round(np.asarray(v, float), 4).tolist()) + "\n")

    @property
    def finished(self):
        return self.stage == "run" and not self.queue and self.t > self.t_end + 15

    # ---------- interface ----------
    def act(self, obs, n):
        if self.q is None:
            s = obs["state"]
            self.q = {a: np.asarray(s[f"{a}_arm_joint_state"], float).copy() for a in ("left", "right")}
            self.g = {"left": 1., "right": 1.}
        if self.stage == "look" and not self.queue:
            self.look(np.asarray(obs["vision"]["cam_head"]["color"]))
        out = []
        for _ in range(n):
            if self.queue:
                self.q, self.g = self.queue.pop(0)
                self.t_end = self.t
            self.t += 1
            out.append({"left_arm_joint_state": self.q["left"].copy(), "left_ee_joint_state": np.array([self.g["left"]]),
                        "right_arm_joint_state": self.q["right"].copy(), "right_ee_joint_state": np.array([self.g["right"]])})
        return out

    def look(self, rgb):
        """Work out what is on the table and queue one move; called at the start and whenever both arms are home again."""
        if self.size is None:
            c, fit, self.size = find_bowls(rgb)
            counts = (1, 1, 1)
        else:
            counts, c, fit = find_stacks(rgb, *self.size, GAP[self.size[0]])
        self.log(event="bowls", counts=counts, centres=c, size=self.size, fit=fit)
        if self.tried and self.tried[-1][0] == len(counts):
            self.failed.append(self.tried[-1][1:])  # same picture as before the move: that grasp did not work
        if len(counts) == 1 or self.t > 800 - 130:
            self.stage = "run"
            return
        if not self.plan(c, *self.size, counts):
            self.stage = "run"

    # ---------- choosing what to do ----------
    def candidates(self, c, k, base, others, R, h, level):
        """Cheapest feasible (cost, arm, phi, tilt, flip, joints) for moving bowl k onto the base, or None."""
        todo, rim = [], TABLE + h
        for arm in ("left", "right"):
            b = kin.BASE[arm][:2]
            if np.linalg.norm(c[k] - b) > .72 or np.linalg.norm(c[base] - b) > .72:
                continue
            bear = np.arctan2(*(c[k] - b)[::-1])
            for dphi, tilt in itertools.product(np.deg2rad([0, 30, -30, 60, -60, 90, -90]), np.deg2rad([25, 10, 40])):
                phi = bear + dphi
                u = np.array([np.cos(phi), np.sin(phi)])
                outer = c[k] - u * (R + OPEN_PICK + .02)
                clear = min([np.linalg.norm(outer - c[j]) - R for j in others] + [9])
                if clear < .012:
                    continue
                cost = (np.linalg.norm(c[k] - c[base]) + .15 * np.abs(dphi) + .1 * np.abs(tilt - .43)
                        + .3 * max(0, .04 - clear) / .04 + .25 * self.crowd(arm, c[base], R) + .25 * self.crowd(arm, c[k], R)
                        + sum(.5 for a, f, tl in self.failed if a == arm and abs(np.angle(np.exp(1j * (f - phi)))) < .3))
                todo += [(cost, arm, phi, tilt, flip) for flip in (False, True)]
        best = None
        for arm in ("left", "right"):
            C = [v for v in todo if v[1] == arm]
            if not C:
                continue
            cost = np.array([v[0] for v in C])
            U = np.array([[np.cos(v[2]), np.sin(v[2]), 0] for v in C])
            M = np.array([grasp_R(*v[2:]) for v in C])
            r = R - INSET[R]
            p0, p1 = np.r_[c[k], rim - DEPTH] - U * r, np.r_[c[base], rim + level * GAP[R] + DROP] - U * r
            up = p0[0, 2] + LIFT + level * GAP[R]
            qa, ok = solve_batch(arm, p0, M, SEEDS)
            ql, o = solve_batch(arm, np.c_[p0[:, :2], np.full(len(C), up)], M, [qa])
            qm, o2 = solve_batch(arm, np.c_[p1[:, :2], np.full(len(C), up)], M, [ql])
            qb, o3 = solve_batch(arm, p1, M, [qm])
            ok = ok & o & o2 & o3 & (np.abs(qm - ql).max(1) < 2.2)
            total = np.where(ok, cost + .15 * np.abs(qa[:, 5]), np.inf)
            i = int(total.argmin())
            if ok[i] and (best is None or total[i] < best[0]):
                best = (float(total[i]), *C[i][1:], qa[i])
        return best

    @staticmethod
    def crowd(arm, target, R):
        """How far the carried bowl gets into the other arm's parking spot."""
        o = kin.fk("right" if arm == "left" else "left", HOME)[0][:2]
        return max(0, .22 + R - np.linalg.norm(target - o)) / .1

    def plan(self, c, R, h, counts):
        """Queue the first move of the cheapest way to finish. Returns False if nothing is reachable."""
        best = None
        if len(counts) == 2:  # a pair and a loose bowl
            x = self.candidates(c, 1, 0, [0], R, h, 1)
            best = x and (x[0], 0, 1, x, 1)
        else:
            for base in range(3):
                a, b = [i for i in range(3) if i != base]
                for first, second in ((a, b), (b, a)):
                    x = self.candidates(c, first, base, [base, second], R, h, 0)
                    y = self.candidates(c, second, base, [base], R, h, 1) if x else None
                    if x and y and (best is None or x[0] + y[0] < best[0]):
                        best = (x[0] + y[0], base, first, x, 0)
        if not best:
            self.log(event="no_plan")
            return False
        _, base, k, (cost, arm, phi, tilt, flip, qa), level = best
        self.tried.append((len(counts), arm, phi, tilt))
        self.log(event="move", bowl=k, base=base, arm=arm, phi_deg=np.rad2deg(phi), tilt_deg=np.rad2deg(tilt), cost=cost, start=0)
        self.pick_place(arm, c[k], c[base], R, h, phi, tilt, flip, qa, level)
        self.hold(arm, 1., 3)
        return True

    # ---------- motion ----------
    def last(self):
        return self.queue[-1] if self.queue else (self.q, self.g)

    def push(self, arm, q, g):
        a, b = self.last()
        self.queue.append(({**a, arm: np.array(q)}, {**b, arm: float(g)}))

    def joints(self, arm, q1, g1, vmax=.09):
        """Smooth joint-space move."""
        a, b = self.last()
        q0, g0 = a[arm], b[arm]
        n = max(2, int(np.ceil(1.5 * np.abs(q1 - q0).max() / vmax)))
        for i in range(1, n + 1):
            s = i / n
            s = s * s * (3 - 2 * s)
            self.push(arm, q0 + s * (q1 - q0), g0 + s * (g1 - g0))

    def line(self, arm, p1, M, g1, v=.015):
        """Straight fingertip move at fixed orientation, at most v metres per step."""
        a, b = self.last()
        p0, _ = kin.fk(arm, a[arm])
        g0, q = b[arm], a[arm]
        n = max(1, int(np.ceil(np.linalg.norm(p1 - p0) / v)))
        for i in range(1, n + 1):
            q, ep, _ = kin.ik(arm, p0 + (p1 - p0) * i / n, M, q)
            if ep > .01:
                self.log(event="ik_miss", arm=arm, err=ep)
            self.push(arm, q, g0 + (g1 - g0) * i / n)

    def hold(self, arm, g, n):
        for _ in range(n):
            self.push(arm, self.last()[0][arm], g)

    def pick_place(self, arm, c, dst, R, h, phi, tilt, flip, qa, level):
        M, u = grasp_R(phi, tilt, flip), np.array([np.cos(phi), np.sin(phi), 0])
        rim, a, r = TABLE + h, M[:, 0], R - INSET[R]
        grab = np.r_[c, rim - DEPTH] - u * r
        pre = grab - a * .06
        og = grip(OPEN_PICK)
        self.joints(arm, solve(arm, pre, M, [qa]) if solve(arm, pre, M, [qa]) is not None else qa, og)
        self.line(arm, grab, M, og, .008)
        self.hold(arm, og, 3)
        self.hold(arm, 0., 8)
        self.line(arm, grab + [0, 0, LIFT + level * GAP[R]], M, 0., .012)
        put = np.r_[dst, rim + level * GAP[R] + DROP] - u * r
        self.line(arm, np.r_[put[:2], grab[2] + LIFT + level * GAP[R]], M, 0., .015)
        self.line(arm, put, M, 0., .008)
        self.hold(arm, 0., 4)
        self.hold(arm, og, 6)
        self.line(arm, put - a * .08, M, og, .012)
        self.joints(arm, HOME, 1.)
