"""Hand-written stack_blocks policy: look, move one cube onto another, go home, look again, until one tower of three stands.

No neural network, no demonstrations. Numbers were set by reasoning or by watching runs on layout seeds 1 and 2.
"""
import itertools
import json
import os

import numpy as np

from . import kin
from .vision import TABLE, find_blocks, find_towers

HOME = np.zeros(6)
TIP_Z = .012      # fingertip height above the bottom of the cube being held
DROP = .003       # height above the tower at release
MARGIN = .016     # extra opening on each side of the cube when approaching
FINGER = .012     # half size of a fingertip, with some margin
HANDS = .17      # keep this far from the other arm's parked fingertips, or the two hands collide
MIN_FIT = .55     # a finished tower must match the picture at least this well
CARRY = .05       # clearance between the held cube and the tower top while carrying
STEPS = 550
BONUS = .10       # how much worse the expected scene may fit and still be believed
QMIN = np.array([-2.6, -.05, -.05, -1.6, -1.6, -2.9])
QMAX = np.array([2.6, 3.5, 3.2, 1.6, 1.6, 2.9])
SEEDS = [np.array(s, float) for s in ((0, 1.2, 1.2, .5, 0, 0), (0, 1.8, 1.4, .8, 0, 0), (0, 1.0, 1.6, 1.2, 0, 0), (0, 2.2, 1.6, .4, 0, 0))]

if os.environ.get("HL_PARAMS"):  # experiments only
    globals().update(json.loads(os.environ["HL_PARAMS"]))


def grip(half_opening):
    """Metres of finger half-opening -> the simulator's 0..1 gripper command."""
    return float(np.clip((half_opening + .01) / .054, 0, 1))


def grasp_R(o, lean, tilt):
    """Tool frame. o: horizontal opening direction. lean: horizontal direction, at right angles to o, the gripper points towards when tilted."""
    a = -np.cos(tilt) * np.array([0, 0, 1.]) + np.sin(tilt) * lean
    return np.stack([a, o, np.cross(a, o)], 1)


def solve_batch(arm, P, M, seeds):
    """IK for many poses; each seed is one start or one start per pose. Returns (joints, reachable)."""
    out, ok = np.zeros((len(P), 6)), np.zeros(len(P), bool)
    for s in seeds:
        q, ep, er = kin.ik_batch(arm, P, M, np.broadcast_to(s, (len(P), 6)))
        good = ~ok & (ep < .002) & (er < .02) & (q > QMIN).all(1) & (q < QMAX).all(1)
        out[good], ok = q[good], ok | good
    return out, ok


class StackBlocks:
    def __init__(self, log=None):
        self.log_f, self.queue, self.q, self.g = log, [], None, None
        self.t, self.t_end, self.done = 0, 0, False
        self.size, self.tried, self.failed, self.expect = None, None, [], []

    def log(self, **k):
        if self.log_f:
            self.log_f.write(json.dumps({"t": self.t, **k}, default=lambda v: np.round(np.asarray(v, float), 4).tolist()) + "\n")

    @property
    def finished(self):
        return self.done and not self.queue and self.t > self.t_end + 15

    def act(self, obs, n):
        if self.q is None:
            s = obs["state"]
            self.q = {a: np.asarray(s[f"{a}_arm_joint_state"], float).copy() for a in ("left", "right")}
            self.g = {"left": 1., "right": 1.}
        if not self.done and not self.queue:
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

    # ---------- deciding ----------
    def look(self, rgb):
        if self.size is None:
            c, fit, self.size = find_blocks(rgb)
            counts = (1, 1, 1)
        else:
            counts, c, fit = find_towers(rgb, self.size, self.expect, MIN_FIT)
        self.log(event="blocks", counts=counts, centres=c, size=self.size, fit=fit)
        if self.tried and self.tried[0] == len(counts):
            self.failed.append(self.tried[1:])  # nothing gained by the last move: avoid that grasp
        if len(counts) == 1 or not self.plan(c, counts) or self.t + len(self.queue) > STEPS - 3:
            self.queue, self.done = [], True

    def best_move(self, c, counts):
        """Cheapest way to finish as (cost, base, cube, grasp, level) for its first move, or None."""
        if len(counts) == 2:  # a pair and a loose cube
            x = self.candidates(c, 1, 0, [0], 2)
            return x and (x[0], 0, 1, x, 2)
        best = None
        for base in range(3):
            i, j = [i for i in range(3) if i != base]
            for a, b in ((i, j), (j, i)):
                x = self.candidates(c, a, base, [base, b], 1)
                y = self.candidates(c, b, base, [base], 2) if x else None
                if x and y and (best is None or x[0] + y[0] < best[0]):
                    best = (x[0] + y[0], base, a, x, 1)
        return best

    def hand_over(self, c, counts):
        """No arm can do the next move alone: put a loose cube down near the middle, where both arms reach. Same format as best_move."""
        todo = []
        for k in range(len(c)):
            rest = [j for j in range(len(c)) if j != k]
            for spot in itertools.product((-.08, 0., .08), (-.05, -.12, -.19)):
                if counts[k] == 1 and min(np.linalg.norm(c[j] - spot) for j in rest) > .10:
                    todo.append((np.linalg.norm(c[k] - spot), k, rest, np.array(spot)))
        for _, k, rest, spot in sorted(todo, key=lambda v: v[0]):  # shortest carry first; the first one that works is good enough
            x = self.candidates(np.vstack([c, spot]), k, len(c), rest, 0)
            if x and x[0] < 2:
                after = c.copy()
                after[k] = spot
                y = self.best_move(after, counts)
                if y and y[0] < 2:
                    return x[0], len(c), k, x, 0, spot
        return None

    def plan(self, c, counts):
        best, c = self.best_move(c, counts), np.asarray(c, float)
        if not best or best[0] > 2:  # out of reach, or only possible right next to the other hand
            best = self.hand_over(c, counts) or best
        if not best:
            self.log(event="no_plan")
            return False
        _, base, k, (cost, arm, o, lean, tilt, qa), level = best[:5]
        dst = best[5] if level == 0 else c[base]
        self.tried = (len(counts), arm, o, tilt) if level else None
        self.log(event="move", block=k, to=dst, arm=arm, open_dir=o[:2], tilt_deg=np.rad2deg(tilt), cost=cost, level=level)
        rest = [j for j in range(len(c)) if j != k and j != base]
        if level == 2:
            done = (3,), np.array([dst])
        elif level == 1:
            done = (2, 1), np.array([dst, c[rest[0]]])
        else:
            done = counts, np.array([dst if j == k else c[j] for j in range(len(c))])
        self.expect = [(*done, BONUS), (counts, c, 0.)]  # what the move should give, and nothing changed
        self.pick_place(arm, c[k], dst, grasp_R(o, lean, tilt), qa, level)
        return True

    def candidates(self, c, k, base, others, level):
        """Cheapest reachable (cost, arm, opening direction, lean direction, tilt, joints) for putting cube k on the base."""
        h, best = self.size, None
        opening = h / 2 + MARGIN
        for arm in ("left", "right"):
            b = kin.BASE[arm][:2]
            if max(np.linalg.norm(c[k] - b), np.linalg.norm(c[base] - b)) > .74:
                continue
            park = kin.fk("right" if arm == "left" else "left", HOME)[0][:2]
            near = 2. * (min(np.linalg.norm(c[k] - park), np.linalg.norm(c[base] - park)) < HANDS)
            fwd, C = (c[k] - b) / np.linalg.norm(c[k] - b), []
            for o, tilt in itertools.product(([1., 0, 0], [-1., 0, 0], [0, 1., 0], [0, -1., 0]), np.deg2rad([0, 15, 30, 45])):
                o = np.array(o)
                side = np.array([-o[1], o[0], 0])
                clear = 9.
                for j in others:  # both fingertips must fit beside the neighbouring cubes
                    v = c[j] - c[k]
                    for s in (1, -1):
                        gx = abs(v @ o[:2] - s * (opening + FINGER)) - h / 2 - FINGER
                        gy = abs(v @ side[:2]) - h / 2 - FINGER
                        clear = min(clear, max(gx, gy))
                if clear < .003:
                    continue
                for lean in ((side, -side) if tilt else (side,)):
                    cost = (np.linalg.norm(c[k] - c[base]) + .15 * tilt + (.3 * max(0, -lean[:2] @ fwd) if tilt else 0) + 5 * max(0, .012 - clear)
                            + .25 * self.crowd(arm, c[base]) + .25 * self.crowd(arm, c[k]) + near
                            + sum(.4 for a, f, tl in self.failed if a == arm and abs(f @ o) > .9 and abs(tl - tilt) < .1))
                    C.append((cost, arm, o, lean, tilt))
            if not C:
                continue
            cost = np.array([v[0] for v in C])
            M = np.array([grasp_R(*v[2:]) for v in C])
            p0, p1 = np.r_[c[k], TABLE + TIP_Z], np.r_[c[base], TABLE + level * h + TIP_Z + DROP]
            up = TABLE + max(level, 1) * h + TIP_Z + CARRY
            P = lambda p, z: np.tile(np.r_[p[:2], z], (len(C), 1))
            qa, ok = solve_batch(arm, P(p0, p0[2]), M, SEEDS)
            ql, o1 = solve_batch(arm, P(p0, up), M, [qa])
            qm, o2 = solve_batch(arm, P(p1, up), M, [ql])
            qb, o3 = solve_batch(arm, P(p1, p1[2]), M, [qm])
            ok = ok & o1 & o2 & o3 & (np.abs(qm - ql).max(1) < 2.2)
            total = np.where(ok, cost + .1 * np.abs(qa[:, 5]), np.inf)
            i = int(total.argmin())
            if ok[i] and (best is None or total[i] < best[0]):
                best = (float(total[i]), *C[i][1:], qa[i])
        return best

    @staticmethod
    def crowd(arm, p):
        """How far a point is inside the other arm's parking spot."""
        o = kin.fk("right" if arm == "left" else "left", HOME)[0][:2]
        return max(0, .24 - np.linalg.norm(p - o)) / .1

    # ---------- motion ----------
    def last(self):
        return self.queue[-1] if self.queue else (self.q, self.g)

    def push(self, arm, q, g):
        a, b = self.last()
        self.queue.append(({**a, arm: np.array(q)}, {**b, arm: float(g)}))

    def joints(self, arm, q1, g1, vmax=.09):
        a, b = self.last()
        q0, g0 = a[arm], b[arm]
        n = max(2, int(np.ceil(1.5 * np.abs(q1 - q0).max() / vmax)))
        for i in range(1, n + 1):
            s = i / n
            s = s * s * (3 - 2 * s)
            self.push(arm, q0 + s * (q1 - q0), g0 + s * (g1 - g0))

    def line(self, arm, p1, M, g1, v):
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

    def pick_place(self, arm, c, dst, M, qa, level):
        h, a = self.size, M[:, 0]
        og = grip(h / 2 + MARGIN)
        grab, put = np.r_[c, TABLE + TIP_Z], np.r_[dst, TABLE + level * h + TIP_Z + DROP]
        up = TABLE + max(level, 1) * h + TIP_Z + CARRY
        pre, ep, er = kin.ik(arm, grab - a * .07, M, qa)
        self.joints(arm, pre if ep < .004 else qa, og)
        self.line(arm, grab, M, og, .009)
        self.hold(arm, og, 3)
        self.hold(arm, 0., 7)
        self.line(arm, np.r_[grab[:2], up], M, 0., .012)
        self.line(arm, np.r_[put[:2], up], M, 0., .015)
        self.hold(arm, 0., 3)
        self.line(arm, put, M, 0., .006)
        self.hold(arm, 0., 5)
        self.hold(arm, og, 6)
        self.line(arm, put - a * .08, M, og, .01)
        self.joints(arm, HOME, 1.)
        self.hold(arm, 1., 3)
