"""Shared motion code for the hand-written policies. A task policy subclasses Base and writes decide(obs), which queues motions.

No neural network, no demonstrations. Numbers were set by reasoning or by watching runs on layout seeds 1 and 2.
"""
import json
import traceback

import numpy as np

from . import kin

TABLE = .765
HOME = np.zeros(6)
RAISE = .08     # the hands go up this much before they swing over the table
QMIN = np.array([-2.6, -.05, -.05, -1.6, -1.6, -2.9])
QMAX = np.array([2.6, 3.5, 3.2, 1.6, 1.6, 2.9])
SEEDS = [np.array(s, float) for s in ((0, 1.2, 1.2, .5, 0, 0), (0, 1.8, 1.4, .8, 0, 0), (0, 1.0, 1.6, 1.2, 0, 0), (0, 2.2, 1.6, .4, 0, 0))]
ARMS = ("left", "right")
VMAX = .12      # joint speed limit, rad per step


def grip(half_opening):
    """Metres of finger half-opening -> the simulator's 0..1 gripper command."""
    return float(np.clip((half_opening + .01) / .054, 0, 1))


def grasp_R(o, lean=None, tilt=0.):
    """Tool frame. o: horizontal opening direction. lean: horizontal direction, at right angles to o, the gripper points towards when tilted."""
    o = np.asarray(o, float)
    lean = np.array([-o[1], o[0], 0]) if lean is None else np.asarray(lean, float)
    a = -np.cos(tilt) * np.array([0, 0, 1.]) + np.sin(tilt) * lean
    return np.stack([a, o, np.cross(a, o)], 1)


def solve(arm, P, M, seeds=SEEDS):
    """IK for many poses; each seed is one start or one start per pose. Returns (joints, reachable)."""
    P, M = np.asarray(P, float), np.asarray(M, float)
    out, ok = np.zeros((len(P), 6)), np.zeros(len(P), bool)
    for s in seeds:
        q, ep, er = kin.ik_batch(arm, P, M, np.broadcast_to(s, (len(P), 6)))
        good = ~ok & (ep < .002) & (er < .02) & (q > QMIN).all(1) & (q < QMAX).all(1)
        out[good], ok = q[good], ok | good
    return out, ok


def _raised(arm):
    p, R = kin.fk(arm, HOME)
    return kin.ik(arm, p + [0, 0, RAISE], R, HOME + [0, .3, .3, 0, 0, 0])[0]


UP = {a: _raised(a) for a in ARMS}
ASIDE = {a: UP[a] + np.array([w, 0, 0, 0, 0, 0]) for a, w in (("left", 1.5), ("right", -1.5))}  # hands beside the bases, above everything


def park(arm):
    """Fingertip position of a parked arm."""
    return kin.fk(arm, HOME)[0]


def tint(obs):
    """How much bluer than usual the empty back part of the table looks."""
    from . import shapes
    s = np.s_[88:128:2, 120:520:3, 2]
    return float(np.median(np.asarray(obs["vision"]["cam_head"]["color"]).astype(float)[s] - np.asarray(shapes.REF, float)[s]))


class Base:
    STEPS, errors = 1000, 0

    def __init__(self, log=None):
        self.log_f, self.queue, self.q, self.g = log, [], None, None
        self.t, self.t_end, self.done, self.miss = 0, 0, False, 0

    def decide(self, obs):
        """Queue the next motions, or set self.done."""
        raise NotImplementedError

    lines = None

    def log(self, **k):
        line = json.dumps({"t": self.t, **k}, default=lambda v: np.round(np.asarray(v, float), 4).tolist()) + "\n"
        if self.log_f:
            self.log_f.write(line)
        elif self.lines is not None:
            self.lines.append(line)

    def __getstate__(self):  # a policy may do its thinking in a helper process: the log file stays behind, lines are collected
        return {**self.__dict__, "log_f": None, "lines": self.lines or []}

    @property
    def finished(self):
        return self.done and not self.queue and self.t > self.t_end + 15

    def prepare(self, obs):
        if self.q is None:
            s = obs["state"]
            self.q = {a: np.asarray(s[f"{a}_arm_joint_state"], float).copy() for a in ARMS}
            self.g = {"left": 1., "right": 1.}
        if not self.done and not self.queue:
            if self.waving:                             # the hands are back: start again
                self.waving, self.t = False, 0
            try:
                if self.t == 0 and self.WAVE and self.waves < 2 and tint(obs) > 8:
                    self.wave("tint")
                    return
                self.decide(obs)
            except Exception as e:                      # one episode must never take the others down with it
                self.errors += 1
                self.queue = []
                if self.t == 0 and self.WAVE and self.waves < 2:
                    self.wave(repr(e))
                    return
                self.log(event="error", why=repr(e), at=traceback.format_exc()[-400:])
                if self.errors > 3:
                    for a in ARMS:
                        self.joints(a, HOME, 1.)
                    self.done = True
                else:
                    self.queue = [(self.q, self.g)] * 10

    WAVE, waves, waving, lost = True, 0, False, 0

    @property
    def now(self):
        """Steps of the episode that are over; t starts again after a wave."""
        return self.t + self.lost

    def wave(self, why):
        """The first picture after a restart can have wrong colours until something moves: swing the hands out and back, then look again."""
        self.log(event="wave", why=why)
        self.waves, self.waving = self.waves + 1, True
        q = {a: self.q[a].copy() for a in ARMS}
        self.lost += 20
        for to in ({a: q[a] + .5 * (ASIDE[a] - q[a]) for a in ARMS}, q):
            a, b = self.last()
            q0 = {x: a[x] for x in ARMS}
            for i in range(1, 11):
                s = i / 10
                s = s * s * (3 - 2 * s)
                self.queue.append(({x: q0[x] + s * (to[x] - q0[x]) for x in ARMS}, dict(b)))

    def act(self, obs, n):
        self.prepare(obs)
        out = []
        for _ in range(n):
            if self.queue:
                self.q, self.g = self.queue.pop(0)
                self.t_end = self.t
            self.t += 1
            out.append({"left_arm_joint_state": self.q["left"].copy(), "left_ee_joint_state": np.array([self.g["left"]]),
                        "right_arm_joint_state": self.q["right"].copy(), "right_ee_joint_state": np.array([self.g["right"]])})
        return out

    # ---------- motion ----------
    def last(self):
        return self.queue[-1] if self.queue else (self.q, self.g)

    def push(self, arm, q, g):
        a, b = self.last()
        q0, g0, q1 = a[arm], b[arm], np.array(q)
        n = max(1, int(np.ceil(np.abs(q1 - q0).max() / VMAX)))  # slow down where a joint would have to jump
        for i in range(1, n + 1):
            self.queue.append(({**a, arm: q0 + (q1 - q0) * i / n}, {**b, arm: float(g0 + (g - g0) * i / n)}))

    def joints(self, arm, q1, g1, vmax=.09):
        """Smooth joint-space move."""
        a, b = self.last()
        q0, g0 = a[arm], b[arm]
        n = max(2, int(np.ceil(1.5 * np.abs(q1 - q0).max() / vmax)))
        for i in range(1, n + 1):
            s = i / n
            s = s * s * (3 - 2 * s)
            self.push(arm, q0 + s * (q1 - q0), g0 + s * (g1 - g0))

    def line(self, arm, p1, M, g1, v):
        """Straight fingertip move at v metres per step; the hand turns evenly from its present direction to M."""
        a, b = self.last()
        p0, R0 = kin.fk(arm, a[arm])
        g0, q = b[arm], a[arm]
        w = kin.rotvec(M @ R0.T)
        ang = np.linalg.norm(w)
        n = max(1, int(np.ceil(max(np.linalg.norm(p1 - p0) / v, ang / .09))))
        for i in range(1, n + 1):
            R = expm(w * i / n) @ R0 if ang > .02 else M
            q, ep, _ = kin.ik(arm, p0 + (p1 - p0) * i / n, R, q)
            if ep > .01:
                self.miss += 1
                self.log(event="ik_miss", arm=arm, err=ep)
            self.push(arm, q, g0 + (g1 - g0) * i / n)

    def hold(self, arm, g, n):
        for _ in range(n):
            self.push(arm, self.last()[0][arm], g)

    def home(self, *arms, g=1.):
        for arm in arms or ARMS:
            self.joints(arm, HOME, g)
        self.hold((arms or ARMS)[-1], g, 3)

    def aside(self, *arms, g=1.):
        """Raise the hands and swing them sideways out of the head picture, both at the same time."""
        f = {a: (lambda a=a: (self.joints(a, UP[a], g) if np.abs(self.last()[0][a] - HOME).max() < .05 else None, self.joints(a, ASIDE[a], g), self.hold(a, g, 4))) for a in arms or ARMS}
        if len(f) == 2:
            together(self, f["left"], "left", f["right"], "right")
        else:
            f[arms[0]]()

    def above(self, arm, p, M, back, g, vmax=.09):
        """Joint move to `back` metres behind the pose (p, M). Returns False if it cannot be reached."""
        q, ok = solve(arm, [p - M[:, 0] * back], [M])
        if not ok[0]:
            self.log(event="unreachable", arm=arm, p=p)
            return False
        self.joints(arm, q[0], g, vmax)
        return True


def expm(w):
    a = np.linalg.norm(w)
    if a < 1e-9:
        return np.eye(3)
    k = w / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def together(pol, fa, arm_a, fb, arm_b):
    """Run two queued motions at the same time: fa may move only arm_a, fb only arm_b."""
    n = len(pol.queue)
    start = pol.last()
    fa()
    A = pol.queue[n:]
    pol.queue = pol.queue[:n] + ([] if n else [])
    keep = pol.q, pol.g
    if not n:
        pol.q, pol.g = start
    fb()
    B = pol.queue[n:]
    pol.queue = pol.queue[:n]
    pol.q, pol.g = keep
    A, B = A or [start], B or [start]
    for i in range(max(len(A), len(B))):
        a, b = A[min(i, len(A) - 1)], B[min(i, len(B) - 1)]
        pol.queue.append(({arm_a: a[0][arm_a], arm_b: b[0][arm_b]}, {arm_a: a[1][arm_a], arm_b: b[1][arm_b]}))


def chain(arm, poses, jump=1.6):
    """Check a list of (point, hand direction) one after another. Returns (reachable, first joints, cost)."""
    q, prev, first, cost = None, None, None, 0.
    for p, M in poses:
        s, ok = solve(arm, [p], [M], SEEDS if q is None else [q])
        if not ok[0]:
            return False, None, 9.
        if q is not None and np.abs(s[0] - q).max() > jump:
            return False, None, 9.
        q = s[0]
        first = q if first is None else first
        cost = max(cost, abs(q[5]) * .3, abs(q[4]) * .3)
    return True, first, cost
