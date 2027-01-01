"""Hand-written align_blocks policy: put both closed grippers behind the ruler and sweep it forward until all three cubes sit flat against it.

No neural network, no demonstrations. Numbers were set by reasoning or by watching runs on layout seeds 1 and 2.
"""
import json
import os

import numpy as np

from . import kin
from .vision import find_scene

HOME = np.zeros(6)
TABLE = .765
RULER_W = .0135   # half width of the ruler
CUBE = .0175      # half size of a cube
SETTLE = .065     # how far to keep pushing after the farthest cube is touched, so every cube turns flat
REACH = .17       # each gripper pushes this far from the ruler's middle
TIP_BACK = .012   # half thickness of the closed fingertips, measured across the ruler
TIP_Z = .012      # fingertip height above the table while pushing
TILT = np.deg2rad(25)  # grippers lean back towards the robot
MIN_GAP = .045    # cubes closer than this along the ruler would block each other
STEPS = 200
QMIN = np.array([-2.6, -.05, -.05, -1.6, -1.6, -2.9])
QMAX = np.array([2.6, 3.5, 3.2, 1.6, 1.6, 2.9])
SEEDS = [np.array(s, float) for s in ((0, 1.2, 1.2, .5, 0, 0), (0, 1.8, 1.4, .8, 0, 0), (0, 1.0, 1.6, 1.2, 0, 0), (0, .6, .8, .8, 0, 0))]

if os.environ.get("HL_PARAMS"):  # experiments only
    globals().update(json.loads(os.environ["HL_PARAMS"]))


def axes(yaw):
    return np.array([np.cos(yaw), np.sin(yaw)]), np.array([-np.sin(yaw), np.cos(yaw)])


def tool(yaw, side):
    """Closed gripper pointing down and forward, its two fingers side by side along the ruler."""
    u, n = (np.r_[v, 0] for v in axes(yaw))
    a = -np.cos(TILT) * np.array([0, 0, 1.]) + np.sin(TILT) * n
    y = u * side
    return np.stack([a, y, np.cross(a, y)], 1)


def spacing(cubes, yaw):
    return np.diff(np.sort(cubes @ axes(yaw)[0])).min()


class AlignBlocks:
    def __init__(self, log=None):
        self.log_f, self.queue, self.q, self.g = log, [], None, None
        self.t, self.t_end, self.done, self.tries = 0, 0, False, 0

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
        try:
            c, yaw, cubes, turn = find_scene(rgb)
        except ValueError as e:
            self.log(event="blind", why=str(e))
            self.done = True
            return
        d = (cubes - c) @ axes(yaw)[1] - RULER_W - CUBE
        self.log(event="scene", ruler=c, yaw_deg=np.rad2deg(yaw), cubes=cubes, ahead=d, turn_deg=np.rad2deg(turn - yaw))
        flat = np.ptp(d) < .004 and d.max() < .006
        if self.tries and flat or self.tries >= 2:
            self.done = True
            return
        ok = self.sweep(c, yaw, cubes, turn)
        if not ok or self.t + len(self.queue) > STEPS - 5:  # no plan, or not enough time left to finish it
            self.queue, self.done = [], True
        self.tries += 1

    def sweep(self, c, yaw, cubes, turn):
        """Pick the ruler's final angle: little turning for every cube, no cube behind another, little ruler rotation."""
        def cost(t):
            need = np.abs((turn - t + np.pi / 4) % (np.pi / 2) - np.pi / 4).max()
            return np.rad2deg(need) + .3 * np.rad2deg(abs(t - yaw)) + 2000 * max(0, MIN_GAP + .005 - spacing(cubes, t))
        T = sorted([yaw, *np.deg2rad(np.arange(-25, 26, 2.5))], key=cost)
        for end in T[:8]:
            travel = ((cubes - c) @ axes(end)[1]).max() - RULER_W - CUBE + SETTLE
            for reach in (REACH, REACH - .03, REACH + .03, REACH - .06):
                p = [x for x in (self.plan(c, yaw, end, travel, reach, flip) for flip in (1, -1)) if x]
                if p:
                    self.queue = min(p, key=len)
                    self.log(event="sweep", yaw_deg=np.rad2deg(yaw), end_deg=np.rad2deg(end), travel=travel, reach=reach, steps=len(self.queue), cost=cost(end))
                    return True
        self.log(event="no_plan")
        return False

    # ---------- motion ----------
    def plan(self, c, yaw, end, travel, reach, flip):
        """Both arms' joint path for one sweep, or None if some point is out of reach."""
        def tip(arm, s, back, z):
            """Fingertip pose behind the ruler when the sweep is a fraction s done."""
            w = yaw + (end - yaw) * min(1, s / .6)
            u, n = axes(w)
            p = c + axes(end)[1] * travel * s + u * reach * (1 if arm == "right" else -1) - n * (RULER_W + TIP_BACK + back)
            return np.r_[p, TABLE + z], tool(w, flip)
        n_push = max(12, int(np.ceil(travel / .007)))
        S = np.linspace(0, 1, n_push + 1)[1:]
        way = [(0, .02, TIP_Z)] + [(s * (2 - s) if travel > .03 else s, 0, TIP_Z) for s in S] + [(1, 0, TIP_Z)] * 3 + [(1, .02, TIP_Z + .01), (1, .04, TIP_Z + .04), (1, .05, TIP_Z + .08)]
        out = {}
        for arm in ("left", "right"):
            P, M = tip(arm, 0, .03, TIP_Z + .08)
            q = None
            for s in SEEDS:
                x, ep, er = kin.ik(arm, P, M, s)
                if ep < .002 and er < .02 and (x > QMIN).all() and (x < QMAX).all():
                    q = x
                    break
            if q is None:
                return None
            down = [q]
            for f in np.linspace(0, 1, 9)[1:]:
                P, M = tip(arm, 0, .03 - .01 * f, TIP_Z + .08 * (1 - f))
                down.append(self.near(arm, P, M, down[-1]))
                if down[-1] is None:
                    return None
            path = list(down)
            for s, b, z in way[1:]:
                x = self.near(arm, *tip(arm, s, b, z), path[-1])
                if x is None:
                    return None
                path.append(x)
            out[arm] = path
        q0 = self.q
        k = max(self.count(q0[a], out[a][0]) for a in out)
        m = max(self.count(out[a][-1], HOME) for a in out)
        full = {a: self.ease(q0[a], out[a][0], k) + out[a][1:] + self.ease(out[a][-1], HOME, m) for a in out}
        N = len(full["left"])
        g = [0. if i < N - m else 1. for i in range(N)]
        return [({a: full[a][i] for a in full}, {"left": g[i], "right": g[i]}) for i in range(N)]

    @staticmethod
    def near(arm, P, M, seed):
        x, ep, er = kin.ik(arm, P, M, seed)
        return x if ep < .003 and er < .03 and (x > QMIN).all() and (x < QMAX).all() and np.abs(x - seed).max() < .5 else None

    @staticmethod
    def count(a, b, vmax=.09):
        return max(4, int(np.ceil(1.5 * np.abs(np.asarray(b) - a).max() / vmax)))

    @staticmethod
    def ease(a, b, n):
        s = np.arange(1, n + 1) / n
        s = s * s * (3 - 2 * s)
        return [np.asarray(a) + v * (np.asarray(b) - a) for v in s]
