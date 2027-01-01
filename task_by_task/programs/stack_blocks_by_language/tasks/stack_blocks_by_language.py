"""stack_blocks_by_language: stack three coloured 35 mm cubes in the order named in the instruction."""
import itertools

import cv2
import numpy as np

from .. import cubes
from ..base import HOME, TABLE, together
from ..pick import Picker

SIDE = .035
HUE = {"blue": 120, "green": 60, "red": 0, "yellow": 30, "orange": 18, "cyan": 90}  # OpenCV hue, 0..180
RANGE = {"red": (-8, 6), "orange": (7, 24), "yellow": (25, 45), "green": (46, 75), "cyan": (76, 104), "blue": (105, 135)}
SURE = .80      # a cube whose outline fits worse is partly hidden: move that arm away and look again


def find(rgb, name, clear=None):
    """Position and yaw of one coloured cube."""
    h = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(int)
    d = np.abs((h[..., 0] - HUE[name] + 90) % 180 - 90)
    m = (d < 7) & (h[..., 1] > 90) & (h[..., 2] > 130)
    if name in ("red", "orange"):
        m &= (h[..., 2] > 170) & (h[..., 1] > 110)
    m[:95] = False
    n, lab, st, cen = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    if n < 2:
        return None
    k = 1 + int(st[1:, 4].argmax())
    v, u = np.indices(m.shape)
    near = np.hypot(u - cen[k][0], v - cen[k][1]) < 30  # a finger may cut the cube in two
    lo, hi = RANGE[name]                                # shaded sides differ in hue: next to the cube take the whole range
    side = ((h[..., 0] - lo) % 180 <= hi - lo) & (h[..., 1] > (215 if name in ("red", "orange") else 55 if name == "cyan" else 90)) & (h[..., 2] > 60)
    m = (m | side) & near
    v, u = np.nonzero(m)
    p = cubes.kin.unproject(np.array([u.mean(), v.mean()]), TABLE + SIDE * .6)
    return cubes.fit(m, p[0], p[1], SIDE, SIDE, clear=clear)


class Policy(Picker):
    moved = None
    AVOID = True

    def decide(self, obs):
        if self.t and not (self.moved and not self.again):
            self.done = True
            return
        rgb = np.asarray(obs["vision"]["cam_head"]["color"]).astype(np.uint8)
        text = obs["instruction"].lower()
        names = sorted((n for n in HUE if n in text), key=text.index)
        clear = None
        if self.moved:
            self.again = True
            self.HOLD = (2, 6, 1, 4, 5)  # the extra look costs about 25 of the 400 steps
            v = np.zeros(cubes.SEEN.shape, bool)
            v[95:380, :320] = self.moved == "left"
            v[95:380, 320:] = self.moved == "right"
            clear = cubes.SEEN | v
        F = [find(rgb, n, clear) for n in names]
        self.log(event="see", order=names, cubes=F)
        bad = [i for i, f in enumerate(F) if f is None or f[3] < SURE]
        if bad and not self.moved:
            seen = [F[i][0] for i in bad if F[i]]
            self.moved, self.again = "left" if (seen[0] if seen else 0) < 0 else "right", False
            q = HOME.copy()
            q[0] = 1.5 if self.moved == "left" else -1.5
            self.joints(self.moved, q, 1., .18)  # cubes are low: no need to raise the hand first
            self.hold(self.moved, 1., 5)
            return
        if len(F) != 3 or any(f is None for f in F):
            self.done = True
            return
        c, yaw = np.array([f[:2] for f in F]), [f[2] for f in F]
        plan = self.best(c, yaw)
        if plan is None:
            self.log(event="no_plan")
            self.done = True
            return
        for step in plan[1]:
            self.carry(*step)
        other = "right" if self.arm == "left" else "left"
        if self.moved == other:  # the arm that was swung out of the way has to go home too
            together(self, lambda: self.home(self.arm), self.arm, lambda: self.home(other), other)
        else:
            self.home(self.arm)

    def best(self, c, yaw):
        """(cost, moves). First with the bottom cube where it is; if no arm reaches, or only beside the other hand, bring it to the middle first."""
        h, up = SIDE / 2, lambda lv: TABLE + max(lv, 1) * SIDE + self.TIP + self.CARRY
        best = None
        spots = [(None, c[0])] + [(1, np.array(s)) for s in itertools.product((-.09, 0., .09), (-.05, -.12, -.19))]
        spots[1:] = sorted(spots[1:], key=lambda s: np.linalg.norm(c[0] - s[1]) + .5 * np.linalg.norm(c[1] - s[1]) + .5 * np.linalg.norm(c[2] - s[1]))
        for moved, s in spots:
            if moved and best and best[0] < 2:
                break
            if moved and min(np.linalg.norm(c[j] - s) for j in (1, 2)) < .09:
                continue
            M, cost, arm = [], 0., None
            jobs = ([(0, 0, (1, 2))] if moved else []) + [(1, 1, (2,) if moved else (0, 2)), (2, 2, () if moved else (0,))]
            for k, lv, near in jobs:
                near = [(*c[j], h * 1.2) for j in near] + ([(*s, h * 1.3)] if moved and lv else [])
                g = self.grasp(c[k], yaw[k], TABLE, s, TABLE + lv * SIDE, SIDE, up(lv), near, arm)
                if g is None:
                    break
                arm, cost = g[1], cost + g[0]
                M.append((g, c[k], TABLE, s, TABLE + lv * SIDE, SIDE, up(lv)))
            if len(M) == len(jobs) and (best is None or cost < best[0]):
                best = (cost + bool(moved) * .3, M)
        return best
