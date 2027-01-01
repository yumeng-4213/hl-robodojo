"""stack_blocks_random: stack a white, an orange and a red cube in any order, on a cluttered table under coloured light.

The light colour is read from the robot's own white hands. Then both arms swing out of the picture, the cubes are found,
and the order, arms and grips are chosen together, keeping the fingers off the clutter.
"""
import itertools

import cv2
import numpy as np

from .. import clutter, kin
from ..base import ARMS, ASIDE, HOME, TABLE, UP, grip, together
from ..pick import FINGER, Picker

CLEAR = np.zeros((480, 640), bool)
CLEAR[95:380] = True      # rows without any part of the robot when both arms are aside


class Policy(Picker):
    HANDS, CARRY, BACK = 0., .07, .08
    stage = 0
    AVOID = True

    def home(self, *arms, g=1.):
        self.aside(*arms, g=g)

    def finish(self):
        f = {a: (lambda a=a: (self.joints(a, UP[a], 1.), self.joints(a, HOME, 1.), self.hold(a, 1., 4))) for a in ARMS}
        together(self, f["left"], "left", f["right"], "right")

    def decide(self, obs):
        rgb = np.asarray(obs["vision"]["cam_head"]["color"]).astype(np.uint8)
        self.stage += 1
        if self.stage == 1:
            self.light = clutter.light_of(rgb)
            self.aside()
        elif self.stage == 2:
            c, q, side = clutter.find_blocks(rgb, self.light, CLEAR)
            self.log(event="see", cubes=c, quality=q, side=side, light=self.light)
            if (q > 0).all():
                self.obst = self.blocked(rgb, c, side)
                plan = self.best(c, side)
                if plan is None:
                    self.log(event="no_plan")
                else:
                    self.log(event="plan", cost=plan[0], moves=len(plan[1]))
                    for m in plan[1]:
                        self.carry(*m)
                    self.HELD = side
            self.finish()
        else:
            self.done = True

    def blocked(self, rgb, c, side):
        m = clutter.obstacles(rgb, self.light).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        for x, y in c:
            f = np.zeros_like(m)
            cv2.fillConvexPoly(f, np.int32(clutter.outline(x, y, side, side).round()), 1)
            m[cv2.dilate(f, np.ones((7, 7), np.uint8)) > 0] = 0
        return m

    def cost_of(self, P):
        """Share of clutter where the fingers would stand; P: N x 2."""
        out = 0.
        for p in np.atleast_2d(P):
            u, v = kin.project(np.r_[p, TABLE]).round().astype(int)
            w = self.obst[max(0, v - 4):v + 5, max(0, u - 4):u + 5]
            out += w.mean() if w.size else 1.
        return 1.2 * out

    def best(self, c, side):
        """(cost, moves): any order of the three cubes; the bottom one stays, or is first brought to a free place both arms reach."""
        h, up = side / 2, lambda lv: TABLE + max(lv, 1) * side + self.TIP + self.CARRY
        best, memo = None, {}

        def grasp(k, s, lv, near, arm):
            key = (k, tuple(np.round(s, 3)), lv, len(near), arm)
            if key not in memo:
                memo[key] = self.grasp(c[k], 0., TABLE, s, TABLE + lv * side, side, up(lv), near, arm, cost_of=self.cost_of)
            return memo[key]
        free = [np.array(s) for s in itertools.product((0., -.08, .08), (-.08, -.14, -.02, -.2))]
        free = [s for s in free if self.cost_of([s + d for d in ((0, 0), (.03, 0), (-.03, 0), (0, .03), (0, -.03))]) < .5]
        for moved in (False, True):
            if moved and best and best[0] < 2.:
                break
            for order in itertools.permutations(range(3)):
                for s in (free[:4] if moved else [c[order[0]]]):
                    if moved and min(np.linalg.norm(c[j] - s) for j in order[1:]) < .09:
                        continue
                    M, cost, arm = [], .4 * moved, None
                    jobs = ([(order[0], 0, order[1:])] if moved else []) + [(order[1], 1, order[2:] if moved else (order[0], order[2])), (order[2], 2, () if moved else (order[0],))]
                    for k, lv, near in jobs:
                        near = [(*c[j], h * 1.2) for j in near] + ([(*s, h * 1.3)] if moved and lv else [])
                        g = grasp(k, s, lv, near, arm)
                        if g is None:
                            break
                        arm, cost = g[1], cost + g[0]
                        M.append((g, c[k], TABLE, s, TABLE + lv * side, side, up(lv)))
                    if len(M) == len(jobs) and (best is None or cost < best[0]):
                        best = (cost, M)
        return best
