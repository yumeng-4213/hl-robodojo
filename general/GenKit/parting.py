"""Drawing the pan away from what touches it: small things that lean on its outside, or the brush that lies against or under it.

Between such a thing and the wall there is no room for a finger. Held by its handle the pan slides some centimetres away from it, and the thing lies free.
"""
import itertools
import time

import numpy as np

from . import kin
from .base import ARMS, TABLE, many_chains, solve
from .gather import Gatherer

Z = np.array([0., 0., 1.])


def nearest(A, B):
    """The distance of each of A from the closest one of B."""
    return np.linalg.norm(np.reshape(A, (-1, 1, 2)).astype(float) - np.asarray(B, float)[None], axis=2).min(1)


class Parter(Gatherer):
    def draw_off(self, q, side, free, others=(), tool=None, back=False):
        """Move the pan so that all of `free` (places on the table) lie clear of it; `others` are not to be pushed along. True if a way was found.

        back: backwards, to see what is under its front."""
        keep = min(ARMS, key=lambda k: np.linalg.norm(q["grip"] - kin.BASE[k][:2]))
        P = q["where"][::max(1, len(q["where"]) // 400)]
        free = np.reshape(free, (-1, 2)).astype(float)
        O = np.reshape([*free, *(np.asarray(x, float)[:2] for x in others)], (-1, 2))
        B = self.outline(tool) if tool is not None else np.zeros((0, 2))
        d0, b0 = nearest(O, P), nearest(B, P) if len(B) else None
        mid = q["mouth"] - self.pan_was["round"] * q["out"]
        ways = []
        for w, far in itertools.product(np.deg2rad(np.arange(0, 360, 30)), (.05, .08, .11)):
            D = far * np.array([np.cos(w), np.sin(w)])
            ok = not back or far > .06 and D @ q["out"] < -.8 * far
            for u in (.25, .5, .75, 1.):                      # nothing is pushed along on the way
                ok = ok and (nearest(O, P + u * D) > np.minimum(d0, .022) - .004).all()
                ok = ok and (b0 is None or (nearest(B, P + u * D) > np.minimum(b0, .012) - .004).all())
            if not ok or (nearest(free, P + D) < .040).any() or b0 is not None and min(b0) < .015 and nearest(B, P + D).min() < .020:
                continue
            m = mid + D
            if abs(m[0]) > .36 or not -.17 < m[1] < .25:
                continue
            lose = max(0., -(D @ q["out"]) / far)             # (backwards what lies in it may be left behind)
            past = 0.
            if tool is not None:                              # not past the brush: that stays on the side of the hand that sweeps
                was = self.brush_off(tool, q, side)
                now = was - side * D[0]
                if now < min(was, .08):
                    continue
                past = 2. * max(0., .20 - now)
            ways.append((far + .04 * lose + .25 * max(0., side * m[0] + .02) + past, D))
        began = time.time()
        for _, D in sorted(ways, key=lambda v: v[0])[:8]:
            if time.time() - began > 40:
                break
            hold = self.hold_for(keep, q, D, O, B)
            if hold is None:
                continue
            g, M = hold
            self.log(event="pan_drawn_off", by=D, free=free)
            if any(np.abs(self.last()[0][x]).max() > .05 for x in ARMS):
                self.home()
            self.over(keep, solve(keep, [g - M[:, 0] * .08], [M])[0][0], 1.)
            self.line(keep, g, M, 1., .015)
            self.hold(keep, 0., 6)
            self.line(keep, g + [*D, 0], M, 0., .010)
            self.hold(keep, 0., 3)
            self.hold(keep, 1., 6)
            self.line(keep, g + [*D, 0] - M[:, 0] * .08, M, 1., .015)
            self.home(keep)
            return True
        self.log(event="pan_stays", free=free, ways=len(ways))
        return False

    def hold_for(self, keep, q, D, O, B):
        """(fingertips, hand) for the handle that reach both ends of the way D and have room for the fingers."""
        H = []
        for n, at in enumerate(q["grips"]):
            for tilt, f, back, turn in itertools.product(np.deg2rad((0, 15, 30, 45, 60)), (1, -1), (1, -1), np.deg2rad((0, 10, -10, 20, -20))):
                d = kin.rot(2, turn)[:2, :2] @ q["along"]
                o = f * np.array([-d[1], d[0], 0.])
                tips = at + np.outer((-.045, .045), o[:2])
                tight = min(nearest(tips, O).min() if len(O) else 1., nearest(tips, B).min() + .008 if len(B) else 1.) < .022
                ap = -np.cos(tilt) * Z + np.sin(tilt) * back * np.r_[d, 0]
                M, g = np.stack([ap, o, np.cross(ap, o)], 1), np.r_[at, TABLE + q["z"]]
                H.append((tilt + 4. * abs(turn) + .3 * n + 3. * tight, g, M, [(g - ap * .08, M), (g, M), (g + [*D, 0], M)]))
        H = [(c[2] + v, g, M) for (v, g, M, _), c in zip(H, many_chains(keep, [h[3] for h in H])) if c[0]]
        best = min(H, key=lambda h: h[0], default=None)
        return None if best is None else best[1:]

    @staticmethod
    def outline(t):
        from .broom import ground
        P = ground(t, .004)
        return P[::max(1, len(P) // 200)]
