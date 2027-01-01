"""A box that was pushed or turned while it was filled: one hand takes one of its walls between the fingers and brings it back to where it stood at first."""
import itertools

import numpy as np

from . import crate
from .base import ARMS, ASIDE, TABLE, expm, grasp_R, grip, solve

TURN, AWAY = .30, .10                                                    # less than that does no harm
Z = np.array([0, 0, 1.])


def middle(p):
    return p[:2] + np.array([-np.sin(p[2]), np.cos(p[2])]) * p[4] / 2


def askew(p, first):
    """How far the box is turned (rad; its two ends look the same) and shifted from where it stood."""
    d = (first[2] - p[2] + np.pi / 2) % np.pi - np.pi / 2
    return float(d), middle(first) - middle(p)


class Righter:
    def set_right(self, p, more=True):
        """Queue the moves that bring the box p back, all the way or a part of it. False if it stands well enough or no hand can do it. more: something still has to go in, so its place counts as well."""
        first = getattr(self, "stood_", None)
        if first is None:
            self.stood_, self.righted = np.array(p, float), 0
            return False
        turn, shift = askew(p, first)
        if (abs(turn) < TURN and (not more or np.linalg.norm(shift) < AWAY)) or self.righted >= 4:
            return False
        c0, h = middle(p), p[5]
        B, _ = crate.corners(p)
        C = []
        for (i, j), s, deep in itertools.product(((0, 1), (3, 2)), np.arange(-.06, .061, .02), (.016, .026)):           # the two walls without a lid half
            d = (B[j] - B[i])[:2] / np.linalg.norm(B[j] - B[i])
            n = np.array([-d[1], d[0]])
            g = np.r_[(B[i] + B[j])[:2] / 2 + d * s, TABLE + h - deep]
            for sg, tilt in itertools.product((1, -1), np.deg2rad([-50, -35, -18, 0, 18, 35, 50])):
                C.append((g, grasp_R(sg * np.r_[n, 0], np.r_[d, 0] * (1 if tilt >= 0 else -1), abs(tilt)), 1.5 * abs(s) + .15 * abs(tilt) + 2 * (.026 - deep)))
        best = None
        for part in (1., .75, .5, .3):
            k = np.linspace(0, part, max(3, int(part * max(abs(turn) / .12, np.linalg.norm(shift) / .03)) + 2))
            S = [expm(Z * turn * a) for a in k]
            for arm in ARMS:
                ok, q, cost, qs = np.ones(len(C), bool), None, np.array([c[2] for c in C]), []
                way = [lambda c: (c[0] - c[1][:, 0] * .08, c[1]), lambda c: c[:2]] + [(lambda c, a=a, s=s: (np.r_[c0 + shift * a, 0] + s @ (c[0] - np.r_[c0, 0]), s @ c[1])) for a, s in zip(k[1:], S[1:])]
                way.append(lambda c, f=way[-1]: (f(c)[0] - f(c)[1][:, 0] * .09, f(c)[1]))
                for m, f in enumerate(way):
                    at = np.nonzero(ok)[0]
                    if not len(at):
                        break
                    X = [f(C[a]) for a in at]
                    z, good = np.zeros((len(C), 6)), np.zeros(len(C), bool)
                    z[at], good[at] = solve(arm, np.array([x[0] for x in X]), np.array([x[1] for x in X]), *([] if q is None else [[q[at]]]))
                    if q is not None:
                        good &= np.abs(z - q).max(1) < 1.
                    ok &= good
                    q = z
                    qs.append(z)
                if not ok.any():
                    continue
                at = np.nonzero(ok)[0]
                at = at[np.argsort(cost[at])][:16]
                wall, pick = self.wall, None
                for a in at:                                                # not with the arm in the lid, on all the way
                    w = wall[np.linalg.norm(wall[:, :2] - C[a][0][:2], axis=1) > .045]
                    bad = 0.
                    for m in range(len(qs)):
                        n = min(max(m - 1, 0), len(k) - 1)
                        self.wall = np.r_[c0 + shift * k[n], 0] + (w - np.r_[c0, 0]) @ S[n].T
                        bad = max(bad, float(self.knocks(arm, [qs[m][a]])[0]))
                        if bad > .006:
                            break
                    if bad <= .006 and (pick is None or cost[a] + 30 * bad < pick[0]):
                        pick = cost[a] + 30 * bad, a
                self.wall = wall
                if pick is None:
                    continue
                cost[pick[1]], a = pick
                if best is None or cost[a] < best[0]:
                    best = float(cost[a]), arm, C[a], [f(C[a]) for f in way], qs[0][a], part
            if best is not None and best[0] < .6:
                break
        if best is None:
            self.log(event="no_way_to_right", turn=turn, shift=shift)
            return False
        cost, arm, c, way, q0, part = best
        self.righted += 1
        self.log(event="set_right", arm=arm, turn=turn, shift=shift, part=part, cost=cost, at=c[0])
        o, op = "right" if arm == "left" else "left", grip(.020)
        if np.abs(self.last()[0][o] - ASIDE[o]).max() > .05:
            self.skirt(o, ASIDE[o], 1.)
        self.skirt(arm, q0, op)
        self.line(arm, *way[1], op, .010)
        self.hold(arm, op, 2)
        for f in np.linspace(op, 0., 5)[1:]:
            self.hold(arm, float(f), 1)
        self.hold(arm, 0., 4)
        for w in way[2:-1]:
            self.line(arm, *w, 0., .008)
        self.hold(arm, 0., 4)
        self.hold(arm, op, 4)
        self.line(arm, *way[-1], op, .012)
        self.skirt(arm, ASIDE[arm], 1.)
        self.arm = arm
        return True
