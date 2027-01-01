"""Games with tiles: wait until the other side has made its move, find one's own tiles that match, lay them open, and draw a new one.

What the words mean is known (a kong is four of a kind: three of one's own and the one just played; whoever has it lays them open and draws one from the end of the stack, which joins the row at its end).
How many tiles there are, how large they are, where they stand and what is printed on them shows from the pictures.
"""
import itertools

import cv2
import numpy as np

from . import kin, tiles
from .base import ARMS, SEEDS, UP, grasp_R, grip, solve, together

TABLE = .765
Z = np.array([0, 0, 1.])
MELDS = {w: v for ws, v in (("kong gang quad", (3, True)), ("pung pong pon triplet", (2, False)))for w in ws.split()}        # how many of one's own go with the one played, and whether a new one is drawn


def light(rgb):
    return cv2.GaussianBlur(np.sqrt(cv2.resize(np.asarray(rgb, np.uint8), None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA).astype(np.float32)), (3, 3), 0)


def chains(arm, P, M, start, jump=2.6, free=()):
    """Many ways at once, each a list of poses to go through. P: ways x poses x 3. free: poses that are not reached in a straight line, so that the arm may come to them in any manner. Returns (joints: ways x poses x 6, possible, how far the joints travel)."""
    n, k = P.shape[:2]
    Q, ok, far, q = np.zeros((n, k, 6)), np.ones(n, bool), np.zeros(n), np.broadcast_to(start, (n, 6))
    for i in range(k):
        q1, o = solve(arm, P[:, i], M[:, i], [q, *SEEDS] if i == 0 or i in free else [q])
        d = np.abs(q1 - q).max(1)
        ok &= o & (d < (3.2 if i in free or free and i == 0 else jump))
        far += d
        Q[:, i] = q = q1
    return Q, ok, far


class Claimer:
    before = None

    def do_wait(self, a, T, acts):
        """Hands still, eyes open: until somebody has come, done something, and gone again."""
        self.before = self.picture().copy()
        self.before_see = self.see.copy()
        f0 = last = light(self.before)
        start, calm, most = None, 0, 0
        while self.t < 1000:
            yield
            f = light(self.picture())
            n, far = int((np.abs(f - last).max(2) > .9).sum()), int((np.abs(f - f0).max(2) > .9).sum())
            last, most = f, max(most, far)
            if n > 12:
                start, calm = start or self.t, 0
            else:
                calm += 1
            if start and calm >= 3 and far < .5 * most or calm >= (30 if start else 60):
                break
        self.log(event="waited", began=start, ended=self.t, changed=far, most=most)

    def do_claim(self, a, T, acts):
        T = yield from self.scene()
        rgb = self.first
        S = [t.mask for t in [*T, *self.pieces] if t.mask is not None]
        R = tiles.nearest_row(rgb, S) if S else None
        if R is None or self.before is None:
            self.log(event="cannot", do="claim", rows=int(R is not None))
            return
        row = R[0]
        body = tiles.cover(tiles.box_corners(row["at"].mean(0), np.arctan2(*row["u"][::-1]), (row["count"] * row["step"], row["thick"], row["tall"])))
        size = row["step"], row["tall"], row["thick"]
        new = tiles.newcomer(self.before, rgb, self.see & self.before_see, size, body)
        self.log(event="tiles", count=row["count"], size=size, first=row["at"][0], last=row["at"][-1], score=row["score"], new=new and (new[0], *new[1], new[2]))
        if new is None:
            self.log(event="cannot", do="claim")
            return
        k, draws = next((MELDS[w] for p in a.things for w in (p.noun, *p.words) if w in MELDS), (2, False))
        mine, fit, lead, _, _ = tiles.same_as(rgb, row, new[1], new[2], k)
        self.log(event="match", mine=mine, fit=fit, lead=lead)
        self.topple(row, mine)
        if draws:
            changed = tiles.cover(tiles.box_corners(new[1], new[2], (size[0], size[1], size[2])))
            near = cv2.dilate(changed.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            C = [t.mask for t in T if t.mask is not None and (t.mask & body).sum() < .3 * t.mask.sum() and not (t.mask & near).any() and t.mask.sum() > 250]
            C = [(s, m) for m in C for s in [tiles.stack_of(m, size, rgb)] if s and s["score"] > .6 and s["n"][2] > 1]
            C = [(s, tiles.standing_stack(m, row)) for s, m in C]
            self.log(event="stacks", found=[(*s["n"], *s["c"], s["yaw"], s["score"], o) for s, o in C])
            C = [v for v in C if v[0]["score"] > v[1] - .03 and min(np.linalg.norm(v[0]["c"] - kin.BASE[arm][:2]) for arm in ARMS) < .60]
            if C:
                self.draw_tile(max(C, key=lambda v: v[0]["score"])[0], row)
            else:
                self.log(event="cannot", do="draw")
        yield
        self.home()
        yield

    def topple(self, row, which):
        """Lay standing pieces on their backs: a push high up on the face, one after the other."""
        u, n, L, D = np.r_[row["u"], 0.], np.r_[row["n"], 0.], row["tall"], row["thick"]
        F = [np.r_[row["at"][i], TABLE] - n * D / 2 for i in which]
        mid = np.mean(F, 0)
        best = None
        q0 = self.last()[0]
        for arm, s, t in itertools.product(ARMS, (1, -1), np.deg2rad((0, 8, 16, 30))):
            side = u if arm == "left" else -u
            M = grasp_R(s * n, side, t)
            G = F if arm == "left" else F[::-1]
            P = [G[0] - n * .05 + Z * (.9 * L + .04)]
            for f in G:
                P += [f - n * .05 + Z * .92 * L, f + n * (D + .3 * L) + Z * .86 * L, f - n * .05 + Z * 1.15 * L]
            Q, ok, far = chains(arm, np.array(P)[None], np.repeat(M[None, None], len(P), 1), q0[arm])
            c = far[0] + 6 * t + .6 * ((mid[0] > 0) == (arm == "left"))
            if ok[0] and (best is None or c < best[0]):
                best = c, arm, M, P, Q[0]
        if best is None:
            self.log(event="no_plan", do="topple")
            return
        _, arm, M, P, Q = best
        self.log(event="topple", arm=arm, at=F)
        self.joints(arm, Q[0], 0.)
        for i in range(1, len(P), 3):
            self.line(arm, P[i], M, 0., .016)
            self.line(arm, P[i + 1], M, 0., .009)
            self.line(arm, P[i + 2], M, 0., .016)
        self.joints(arm, UP[arm], 1.)

    def draw_tile(self, s, row):
        """The nearest end piece of the upper layer: one hand lifts it, the other takes it in the air and stands it at the end of the row."""
        W, L, D = row["step"], row["tall"], row["thick"]
        u, n = np.r_[row["u"], 0.], np.r_[row["n"], 0.]
        a, b, k = s["n"]
        t, w = np.r_[np.cos(s["yaw"]), np.sin(s["yaw"]), 0.], np.r_[-np.sin(s["yaw"]), np.cos(s["yaw"]), 0.]
        ends = [np.r_[s["c"], TABLE + (k - .5) * D] + t * i * (a - 1) / 2 * L + w * j * (b - 1) / 2 * W for i in (-1, 1) for j in (-1, 1)]
        c = min(ends, key=lambda p: np.linalg.norm(p[:2] - [0, -.41]))
        if t @ np.r_[-s["c"], 0.] < 0:                                    # which end of it is up cannot be seen from behind: taken to be the one that points to the middle of the table
            t = -t
        Rs = np.stack([np.cross(t, -Z), t, -Z], 1)                        # columns: its width, its upper end, its face
        Re = np.stack([u, Z, -n], 1)
        goal = np.r_[row["at"][-1], TABLE + L / 2 + .004] + u * (W + .005)                 # a little apart, so that it does not push the others
        q0 = self.last()[0]
        go, gc = grip(L / 2 + .012), grip(D / 2 + .012)
        off = np.array([-.22 * W, 0, 0])                                  # not in the middle: the other hand needs room
        best = None
        mids = [np.array([x, y, TABLE + .185]) for x in (0, -.07, .07) for y in (-.20, -.14, -.26)]
        phis = np.arange(0, 2 * np.pi, np.pi / 12)
        turns = [kin.rot(2, f) @ Rs for f in phis]
        for one, two in (ARMS, ARMS[::-1]):
            if np.linalg.norm(c[:2] - kin.BASE[one][:2]) > .62:
                continue
            A, KA = [], []
            for (i, m), (j, R), sg, tilt in itertools.product(enumerate(mids), enumerate(turns), (1, -1), np.deg2rad((25, 15, 35))):
                H = np.stack([np.cos(tilt) * np.array([0, 0, 1.]) + np.sin(tilt) * np.array([1., 0, 0]), np.array([0, sg, 0.]), np.zeros(3)], 1)     # hand in the tile: comes from behind, leaning away from the side of the other hand
                H[:, 2] = np.cross(H[:, 0], H[:, 1])
                g, M0, M1 = c + Rs @ off, Rs @ H, R @ H
                A.append(([g + Z * .08, g, g + Z * .10, m + R @ off], [M0, M0, M0, M1]))
                KA.append((i, j, tilt))
            QA, okA, fA = chains(one, np.array([v[0] for v in A]), np.array([v[1] for v in A]), q0[one])
            B, KB = [], []
            for (i, m), (j, R), be, sg in itertools.product(enumerate(mids), enumerate(turns), np.deg2rad((58, 64, 70, 78)), (1, -1)):
                ap = -np.array([np.cos(be), np.sin(be), 0])
                H = np.stack([ap, np.array([0, 0, sg * 1.]), np.cross(ap, [0, 0, sg])], 1)
                h, e = R @ H, Re @ H
                x = goal + e[:, 0] * .009
                y = m + h[:, 0] * .009
                B.append(([y - h[:, 0] * .085, y, x + Z * .10, x, x - e[:, 0] * .07], [h, h, e, e, e]))
                KB.append((i, j, be))
            QB, okB, fB = chains(two, np.array([v[0] for v in B]), np.array([v[1] for v in B]), q0[two])
            a1, b1 = {}, {}
            for K, ok, f, out in ((KA, okA, fA, a1), (KB, okB, fB, b1)):
                for v in np.flatnonzero(ok):
                    key, cost = K[v][:2], f[v] + .3 * K[v][2]
                    if key not in out or cost < out[key][0]:
                        out[key] = cost, v
            for key in a1.keys() & b1.keys():
                cost = a1[key][0] + b1[key][0]
                if best is None or cost < best[0]:
                    best = cost, one, two, A[a1[key][1]], QA[a1[key][1]], B[b1[key][1]], QB[b1[key][1]], key
        if best is None:
            self.log(event="no_plan", do="draw", at=c)
            return False
        cost, one, two, (PA, MA), QA, (PB, MB), QB, key = best
        self.log(event="draw", cost=cost, arm=one, other=two, at=c, up=t, goal=goal, meet=mids[key[0]], turn=float(np.rad2deg(phis[key[1]])))

        def lift():
            self.joints(one, QA[0], go)
            self.line(one, PA[1], MA[1], go, .012)
            self.hold(one, go, 2)
            for f in np.linspace(go, 0, 6)[1:]:
                self.hold(one, float(f), 1)
            self.hold(one, 0., 4)
            self.line(one, PA[2], MA[2], 0., .010)
            self.joints(one, QA[3], 0.)
            self.hold(one, 0., 3)
        together(self, lift, one, lambda: self.joints(two, QB[0], gc), two)
        self.line(two, PB[1], MB[1], gc, .008)
        self.hold(two, gc, 3)
        for f in np.linspace(gc, 0, 6)[1:]:
            self.hold(two, float(f), 1)
        self.hold(two, 0., 4)
        self.hold(one, go, 5)
        self.line(one, PA[3] - MA[3][:, 0] * .08, MA[3], go, .012)

        def stand():
            self.hold(two, 0., 2)
            self.line(two, PB[1] + Z * .04, MB[1], 0., .012)
            self.joints(two, QB[2], 0., vmax=.09)
            self.hold(two, 0., 4)
            self.line(two, PB[3], MB[3], 0., .006)
            self.hold(two, 0., 3)
            self.hold(two, gc, 5)
            self.line(two, PB[4], MB[4], gc, .010)
            self.hold(two, 1., 3)
        together(self, stand, two, lambda: self.home(one), one)
        return True
