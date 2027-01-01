"""Things with a handle onto a post with arms: read the arms in space, find the handle's opening, lead it over an arm from the arm's free end, let go."""
import itertools
from dataclasses import replace

import cv2
import numpy as np

from . import kin, rack, shape
from .base import ARMS, SEEDS, UP, expm, park, solve, together
from .hands import grip

TABLE = .765
Z = np.array([0, 0, 1.])
ARM_R, POST_R = .007, .014


def gap(P, a, b):
    """Distance of the points P (..., 3) from the segment a-b."""
    d = b - a
    t = np.clip((P - a) @ d / max(d @ d, 1e-12), 0, 1)
    return np.linalg.norm(P - a - t[..., None] * d, axis=-1)


class Hanger:
    def tree(self, t):
        """The goal as a post with arms: dict(xy, top, arms=[(root, end)]) or None."""
        if t.mask is None:
            return None
        try:
            R = rack.read(self.first, t.mask, self.see)
            S = rack.solve(R) if R is not None and len(R["arms"]) >= 2 else None
        except (ValueError, IndexError, np.linalg.LinAlgError):
            return None
        E = None
        if R is not None and len(R["arms"]) > 2:                   # no arm to hang things on is as low as that: what lies behind, or a handle
            high = [a for a in R["arms"] if a[0] >= .06]
            if 2 < len(high) < len(R["arms"]):
                R["arms"] = high
                S = rack.solve(R)
        if S is not None:
            try:
                E = rack.even(R, S)
            except (ValueError, IndexError, np.linalg.LinAlgError):
                E = None
        if E is None and (S is None or len(S["arms"]) < 2 or S["cost"] > 6 * len(S["arms"])):
            self.log(event="no_tree", found=0 if R is None else len(R["arms"]), cost=None if S is None else S["cost"])
            return None
        if E is not None:
            self.log(event="regular", was=[S["slope"], S["long"], *R["xy"]], n=E["n"], cost=E["cost"])
            S, R["xy"] = E, E["xy"]
        A = rack.more(R, S)
        if min(z for z, _ in A) < .06:                       # nothing could hang down there: it is something else that is long and thin
            self.log(event="no_tree", found=len(A), low=min(z for z, _ in A))
            return None
        out = []
        for z, az in A:
            root = np.r_[R["xy"], TABLE + z]
            out.append((root, root + S["long"] * np.r_[np.cos(S["slope"]) * np.cos(az), np.cos(S["slope"]) * np.sin(az), np.sin(S["slope"])]))
        self.log(event="tree", xy=R["xy"], foot=R["foot"], cost=S["cost"], long=S["long"], slope=np.rad2deg(S["slope"]), arms=[(z, np.rad2deg(a)) for z, a in A])
        # an arm that points at the eye, or away from it, looks like a piece of the post: there may be one between the others
        to_eye, tiers, hidden = np.array([0, -.41]) - R["xy"], sorted({round(z, 2) for z, _ in A}), []
        a = np.arctan2(*(out[0][1] - out[0][0])[:2][::-1]) + np.pi / 2
        u = np.array([np.cos(a), np.sin(a)]) * (1 if np.cos(a) * to_eye[0] + np.sin(a) * to_eye[1] > 0 else -1)
        for z0, z1 in zip(tiers, tiers[1:]):
            if z1 - z0 > .10 and not any(z0 + .03 < z < z1 - .03 for z, _ in A):
                for e in (1, -1):
                    root = np.r_[R["xy"], TABLE + (z0 + z1) / 2]
                    hidden.append((root, root + S["long"] * np.r_[np.cos(S["slope"]) * u * e, np.sin(S["slope"])]))
        return dict(foot=float(R["foot"]), xy=R["xy"], top=max(z for z, _ in A) + .04, arms=out, hidden=hidden)

    # ---------- getting past things ----------
    def solids(self, tree):
        return [(np.r_[tree["xy"], TABLE], np.r_[tree["xy"], TABLE + tree["top"]], POST_R)] + [(a, b, ARM_R) for a, b in [*tree["arms"], *tree["hidden"]]]

    def clear_of(self, arm, Q, g=1., held=None):
        """Least distance between the arm, with what it holds (middle seen from the fingertips in the hand's axes, radius), and everything in self.block_ over the joint positions Q."""
        X, w, tip, R = kin.chains(arm, Q)
        half = max(.0, .054 * g - .01) + .006
        F = [(tip - R[:, :, 0] * bk + R[:, :, 1] * e * half)[:, None] for bk in (0., .025, .05) for e in (1, -1)]
        X, w = np.concatenate([X, *F], 1), np.r_[w, np.full(6, .010)]
        if held is not None:
            X, w = np.concatenate([X, (tip + R @ held[0])[:, None]], 1), np.r_[w, held[1]]
        d = np.full(len(X), 9.)
        for a, b, r in self.block_:
            d = np.minimum(d, (gap(X, a, b) - w - r).min(1))
        return np.minimum(d, (X[..., 2] - w - TABLE).min(1) + .006)

    def route(self, arm, q1, g, held=None, vmax=.17):
        """A joint move to q1 that keeps clear of what stands about; round it or over it if the straight way does not."""
        q0, g0 = self.last()[0][arm], self.last()[1][arm]

        def worst(P):
            U = np.concatenate([a + (b - a) * np.linspace(0, 1, max(2, int(np.abs(b - a).max() / .06) + 1))[:, None] for a, b in zip(P, P[1:])])
            d = self.clear_of(arm, U, max(g0, g), held)
            return float((d - np.minimum(0, np.minimum(d[0], d[-1]))).min())
        direct = worst([q0, q1])
        best = (direct, [q1])
        if direct < .008:
            (p0, M0, *_), (p1, M1, *_) = kin.fk(arm, q0), kin.fk(arm, q1)
            side, V = np.sign(kin.BASE[arm][0]), []
            spots = [(p, M) for u in (.08, .16, .24, .32) for p, M in ((p0 + [0, 0, u], M0), (p1 + [0, 0, u], M1))]
            spots += [(np.array([x, y, TABLE + z]), M) for x in (side * .30, side * .18, side * .05) for y in (-.30, -.20) for z in (.16, .28, .40) for M in (M0, M1)]
            q, ok = solve(arm, [p for p, _ in spots], [M for _, M in spots], [q0, q1, *SEEDS])
            V = [v for v, o in zip(q, ok) if o] + [UP[arm]]
            C = [[v, q1] for v in V] + [[UP[arm], v, q1] for v in V] + [[v, UP[arm], q1] for v in V]
            length = lambda P: sum(np.abs(b - a).max() for a, b in zip([q0, *P], P))
            for P in sorted(C, key=length):
                d = worst([q0, *P])
                if d > best[0]:
                    best = (d, P)
                if d > .012:
                    break
            V2 = V[:: max(1, len(V) // 14)]
            if best[0] < .004:
                for P in sorted(([a, b, q1] for a in V2 for b in V2 if a is not b), key=length):
                    d = worst([q0, *P])
                    if d > best[0]:
                        best = (d, P)
                    if d > .010:
                        break
            self.log(event="round", arm=arm, straight=direct, now=best[0], by=len(best[1]) - 1)
        for q in best[1]:
            self.joints(arm, q, g, vmax)

    def homeward(self, *arms):
        for a in arms or ARMS:
            if np.abs(self.last()[0][a]).max() > .05:
                self.route(a, np.zeros(6), 1.)

    def without_tree(self, v):
        """A close-up in which the tree itself, whose place is known, counts as not seen: its foot behind a thing looks like a handle."""
        tr = getattr(self, "tree_", None)
        if tr is None:
            return v
        w, out = np.linspace(0, 2 * np.pi, 40, endpoint=False), np.zeros(v.fg.shape, np.uint8)
        ring = lambda q: np.c_[np.cos(w), np.sin(w)] * q + tr["xy"]
        foot = tr["foot"] + .008
        P = np.r_[np.c_[ring(foot), np.full(40, TABLE)], np.c_[ring(foot), np.full(40, TABLE + .016)]]
        if v.cam.depth(P).min() > .03:
            cv2.fillConvexPoly(out, cv2.convexHull(np.float32(v.cam.project(P))).round().astype(np.int32), 1)
        for a, b, q in self.solids(tr):
            X = a + (b - a) * np.linspace(0, 1, 30)[:, None]
            d = v.cam.depth(X)
            X, d = X[d > .05], d[d > .05]
            if len(X) < 2:
                continue
            u = v.cam.project(X)
            e = np.cross(b - a, X[0] - v.cam.pos)
            size = np.linalg.norm(v.cam.project((X[:1] + e / max(np.linalg.norm(e), 1e-9) * (q + .003))) - u[:1]) * d[0]
            for p, n, k in zip(u, u[1:], size / d):
                if np.abs(p).max() < 3000 and np.abs(n).max() < 3000:
                    cv2.line(out, tuple(int(x) for x in p), tuple(int(x) for x in n), 1, max(1, int(round(2 * k))))
        return shape.View(v.cam, v.fg, v.see & (out == 0))

    def handled(self, t, like=None):
        """An upright round thing with a handle: dict(xy, r, h, way to the handle, reach of its end) or None."""
        if not hasattr(t, "near_") or t.mask is None:
            return None
        near = self.without_tree(t.near_)
        V = [shape.View(kin.HEAD, t.mask, self.see), near]
        b = shape.barrel(V, self.stand(t))
        if b is None or b[0] < .82:
            self.log(event="no_body", at=self.stand(t), fit=None if b is None else b[:2])
            return None
        h = shape.handle(near, b)
        stout = lambda h, b: self.LOOP[0] < h[1] - max(b[3], b[4]) < self.LOOP[1]
        ok = h is not None and h[2] < .045 and h[3] > .004 and stout(h, b)
        if ok:                                                # once more, now that it is known where the handle is
            b1, h1 = shape.bare(V, self.stand(t), b, h, like=like, trust=5.)
            if h1[2] < .045 and h1[3] > .004 and stout(h1, b1):
                b, h = b1, h1
        self.log(event="handle", xy=b[2], radii=b[3:5], height=b[5], way=None if h is None else np.rad2deg(h[0]), end=None if h is None else h[1], wide=None if h is None else h[2], much=None if h is None else h[3], ok=ok)
        if not ok:
            return None
        return dict(xy=b[2], r=max(b[3], b[4]), foot=b[3], rim=b[4], h=b[5], way=h[0], end=h[1], thing=t)

    LOOP = .012, .050              # a handle that something goes through stands out from the body by this much; less is a shadow or a gleam, more is something else behind it
    SWING = .54                    # a thing held by its rim with a leaning hand swings after the hand by this share of the lean

    def holds_of(self, m):
        """Ways to hold it, for a thing at the origin with its handle along +x: (cost, fingertips, hand, half opening, how far to back out, the hand when the thing is to be upright again)."""
        out, r, h = [], m["r"], m["h"]
        if 2 * r < .078:                                                   # around the body
            for a, tilt, s in itertools.product(np.deg2rad((60, 75, 90, 105, 120)), np.deg2rad((0, 15, 30, 45, 60, 75)), (1, -1)):
                o = np.r_[np.cos(a), np.sin(a), 0.]
                lean = s * np.r_[-o[1], o[0], 0.]
                ap = -np.cos(tilt) * Z + np.sin(tilt) * lean
                tip = max(.55 * h, .034 + .012 * np.sin(tilt)) if tilt < 1 else max(.6 * h, .045)
                p = np.r_[0, 0, min(tip, h - .012)] + ap * .006 * np.sin(tilt)
                for f in (1, -1):
                    M = np.stack([ap, f * o, np.cross(ap, f * o)], 1)
                    out.append((.5 * tilt + .8 * (tilt > 1.2) + .3 * abs(a - np.pi / 2) + self.wide_grip(r), p, M, r, h - tip + .04 if tilt < .6 else r + .05, M))
        else:
            out += self.lower_down(m)
        wall = float(np.clip(np.arctan2(m["rim"] - m["foot"], h), 0., .5))
        for d, tilt, side, f in itertools.product(np.deg2rad(np.arange(50, 311, 20)), np.deg2rad((0, 20, 40, 55)), (1, -1), (1, -1)):         # by the rim: the pads lie along the wall, or closing them turns it; the hand may lean sideways
            deep = min(.032, .5 * h)
            if tilt > .1:                                                      # the finger inside comes in aslant: it must not run into the wall across from where it enters
                chord = np.sqrt(max((m["rim"] - .004) ** 2 - max(m["rim"] - .018, 0.) ** 2, 0.))
                deep = min(deep, (chord - .010) / np.tan(tilt))
                if deep < .020:
                    continue
            u = -np.r_[np.cos(d), np.sin(d), 0.]
            o = np.cos(.6 * wall) * u + np.sin(.6 * wall) * Z
            down = -np.cos(.6 * wall) * Z + np.sin(.6 * wall) * u
            ap = np.cos(tilt) * down + side * np.sin(tilt) * np.r_[-u[1], u[0], 0.]
            M = np.stack([ap, f * o, np.cross(ap, f * o)], 1)
            # it tips over in such a grip (the nearer to the handle, the less that moves the opening) and seldom gets where it should: only if nothing else will do
            out.append((2.6 + .5 * tilt + .25 * (np.pi - abs(d - np.pi)), np.r_[-(m["rim"] - .004) * u[:2], h - deep], M, .014, .07, expm(-self.SWING * side * tilt * u) @ M))
        return out

    AIM = -.006, .002              # held round its body a thing is led over the arm a little low: the arm only meets the upper edge of the opening, where it will hang anyway; too high it meets the handle's foot. Held by its edge it swings when it is touched there
    REACH = .0405                  # half the breadth that still goes between the open fingers

    @staticmethod
    def wide_grip(half):
        """The nearer to the full opening of the hand, the more often the fingers push a thing over, and the sooner it turns between them."""
        return 120 * max(0., half - .035) + 500 * max(0., half - .0380)

    def lower_down(self, m):
        """Too wide at the rim, but narrower towards the foot: around the body from the side, the fingers aslant so that they pass below the widest part."""
        out, h = [], m["h"]
        back, b = np.meshgrid(np.linspace(0, .075, 26), (-.008, 0., .008))
        for a, tilt, s, z, ahead in itertools.product(np.deg2rad((60, 75, 90, 105, 120)), np.deg2rad((15, 30, 45, 60)), (1, -1), (.024, .030, .036, .042), (.006, .012)):
            o = np.r_[np.cos(a), np.sin(a), 0.]
            lean = s * np.r_[-o[1], o[0], 0.]
            ap = -np.cos(tilt) * Z + np.sin(tilt) * lean
            p = np.r_[0, 0, z] + ap * ahead
            if p[2] < .014 + .008 * np.sin(tilt):
                continue
            cr = np.cross(ap, o)
            X = p - ap * back[..., None] + cr * b[..., None]
            x, y = X @ lean, X[..., 2]
            r = np.where((y > 0) & (y < h), m["foot"] + (m["rim"] - m["foot"]) * np.clip(y / h, 0, 1) ** .7, 0.)        # walls bulge rather than run straight
            need = float(np.sqrt(np.clip(r ** 2 - x ** 2, 0, None)).max())                # flat fingers touch where it is broadest between them
            if not .012 < need < self.REACH:
                continue
            for f in (1, -1):
                M = np.stack([ap, f * o, np.cross(ap, f * o)], 1)
                out.append((.3 + .5 * tilt + .3 * abs(a - np.pi / 2) + self.wide_grip(need), p, M, need, h - z + .05 if tilt < .6 else m["r"] + .05, M))
        return out

    def plan_hang(self, m, tree, used, hung, only=None):
        """{arm of the tree: the best way to bring m onto it}, for those that are still free."""
        missed = [v for v in getattr(self, "missed_", ()) if self.looks_same(v[0], m["thing"])]                      # grips that came up empty on this one
        H = [(c + .8 * sum(np.linalg.norm(p - q) < .015 and M[:, 0] @ N[:, 0] > .94 for _, q, N in missed), p, M, *o) for c, p, M, *o in self.holds_of(m)]
        rh, zh = m["r"] + .30 * (m["end"] - m["r"]), .58 * m["h"]            # the opening is between the body and the handle, which is itself about a finger's breadth thick; carried things hang a few millimetres low
        all_, why = {}, {}
        self.why_ = why
        solid = self.solids(tree)
        near = [n for n in self.others_ if n[2] is not m["thing"] and np.linalg.norm(n[0] - m["xy"]) > .02]
        low_ = min(a[2] for a, b in tree["arms"])
        w = np.linspace(0, 2 * np.pi, 12, endpoint=False)
        body = np.concatenate([np.c_[np.cos(w) * m["r"], np.sin(w) * m["r"], np.full(12, z)] for z in (.01, .5 * m["h"], m["h"])])
        for k, (a, b) in enumerate(tree["arms"]):
            if k in used or only is not None and k not in only:
                continue
            best = None
            L = np.linalg.norm(b - a)
            d = (b - a) / L
            az = np.arctan2(d[1], d[0])
            s_in = float(np.clip(m["r"] + .018, .045, L - .028))
            C = []
            for sg, dev, up_ in itertools.product((1, -1), np.deg2rad((0, 12, -12)), np.deg2rad((0, 90, 70))):         # up_: turned on its side so that the handle points up, the way it will hang; the hand then comes in level
                phi = az + sg * np.pi / 2 + dev
                R1 = kin.rot(2, phi) @ kin.rot(1, -up_)
                sag = .010 if up_ else 0.                            # held at one end and level it hangs about a centimetre low
                hole = R1 @ np.r_[rh - sag, 0, zh]
                H_ = H if up_ == 0 else [(c + (-.6 if half == .014 else .7) + .3 * (np.pi / 2 - up_), p, M, half, back, M) for c, p, M, half, back, N in H
                                         if M[2, 0] < -.85 and (half != .014 or p[0] < -.85 * np.linalg.norm(p[:2]))]          # held across from the handle nothing turns it in the fingers
                if not H_:
                    continue
                low1 = -.018 if up_ == 0 else -min(.022, max(.012, m["end"] - .008 - rh + sag))
                far_round = abs((phi - m["way"] + np.pi) % (2 * np.pi) - np.pi)                     # carried half around it swings out of the fingers; the other way round it always takes less
                at = lambda s, dz=0.: a + d * s - hole + np.r_[0, 0, dz]             # where its foot is with the opening around the arm at s
                P = [at(L + .10), at(L + .025), at(s_in), at(s_in, low1)]
                turned = body @ R1.T if up_ else body
                mid_ = R1 @ [0, 0, m["h"] / 2]
                # does the thing itself get past everything?
                own = min(float((gap(q + turned, x, y) - r).min()) + (.008 if n_ == k + 1 else 0.) for q in (P[1], P[2], P[3]) for n_, (x, y, r) in enumerate(solid))          # the arm it hangs on goes right past its body, and most bodies are narrower there than at their widest
                own = min([own] + [np.linalg.norm(q + mid_ - c) - m["r"] - c_r for q in P[1:] for c, c_r in hung])
                if own < .001:
                    continue
                for c, p, M, half, back, N in H_:
                    T0, T1, aim = kin.rot(2, m["way"]), R1, np.r_[0, 0, self.AIM[half < .02]]
                    C.append((c + 6 * max(0, .012 - own) / .012 * .1 + .2 * abs(dev) + 2. * max(0., far_round - 1.8) + .3 * (a[2] > low_ + .08), [*(q + aim for q in P[:3]), P[3]], T0 @ p, T1 @ p, T0 @ M, T1 @ N, half, back, phi, (R1, sag, a + d * s_in + aim)))
            if not C:
                why[k] = 'body'
                continue
            for arm in ARMS:
                base, rest_ = kin.BASE[arm][:2], park("right" if arm == "left" else "left")[:2]
                if np.linalg.norm(m["xy"] - base) > .74:
                    continue
                D = C
                p0 = np.array([np.r_[m["xy"], TABLE] + c[2] for c in D])
                M0, M1 = np.array([c[4] for c in D]), np.array([c[5] for c in D])
                if near:                                                 # the open hand beside the others
                    ok0 = np.array([min(np.linalg.norm(p0[i][:2] - M0[i][:2, 0] * .02 - n[0]) - n[1] for n in near) > .03 for i in range(len(D))])
                else:
                    ok0 = np.ones(len(D), bool)
                qa, ok = solve(arm, p0, M0)
                why[k, arm] = [len(D), int(ok.sum()), int((ok & ok0).sum())]
                ok &= ok0
                if not ok.any():
                    continue
                i = np.flatnonzero(ok)
                D, p0, M0, M1, qa = [D[j] for j in i], p0[i], M0[i], M1[i], qa[i]
                up = .10
                ql, o1 = solve(arm, p0 + [0, 0, up], M0, [qa])
                Q, good = [], o1.copy()
                prev = ql
                six = 2 * np.pi * np.eye(6)[5]
                for j in range(4):
                    q, o = solve(arm, np.array([c[1][j] + c[3] for c in D]), M1, [prev] if j else [prev, *SEEDS, prev + six / 2, prev - six / 2])
                    why[k, arm] += [(int(o.sum()), int((good & o).sum()))]
                    good &= o & (np.abs(q - prev).max(1) < (2.6 if j == 0 else 1.2))
                    Q.append(q)
                    prev = q
                qo, o = solve(arm, np.array([c[1][3] + c[3] - c[5][:, 0] * c[7] for c in D]), M1, [Q[3]])               # out again
                good &= o
                j = np.flatnonzero(good)
                why[k, arm] += [int(o1.sum()), len(j)]
                if len(j) == 0:
                    continue
                room = np.full(len(D), 9.)
                for n_, q in enumerate([Q[0], (Q[0] + Q[1]) / 2, Q[1], (Q[1] + Q[2]) / 2, Q[2], Q[3], (Q[3] + qo) / 2, qo]):
                    X, wd, tip, R = kin.chains(arm, q[j])
                    half = np.array([D[i_][6] for i_ in j]) + (.014 if n_ > 5 else .008)
                    F = np.concatenate([(tip - R[:, :, 0] * bk + R[:, :, 1] * (e * half)[:, None])[:, None] for bk in (0., .02, .04) for e in (1, -1)], 1)
                    X = np.concatenate([X[:, [i_ for i_ in range(X.shape[1]) if i_ not in (7, 8)]], F], 1)
                    wd = np.r_[np.delete(wd, (7, 8)), np.full(6, .009)]
                    for x, y, r in solid:
                        room[j] = np.minimum(room[j], (gap(X, x, y) - wd - r).min(1))
                    for c, r in hung:
                        room[j] = np.minimum(room[j], (np.linalg.norm(X - c, axis=2) - wd - r).min(1))
                    room[j] = np.minimum(room[j], (X[..., 2] - wd - TABLE).min(1) + .004)
                cost = np.array([c[0] for c in D]) + .25 * np.abs(Q[0] - ql).max(1) + 40 * np.clip(.008 - room, 0, .02) + .1 * (self.arm is not None and self.arm != arm) + 1.2 * (np.linalg.norm(p0[:, :2] - rest_, axis=1) < .19) + 1.2 * (np.linalg.norm(tree["arms"][k][1][:2] - rest_) < .19)
                cost = np.where(good & (room > -.002), cost, np.inf)
                why[k, arm] += [int(np.isfinite(cost).sum()), round(float(room[j].max()), 3)]
                i = int(cost.argmin())
                if np.isfinite(cost[i]) and (best is None or cost[i] < best["cost"]):
                    c = D[i]
                    best = dict(level=bool(c[5][2, 0] > -.6 and c[4][2, 0] < -.85), cost=float(cost[i]), arm=arm, peg=k, p0=p0[i], M0=M0[i], M1=M1[i], way=[x + c[3] for x in c[1]], half=c[6], back=c[7], qa=qa[i], ql=ql[i], q=[q[i] for q in Q], qo=qo[i], up=up, room=float(room[i]),
                                turn=float(np.rad2deg(c[8] - m["way"])), R1=c[9][0], sag=c[9][1], on=c[9][2], rests=a + d * s_in - [0, 0, .045 + .3 * m["r"]], size=max(m["r"], .5 * m["h"]), thing=m)
            if best is not None:
                all_[k] = best
        return all_

    @staticmethod
    def share_out(W):
        """W: per thing {arm: way}. Which thing goes where, as many as possible, then as cheaply as possible: [(thing, arm)]."""
        best = None
        for c in itertools.product(*[[None, *w] for w in W]):
            u = [k for k in c if k is not None]
            if len(set(u)) < len(u):
                continue
            v = (-len(u), sum(W[i][k]["cost"] for i, k in enumerate(c) if k is not None))
            if best is None or v < best[0]:
                best = v, c
        return [(i, k) for i, k in enumerate(best[1]) if k is not None]

    def standing(self, goal, T):
        """(the goal as one thing, the pieces of it that were taken for things of their own): thin arms on a post come apart easily in the picture. None: nothing that stands high."""
        if goal.mask is None:
            return None
        up = kin.project(np.c_[np.tile(self.stand(goal), (60, 1)), TABLE + np.linspace(.08, .42, 60)])
        parts = []
        for t in T:
            if t is goal or t.mask is None:
                continue
            y, x = np.nonzero(t.mask)
            d = np.hypot(x[::3, None] - up[None, :, 0], y[::3, None] - up[None, :, 1])
            if len(x) and d.min() < 9 and y.max() < up[0, 1] + 6 and np.abs(x.mean() - up[:, 0].mean()) < 60:
                parts.append(t)
        if len(parts) > 1:
            m = goal.mask.copy()
            for t in parts:
                m |= t.mask
            return replace(goal, mask=m), parts
        return (goal, []) if self.large(goal) or goal.axes[0] > .3 and goal.axes[1] > .1 else None

    def do_hang(self, goal, things, T=()):
        """All of them, one after another; whatever is still standing on the table afterwards gets another try. False: this goal has no arms."""
        S = self.standing(goal, T)
        tree = self.tree(S[0]) if S else None
        if tree is None:
            for t in T:                                         # the word went to the wrong thing: what one hangs things on stands high and has arms
                S = self.standing(t, T) if t is not goal else None
                tree = self.tree(S[0]) if S else None
                if tree is not None:
                    self.log(event="other_stand", at=self.stand(t))
                    things = [q for q in things if q is not t]
                    if not any(goal is p for p in S[1]):
                        things.append(goal)
                    break
        if tree is None:
            return False
        if S[1]:
            self.log(event="one_stand", of=len(S[1]) + 1)
            things = [t for t in things if not any(t is p for p in S[1])]
        self.tree_ = tree
        used, hung, todo, on_ = set(), [], list(things), []
        self.clean_ = self.first.copy()
        for turn_ in range(8):
            yield from self.closer(todo)
            M = []
            for t in todo:
                m = self.handled(t)
                if m is not None:
                    M.append(m)
                elif hasattr(t, "near_"):                        # its handle points away: another time from another side
                    x = np.asarray(self.stand(t), float)[:2]
                    v = t.near_.cam.pos - np.r_[x, TABLE + .05]
                    self.unseen_from = [*self.unseen_from, (x, v / np.linalg.norm(v))]
            self.tall_as = [*getattr(self, "tall_as", ()), *(m["h"] for m in M)]
            if len(self.tall_as) > 2:                         # things of one name are about as tall as each other: the odd one is looked at again
                usual = float(np.median(self.tall_as))
                M = [(self.handled(m["thing"], usual) or m) if abs(m["h"] - usual) > .006 else m for m in M]
            self.others_ = [next(((m["xy"], m["r"] + .008, t) for m in M if m["thing"] is t), (np.asarray(self.stand(t), float), .04, t)) for t in todo]
            left, tried = list(M), []
            plans = [self.plan_hang(m, tree, used, hung) for m in left]
            while left:
                J = self.share_out(plans)
                if not J:
                    self.log(event="cannot_hang", at=[m["xy"] for m in left], r=[m["r"] for m in left], used=sorted(used), why={str(a): b for a, b in getattr(self, "why_", {}).items()})
                    break
                low = lambda j: (tree["arms"][j[1]][0][2] > min(tree["arms"][q[1]][0][2] for q in J) + .05, plans[j[0]][j[1]]["cost"])         # from below upwards
                i, k = min(J, key=low)
                g = plans[i][k]
                m = g["thing"]
                left, plans = [x for x in left if x is not m], [p for x, p in zip(left, plans) if x is not m]
                self.others_ = [n for n in self.others_ if n[2] is not m["thing"]]
                self.solids_ = self.solids(tree) + [(c, c + [0, 0, .001], r_) for c, r_ in hung]
                tried.append(m["thing"])
                self.hang_one(g)
                yield
                if self.holds(g["arm"], .0004 if g["half"] < .02 else .6 * g["half"]):          # a thin wall between them: only an empty hand closes all the way
                    how = None
                    if g["half"] < .02 or max(g["half"], m["r"] + .001) >= .035:                   # held round a slim straight body it does not turn
                        how = yield from self.regard(g)
                    if how == "unseen" and self.put_back(g):
                        self.others_ = [*self.others_, (np.asarray(m["xy"], float), m["r"] + .008, m["thing"])]
                    elif how == "gone" or not (yield from self.hang_on(g)):
                        self.log(event="lost", at=m["xy"], half=g["half"], shown=bool(g.get("shown")))
                    else:
                        used.add(g["peg"])
                        hung.append((g["rests"], g["size"]))
                        on_.append((g["peg"], m["thing"], hung[-1]))
                else:
                    back_ = kin.rot(2, -m["way"])
                    self.missed_ = [*getattr(self, "missed_", ()), (m["thing"], back_ @ (g["p0"] - np.r_[m["xy"], TABLE]), back_ @ g["M0"])]
                    self.log(event="nothing_held", at=m["xy"], half=g["half"], fingers=float(np.ravel(self.obs["state"][f"{g['arm']}_ee_joint_state"])[0]) * .088)
                    self.hold(g["arm"], 1., 3)
                    self.line(g["arm"], g["p0"] + [0, 0, g["up"]], g["M0"], 1., .016)
                self.arm = g["arm"]
                # what hangs now is in the way: is the plan for each of the others still good?
                for n, x in enumerate(left):
                    keep = [q for z_, q in self.share_out(plans) if z_ == n]
                    new = self.plan_hang(x, tree, used, hung, keep) if keep else {}
                    plans[n] = {q: p for q, p in plans[n].items() if q not in used and q not in keep} | new
                    if keep and not new:
                        plans[n] = self.plan_hang(x, tree, used, hung)
            if used or hasattr(self, "solids_"):
                self.homeward()
            T = yield from self.scene()
            waits = [np.asarray(self.stand(t), float)[:2] for t in todo if not any(t is x for x in tried)]                       # never touched: it is still where it was, even if a shadow made it look otherwise
            todo = [t for t in self.loose(T) if (any(self.looks_same(t, x) for x in things) or any(np.linalg.norm(self.stand(t) - x) < .05 for x in waits)) and np.linalg.norm(self.stand(t) - tree["xy"]) > .06]
            self.log(event="hung", still=[self.stand(t) for t in todo])
            for t in todo:                                       # what came down again has left its place free
                i = next((i for i, v in enumerate(on_) if self.looks_same(t, v[1])), None)
                if i is not None:
                    k, _, h = on_.pop(i)
                    used.discard(k)
                    hung = [x for x in hung if x is not h]
            if not todo:
                break
        self.home()
        return True

    @staticmethod
    def looks_same(t, x):
        return np.abs(np.asarray(t.color[:2]) - np.asarray(x.color[:2])).max() < .06 and .3 < t.area / max(x.area, 1e-9) < 3

    def hang_one(self, g):
        arm, og = g["arm"], grip(g["half"] + self.MARGIN)
        self.block_ = self.solids_ + [(np.r_[n[0], TABLE], np.r_[n[0], TABLE + .08], n[1]) for n in self.others_]
        self.log(event="hang", arm=arm, peg=g["peg"], at=g["p0"], hand=g["M0"][:, 0], cost=g["cost"], room=g["room"], turn=g["turn"], half=g["half"], to=g["way"][2], level=g["level"])
        pre = g["p0"] - g["M0"][:, 0] * max(self.BACK, g["back"])

        def go():
            q, ok = solve(arm, [pre], [g["M0"]], [g["qa"]])
            self.route(arm, q[0] if ok[0] else g["ql"], og)
            self.line(arm, g["p0"], g["M0"], og, .012)
            for f in np.linspace(og, 0., 6)[1:]:
                self.hold(arm, float(f), 1)
            self.hold(arm, 0., 5)
            self.line(arm, g["p0"] + [0, 0, .05], g["M0"], 0., .012, ease=2)
        o = "right" if arm == "left" else "left"
        if np.abs(self.last()[0][o]).max() > .05:
            together(self, lambda: self.homeward(o), o, lambda: (self.hold(arm, self.last()[1][arm], 10), go()), arm)
        else:
            go()

    def still_held(self, g):
        return self.holds(g["arm"], .0004 if g["half"] < .02 else .6 * g["half"])

    def put_back(self, g):
        """Its opening is not where it was thought to be: back to where it stood, to be looked at from another side. False: that was tried before."""
        t, arm, m = g["thing"]["thing"], g["arm"], g["thing"]
        if any(self.looks_same(t, x) for x in getattr(self, "returned_", ())):
            return False
        self.returned_ = [*getattr(self, "returned_", ()), t]
        self.log(event="put_back", arm=arm, at=m["xy"])
        self.route(arm, g["ql"], 0., None, .10)
        self.line(arm, g["p0"] + [0, 0, .004], g["M0"], 0., .012, ease=2)
        self.hold(arm, 0., 2)
        og = grip(g["half"] + self.MARGIN)
        for f in np.linspace(0., og, 5)[1:]:
            self.hold(arm, float(f), 1)
        self.line(arm, g["p0"] - g["M0"][:, 0] * max(self.BACK, g["back"]), g["M0"], og, .014)
        if hasattr(t, "near_"):
            v = t.near_.cam.pos - np.r_[m["xy"], TABLE + .05]
            self.unseen_from = [*self.unseen_from, (np.asarray(m["xy"], float), v / np.linalg.norm(v))]
        return True

    def hang_on(self, g):
        """False: it slipped out of the hand on the way."""
        arm = g["arm"]
        if not g.get("shown"):
            self.line(arm, g["p0"] + [0, 0, g["up"]], g["M0"], 0., .016)
        m = g["thing"]
        self.route(arm, g["q"][0], 0., (g["M0"].T @ (np.r_[m["xy"], TABLE + .5 * m["h"]] - g["p0"]), max(m["r"], .5 * m["h"])), .10)
        yield
        if not self.still_held(g):
            return False
        self.line(arm, g["way"][1], g["M1"], 0., .014, ease=2)
        self.hold(arm, 0., 3)
        self.line(arm, g["way"][2], g["M1"], 0., .006, ease=2)
        self.line(arm, g["way"][3], g["M1"], 0., .004)
        self.hold(arm, 0., 3)
        og = grip(g["half"] + self.MARGIN)
        for f in np.linspace(0., og, 5)[1:]:
            self.hold(arm, float(f), 1)
        self.hold(arm, og, 5)
        x = g["way"][3] - g["M1"][:, 0] * g["back"]
        self.line(arm, x, g["M1"], og, .012)
        self.hold(arm, og, 1)
        return True
