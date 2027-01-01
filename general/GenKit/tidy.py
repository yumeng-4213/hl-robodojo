"""Several things, each with a place of its own: "put A on B, C on D and push E into F"."""
import copy

import cv2
import itertools
import numpy as np

from . import cutout, eyes, kin, shape
from .base import ARMS, ASIDE, HOME, UP, together
from .hands import TABLE, Solid, high
from .lexicon import SIZES

DRAWN = {"frame", "outline", "rectangle", "border", "square", "marking", "contour"}            # places that may be no more than lines on the table
FIGURES = {"figure", "figurine", "statue", "doll", "robot", "bear", "ornament"}


def solidity(m):
    c, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    h = cv2.convexHull(np.concatenate(c))
    return float(m.sum() / max(cv2.contourArea(h) + .5 * len(h), 1))


class Tidy:
    clean = False

    # ---------- seeing ----------
    def clear_scene(self):
        """Everything on the table told apart by colour against the table's; drawn lines apart."""
        Q = self.last()[0]
        if all(np.abs(Q[a] - HOME).max() < .05 for a in ARMS):              # tall things may stand beside the hands: over them
            def go(a):
                p, R = kin.fk(a, HOME)
                q, e, _ = kin.ik(a, p + [0, -.10, .24], R, HOME + [0, .3, .8, -.6, 0, 0])
                self.joints(a, q if e < .004 else UP[a], 1.)
                self.joints(a, (q if e < .004 else UP[a]) + ASIDE[a] - UP[a], 1.)
            together(self, lambda: go("left"), "left", lambda: go("right"), "right")
            self.hold("left", 1., 3)
        elif self.cramped:
            for a in ARMS:
                self.go_past(a, lambda a=a: self.aside(a))
        else:
            self.aside()
        yield
        self.see = self.clear if self.clear is not None else self.see
        return self.clear_look()

    ledges = ()                                                      # fronts of what something was put on
    cramped = False                                                  # several things, each with a place of its own, among large ones that stay where they are

    def clear_look(self):
        self.survey()
        rgb, v = self.first, self.head.v
        M, lines = cutout.things(rgb, self.see, cramped=self.cramped)
        T = [t for t in (eyes.thing_of(m, self.see, v) for m in M) if t.area > 6e-5]
        big = [t.mask for t in T if t.axes[0] > .3 or t.xy[1] > .24]
        near_ = [cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0 for m in big]
        for t in T:                                              # a piece that lies against something big may be a part of that
            y, x = np.nonzero(t.mask)
            P = kin.unproject(np.c_[x, y].astype(float), TABLE)[:, :2]
            t.near = P[:, 1].min()
            t.cut = P[:, 1].max() > .29                           # it goes on beyond the table
            t.blob = next((b for q, b in cutout.WHOLE if q is t.mask or (q == t.mask).all()), t.mask)
            t.piece = any((t.mask & b).any() for b, m in zip(near_, big) if m is not t.mask)
        self.drawn = cutout.frames(lines, self.see)
        slope, near = self.head.slope, [t for t in T if self.on_table(t)]
        fg = np.any([t.mask for t in T], 0) if T else np.zeros_like(self.see)
        self.head = shape.View(kin.HEAD, fg, self.see)
        self.head.v, self.head.slope, self.head.alt = v, slope, shape.View(kin.HEAD, fg, self.see)
        for t in T:
            if t.mask is not None and not hasattr(t, "lies"):
                self.lay(t)
        self.table, self.varied, self.outside = T, True, []
        self.tall = []
        for t in near:
            if t.base is None and not hasattr(t, "lies") and (not self.large(t) or self.cramped and not t.cut and self.lowness(t) < .5):
                xy, wide, tall = self.erect(t)
                if tall > .07 and wide < (.17 if self.cramped else .12):           # what has wide arms is knocked over all the same
                    self.tall.append((xy, min(wide / 2, .06) + .008, min(tall, .27)))
        self.log(event="clear", things=[dict(xy=t.xy, size=t.axes[:2], color=t.color) for t in T], drawn=[c.mean(0) for c, _ in self.drawn])
        return T

    def suits(self, n, t, moved):
        """How well a thing suits a name when everything about it counts: size, colour, how jagged its outline is, whether it can be reached."""
        if moved and (self.large(t) and t.axes[1] > (.27 if n.noun in FIGURES and not t.cut and self.stature(t)[1] > .1 else .2) or t.axes[0] < .035):          # the picture of something tall is larger than the thing
            return .01
        s = self.fits_word(n, t, False)
        q = solidity(t.mask)
        f = 1 / (1 + np.exp((q - .84) / .025))                             # limbs and heads stick out of a figure; other things have plain outlines
        known = SIZES.get(n.noun)
        up = 1. if self.large(t) and t.cut and not (self.cramped and t.axes[1] < .2) else float(self.stature(t)[1])                   # how far it reaches up from the table
        if n.noun in FIGURES:                                      # they stand up, and nothing low is one
            s = max(s, .15) * (.15 + .85 * max(f, .8 * np.clip((up - .085) / .025, 0, 1))) * (.3 + .7 * float(np.clip((up - .06) / .03, 0, 1)))
        elif moved and n.noun in SIZES:
            s = max(s, .02) * (1 - .8 * f * float(np.clip((up - .06) / .03, .3, 1)))
            s *= float(np.clip(1 - (up - 1.6 * known[2] - .03) / .033, .4, 1))             # far too tall
        elif not moved and known and known[2] < .03:               # something flat has a plain outline
            s *= float(np.clip((q - .65) / .2, .2, 1))
        elif not moved and known and known[2] > .12 and not t.cut and not t.piece and up < .03 and q > .9:             # and a sheet on the table is no cupboard
            s *= .5
        if t.piece:
            s *= .5 if t.axes[0] * t.axes[1] > .003 else .1
        stands = self.cramped and n.noun in FIGURES and t.cut and t.near < .12 and t.axes[1] < .2 and up > .1              # only its picture goes beyond the table
        if moved and (t.cut and not stands or abs(t.xy[0]) > .53 and t.axes[0] < .14):
            return .01
        if not moved and t.cut and t.area > .006 and (SIZES.get(n.noun) or (0,))[0] > .2:             # only a part of it shows
            s = max(s, .7 * min(1., t.area / .03) * float(np.clip((.25 - t.near) / .12, .1, 1)))
        if t.xy[1] > .19 and t.axes[1] < .2 and not stands and not (t.cut and t.area > .015 and not moved):
            s *= .1
        if t.axes[0] > .55 or np.linalg.norm(t.xy - np.array([np.sign(t.xy[0]) * .3, -.45])) > .85:
            s *= .05
        return s

    def match(self, A, T):
        """{number of the act: (thing, place)}; a place is a thing or the corners of a drawn frame, None if not seen."""
        from scipy.optimize import linear_sum_assignment
        rows, W = [], []
        F = [f for t in T if self.cramped and t.cut and self.large(t) and t.area > .006 for f in [self.front_of(t)] if f is not None]
        inner = np.array([.02 if any(t.near > f[0] - .015 and f[1] < t.xy[0] < max(f[2], f[1] + .2) for f in F) else 1. for t in T])          # what shows behind the foot of something large is a part of that
        for i, a in enumerate(A):
            for n, m in ((a.things[0], True), (a.on, False)):
                if not m and n.noun in DRAWN and self.drawn:
                    continue
                w = np.array([self.suits(n, t, m) for t in T])
                if m:
                    w = w * inner
                if not m:
                    known = SIZES.get(n.noun)
                    flat = np.array([self.lowness(t) for t in T])
                    if known is None or n.noun in ("stand", "base", "holder", "rack"):        # what a stand looks like nobody knows: something flat that is not anything else
                        w = np.maximum(.1, .25 * w) * flat * np.array([(not t.piece and t.axes[0] < 2.2 * t.axes[1] and .004 > t.axes[0] * t.axes[1] > 2.5e-4) * .9 * (t.axes[1] / t.axes[0]) + .1 for t in T])
                if not m and n.noun in DRAWN:                              # its lines are hidden just now: rather wait than take something solid for it
                    w = .02 * w
                if not m and not (known and max(known[:2]) > .2):              # a small place is not at the far end, where the large things stand
                    w = w * inner * np.array([.05 if t.cut or t.xy[1] > .24 else 1. for t in T])
                rows.append((i, m)), W.append(w)
        W = np.array(W)
        if getattr(self, "tell", False):
            for (i, m), w in zip(rows, W):
                print(i, m, " ".join(f"{t.xy[0]:.2f},{t.xy[1]:.2f}:{x:.2f}/{solidity(t.mask):.2f}" for t, x in zip(T, w)))
        r, c = linear_sum_assignment(-np.log(np.maximum(W, 1e-3)))
        out = {i: [None, self.drawn[0][0] if a.on.noun in DRAWN and self.drawn else None] for i, a in enumerate(A)}
        for k, j in zip(r, c):
            i, m = rows[k]
            if W[k, j] > .015:
                out[i][0 if m else 1] = T[j]
        self.log(event="match", parts=[dict(what=str(a.things[0].noun), at=None if out[i][0] is None else out[i][0].xy, on=str(a.on.noun), to=None if out[i][1] is None else out[i][1].mean(0) if isinstance(out[i][1], np.ndarray) else out[i][1].xy) for i, a in enumerate(A)])
        return out

    def differs(self, t, o):
        """How different two things look, in colour and size: 0 for the same."""
        c, d = np.asarray(t.color, float) - self.tint, np.asarray(o.color, float)
        return float(np.hypot(np.linalg.norm(c[:2] - d[:2]) / .05, (c[2] - d[2]) / .8) + abs(np.log(max(t.area, 1e-5) / max(o.area, 1e-5))) / .5)

    def recall(self, A, T, left, moved):
        """Names stay with the things: what lies where it lay keeps its name, only what was moved or has gone is looked for again, among what is new."""
        if not self.names:
            M = self.match(A, T)
            self.names = {(i, k == 0): M[i][k] for i in M for k in (0, 1)}
            self.scenery = [t for t in T if not any(t is o for o in self.names.values())]
            return M
        rest, lost, D = list(T), [], []
        for o in [*(o for o in self.names.values() if o is not None and not isinstance(o, np.ndarray)), *self.scenery]:
            t = min(T, key=lambda t: np.linalg.norm(t.xy - o.xy), default=None)
            if t is not None and np.linalg.norm(t.xy - o.xy) < .015 and abs(np.log(max(t.area, 1e-5) / max(o.area, 1e-5))) < .3:
                D.append(np.asarray(t.color, float) - np.asarray(o.color, float))
        self.tint = np.median(D, 0) if len(D) > 2 else np.zeros(3)                 # the light is judged anew at each look: what all have in common does not count

        def take(o):
            c = [t for t in rest if (d := np.linalg.norm(t.xy - o.xy)) < .03 and self.differs(t, o) < (3 if d > .015 else 6)]
            if not c:
                return None
            t = min(c, key=lambda t: np.linalg.norm(t.xy - o.xy))
            rest[:] = [q for q in rest if q is not t]
            return t
        for (i, thing), o in list(self.names.items()):
            if o is None or isinstance(o, np.ndarray) or (i, thing) == (moved, True) or thing and i not in left:
                continue
            t = take(o)
            if t is not None:
                self.names[i, thing] = t
            elif thing:
                lost.append(i)
            elif o.cut or self.large(o):                                       # the same large thing with another outline: something in front of it has gone or come
                c = [(float((t.mask & o.mask).sum()) / (t.mask | o.mask).sum(), k) for k, t in enumerate(rest) if t.cut and self.large(t)]
                if c and max(c)[0] > .4:
                    self.names[i, thing] = rest.pop(max(c)[1])
        self.scenery = [take(o) or o for o in self.scenery]
        gone = {}
        shown = lambda t, o: o.mask is not None and t.area < .5 * o.area and (t.mask & (cv2.dilate(o.mask.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)).sum() > .6 * t.mask.sum()          # it was behind that one
        for i, near in [(i, True) for i in lost] + ([(moved, False)] if moved in left else []) + [(i, False) for i in lost]:       # the same look somewhere else; first those hardly moved
            if gone.get(i) is not None:
                continue
            o = self.names[i, True]
            c = [t for t in rest if self.on_table(t) and t.xy[1] < .24 and not t.cut and not shown(t, o) and self.differs(t, o) < (3 if i == moved else 6) and (not near or np.linalg.norm(t.xy - o.xy) < .07)]
            if not c and i == moved and self.stature(o)[1] > .06:                                              # it may have fallen over: something new of its size that was not there before
                c = [t for t in rest if self.on_table(t) and t.xy[1] < .24 and not t.cut and not t.piece and not shown(t, o) and .35 < t.area / max(o.area, 1e-5) < 2.5 and self.differs(t, o) < 6]
            t = min(c, key=lambda t: self.differs(t, o)) if c else None
            to = self.names[i, False]
            if t is None and i == moved and self.stature(o)[1] > .1 and to is not None and not isinstance(to, np.ndarray) and not self.large(to):       # something tall on a small place does not vanish there
                c = [t for t in rest if self.on_table(t) and not t.cut and not t.piece and t.xy[1] < .24 and .25 < t.area / max(o.area, 1e-5) < 3 and self.stature(t)[1] > .05 and np.linalg.norm(t.xy - to.xy) < .2]
                t = min(c, key=lambda t: self.differs(t, o) + np.linalg.norm(t.xy - to.xy) / .05, default=None)
            gone[i] = t
            if t is not None:
                rest = [q for q in rest if q is not t]
                self.names[i, True] = t
        bare = [i for i in left if self.names[i, True] is None or self.names[i, False] is None]
        if bare and rest:                                                         # what had no name yet
            M = self.match([A[i] for i in bare], rest)
            for n, i in enumerate(bare):
                for k in (0, 1):
                    if self.names[i, k == 0] is None:
                        self.names[i, k == 0] = M[n][k]
        self.log(event="recall", moved=moved, lost=lost, found={str(i): None if t is None else t.xy for i, t in gone.items()}, new=[t.xy for t in rest])
        return {i: [None if gone.get(i, 0) is None else self.names[i, True], self.names[i, False]] for i in left}

    def lowness(self, t):
        """1 for something flat: its outline on the table is plain and its picture has one colour."""
        q = solidity(t.mask)
        v = self.head.v[t.mask]
        return float(np.clip((q - .75) / .15, .1, 1) * np.exp(-max(0., float(np.std(v[:, 2])) - .25)))

    def front_of(self, t):
        """Something big and upright, a cabinet: (its front line on the table, x from, x to, height of its upper front edge)."""
        y, x = np.nonzero(t.mask)
        f = cutout.features(self.first)[..., 2]
        tone = np.median(f[t.mask])
        full = t.mask.copy()                                        # with its other feet: pieces of the same grey that lie against it
        for o in self.table:
            v, u = np.nonzero(o.mask)
            low = v > v.max() - 9
            end = not self.cramped or not x.min() + .2 * np.ptp(x) < u[v > v.max() - 4].mean() < x.max() - .2 * np.ptp(x)             # (feet are at its ends)
            if o is not t and end and (o.piece or self.cramped and o.mask.sum() > 150 and abs(o.xy[0]) > .45) and abs(np.median(f[v[low], u[low]] if self.cramped else f[o.mask]) - tone) < (1.3 if self.cramped else .8) and abs(o.xy[0] - t.xy[0]) < .3 and o.xy[1] < t.xy[1] and np.ptp(self.first[o.mask].astype(float), 1).mean() < 18:
                full |= o.mask
        if self.cramped:                                            # not the foot of something else that the outline has run together with
            g = full & (np.abs(f - tone) < 1.6) & (np.ptp(cv2.GaussianBlur(self.first, (3, 3), 0).astype(float), 2) < 22)
            full = cv2.morphologyEx(g.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0 if g.sum() > .5 * full.sum() else full
            y, x = np.nonzero(full)
        else:
            y, x = np.nonzero(full | t.mask)
        x0, x1 = x.min(), x.max()
        low = [np.array([x[k].mean(), y[k].max()]) for lo, hi in ((x0, x0 + .3 * (x1 - x0)), (x1 - .3 * (x1 - x0), x1)) for k in [(x >= lo) & (x <= hi)] if k.any()]
        feet = [np.array([x[(y >= p[1] - 1) & (np.abs(x - p[0]) < .3 * (x1 - x0) + 1)].mean(), p[1]]) for p in low]
        F = kin.unproject(np.array(feet), TABLE)[:, :2]
        yf = float(np.min(F[:, 1]))
        a, b = float(F[:, 0].min()), float(F[:, 0].max())
        X = np.linspace(a + .15 * (b - a), b - .15 * (b - a), 25)
        H = np.arange(.03, .36, .002)
        q = np.array([[X_, yf, TABLE + h] for h in H for X_ in X])
        uv = kin.HEAD.project(q)
        ok = (uv[:, 0] > 1) & (uv[:, 0] < 638) & (uv[:, 1] > 1) & (uv[:, 1] < 478)
        val = np.where(ok, cv2.remap(f, uv[:, 0].astype(np.float32).reshape(1, -1), uv[:, 1].astype(np.float32).reshape(1, -1), cv2.INTER_LINEAR)[0], np.nan).reshape(len(H), len(X))
        best = None
        for i in range(12, len(H) - 8):
            d = np.nanmean(val[i + 2:i + 5], 0) - np.nanmean(val[i - 4:i - 1], 0)
            d = d[np.isfinite(d)]
            if len(d) < 12:
                continue
            step, even = float(np.median(d)), float((np.sign(d) == np.sign(np.median(d))).mean())
            Q = np.array([[X_, yf + e, TABLE + H[i]] for e in (.03, .05, .07) for X_ in X])          # behind the edge a level face goes on in one colour
            w = kin.HEAD.project(Q)
            w = np.nan_to_num(w, nan=0.)
            z = cv2.remap(f, w[:, 0].astype(np.float32).reshape(1, -1), w[:, 1].astype(np.float32).reshape(1, -1), cv2.INTER_LINEAR)[0]
            s = min(abs(step), .6) * (even > .85) * float(np.exp(-4 * np.std(z)))
            if best is None or s > best[0]:
                best = (s, float(H[i]), step)
        self.log(event="front", y=yf, x=(a, b), height=None if best is None else best[1], score=None if best is None else best[0])
        return None if best is None or best[0] < .02 else (yf, a, b, best[1])

    def broad(self, t):
        """Something in the way that stands: a post as wide as it is at its widest place."""
        f = self.figure(t) if self.stature(t)[1] > .1 else None
        if f is None:
            return self.post(t)
        r = float(np.clip(f.span + .004, .03, .09))
        a = np.arange(-r, r + 1e-4, .002)
        P = np.array([[x, y] for x in a for y in a if np.hypot(x, y) <= r])
        s = Solid(f.xy, P, f.height)
        s.size, s.yaw, s.fit, s.thing = (2 * r, 2 * r), 0., .5, t
        return s

    def figure(self, t):
        """Something tall and irregular that stands (a figurine) as a Solid from the head picture: its foot is the near end of the outline, and above that point the outline shows how wide it is
        at every height, seen across the line of sight. It is held across that line, high up, where it is neither thin nor wide. None if there is no such place."""
        m = t.mask.astype(np.uint8)
        y, x = np.nonzero(m)
        P = kin.unproject(np.c_[x, y].astype(float), TABLE)[:, :2]
        o = np.array([0, -.41])
        a = P[np.argsort(np.linalg.norm(P - o, axis=1))[:max(12, len(P) // 25)]].mean(0) - o
        d = a / np.linalg.norm(a)
        for _ in range(2):                                                  # the line of sight through the foot
            n = np.array([-d[1], d[0]])
            u, v = (P - o) @ d, (P - o) @ n
            near = np.percentile(u, .5)
            low = v[u < near + .012]
            c = np.ptp(low) / 2
            radius = float(np.clip((c * c + .012 ** 2) / .024, .018, .05))
            foot = o + d * (near + radius) + n * float((low.min() + low.max()) / 2)
            d = (foot - o) / np.linalg.norm(foot - o)
        n = np.array([-d[1], d[0]])
        V = np.arange(-.09, .0901, .0015)
        Z = np.arange(.01, .24, .003)
        uv = kin.HEAD.project(np.array([np.r_[foot + n * q, TABLE + z] for z in Z for q in V]))
        i, j = np.round(uv).astype(int).T
        ok = (i >= 0) & (i < m.shape[1]) & (j >= 0) & (j < m.shape[0])
        M = np.zeros(len(uv), bool)
        M[ok] = m[j[ok], i[ok]] > 0
        M = M.reshape(len(Z), len(V))
        full = np.nonzero(M.sum(1) > 4)[0]
        if len(full) < 10:
            return None
        h = float(Z[full.max()])
        if h > .23:                                                     # higher than what a hand can bring: it runs together with something behind it
            h = .2
        span = max(float(np.percentile(np.abs(V[M[k]]), 97)) for k in full)
        best = None
        for k in full:
            z = Z[k]
            if not max(.5 * h, h - .075) <= z <= h - .016:
                continue
            band = M[(Z > z - .007) & (Z < z + .010)]                     # as high as the pads reach
            e = [(V[q].min(), V[q].max(), q.sum() * .0015) for q in band if q.sum() > 2]
            if len(e) < len(band):
                continue
            e = np.array(e)
            lo, hi = e[:, 0].min(), e[:, 1].max()
            w = hi - lo
            if w > .072 or w < .012:
                continue
            uneven = max(np.ptp(e[:, 0]), np.ptp(e[:, 1]))
            cost = 1.5 * uneven / .02 + 2 * max(0, .03 - w) / .02 + 2 * max(0, w - .062) / .01 + .8 * abs((lo + hi) / 2) / .02 + (1 - e[:, 2].min() / w) + .6 * max(0, h - z - .045) / .02 + 2.5 * max(0, (.045 if self.cramped else .030) - (h - z)) / .01      # by its very top it slips out
            if best is None or cost < best[0]:
                best = cost, z, lo, hi
        self.log(event="figure", at=foot, height=h, radius=radius, hold=None if best is None else best[1], width=None if best is None else best[3] - best[2], beside=None if best is None else (best[3] + best[2]) / 2, cost=None if best is None else best[0])
        broadside = n
        if best is None or best[0] > 3.:                                 # broad shoulders: from the front and the back then, about as thick as its foot is wide at the most
            z, lo, hi, n, d = (.6 if self.cramped else .72) * h, -min(radius, .032), min(radius, .032), d, n
        else:
            _, z, lo, hi = best
        g = np.arange(-.03, .0301, .0015)
        A, B = np.meshgrid(np.arange(lo, hi + 1e-4, .0015), g)
        q = min(.5 * (hi - lo), .02)
        Q = np.c_[A.ravel(), B.ravel()]
        Q = Q[((Q[:, 0] - (lo + hi) / 2) / ((hi - lo) / 2 + 1e-6)) ** 4 + (Q[:, 1] / q) ** 4 <= 1.02]
        s = Solid(foot, Q[:, :1] * n + Q[:, 1:] * d, h)
        s.size, s.yaw, s.fit, s.thing, s.hold, s.top, s.ridge = (max(hi - lo, 2 * q), min(hi - lo, 2 * q)), 0., .7, t, z, h, n
        s.lines, s.deep, s.span, s.broadside = radius, .016, span, broadside
        return s

    # ---------- doing ----------
    @staticmethod
    def separate(acts):
        """The acts that each bring one thing to its own place, if the sentence is made of those."""
        A = [a for a in acts if a.do in ("place", "push") and len(a.things) == 1 and a.on is not None and a.source is None and a.tool is None]
        if len(A) < 2 or any(a.do not in ("place", "push", "reset") for a in acts) or any(a.things[0].many or a.things[0].count not in (None, 1) or a.things[0].ref or a.on.ref for a in A):
            return None
        if len({(a.on.noun, a.on.words) for a in A}) < len(A) or len({a.things[0].noun for a in A}) < len(A):
            return None
        return A

    def do_each(self, A):
        done, tries, moved, last = set(), {i: 0 for i in range(len(A))}, None, None
        self.names, self.scenery, self.pushed, self.came_empty, self.tint = {}, [], {}, False, np.zeros(3)
        self.erect0, self.cramped, self.ledges = {}, True, ()
        self.stay, self.asides, self.shy = False, 0, 4.
        self.at_rest = self.see
        self.survey()                                                 # the light is judged with the arms at rest
        while len(done) < len(A) and self.t < 940:
            T = yield from self.clear_scene()
            left = [i for i in range(len(A)) if i not in done]
            M = self.recall(A, T, left, moved)
            if moved in left and M[moved][0] is None and not self.came_empty and A[moved].do != "push":         # brought, and nothing like it is left anywhere: it has merged with its place
                self.log(event="taken_as_done", what=A[moved].things[0].noun)
                done.add(moved)
                left.remove(moved)
            moved = None
            for i in left:                                              # already where it belongs?
                s, g = M[i]
                if s is not None and g is not None and tries[i] and self.there(A[i], s, g):
                    done.add(i)
            ready = [i for i in left if i not in done and M[i][0] is not None and M[i][1] is not None and tries[i] < 3]
            if not ready:
                if all(tries[i] > 0 for i in left if i not in done) or getattr(self, "idle_", 0) > 1:
                    break
                self.idle_ = getattr(self, "idle_", 0) + 1
                hides = [i for i in left if M[i][0] is not None and M[i][1] is None]
                if hides:                                               # the place may be behind the thing itself: take that aside and look again
                    s = M[hides[0]][0]
                    v = self.sure([s], (yield from self.closer([s])))[0]
                    p = self.spot(max(v.size), [(*o.xy, .5 * o.axes[0]) for o in T if o is not s], near=v.xy + np.array([.04 * np.sign(-v.xy[0]), -.12]))
                    self.log(event="set_aside", at=s.xy, to=p)
                    if p is not None and self.move(v, p, 0., near=[], near1=[], _relay=True):
                        yield
                    continue
                for i in left:
                    tries[i] += 1
                continue
            hides = [i for i in left if i not in done and M[i][0] is not None and M[i][1] is None and A[i].on.noun not in DRAWN and self.stature(M[i][0])[1] > .1]
            if hides and self.asides < 2 and self.t < 800 and not any(SIZES.get(A[i].things[0].noun, (0, 0, .1))[2] > .05 and A[i].do != "push" and tries[i] < 1 for i in ready):
                self.asides += 1
                s, c = M[hides[0]][0], M[hides[0]][0].xy
                v = self.figure(s) if A[hides[0]].things[0].noun in FIGURES else None
                v = v if v is not None else self.sure([s], (yield from self.closer([s])))[0]
                F = [(f.mean(0), .6 * np.ptp(f, 0).max()) for f in self.drawn[:1] for f in [np.asarray(f[0])]]
                p = self.spot(.10, [(*o.xy, .5 * o.axes[0] if not self.large(o) or o.axes[1] < .2 else .5 * o.axes[1]) for o in T if o is not s and not o.cut] + [(*q, r) for q, r in F], near=v.xy + np.array([.05 * np.sign(-v.xy[0]), -.12]))
                self.log(event="set_aside", at=c, to=p)
                near = [self.seen(o) if self.lowness(o) > .6 or hasattr(o, "lies") else self.broad(o) for o in T if o is not s and not self.large(o) and np.linalg.norm(o.xy - v.xy) < .4]
                w = dict(z1=.004, near=near, near1=[], tilts=(30, 45, 60, 75))
                C = [] if p is None else sorted((q["cost"], a) for a in np.deg2rad((0, -30, 30, -60, 60)) for q in [self.plan(v, p, a, **w)] if q is not None)
                if any(self.move(v, p, a, _relay=True, **w) for _, a in C):
                    yield
                    continue
            free = [i for i in ready if not self.in_way(M[i], [M[j][0] for j in left if j != i and M[j][0] is not None])]
            again = lambda i: 0 if tries[i] == 1 and A[i].do != "push" and self.came_empty and i == last and self.t < 700 else tries[i]          # the fingers closed on nothing: at once again, before it is pushed over
            i = min(free or ready, key=lambda i: (again(i), A[i].do == "push", i != last, i))
            last = i
            tries[i] += 1
            s, g = M[i]
            self.mends, self.came_empty, self.bumps_ = 0, False, 2
            self.log(event="bring", what=A[i].things[0].noun, at=s.xy, to=g.mean(0) if isinstance(g, np.ndarray) else g.xy)
            if isinstance(g, np.ndarray) or A[i].do == "push":
                ok = yield from self.slide(s, g, i)
            else:
                s.kind = A[i].things[0].kind                        # what the sentence calls no vessel is not held by a rim
                ok = yield from self.deliver_to(s, g, [t for t in T if t is not s and t is not g], SIZES.get(A[i].things[0].noun), A[i].things[0].noun in FIGURES and s.xy is not None and not self.fell(i, s))
                if ok is None and np.linalg.norm(s.xy) < 1:             # no hand fits around what was measured from close by: as it looks from afar
                    ok = yield from self.deliver_to(s, g, [t for t in T if t is not s and t is not g], SIZES.get(A[i].things[0].noun), False, True)
            if ok is None:
                self.log(event="gave_up", what=A[i].things[0].noun)
            else:
                moved = i
        self.home()
        yield

    def in_way(self, m, others):
        """Does another thing that still has to go stand on the place, or in the way of something that will be pushed there?"""
        g = m[1]
        if not isinstance(g, np.ndarray) and g.cut:                 # its feet have to be seen
            d = cv2.dilate(g.mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
            return any((o.mask & d).sum() > 25 for o in others if o is not m[0])
        c = g.mean(0) if isinstance(g, np.ndarray) else g.xy
        r = .5 * max(np.linalg.norm(g[0] - g[1]), np.linalg.norm(g[1] - g[2])) if isinstance(g, np.ndarray) else .5 * g.axes[1]
        return any(np.linalg.norm(self.stand(t) - c) < r + .02 for t in others if t is not m[0])

    def fell(self, i, t):
        """Does it lie now? What stood at first and was moved shows as a far shorter outline."""
        was = self.erect0.setdefault(i, self.erect(t)[2])
        return self.erect(t)[2] < .6 * was

    def there(self, a, s, g):
        if isinstance(g, np.ndarray):
            return np.linalg.norm(self.seen(s, .012).xy - g.mean(0)) < .026            # a push over less than that moves nothing but what stands beside it
        if self.large(g) and self.front_of(g) is not None and not g.axes[1] < .2:
            return False
        tall = self.stature(s)[1] > .1 and g.axes[1] < .2            # something tall that stands on its place is not worth another grip for the last bit
        return np.linalg.norm(np.asarray(self.stand(s)) - g.xy) < max(.035 if tall else .02, .25 * g.axes[1])

    def deliver_to(self, t, g, others, size=None, figure=False, afar=False):
        s = self.figure(t) if figure and t.xy[1] > -.36 else None              # what has limbs is measured worse from close by than from afar
        if s is None:
            s = (self.seen(t) if hasattr(t, "lies") or self.stature(t)[1] <= .03 else self.post(t)) if afar else self.sure([t], (yield from self.closer([t])))[0]
        else:
            size = None
        if size is not None and not getattr(s, "guess", False) and max(s.size) > 1.4 * max(size[:2]) and max(s.size) > 1.3 * t.axes[1]:     # far too big for what it is: from close by it has run together with its neighbour
            self.log(event="too_big", at=s.xy, size=s.size, known=size)
            s = self.seen(t) if hasattr(t, "lies") or self.stature(t)[1] <= .03 else self.post(t)
        if self.cramped and size is not None and size[2] > .05 and min(s.size) > 1.5 * min(size[:2]) and max(s.size) > 1.2 * max(size[:2]) and not hasattr(t, "lies"):          # it has run together with what lies next to it
            self.log(event="too_wide", at=s.xy, size=s.size, known=size)
            s = self.post(t)
            r = min(s.size[0] / 2, .0375, .5 * max(size[:2]))
            s.pts, s.size, s.height = s.pts[np.hypot(*s.pts.T) <= r], (2 * r, 2 * r), float(np.clip(s.height, .7 * size[2], size[2]))
        if self.cramped and size is not None and size[2] > .05 and not hasattr(t, "lies") and s.height > .03:          # seen from above it often seems flatter than such a thing is, and is then held too low
            s.height = max(s.height, .7 * size[2])
        if size is not None and max(s.height, (getattr(s, "top", 0.) or 0.) if size[2] < .045 else 0.) > 1.5 * size[2]:                   # it is a flat thing: hold it low
            if size[2] < .045:
                self.log(event="too_high", at=s.xy, height=s.height, known=size)
                s = self.seen(t, size[2])
            else:
                s.height = 1.2 * size[2]
        near = [self.seen(o) if self.lowness(o) > .6 or hasattr(o, "lies") else self.broad(o) for o in others if not self.large(o) and np.linalg.norm(o.xy - s.xy) < .4]
        dst, z = g.xy.copy(), .004
        ways = [dict(z1=z)]
        if g.cut or self.large(g) and self.stature(g)[1] > .06 and self.lowness(g) < .5:
            f = self.front_of(g)
            if f is None:
                return None
            if f is not None:
                yf, a, b, h = f
                self.ledges = [*self.ledges, f]
                r = .5 * max(s.size)
                self.log(event="on_top", height=h, y=yf)
                x = np.clip(s.xy[0], a + .3 * (b - a), b - .3 * (b - a))
                s.face = np.array([0., 1.])
                v = s.pts @ kin.rot(2, s.yaw)[:2, :2]
                for k in (0, 1):                                                # pictures make things a little too wide: what the open hand just takes counts as fitting
                    if .075 < np.ptp(v[:, k]) < .088:
                        v[:, k] *= .075 / np.ptp(v[:, k])
                s.pts = v @ kin.rot(2, s.yaw)[:2, :2].T
                spots = [np.array([x, yf + e]) for e in (r + .035, r + .02, r + .05)] + [np.array([b - .3 * (b - a), yf + r + .025])]
                ways = [dict(z1=h + .006, lift=u, tilts=(30, 45, 60, 75), free_turn=v) for u, v in ((.06, False), (.06, True), (.045, False), (.03, True), (.015, False), (.015, True))]       # its sides may stand higher than the front
                for w in ways:
                    for p in spots:
                        if self.move(s, p, 0., near=near, near1=[], _relay=True, **w):
                            yield
                            return True
                for w in (ways[0], ways[1], ways[3]):                             # not from where it lies: lay it down somewhere handy first
                    if self.move(s, spots[0], 0., near=near, near1=[], _relay=False, **w):
                        self.log(event="up_by_relay", at=s.xy)
                        yield
                        return True
                return None
        s.via = self.corner(s, dst, others)
        if hasattr(s, "ridge"):                                              # which way it faces does not matter: as the hand reaches best
            w = dict(z1=z, near=near, near1=[], tilts=(0, 15, 30, 45, 60, 75))
            C = []
            for a in np.deg2rad((0, -30, 30, -60, 60) + ((-90, 90) if self.cramped else ())):
                e, side, room = self.squeeze(s, dst, a)
                p = dst + np.array([side * min(max(e, 0), .015), 0])                            # a little further from the wall
                q = self.plan(s, p, a, **w)
                if q is not None:
                    over = max(0, side * q["M1"][0, 0] - .15) if room < .095 else 0                 # the hand would reach down from above the large thing and strike its side
                    C.append((q["cost"] + (.5 + 25 * e if e > 0 else 0) + 1.5 * over, a, p))
            C.sort(key=lambda v: v[0])
            self.log(event="turns", costs=[(c, float(np.rad2deg(a)), float(p[0] - dst[0])) for c, a, p in C])
            for _, a, p in C:
                if self.move(s, p, a, _relay=True, **w):
                    yield
                    return True
        for direct in (True, False):
            for w in (dict(z1=z), dict(z1=z, free_turn=True)):
                if self.move(s, dst, 0., near=near, near1=[], _relay=direct, **w):
                    yield
                    return True
        return None

    def squeeze(self, s, dst, a):
        """How much (m) too wide something broad is, turned by a, for the room between its place and the side of a large thing next to it; to which side it is free, and that room."""
        if not self.cramped or not self.ledges or getattr(s, "broadside", None) is None:
            return 0., 0, 1.
        yf, x0, x1, _ = self.ledges[-1]
        side = 1 if dst[0] > x1 else -1 if dst[0] < x0 else 0
        if not side or dst[1] < yf - .03:
            return 0., 0, 1.
        n = kin.rot(2, a)[:2, :2] @ s.broadside
        room = float(dst[0] - x1 if side > 0 else x0 - dst[0])
        return float(np.hypot(s.span * n[0], s.lines * n[1])) + .008 - room, side, room

    def corner(self, s, dst, others):
        """Where to pass so that what is carried keeps clear of the front corners of a cabinet: None if the straight way does."""
        r = .5 * max(getattr(s, "size", (.06,))) + (.065 if high(s) > .1 else .02)
        F = [f for o in others if (o.cut or self.stature(o)[1] > .06 and self.lowness(o) < .5) and self.large(o) and o.xy[1] >= 0 for f in [self.front_of(o)] if f is not None and f[3] >= .05]
        for yf, a, b, _ in F or self.ledges[-1:]:                                # not made out this time: it has not moved since
            W = s.xy + np.linspace(0, 1, 40)[:, None] * (dst - s.xy)
            gap = np.hypot(np.maximum(0, np.maximum(a - W[:, 0], W[:, 0] - b)), np.maximum(0, yf - W[:, 1]))
            if gap.min() < r and gap[-1] > .03:
                x = b + r if dst[0] > (a + b) / 2 else a - r
                x = max(x, dst[0]) if dst[0] > (a + b) / 2 else min(x, dst[0])
                p = np.array([x, min(yf - r, dst[1])])
                self.log(event="corner", front=(yf, a, b), r=r, gap=gap.min(), past=p)
                return [p]
        return None

    def lies_now(self, at, l, w):
        """(middle, direction) of the flat thing of this size that was pushed to about there, seen with the hands at rest."""
        rgb = self.picture()
        v = eyes.looks(rgb, self.light)
        best = None
        for m in cutout.things(rgb, self.at_rest, cramped=True)[0]:
            t = eyes.thing_of(m, self.at_rest, v)
            if np.linalg.norm(t.xy - at) > .12:
                continue
            s = self.seen(t, .012)
            (x, y), (p, q), a = cv2.minAreaRect(np.float32((s.pts + s.xy) * 1000))
            a, p, q = np.deg2rad(a + (0 if p >= q else 90)), max(p, q) / 1000, min(p, q) / 1000
            miss = abs(p / l - 1) + .5 * abs(q / w - 1)
            if miss < .25 and (best is None or miss < best[0]):
                best = miss, np.array([x, y]) / 1000, (a + np.pi / 2) % np.pi - np.pi / 2
        self.log(event="lies_now", thought=at, at=None if best is None else best[1], yaw=None if best is None else best[2])
        return None if best is None else best[1:]

    def slide(self, t, g, key=None):
        """Push something flat over the table onto a place, with closed fingers behind it: first along its length, then across."""
        s = self.seen(t, .012)
        G = g if isinstance(g, np.ndarray) else np.asarray(self.seen(g, .004).pts + self.seen(g, .004).xy)
        c = G.mean(0) if len(G) == 4 else np.array(cv2.minAreaRect(np.float32(G * 1000))[0]) / 1000
        (_, (l, w), a) = cv2.minAreaRect(np.float32(s.pts * 1000))
        a = np.deg2rad(a + (0 if l >= w else 90))
        l, w = max(l, w) / 1000, min(l, w) / 1000
        a = (a + np.pi / 2) % np.pi - np.pi / 2
        at = np.array(cv2.minAreaRect(np.float32((s.pts + s.xy) * 1000))[0]) / 1000
        u, v = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
        along, across = (c - at) @ u, (c - at) @ v
        more = np.zeros(2)
        if key in self.pushed:                                         # it stopped short last time: push so much farther
            was, asked = self.pushed[key]
            miss = asked - (at - was)
            more = np.array([m if np.sign(m) == np.sign(q) == np.sign(r) and abs(q) > .02 else 0. for m, q, r in zip((miss @ u, miss @ v), (asked @ u, asked @ v), (along, across))])
            more = np.clip(more, -.05, .05)
        self.pushed[key] = at, c - at
        self.log(event="slide", at=at, to=c, size=(l, w), yaw=a, along=along, across=across, more=more)
        thin = dict(low=.005, rest=10)
        did = False
        (_, (gl, gw), ga) = cv2.minAreaRect(np.float32(G * 1000))
        goal = np.deg2rad(ga + (0 if gl >= gw else 90)) if max(gl, gw) > 1.25 * min(gl, gw) else 0.              # the way the place lies, or square to the table
        if abs(along) > .012:
            e = a - np.pi / 2 if along > 0 else a + np.pi / 2             # (-sin e, cos e) points along
            near = sorted(ARMS, key=lambda b: np.linalg.norm(at - kin.BASE[b][:2]))
            path = next((p for b in near for k in (25, 10, 40, 0, 55) for p in [self.sweep(at, e, e, l / 2, abs(along + more[0]), 0., lean=np.deg2rad(k), arms=[b], **thin)] if p), None)
            if path:
                self.follow(path)
                at, did = at + along * u, True
            self.log(event="end_push", ok=bool(path))
        if did:                                                         # pushed at its end it turns a little and does not go all the way: look where it lies now
            self.home()
            yield
            q = self.lies_now(at, l, w)
            if q is not None:
                at, a = q
                u, v = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
        off = (goal - a + np.pi / 2) % np.pi - np.pi / 2                 # turn it straight on the way
        end = a + off if abs(off) < np.deg2rad(50) else a
        across = (c - at) @ np.array([-np.sin(end), np.cos(end)])
        if abs(across) > .01 or abs(off) > np.deg2rad(8) and across > -.01:
            f = 0. if across > -.01 else np.pi
            far = max(abs(across + (more[1] if not did else 0.)) - .002, .02 if abs(off) > np.deg2rad(8) else 0.)
            for k, reach in itertools.product((25, 10, 40, 0, 55), (.33 * l, .28 * l, .2 * l, 0.)):
                path = self.sweep(at, a + f, end + f, w / 2, far, reach, lean=np.deg2rad(k), calm=True, **thin)
                if path:
                    self.follow(path, even=True)
                    did = True
                    break
            self.log(event="side_push", ok=bool(path), reach=reach, at=at, yaw=a, end=end, across=across)
        yield
        return True if did or max(abs(along), abs(across)) < .02 else None
