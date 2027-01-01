"""Taking things off something that moves under the hands. What is on it, how high it is and how fast it goes is measured (ride.py), which one
is meant is said in the sentence: the one on a picture, the same one as before, or one that is named."""
import re

import cv2
import numpy as np

from . import alike, kin, ride, words
from .base import ARMS, ASIDE, grip
from .grasp import grips
from .reach import Path, about, frame, reachable
from .ride import CELL, X0, Y0

TABLE = .765
UPW = np.array([0, 0, 1.])
LEAD = 2.                     # the arm follows its orders about this many steps late
SETTLE = 3                    # and needs this many more to come down all the way
PLACE = np.array([.08, -.09])                  # in front of the robot, where both hands get to: here a container is held
SLOPE = .15                                    # walls of containers lean outwards about so much (rad); between the fingers the wall comes to stand upright
CONTAINER = "basket box bin crate tray bucket pail container bowl bag cart".split()


def cells_of(r):
    """The height map of one rider alone, with a margin, and the belt place of its corner."""
    a, b = r.cells.min(0) - 10, r.cells.max(0) + 11
    h = np.full(b - a, np.nan, np.float32)
    h[r.cells[:, 0] - a[0], r.cells[:, 1] - a[1]] = r.height
    return h, np.array([X0 + a[1] * CELL, Y0 + a[0] * CELL])


def solid(r, step=3):
    """Points of a rider: its upper side and what must be below it."""
    c = r.cells[::step]
    z = np.maximum(r.height[::step], .004)
    P = np.c_[X0 + (c[:, 1] + .5) * CELL, Y0 + (c[:, 0] + .5) * CELL]
    return np.vstack([np.c_[P, z * k] for k in (1., .5, 0.)])


class Belt:
    def belt_wanted(self, text):
        return re.search(r"\b(?:conveyor|conveyer|belt)\b", text, re.I) is not None

    @staticmethod
    def belt_task(text):
        """What the sentence asks for: which thing, where to, what is to be lifted and how high."""
        t = text.lower()
        far, _ = words.distance(text)
        into = re.search(r"\b(?:into|in|inside) (?:the|a|an) (?:\w+ )?(" + "|".join(CONTAINER) + r")\b", t)
        up = re.search(r"\b(?:lift|raise|hold up|pick up) (?:the|a|an) (?:\w+ )?(" + "|".join(CONTAINER) + r")\b", t)
        which = "photo" if re.search(r"\b(?:image|picture|photo|photograph|poster|drawing)\b", t) else \
            "again" if re.search(r"\b(?:first|before|earlier|remember|previous)\b", t) and re.search(r"\b(?:match\w*|same|again|identical)\b", t) else "named"
        return dict(which=which, into=into and into.group(1), up=up and up.group(1), far=far)

    # ---------- looking ----------
    def unblocked(self, extra=()):
        """Where the head camera sees past the arms (and past what they hold: `extra` points)."""
        m = np.zeros((480, 640), np.uint8)
        for a in ARMS:
            q = np.asarray(self.obs["state"][f"{a}_arm_joint_state"], float)
            P, w = kin.chain(a, q)
            uv, d = kin.project(P), np.maximum(kin.HEAD.depth(P), .05)
            for i in range(len(P)):
                cv2.circle(m, tuple(np.int32(np.clip(uv[i], -2000, 2000))), int(min(1.5 * w[i] + .012, .09) * kin.HEAD.f / d[i]), 1, -1)
        if len(extra):
            cv2.fillConvexPoly(m, cv2.convexHull(np.int32(np.clip(kin.project(np.asarray(extra)), -2000, 2000))), 1)
            m = cv2.dilate(m, np.ones((9, 9), np.uint8))
        return m == 0

    def belt_look(self, extra=()):
        rgb = self.picture()
        self.ride.look(self.t, rgb, self.unblocked(extra))
        if self.dump:
            cv2.imwrite(self.dump.replace("wrist_", "belt_") + f"_t{self.t:03d}.jpg", rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
            if self.t % 40 == 15 and self.t < 420:
                cv2.imwrite(self.dump.replace("wrist_", "exact_") + f"_t{self.t:03d}.png", rgb[..., ::-1])

    def palette_of(self, r, most=4):
        fr = {f[0]: f[1] for f in self.ride.frames}
        px = [alike.dressed(fr[t], w, self.ride.background()) for _, t, w, _ in r.looks[:most]]
        r.colours = np.concatenate(px) if px else None
        return alike.palette(r.colours) if px else None

    def belt_things(self):
        """Everything known to lie on the belt now, those that came first first."""
        R = self.ride
        R.chart(self.pace)
        L = [r for r in R.riders() if len(r.cells) * CELL ** 2 > 3.5e-4]
        R.portraits(L)
        L = [r for r in L if r.looks]
        for r in L:
            r.size = R.size(r)
            r.palette = self.palette_of(r)
        L = self.high_ones(self.apart(L))
        self.lying = L = self.one_piece(L)
        for r in L:
            r.pairs = sum(1 for i, j in R.done if all(abs(r.xy[0] + R.v * R.frames[k][0]) < .52 for k in (i, j)))
        return sorted(L, key=lambda r: -r.xy[0])

    def apart(self, L):
        """Two things that touch along much of their sides: together they have a waist, and are stout or have colours of their own."""
        new, clear = {}, set()
        for k, r in enumerate(L):
            a, b, _ = r.size
            if not (.13 < a < .32 and .07 < b < .20):
                continue
            m = np.zeros(np.ptp(r.cells, 0) + 13, np.uint8)
            i = r.cells - r.cells.min(0) + 6
            m[i[:, 0], i[:, 1]] = 1
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            hull = cv2.convexHull(np.concatenate(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]))
            if m.sum() > .9 * cv2.contourArea(hull):
                continue
            deep = cv2.distanceTransform(m, cv2.DIST_L2, 5)
            for low in range(4, 16):
                n, lab, st, _ = cv2.connectedComponentsWithStats((deep > low).astype(np.uint8), connectivity=4)
                big = [c for c in range(1, n) if deep[lab == c].max() > 1.35 * low and st[c, 4] > 30]
                if len(big) == 2:
                    d = np.stack([cv2.distanceTransform((lab != c).astype(np.uint8), cv2.DIST_L2, 5)[i[:, 0], i[:, 1]] for c in big])
                    P = [ride.Rider(r.cells[w], np.array([X0, Y0]) + (r.cells[w].mean(0)[::-1] + .5) * CELL, r.height[w], float(np.percentile(r.height[w], 97))) for w in (d[0] <= d[1], d[0] > d[1]) if w.sum() > 60]
                    if len(P) == 2:
                        new[k] = P
                        peak = min(deep[lab == c].max() for c in big)
                        clear |= {k} if low < .66 * peak and peak * CELL > .025 else set()                # two stout things with a narrow place between
                    break
        if not new:
            return L
        looks = [r.looks for r in L]
        every = [q for k, r in enumerate(L) for q in new.get(k, [r])]
        self.ride.portraits(every)
        for r, q in zip(L, looks):
            r.looks = q
        for k, P in new.items():
            if all(q.looks for q in P):
                for q in P:
                    q.size, q.palette = ride.Ride.size(q), self.palette_of(q)
                if k in clear or all(q.palette is not None for q in P) and alike.same_colours(P[0].palette, P[1].palette) < .55:
                    continue
            new[k] = [L[k]]
        return [q for k, r in enumerate(L) for q in new.get(k, [r])]

    def high_ones(self, L):
        """Pieces of something high that stand in the same place are one thing."""
        out = []
        for r in sorted(L, key=lambda r: -r.top):
            a = next((q for q in out if min(q.top, r.top) > .13 and max(q.top, r.top) > .15 and max(*q.size[:2], *r.size[:2]) < .20 and np.hypot(*(q.xy - r.xy)) < .065), None)
            if a is None:
                out.append(r)
                continue
            q = ride.Rider(np.r_[a.cells, r.cells], None, np.r_[a.height, r.height], 0.)
            q.xy = np.array([X0 + (q.cells[:, 1].mean() + .5) * CELL, Y0 + (q.cells[:, 0].mean() + .5) * CELL])
            q.top, q.size = float(np.percentile(q.height, 97)), None
            q.size, q.looks = ride.Ride.size(q), sorted(a.looks + r.looks, key=lambda v: -v[0])
            q.palette = self.palette_of(q, 6)
            out[next(i for i, v in enumerate(out) if v is a)] = q
        return out

    def one_piece(self, L):
        """Pieces of the same colours side by side, at least one of them small, are one thing with gaps in its map."""
        again = True
        while again:
            again = False
            for a in L:
                for b in L:
                    if a is b or len(a.cells) < len(b.cells) or len(b.cells) * CELL ** 2 > 2e-3 or np.abs(a.xy - b.xy).max() > .25 or ride.Ride.size(ride.Rider(np.r_[a.cells, b.cells], None, None, 0.))[0] > .20:
                        continue
                    A, B = a.cells[::3], b.cells[::3]
                    if np.sqrt(((A[:, None] - B[None]) ** 2).sum(-1).min()) * CELL > .018 or alike.same_colours(a.palette, b.palette) < .6:
                        continue
                    r = ride.Rider(np.r_[a.cells, b.cells], None, np.r_[a.height, b.height], 0.)
                    r.xy = np.array([X0 + (r.cells[:, 1].mean() + .5) * CELL, Y0 + (r.cells[:, 0].mean() + .5) * CELL])
                    r.top, r.size = float(np.percentile(r.height, 97)), None
                    r.size, r.looks = ride.Ride.size(r), sorted(a.looks + b.looks, key=lambda q: -q[0])
                    r.palette = self.palette_of(r, 6)
                    L = [c for c in L if c is not a and c is not b] + [r]
                    again = True
                    break
                if again:
                    break
        return L

    def now(self, r, i=0):
        """Where a rider is i steps from now."""
        return r.xy + [self.pace * (self.t + i), 0]

    # ---------- clearance ----------
    def relief(self, own=None):
        """Height maps of the belt with everything grown by the radius of a part of the arm."""
        h = np.zeros(self.ride.map.shape, np.float32)
        for r in self.lying:
            if r is not own:
                h[r.cells[:, 0], r.cells[:, 1]] = r.height
        out = {}
        for r in (.008, .012, .02, .028, .03, .035, .045, .05):
            k = 2 * int(np.ceil(r / CELL)) + 1
            out[r] = cv2.dilate(h, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        return out

    def depth_in(self, arm, poses, steps, maps, open_=None):
        """How deep (m) the arm gets into what rides below, worst over these poses. steps: how many steps from now each one is reached."""
        P, w, tip, R = kin.chains(arm, np.array(poses))
        w = list(np.asarray(w, float))
        if open_ is not None:
            P = np.concatenate([P] + [(tip + R[:, :, 1] * e * (o + .008) - R[:, :, 0] * b)[:, None] for o in (open_,) for e in (1, -1) for b in (0., .03)], 1)
            w += [.008] * 4
        worst = 0.
        for k in range(P.shape[1]):
            r = min(maps, key=lambda q: abs(q - w[k]))
            c = ((P[:, k, 0] - self.pace * (self.t + np.asarray(steps)) - X0) / CELL).astype(int)
            y = ((P[:, k, 1] - Y0) / CELL).astype(int)
            ok = (c >= 0) & (c < ride.NX) & (y >= 0) & (y < ride.NY)
            if ok.any():
                h = maps[r][y[ok], c[ok]]
                worst = max(worst, float(np.where(h > .004, h + TABLE - (P[ok, k, 2] - w[k]), 0.).max()))
        return worst

    def into_boxes(self, arm, poses, boxes, skip=0):
        """How deep the arm gets into boxes that stand still: [(low corner, high corner)]."""
        if not boxes:
            return 0.
        P, w, _, _ = kin.chains(arm, np.array(poses))
        P, w = P[:, skip:], w[skip:]
        worst = 0.
        for lo, hi in boxes:
            d = np.maximum(np.asarray(lo) - P, P - np.asarray(hi)).max(-1)
            worst = max(worst, float((w - d).max()))
        return worst

    # ---------- taking a thing that moves ----------
    def breadths(self, r):
        """[(height, half the width along the belt)] of something tall below its upper side, and its middle on the map: a camera that sees it
        come and go sees its walls too. Something wide at the top may be narrower further down."""
        rows, cols = r.cells[r.height > .75 * r.top].T
        if len(rows) < 12:
            return [], r.xy
        (y0, y1), (x0, x1) = (np.percentile(q, (1, 99)) + (0, 1) for q in (rows, cols))
        mid, m, out = np.array([(x0 + x1) / 2, (y0 + y1) / 2]), 6, []
        a, b = int(x0) - m, int(x1) + m
        if a < 0 or b > ride.NX:
            return [], r.xy
        for z in np.arange(.03, r.top - .03, .008):
            k = int(z / ride.ZBIN) + 3
            s = self.ride.count[max(int(y0) - m, 0):int(y1) + m, a:b, k - 1:k + 3].astype(float).sum((0, 2))
            e = np.flatnonzero(s > max(.12 * np.percentile(s, 95), 3))
            if len(e) > 6:
                out.append((float(z), max(mid[0] - a - e[0], e[-1] + 1 + a - mid[0]) * CELL))
        return out, np.array([X0, Y0]) + mid * CELL

    def side_grips(self, r):
        """Something tall and wide at the top is taken from the front, lower down where it may be narrower, the hand leaning."""
        a, b, c = ride.Ride.size(r)
        if c < .07 or not .04 < b < .116 or a > .155 or b < .074 and c < .10:
            return []
        g, mid = self.breadths(r)
        if not g:
            return []
        rim = max(h for z, h in g if z >= g[-1][0] - .01)
        out = []
        for z, half in g:
            if z > .032 and .3 * c < z < .6 * c and half < rim + .004:
                for u in np.deg2rad((-30, -15, 0, 15, 30, 45, -45, 60, -60, 90) if a < 1.25 * b else (-30, -15, 0, 15, 30)):         # something round also from the left or the right
                    out.append(dict(cost=.3 + .3 * (a > .13) + (12 if c < .13 else 50) * max(0., half - .036 + .002 * (c >= .13)) + 4 * abs(z - .5 * c) + .2 * min(abs(u), .8), at=mid, beyond=.014, z=z, angle=float(u), half=min(half, b / 2 - .004), open=.044, deep=.02, crown=c, leans=(45, 55, 65), pre=.11, rim=b / 2))         # from well before it: on the way in, the wide rim must not be under the fingers
        return out

    def waist_grips(self, r):
        """Something high and ragged, a figure on its stand: taken about two thirds up, in the middle of what is there on that level."""
        if r.top < .15:
            return []
        out = []
        for z in (.60 * r.top, .67 * r.top, .74 * r.top):
            k, c = int(z / ride.ZBIN) + 3, np.array(r.xy, float)
            for wide in (.075, .06, .05):                       # the middle, found by going nearer and nearer
                (j0, i0), (j1, i1) = (np.maximum(((c + s * wide - [X0, Y0]) / CELL).astype(int), 0) for s in (-1, 1))
                m = self.ride.count[i0:i1, j0:j1, k - 2:k + 3].sum(2).astype(float)
                m *= m > .25 * np.percentile(m, 99.5) if m.size else 0
                if m.sum() < 60:
                    break
                y, x = np.nonzero(m)
                w, p = m[y, x], np.array([X0, Y0]) + (np.c_[x + j0, y + i0] + .5) * CELL
                span = lambda d, u: np.interp(u * w.sum(), np.cumsum(w[np.argsort(p @ d)]), np.sort(p @ d))
                c = np.array([np.mean(span(d, np.array([.1, .5, .9]))) for d in np.eye(2)])
            else:
                for a in np.arange(12) * np.pi / 12:
                    d = np.array([np.cos(a), np.sin(a)])
                    lo, hi = span(d, np.array([.08, .92]))
                    half = (hi - lo) / 2 + .004
                    if half < .036:
                        out.append(dict(cost=.5 + 6 * half + 3 * abs(z - .67 * r.top), at=c + d * ((lo + hi) / 2 - c @ d), z=float(z), angle=float(a), half=half, open=.044, deep=.03, crown=r.top, leans=(15, 30, 45)))
        return sorted(out, key=lambda g: g["cost"])[:15]

    def ring_grips(self, r):
        """Something flat and too wide for the hand, with a dark hole in it: one finger goes into the hole."""
        a, b, c = ride.Ride.size(r)
        if b < .074 or a > .13 or not .02 < c < .07 or not r.looks:
            return []
        _, tj, w, _ = r.looks[0]
        rgb = next(f[1] for f in self.ride.frames if f[0] == tj)
        y, x = np.nonzero(w)
        s = np.s_[y.min():y.max() + 1, x.min():x.max() + 1]
        L = alike.lab(cv2.GaussianBlur(rgb[s], (3, 3), 0))[..., 0]
        lit = (w[s] & (L > .72 * np.percentile(L[w[s]], 75))).astype(np.uint8)          # its upper side, without the shadow beside it
        full = np.zeros_like(lit)
        cv2.drawContours(full, [max(cv2.findContours(lit, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)], -1, 1, -1)
        deep = cv2.distanceTransform(np.pad(full, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        dark = ((lit == 0) & (deep > .4 * deep.max())).astype(np.uint8)
        n, _, st, cen = cv2.connectedComponentsWithStats(cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), connectivity=4)
        best = max(range(1, n), key=lambda i: st[i, 4], default=None)
        if best is None or not .008 < st[best, 4] / full.sum() < .15 or st[best, 4] < .5 * st[best, 2] * st[best, 3]:
            return []
        hole = kin.HEAD.unproject(cen[best] + [x.min(), y.min()], TABLE + .7 * c)[:2] - [self.ride.v * tj, 0]
        cells = np.array([X0, Y0]) + (r.cells[r.height > .4 * c][:, ::-1] + .5) * CELL - hole
        ang, far = np.arctan2(cells[:, 1], cells[:, 0]), np.hypot(*cells.T)
        edge = [np.percentile(far[np.abs((ang - u + np.pi) % (2 * np.pi) - np.pi) < .3], 97) if (np.abs((ang - u + np.pi) % (2 * np.pi) - np.pi) < .3).sum() > 5 else np.nan for u in np.arange(12) * np.pi / 6]
        e = float(np.nanmedian(edge))
        self.log(event="ring", hole=hole - r.xy, edge=e)
        if not .035 < e < .07:
            return []
        return [dict(cost=.3 + 10 * abs(q - e), at=hole + (e + .007) / 2 * np.array([np.cos(u), np.sin(u)]), z=.5 * c, angle=float(u), half=(e - .007) / 2, open=(e - .007) / 2 + .005, deep=.5 * c, crown=c, leans=(0,))
                for u, q in zip(np.arange(12) * np.pi / 6, edge) if np.isfinite(q)]

    def catch(self, r, arms, spots, starts, lift=.16, back=0., ahead=.10, boxes=(), most=40, tries=36, still=None):
        """Path of one hand that takes the rider r while it moves, None if there is none. starts: (joints, opening, steps until free) per arm.
        still: points of something in the air near by that neither the arm nor the thing may touch."""
        body = solid(r)[::4] if still is not None else None
        h, corner = cells_of(r)
        G = grips(h, CELL)
        S = [dict(g, at=g["at"] - corner) for g in self.side_grips(r) + self.ring_grips(r) + self.waist_grips(r)]
        if not G and not S:
            return None
        v, J = self.pace, []
        for g in S + G[:most]:
            p0 = np.r_[corner + g["at"], TABLE + (g["z"] - .002 if g["z"] > .008 else 0.)]            # something thin is taken with the fingers just above the belt

            o = np.array([np.cos(g["angle"]), np.sin(g["angle"]), 0])
            for arm in arms:
                free = starts[arm][2]
                for xm in spots:
                    n = int((xm - p0[0]) / v - self.t)
                    if n < free + 24 or n > 200:
                        continue
                    out = np.r_[xm, p0[1]] - kin.BASE[arm][:2]
                    side = np.cross(UPW, o)
                    side = side if side[:2] @ out > 0 else -side
                    for b in np.deg2rad(g.get("leans", (0, 15, 30, 45) if g["z"] > .04 else (0, 15, 30))):
                        at = p0 + g.get("beyond", 0.) * side
                        past = (g["crown"] - g["z"]) * np.tan(b) - g.get("beyond", 0.)                # where the fingers go past the height of its rim: that part of it must fit between them
                        tight = np.sqrt(max(0., g.get("rim", 0.) ** 2 - past ** 2)) if past > 0 else g.get("rim", 0.)
                        for s in (1, -1):
                            M = frame(-np.cos(b) * UPW + np.sin(b) * side, s * o)
                            for nearer in ((0., .06) if back else (0.,)):               # far out the hand gets up only on its way back to the robot
                                J.append((40 * g["cost"] + 3000 * max(0., tight - .033) + .12 * n + 14 * b + 25 * max(0., np.linalg.norm(out) - .5) + 60 * nearer, n, arm, at, M, g, back + nearer))
        if not J:
            return None
        J = sorted(J, key=lambda j: j[0])[:4200]
        good = np.zeros(len(J), bool)
        for first in range(0, len(J), 700):                 # the cheap ways may all be out of reach
            if good.sum() > 40:
                break
            for arm in arms:
                I = [i for i, j in enumerate(J[:first + 700]) if j[2] == arm and i >= first]
                if not I:
                    continue
                T = lambda j, k: j[3] + [v * (self.t + j[1] + k), 0, 0]
                Q = [T(J[i], -9) - J[i][5].get("pre", .07) * J[i][4][:, 0] for i in I] + [T(J[i], 4) for i in I] + [T(J[i], 9) + [min(13 * v, ahead), -J[i][6], lift] for i in I]
                good[I] = reachable(arm, Q, [J[i][4] for i in I] * 3).reshape(3, -1).all(0)
        ways = len(J)
        J = [j for j, k in zip(J, good) if k]
        if len(J) < 5:
            self.log(event="hard_to_reach", grips=len(G), ways=ways, reach=len(J), now=self.now(r))
        maps, mine = self.relief(r), self.relief()
        best, done, late, why = None, 0, [], {}
        for c, n, arm, p0, M, g, back in J[:6 * tries]:
            if best is not None and c > best[0] or done >= tries:
                break
            if any(n <= m and arm == a and np.abs(M - N).max() < .3 and np.abs(p0 - q)[1:].max() < .03 for m, a, N, q in late):
                continue                                          # hardly another way was too slow already
            q, o0, free = starts[arm]
            D = g.get("pre", .07)
            nd, nl = int(round(9 * D / .07)), 26
            T = lambda i: p0 + [v * (self.t + i + LEAD), 0, 0]
            slow = lambda u: (u - u * u / 2) * nl
            op = grip(g["open"])
            for high in (0., .08):
                nh = int(np.ceil(high / .012))
                p = Path(arm, q, o0)
                p.quick = True
                p.hold(free)
                pre = -D * M[:, 0] + [0, 0, high]
                p.go(T(n - nd - nh) + pre, M, op)
                if not p.ok or len(p) > n - nd - nh:
                    if p.ok and not high:
                        late.append((n, arm, M, p0))
                    why[p.why or "late"] = why.get(p.why or "late", 0) + 1
                    continue
                p.hold(n - nd - nh - len(p))
                for i in range(nh):
                    p.pose(T(len(p) + 1) - D * M[:, 0] + [0, 0, high * (1 - (i + 1) / nh)], M, op)
                for i in range(nd):
                    p.pose(T(len(p) + 1) - D * M[:, 0] * (1 - (i + 1) / nd), M, op)
                for i in range(SETTLE):
                    p.pose(T(len(p) + 1), M, op)
                for i in range(6):
                    p.pose(T(len(p) + 1), M, op * (1 - (i + 1) / 6))
                for i in range(3):
                    p.pose(T(len(p) + 1), M, 0.)
                b0 = len(p)
                for i in range(nl):
                    u = (i + 1) / nl
                    p.pose(T(b0) + [min(v * slow(u), ahead), -back * u * u, lift * u * u * (3 - 2 * u)], M, 0.)
                if not p.ok:
                    why[p.why] = why.get(p.why, 0) + 1
                    continue
                done += .5
                I = [k for k in range(free, len(p), 3) if k < b0 - 7 - nd] + [b0 - 10, b0 - 5, b0 + 6, b0 + 14, len(p) - 1]
                Q = [p.out[k][0] for k in I]
                hit = self.depth_in(arm, Q, I, maps, g["open"])
                W = [k for k in I if k < b0 - 9 - nd]                    # nor must the waiting hand be in its own way
                own = self.depth_in(arm, [p.out[k][0] for k in W], W, mine, g["open"]) if W else 0.
                box = self.into_boxes(arm, Q, boxes)
                air = 0.
                if still is not None:
                    up = [p.out[k][0] for k in range(b0, len(p), 4)] + [p.out[-1][0]]
                    air = float(self.into_points(arm, Q + up, still).max())
                    tips = kin.chains(arm, np.array(up))[2]
                    air = max(air, max(.02 - float(np.sqrt(((body[:, None] - p0 + [0, 0, TABLE] + x - still[None]) ** 2).sum(-1).min())) for x in tips))
                low = 0.
                if max(g.get("leans", (0,))) > 30:                                      # a leaning hand is near the belt
                    P, w, _, _ = kin.chains(arm, np.array([p.out[k][0] for k in range(max(b0 - 18, 0), b0, 3)]))
                    low = float((w - P[..., 2] + TABLE)[:, 9:].max())
                e = 3000 * max(0., low) + 1500 * air + c + 3000 * max(0., hit - .004) + 3000 * max(0., own - .002) + 6000 * max(0., box - .008) + 3 * bool(high)
                if best is None or e < best[0]:
                    best = e, p, arm, g, b0, M, n, (hit, own, box, air), p0
                if e <= c + 5:
                    break
        if best is None:
            self.log(event="no_way", ways=len(J), why=dict(sorted(why.items(), key=lambda w: -w[1])[:4]), now=self.now(r))
            return None
        e, p, arm, g, b0, M, n, bad, p0 = best
        self.log(event="catch", arm=arm, at=r.xy, now=self.now(r), steps=n, cost=e, hits=[round(float(q), 4) for q in bad], tip=p0[:2] - r.xy, grip=[g["z"], g["angle"], 2 * g["half"], g["deep"], g["cost"]], lean=float(np.degrees(np.arccos(np.clip(-M[2, 0], -1, 1)))))
        return dict(path=p, arm=arm, grip=g, closed=b0, M=M, tip=np.r_[p0[:2], g["z"]], cost=e)

    def missed(self, r, near=1, arm=None):
        """Is it still on the belt where it would be by now? None: that place cannot be seen. near: pixels it may have been pushed."""
        P = solid(r, 2)
        P = P[P[:, 2] > .4 * r.top] + [self.pace * self.t, 0, TABLE]
        uv = np.int32(np.round(kin.project(P)))
        uv = uv[(uv[:, 0] >= 0) & (uv[:, 0] < 640) & (uv[:, 1] >= 0) & (uv[:, 1] < 480)]
        if not len(uv):
            return None
        if arm is not None:                                    # a hand that is seen over that place: what it holds would be taken for what was left there
            tip = kin.project(kin.chains(arm, np.array([self.last()[0][arm]]))[2].reshape(-1, 3)[:1])[0]
            if np.hypot(*(uv - tip).T).min() < 45:
                return None
        m, see = np.zeros((480, 640), bool), self.ride.frames[-1][2]
        m[uv[:, 1], uv[:, 0]] = True
        m &= see & ride.ZONE
        if m.sum() < 60:
            return None
        rgb = self.ride.frames[-1][1]
        there = self.ride.fore(rgb, see)[0] & (cv2.dilate(m.astype(np.uint8), np.ones((near, near), np.uint8)) > 0)
        if there.sum() < .5 * m.sum():
            return False
        return r.palette is None or alike.same_colours(r.palette, alike.palette(alike.dressed(rgb, there, self.ride.background()))) > .35

    # ---------- a container ----------
    @staticmethod
    def vessel(r):
        """Rim height, the rectangle its rim makes (map cells), its handle (whatever goes higher than the rim) and the corner of the map."""
        h, corner = cells_of(r)
        top = np.nan_to_num(h, nan=0.)
        m = cv2.morphologyEx((top > .02).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        rim = m & (cv2.erode(m, np.ones((7, 7), np.uint8)) == 0)
        zr = float(np.median(top[(rim > 0) & (top > .5 * np.percentile(top[top > 0], 80))]))                # its walls end here; a handle goes higher
        y, x = np.nonzero(np.abs(top - zr) < .022)
        rect = cv2.minAreaRect(np.float32(np.c_[x, y]))
        full = cv2.fillConvexPoly(np.zeros(top.shape, np.uint8), np.int32(np.round(cv2.boxPoints(rect))), 1)
        return top, corner, zr, rect, full, cv2.morphologyEx(np.uint8(top > zr + .022), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0

    def known_rim(self, r):
        """How much of the rectangle of its rim has really been seen at that height."""
        top, _, zr, rect, _, _ = self.vessel(r)
        c = cv2.boxPoints(rect)
        near = cv2.dilate(np.uint8(np.abs(top - zr) < .022), np.ones((9, 9), np.uint8))
        P = np.concatenate([c[i] + np.linspace(0, 1, 40)[:, None] * (c[(i + 1) % 4] - c[i]) for i in range(4)])
        P = np.int32(np.clip(P, 0, [top.shape[1] - 1, top.shape[0] - 1]))
        return float(near[P[:, 1], P[:, 0]].mean())

    def rims(self, r, step=5):
        """Points of the walls and the handle of a container, as it stands on the belt."""
        top, corner, zr, rect, full, handle = self.vessel(r)
        y, x = np.nonzero(full & (cv2.erode(full, np.ones((9, 9), np.uint8)) == 0))
        Y, X = np.nonzero(handle)
        P = np.r_[np.c_[np.repeat(np.c_[x, y][::step], 3, 0), np.tile([zr, zr * .7, zr * .4], len(x[::step]))], np.c_[X, Y, top[Y, X]][::step]]
        return np.c_[corner + (P[:, :2] + .5) * CELL, P[:, 2]]

    def handle_of(self, r):
        """Points of whatever goes higher than the rim."""
        top, corner, zr, _, _, handle = self.vessel(r)
        Y, X = np.nonzero(handle)
        return np.c_[corner + (np.c_[X, Y] + .5) * CELL, top[Y, X]][::3]

    @staticmethod
    def into_points(arm, poses, B):
        """How deep (m) the arm gets into some points, at each pose. B: points, the same for all poses or one set for each."""
        P, w, _, _ = kin.chains(arm, np.array(poses))
        if not np.size(B):
            return np.zeros(len(P))
        B = np.broadcast_to(B, (len(P), *np.shape(B)[-2:]))
        return np.array([float((w - .006 - np.sqrt(((p[:, None] - b[None]) ** 2).sum(-1)).min(1)).max()) for p, b in zip(P, B)]).clip(0)

    def walls(self, r):
        """Places on the rim of an open container where a hand can hold one of its walls: [(belt place, height of the rim, normal pointing outwards, distance from its middle)]."""
        top, corner, zr, ((cx, cy), (a, b), w), _, handle = self.vessel(r)
        y, x = np.nonzero(np.abs(top - zr) < .022)
        out = []
        for k in range(4):
            t = np.deg2rad(w + 90 * k)
            nrm, along, reach = np.array([np.cos(t), np.sin(t)]), np.array([-np.sin(t), np.cos(t)]), (a if k % 2 == 0 else b) / 2
            u, s = (np.c_[x, y] - [cx, cy]) @ nrm, (np.c_[x, y] - [cx, cy]) @ along
            Y, X = np.nonzero(handle)
            U, S = (np.c_[X, Y] - [cx, cy]) @ nrm, (np.c_[X, Y] - [cx, cy]) @ along
            for at in np.arange(-.14, .1401, .01) / CELL:
                w_ = (np.abs(s - at) < .012 / CELL) & (u > reach - .035 / CELL)
                if w_.sum() < 12:
                    continue
                if ((np.abs(S - at) < .048 / CELL) & (np.abs(U - reach) < .06 / CELL)).any():             # the handle
                    continue
                q = np.percentile(u[w_], (15, 85))
                c = np.array([cx, cy]) + nrm * q.mean() + along * at + .5
                out.append((corner + c * CELL, zr, nrm, abs(at) * CELL, corner + (np.array([cx, cy]) + .5) * CELL))
        return out

    def hold_up(self, r, arm, start, high):
        """One hand takes a container by a wall while it rides past, and holds it up in front of the robot. Returns a dict with the path."""
        W = self.walls(r)
        seen = self.known_rim(r)
        if seen < (.75 if self.t < 45 and self.now(r)[0] < -.05 else .5):                        # not enough of it seen yet
            self.log(event="rim", seen=seen)
            return None
        zr, self.rim_seen = self.rim_seen, self.vessel(r)[2]
        if zr is None or abs(zr - self.rim_seen) > .012:               # measured twice alike, or it may be the handle that is taken for the rim
            return None
        above, poor = self.handle_of(r), None
        v, C = self.pace, []
        other = kin.BASE["left" if arm == "right" else "right"][:2] - kin.BASE[arm][:2]
        q, g, free = start
        for at, zr, nrm, off, mid in W:
            if nrm @ other > .3 * np.linalg.norm(other):                     # the far wall is for the other hand
                continue
            if off > .10 or round(off * 100) % 2:
                continue
            for b in np.deg2rad((28, 40)):
                fwd = np.array([-nrm[1], nrm[0]])
                fwd = fwd if fwd[1] > 0 else -fwd
                for s in (1, -1):
                    M = frame(np.r_[np.sin(b) * fwd, -np.cos(b)], np.r_[s * nrm, 0])
                    p0 = np.r_[at, TABLE + zr - .045]
                    for xm in np.arange(-.10, .62, .03):
                        n = int((xm - p0[0]) / v - self.t)
                        if free + 24 <= n < 170:
                            C.append((n + 700 * off + 60 * abs(b - .49) + 40 * max(0, nrm @ np.array([0, -1.])), n, p0, M, mid))
        if not C:
            return None
        T = lambda c, k: c[2] + [v * (self.t + c[1] + k), 0, 0]
        up = lambda c: np.r_[c[2][:2] - c[4] + PLACE, c[2][2] + high]
        out = lambda c: c[3][:, 1] * np.sign(c[3][:2, 1] @ (c[2][:2] - c[4]))                            # from the inside of the wall to the outside
        level = lambda c: about(np.cross(UPW, out(c)), SLOPE) @ c[3]                                     # the hand turned so that the bottom is level again
        ok = reachable(arm, [T(c, 0) for c in C], [c[3] for c in C])
        C = sorted([c for c, k in zip(C, ok) if k], key=lambda c: c[0])
        some = len(C)
        for w, turn in ((lambda c: T(c, -10) + [0, 0, .10], lambda c: c[3]), (lambda c: T(c, 24) + [0, 0, high], lambda c: c[3]), (up, level)):
            C = [c for c, k in zip(C, reachable(arm, [w(c) for c in C], [turn(c) for c in C])) if k]
        self.log(event="walls", n=len(W), rim=W[0][1], ways=some, reach=len(C))
        for c in C[:40]:
            n, nd, M = c[1], 10, c[3]
            at = lambda i: c[2] + [v * (self.t + i + LEAD), 0, 0]
            p = Path(arm, q, g)
            p.quick = True
            p.hold(free)
            p.go(at(n - nd) + [0, 0, .10], M, 1.)
            if not p.ok or len(p) > n - nd:
                continue
            p.hold(n - nd - len(p))
            for i in range(nd):
                p.pose(at(len(p) + 1) + [0, 0, .10 * (1 - (i + 1) / nd)], M, 1.)
            for i in range(SETTLE):
                p.pose(at(len(p) + 1), M, 1.)
            for i in range(6):
                p.pose(at(len(p) + 1), M, 1. - (i + 1) / 6)
            for i in range(3):
                p.pose(at(len(p) + 1), M, 0.)
            b0 = len(p)
            for i in range(16):
                p.pose(at(len(p) + 1) + [0, 0, high * (i + 1) / 16], M, 0.)
            p.line(up(c), level(c), 0., v=.008)
            p.hold(4)
            if p.ok:
                I = list(range(n - nd, b0, 3))                 # the hand must not come down on the handle
                hit = float(self.into_points(arm, [p.out[i][0] for i in I], np.stack([above + [v * (self.t + i + LEAD), 0, TABLE] for i in I])).max())
                if poor is None or hit < poor[0]:
                    poor = hit, p, b0, c, n
                if hit < .006:
                    break
        if poor is None:
            return None
        hit, p, b0, c, n = poor
        self.log(event="hold_up", arm=arm, steps=n, all=len(p), at=c[2], rim=W[0][1], off=c[2][:2] - c[4], hit=hit)
        return dict(path=p, closed=b0, shift=np.r_[PLACE - c[4], high], rim=W[0][1], mid=c[4])

    def opening(self, r):
        """The roomiest place of a container to let something fall into: (belt place, distance to the next wall or handle)."""
        _, corner, _, _, full, handle = self.vessel(r)
        inner = cv2.erode(full, np.ones((9, 9), np.uint8)) & ~cv2.dilate(handle.astype(np.uint8), np.ones((3, 3), np.uint8)) & 1
        d = cv2.distanceTransform(np.pad(inner, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        y = np.arange(d.shape[0])[:, None]
        y, x = np.abs(y - np.nonzero(full)[0].mean()), np.abs(np.arange(d.shape[1])[None] - np.nonzero(full)[1].mean())
        best = np.unravel_index((np.minimum(d, .075 / CELL) - .35 * y - .2 * x + (2. / CELL * .01) * (np.arange(d.shape[0])[:, None] < np.nonzero(full)[0].mean())).argmax(), d.shape)                 # near the middle, on the robot's side: it is never held quite as planned
        return corner + (np.array([best[1], best[0]]) + .5) * CELL, float(d[best]) * CELL

    def let_fall(self, got, thing, box, held, boxes=()):
        """Carry what is held over the opening of the container that is held up, and let go."""
        p0, M = got["path"], got["M"]
        spot, room = self.opening(box)
        spot = spot + held["shift"][:2]
        rim = TABLE + held["rim"] + held["shift"][2]
        H = (solid(thing) - got["tip"]) @ M
        B = self.rims(box) + [*held["shift"][:2], held["shift"][2] - .012 + TABLE]
        C = []
        for lean in np.deg2rad((10, 25, 40, 55, 70)):
            for az in np.deg2rad((0, -30, -60, 30, 60)):
                a = np.array([np.sin(lean) * np.sin(-az), np.sin(lean) * np.cos(az), -np.cos(lean)])
                s = np.cross(UPW, a) / np.linalg.norm(np.cross(UPW, a))
                for roll in np.deg2rad(np.arange(0, 360, 45)):
                    D = frame(a, np.cos(roll) * s + np.sin(roll) * np.cross(a, s))
                    Y = H @ D.T
                    lo, hi = np.percentile(Y, 1, 0), np.percentile(Y, 99, 0)
                    over = max(0., np.hypot(*(hi - lo)[:2]) / 2 - room)
                    t = np.r_[spot - (lo + hi)[:2] / 2, rim + .03 - lo[2]]
                    t[2] = max(t[2], rim + .02)
                    turn = np.linalg.norm(kin.rotvec(D @ M.T))
                    for more in (0., .035):
                        C.append((turn + 6 * max(0., t[2] + more - 1.02) + 4 * max(0., hi[2] - lo[2] - .08) + 20 * over, t + [0, 0, more], D, Y[::max(1, len(Y) // 150)]))
        C.sort(key=lambda c: c[0])
        C = C[:200]
        ok = reachable(got["arm"], [c[1] for c in C], [c[2] for c in C])
        best, tried = None, 0
        way = 1 if got["arm"] == "right" else -1
        for (c, t, D, Y), k in zip(C, ok):
            if not k:
                continue
            for fast, up in ((.02, .045), (.015, .045), (.02, .02), (.015, .02)):             # well over the wall, then down; what is held near its edge does not stand a quick turn
                r = p0.copy()
                pre = np.array([way * max(way * (t[0] + way * .16), abs(PLACE[0]) + .22), t[1] - .015, t[2] + up])
                r.go(pre, D, 0., vmax=fast)
                r.line(t + [0, 0, up], D, 0., v=.009)
                r.line(t, D, 0., v=.008)
                r.hold(4)
                r.hold(6, 1.)
                r.line(t - .07 * D[:, 0] + [0, 0, .02], D, 1., v=.012)
                r.line(pre + [0, 0, .02], D, 1., v=.012)
                if r.ok:
                    break
            if not r.ok:
                continue
            tried += 1
            over = t + [0, 0, up]
            near = min(np.sqrt(((Y[:, None] + p - B[None]) ** 2).sum(-1).min()) for p in [*(pre + (over - pre) * u for u in np.linspace(0, 1, 8)), t])        # what is carried must not touch them either
            Q = r.out[len(p0)::3]
            P, w, tip, _ = kin.chains(got["arm"], np.array([s[0] for s in Q]))
            d = np.sqrt(((P[:, :, None] - B[None, None]) ** 2).sum(-1)).min(2)                    # from every part of the arm to the walls
            hit = max(0., float((w - .006 - d).max()))
            hit = max(hit, self.into_boxes(got["arm"], [s[0] for s in Q], boxes) - .008)
            hit = max(hit, .014 - near)
            cost = c + len(r) / 60 + 60 * hit
            if best is None or cost < best[0]:
                best = cost, r, hit, t
            if hit <= 0 or tried > 20:
                break
        if best is None:
            return None
        self.log(event="let_fall", over=spot, room=room, hit=best[2], tip=best[3], steps=len(best[1]) - len(p0))
        return best[1]

    # ---------- the whole thing ----------
    def on_belt(self, text):
        k = self.belt_task(text)
        self.log(event="belt_task", **k)
        self.rim_seen = None
        self.ride, self.pace, self.lane = ride.Ride(), None, {a: [] for a in ARMS}
        box, held, photo, got, seen_first, extra, empty = None, None, None, None, None, (), 0
        met = []                                               # belt places of all the things looked at so far
        keeper = "right"                                       # things come from the left: that hand picks, the other one holds
        hold_far = max(k["far"] or .08, .08) + .05
        self.belt_look()
        self.aside()
        for q, g in self.queue:                                # looking goes on while the arms get out of the way
            for a in ARMS:
                self.lane[a].append((q[a], g[a]))
        self.queue = []
        self.shift()
        yield
        boxes, paces = [], []
        T0 = -99
        while self.t < 690:
            self.belt_look(extra)
            R = self.ride
            v = R.measure_speed(most=3)
            if v:                                              # a belt keeps its speed: one measure among arms and a container in the air does not change it
                paces.append(v)
                self.pace = float(np.median(paces))
            if k["which"] == "photo" and photo is None and self.t < 200:
                photo = alike.shown(self.picture(), R.frames[max(0, len(R.frames) - 4)][1]) if len(R.frames) > 3 else None
                if photo is not None:
                    self.log(event="photo", shape=photo["shape"], box=photo["box"])
                    x = kin.unproject(photo["box"].astype(float), TABLE + .15)[:, 0]
                    boxes = [((x.min() - .012, -.405, TABLE), (x.max() + .012, -.33, TABLE + .165))]
            if self.pace and got is None and (self.t % 10 == 0 or k["up"] and not held and self.t < 200):
                L = self.belt_things()
                if k["up"] and held is None and not self.lane[keeper]:
                    box = self.container(L) or box                  # seen better with every look
                if k["up"] and box is not None and held is None and not self.lane[keeper]:
                    held = self.hold_up(box, keeper, (*[v[keeper] for v in self.last()], 0), hold_far)
                    if held:
                        self.lane[keeper] = list(held["path"].out)
                        held["from"] = self.t + held["closed"]
                        B = solid(box, 9)
                        held["walls"] = self.rims(box) + [*held["shift"][:2], held["shift"][2] - .012 + TABLE]
                        held["pts"] = B + [*held["shift"][:2], held["shift"][2] + TABLE]
                if held:                                       # the container covers a part of the picture once it is held
                    extra = held["pts"] if self.t > held["from"] else ()
                things = [r for r in L if r is not box and (box is None or abs(r.xy[0] - box.xy[0]) > .16) and max(r.size[:2]) < .30]
                if k["which"] == "again":
                    if L and not empty and R.since < 0:           # seen again and again, with the speed known better each time
                        if seen_first is None or self.t % 50 == 0:
                            self.log(event="first", xy=L[0].xy, size=L[0].size)
                        seen_first = L[0]
                    things = [r for r in things if r.xy[0] < seen_first.xy[0] - .12] if seen_first is not None else []
                things = [r for r in things if (r.size[1] > .03 or r.size[2] < 5.5 * r.size[1]) and (r.size[1] > .025 or r.size[2] > .015)]                      # nothing so slim stands on a moving belt: a bit of an arm or of a handle; nor can a crumb be told from a shadow
                S = []
                for r in things:
                    if r.pairs < 3 or self.now(r)[0] < -.50 or not R.there(r):
                        continue
                    S.append((self.meant(k, r, photo, seen_first), r))
                if S:
                    self.log(event="belt", pace=self.pace, things=[dict(now=self.now(r), size=r.size, like=s) for s, r in S])
                late = -.355 if k["up"] else .05                # soon out of reach: then the best so far will have to do
                top = max([s for s, r in S if self.now(r)[0] < (-.15 if k["up"] else .30)], default=0.)       # one that is more like it is on its way: leave the others alone
                early = (.75 if k["which"] == "photo" else .68) if all(r.pairs >= 5 and r.looks[0][3] for s, r in S) else .9                   # something has just come into view: have a look at it first
                area = lambda r: r.size[0] * r.size[1]                 # beside something bigger that is only just coming into view: a part of it, maybe
                S = [(s, r) for s, r in S if not any(q.pairs < 3 and area(q) > 1.5 * area(r) and np.hypot(*(q.xy - r.xy)) < q.size[0] / 2 + r.size[0] / 2 + .02 for q in things)]
                S = [(s, r) for s, r in S if r.pairs >= (5 if k["up"] else 3) and r.looks[0][3]]          # seen well enough to tell it from what lies beside it
                rest = sorted([s for s, r in S], reverse=True)[1:]
                for s, r in S:
                    if r.size[1] > .02 and min((np.hypot(*(r.xy - q)) for q in met), default=9) > .06:
                        met.append(r.xy.copy())
                def bar(r):                                    # hard to please at first, less so with every thing that has gone by
                    if self.now(r)[0] < late:
                        return early
                    if k["which"] != "photo" or not k["up"]:                         # not much like it: as long as there is time, the right one may still come
                        clear, soon = len(rest) > 1 and top > 2.2 * rest[0], self.now(r)[0] > .08       # clear: nothing else is anything like it
                        return (.22 if clear else .32) if soon else .42 if clear else .5
                    return max(.12, .5 * .87 ** sum(q[0] > r.xy[0] + .05 for q in met))
                S = [(s, r) for s, r in S if s > max(bar(r), top - .02) and self.now(r)[0] < .30]
                S = [(s, r) for s, r in S if k["up"] or self.now(r)[0] > -.27]                  # where both hands get to it
                if S and (not k["up"] or held is not None) and self.t > T0 + 9:
                    s, r = max(S, key=lambda v: v[0])
                    T0 = self.t
                    arms = [keeper == "right" and "left" or "right"] if held else list(ARMS)
                    st = {a: (*[v[a] for v in self.last()], len(self.lane[a])) for a in arms}
                    if held:
                        got = self.catch(r, arms, (-.22, -.19, -.16, -.27, -.13, -.245, -.31, -.35), st, lift=.10, back=.06, ahead=.06, boxes=boxes, still=held["walls"])
                    else:
                        got = self.catch(r, arms, np.arange(-.34, .35, .04), st, lift=.17, boxes=boxes)
                    if got and got["cost"] > (110 if k["up"] else 120 if self.now(r)[0] < 0 else 200) and self.now(r)[0] < (-.30 if k["up"] else .10):
                        got = None                                 # a poor way to take it; the next look may show a better one
                    if got:
                        path = got["path"]
                        if held:
                            path = self.let_fall(got, r, box, held, boxes) or path
                        self.lane[got["arm"]] += path.out
                        got["till"] = self.t + len(path.out)
                        got["check"] = self.t + got["closed"] + (26 if held else 36)
                        got["thing"] = r
            if got is not None and "check" in got and self.t >= got["check"]:
                a = got["arm"]
                left = self.missed(got["thing"], 1 if held else 25, a if held else None)
                if left and not got.get("twice"):                    # what is held may hide the place for a moment: look twice
                    got["twice"], got["check"], left = True, got["check"] + 10, None
                    self.shift()
                    yield
                    continue
                if left is not None or self.t > got["check"] + 20:
                    self.log(event="in_hand", left_behind=left, now=self.now(got["thing"]))
                    got.pop("check")
                if left and empty < 2 and self.t < 560:                 # nothing in the hand: look again from here on
                    empty += 1
                    self.lane[a] = []
                    q = Path(a, self.last()[0][a], 1.)
                    q.joints(ASIDE[a], 1.)
                    self.lane[a] = list(q.out)
                    self.ride.forget(self.t)
                    got = None
            if got is not None and self.t > got["till"] + 40 and not any(self.lane.values()):
                break
            self.shift()
            yield
        self.done = True

    def shift(self, n=5):
        """The next steps of both arms, side by side."""
        q, g = self.last()
        for _ in range(n):
            q, g = dict(q), dict(g)
            for a in ARMS:
                if self.lane[a]:
                    q[a], g[a] = self.lane[a].pop(0)
            self.queue.append((q, g))

    @staticmethod
    def container(L):
        """The one that is made to put things into: the largest one, if it is large."""
        L = [r for r in L if min(r.size[:2]) > .10 and max(r.size[:2]) > .18 and r.pairs >= 1]
        return max(L, key=lambda r: r.size[0] * r.size[1], default=None)

    def meant(self, k, r, photo, first):
        """0..1: is this the one that is asked for?"""
        if r.palette is None:
            return 0.
        if k["which"] == "photo":
            return alike.suits(photo, r.colours, r.size, r.looks[0][2]) if photo is not None else 0.
        if k["which"] == "again":
            if first is None or first.palette is None:
                return 0.
            a, b = np.array(first.size), np.array(r.size)
            return alike.same_colours(first.palette, r.palette) * float(np.exp(-.5 * (np.abs(np.log(a / b)) / np.array((.35, .45, .5))).clip(0, 3).mean() ** 2))
        return 1.
