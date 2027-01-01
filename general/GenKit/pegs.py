"""Long things into openings: find the openings of the goal, take the thing near its thick end, bring it upright over one that fits, let it down."""
import itertools

import cv2
import numpy as np

from . import holes, kin
from .base import ARMS, SEEDS, chain, solve, together
from .hands import grip

TABLE = .765
Z = np.array([0, 0, 1.])


def ends(pts):
    """(direction from the thin to the thick end, length, width of the body, middle) of a long footprint."""
    m = pts.mean(0)
    w, V = np.linalg.eigh(np.cov((pts - m).T))
    a = V[:, 1]
    n = np.array([-a[1], a[0]])
    u, v = (pts - m) @ a, (pts - m) @ n
    lo, hi = np.percentile(u, (.5, 99.5))
    L = hi - lo
    span = lambda p, q: [np.ptp(np.percentile(v[s], (3, 97))) for s in [(u > lo + p * L) & (u < lo + q * L)] if s.sum() > 5] or [0.]
    first, last = [float((s.sum())) / max(len(u), 1) for s in (u < lo + .3 * L, u > hi - .3 * L)]
    if first > last:
        a, u, lo, hi = -a, -u, -hi, -lo
        v = -v
    body = float(np.median([span(p, p + .1)[0] for p in (.3, .4, .5, .6)]))
    return a, float(L), body, m + a * (lo + hi) / 2 + np.array([-a[1], a[0]]) * float(np.median(v)), abs(first - last)


def taper(pts):
    """Radii of a round lying thing near its thin end and at its thickest: it rests on both, so its axis rises towards the thick end."""
    a, L, w, mid, _ = ends(pts)
    u, v = (pts - mid) @ a + L / 2, (pts - mid) @ np.array([-a[1], a[0]])
    W = [np.ptp(np.percentile(v[k], (2, 98))) for q in np.linspace(.08, .97, 24) for k in [np.abs(u - q * L) < .035 * L] if k.sum() > 4]
    if len(W) < 8:
        return w / 2, w / 2
    return float(np.median(W[:8])) / 2, max(float(np.median(W[:8])), float(np.ptp(np.percentile(v[u > .78 * L], (.7, 99.3))))) / 2


def blade(pts):
    """The thin end seen along its length: (middle across, how far from side to side, which side reaches out) relative to the line of ends()."""
    a, L, w, mid, _ = ends(pts)
    n = np.array([-a[1], a[0]])
    u, v = (pts - mid) @ a + L / 2, (pts - mid) @ n
    lo, hi = np.percentile(v[u < .55 * L], (2, 98))
    stem = min(((np.ptp(np.percentile(v[k], (3, 97))), float(np.median(v[k]))) for q in np.arange(.1, .7, .05) for k in [np.abs(u - q * L) < .03 * L] if k.sum() > 3), default=(0., 0.))[1]
    return (lo + hi) / 2, hi - lo, 1. if (lo + hi) / 2 >= stem else -1.


class Pegs:
    def openings(self, t, rough=None):
        """Look at a thing from above with a hand and find the openings in its top: (height, [(centre, small radius, large radius)])."""
        y, x = np.nonzero(t.mask)
        P = kin.unproject(np.c_[x, y].astype(float), TABLE + .03)[:, :2]
        c, r = P.mean(0), np.percentile(np.linalg.norm(P - P.mean(0), axis=1), 98) + .02
        near = cv2.dilate(t.mask.astype(np.uint8), np.ones((9, 9))) > 0
        H = holes.enclosed(self.first, near, 12)
        n = len([o for o in H[0] if .75 < o["full"] < 1.45]) if H else 0
        if not n and not rough:
            return None
        out, seen = [], []
        self.home(*[a for a in ARMS if np.abs(self.last()[0][a]).max() > .01] or ARMS[:1])
        for d in (np.zeros(2), np.array([.03, -.02]), np.array([-.03, -.02])):
            w = self.watch(c + d, z=.05)
            if not w:
                continue
            _, arm, q = w
            self.lower(arm, q, 1.)
            self.hold(arm, 1., 5)
            yield
            rgb = self.picture(f"cam_{arm}_wrist")
            q = np.asarray(self.obs["state"][f"{arm}_arm_joint_state"], float)
            if self.dump:
                np.savez_compressed(f"{self.dump}_t{self.t}_{arm}.npz", rgb=rgb, q=q)
            cam = kin.wrist(arm, q)
            ys, xs = np.indices(rgb.shape[:2])
            G = cam.unproject(np.stack([xs, ys], -1).astype(float), TABLE + .04)
            V = holes.variants(rgb, np.hypot(G[..., 0] - c[0], G[..., 1] - c[1]) < r + .03, 60)
            V = [[o for o in v if .6 < o["full"] < 1.5] for v in V]
            V = [v for v in V if v]
            got = holes.best_plate(cam, V, (kin.HEAD, H[0])) if n > 3 else None
            if n <= 3 and V:                                       # few of them: small in the picture from above, so compare two close-ups
                for cam0, V0 in seen:
                    for v0 in V0:
                        g = holes.best_plate(cam, V, (cam0, v0), np.arange(max(rough - .02, .002), rough + .02, .001))
                        if g and (got is None or g[2] < got[2]):
                            got = g
                seen.append((cam, V))
            self.log(event="openings", arm=arm, head=n, hand=[len(o) for o in V], height=got and got[0], off=got and got[2], sizes=got and [p[1] for p in got[1]])
            if got and (not out or got[2] / len(got[1]) < out[2] / len(out[1])):
                out = got
                self.slits = [holes.slit(cam, o, got[0]) for o in max(V, key=len) if n <= 3]
            if got and got[2] < .003:
                break
        self.home()
        return out and (float(out[0]), out[1])

    def upend(self, s, spots, top, used=(), blade=None, turn=0.):
        """Way to take a lying long thing near its thick end and let it down upright, thin end first, at one of the spots, through an opening at height `top`."""
        a, L, w, mid, _ = ends(s.pts)
        mid, r = s.xy + mid, w / 2
        C = []
        flat = s.height < .012
        r1, r2 = getattr(s, "radii", None) or taper(s.pts)
        lean = 0. if flat or len(spots) == 0 else float(np.clip((r2 - r1) / (.85 * L), 0, .12))
        a3 = np.r_[a * np.cos(lean), np.sin(lean)]
        under = -(Z - a3 * a3[2]) / np.linalg.norm(Z - a3 * a3[2])                 # its lower side
        for arm, beta, back in itertools.product(ARMS, np.deg2rad((90, 75) if flat else (45, 60, 35, 75, 90)), (.034, .048, .062, .08) if L > .09 else (.008, .011, .015)):
            if L > .09 and not flat:
                back += .015 / np.tan(beta)                                             # a leaning finger reaches back over the thicker head and would hold only that
            hold = L - back
            r = s.height / 2 if flat else (r1 + lean * (hold - .1 * L) if lean > .01 else w / 2)
            e = (r - (.003 if flat else .004) - .0075 * np.cos(beta)) / np.sin(beta)                       # the fingertips stay just above the table
            low = e * np.cos(beta) + .0125 * np.sin(beta)
            deep = min(hold - low - (.001 if L < .09 else .008), top - .006)
            if deep < min(.035, .45 * L):
                continue
            side = 3 * max(-(s.xy[0]) * np.sign(kin.BASE[arm][0]) - .08, 0)
            for sg in (1, -1):
                o = sg * np.r_[-a[1], a[0], 0.]
                p = -np.cos(beta) * np.r_[a, 0.] - np.sin(beta) * Z
                M0 = np.stack([p, o, np.cross(p, o)], 1)
                P0 = np.r_[mid + a * (hold - L / 2), TABLE + r] + p * e
                A = np.stack([a3, under, np.cross(a3, under)], 1)
                for n, xy in enumerate(spots):
                    line = np.arctan2(*(np.asarray(xy) - kin.BASE[arm][:2])[::-1])
                    ways = np.deg2rad(np.arange(-105, 106, 15))
                    if blade is not None:                                              # its flat side has to turn into the slit: one direction only
                        want = blade[n][1] * np.sign(np.dot([-a[1], a[0], 0.], np.cross(a3, -Z)))
                        ways = [(np.arctan2(-want[0], want[1]) - line + np.pi) % (2 * np.pi) - np.pi]
                    for d in ways:
                        h = np.r_[np.cos(line + d), np.sin(line + d), 0.]
                        B = np.stack([Z, h, np.cross(Z, h)], 1)                         # a -> up, down -> h
                        M1 = B @ A.T @ M0
                        p1 = M1[:, 0]
                        cost = side + .35 * abs(d) + .3 * abs(beta - np.pi / 4) + 2 * (back - .034) + .08 * n
                        cost += sum(.6 * max(0, .06 - abs((np.asarray(v) - xy) @ np.array([-h[1], h[0]]))) / .06 for v in used if (np.asarray(v) - xy) @ h[:2] < .02)       # the hand comes over what already stands there
                        cost += sum(.5 for v in used if (np.asarray(v) - xy)[0] * np.sign(kin.BASE[arm][0]) > .01)      # and does not come across it
                        P1 = np.r_[xy, TABLE + top - deep + hold] + p1 * e                  # the axis is where the fingers' line passes at depth e
                        end = (P1, M1)
                        if turn:                                                       # turn it about its own length before letting go
                            Rz = kin.rot(2, turn)
                            end = (np.r_[xy, P1[2]] + Rz @ (P1 - np.r_[xy, P1[2]]), Rz @ M1)
                        C.append((cost, arm, [(P0 - p * .09, M0), (P0, M0), (np.r_[P0[:2], TABLE + top + .10], M0), (P1 + Z * (deep + .02), M1), (P1, M1), end, (end[0] - end[1][:, 0] * .06, end[1])], w, deep, np.asarray(xy, float)))
        C.sort(key=lambda c: c[0])
        best = None
        for arm in ARMS:
            K = [c for c in C if c[1] == arm]
            for k in range(0, len(K), 150):
                part = K[k:k + 150]
                if best is not None and part[0][0] >= best[0]:
                    break
                ok, q, worst = np.ones(len(part), bool), None, np.zeros(len(part))
                for m in (1, 0, 2, 3, 4, 5, 6):                                             # the grip first: most fail there
                    P, M = np.array([c[2][m][0] for c in part]), np.array([c[2][m][1] for c in part])
                    if m == 1:
                        q, good = solve(arm, P, M)
                        first = q
                    elif m == 2:                                                 # straight up, as far as it goes; the rest of the height on the way
                        x, good = solve(arm, P, M, [first])
                        for up in (.075, .045):
                            low = P * [1, 1, 0] + [0, 0, TABLE + up]
                            x2, g2 = solve(arm, low, M, [first])
                            new = g2 & ~good
                            x[new], good = x2[new], good | g2
                            for i in np.flatnonzero(new):
                                part[i][2][2] = (low[i], M[i])
                        good &= np.abs(x - first).max(1) < 2.6
                        q = np.where(good[:, None], x, q)
                    elif m == 0:                                                 # it starts as far behind as it can
                        x, good = solve(arm, P, M, [first])
                        for back in (.065, .045):
                            near = np.array([c[2][1][0] - c[2][1][1][:, 0] * back for c in part])
                            x2, g2 = solve(arm, near, M, [first])
                            new = g2 & ~good
                            x[new], good = x2[new], good | g2
                            for i in np.flatnonzero(new):
                                part[i][2][0] = (near[i], M[i])
                        good &= np.abs(x - first).max(1) < 2.6
                        q = np.where(good[:, None], x, q)
                    else:
                        x, good = solve(arm, P, M, [q])
                        good &= np.abs(x - q).max(1) < 2.6
                        q = np.where(good[:, None], x, q)
                    ok &= good
                    worst = np.maximum(worst, .3 * np.abs(q[:, 4:]).max(1))
                    if not ok.any():
                        break
                for i in np.flatnonzero(ok):
                    c = part[i]
                    if best is None or c[0] + .3 * worst[i] < best[0]:
                        best = (c[0] + .3 * float(worst[i]), *c[1:])
        if best is not None:                                                      # turn it upright beside the goal, not on the way over it
            arm, P, xy = best[1], best[2], best[5]
            (p2, M2), (p3, M3) = P[2], P[3]
            to = p2[:2] - p3[:2]
            to = to / max(np.linalg.norm(to), 1e-6)
            V = [(p3 + np.r_[Rot @ to * d, 0.], M3) for d in (.17, .14, .11) for Rot in (np.eye(2), kin.rot(2, .5)[:2, :2], kin.rot(2, -.5)[:2, :2])]
            q3 = solve(arm, np.array([p3]), np.array([M3]))[0]
            x, ok = solve(arm, np.array([v[0] for v in V]), np.array([v[1] for v in V]), [np.repeat(q3, len(V), 0)])
            ok &= np.abs(x - q3).max(1) < 1.6
            i = next(iter(np.flatnonzero(ok)), None)
            self.log(event="upright_at", spot=None if i is None else V[i][0], arm=arm)
            if i is not None:
                best = (*best[:2], P[:3] + [V[i]] + P[3:], *best[3:])
        return best

    def fetch(self, way):
        """First half of what upend() planned: take the thing and set it upright in the air."""
        _, arm, P, w, _, _ = way
        og = grip(w / 2 + self.MARGIN)
        q, ok = solve(arm, [P[0][0]], [P[0][1]])
        if ok[0]:
            self.over(arm, q[0], og)
        self.line(arm, *P[1], og, .018)
        for f in np.linspace(og, 0., 4)[1:]:
            self.hold(arm, float(f), 1)
        self.hold(arm, 0., 3)
        self.line(arm, *P[2], 0., .026, ease=2)

    def lower_in(self, way):
        """Second half: over its place, down, let go, away."""
        _, arm, P, w, _, _ = way
        og = grip(w / 2 + self.MARGIN)
        *way_, over, down, end, out = P[3:]
        for x in way_:
            self.line(arm, *x, 0., .027, ease=3)
        self.line(arm, *over, 0., .025, ease=3)
        self.hold(arm, 0., 3)
        self.line(arm, *down, 0., .007, ease=1)
        if np.abs(end[1] - down[1]).max() > .05:
            self.line(arm, *end, 0., .01, ease=1)
        self.hold(arm, 0., 1)
        self.hold(arm, og, 4)
        self.line(arm, *out, og, .02)
        self.off(arm)

    def begin(self, way):
        """Take the next thing; the other arm goes home meanwhile."""
        arm = way[1]
        o = "right" if arm == "left" else "left"
        if np.abs(self.last()[0][o]).max() > .05:
            together(self, lambda: self.home(o), o, lambda: (self.hold(arm, self.last()[1][arm], 12), self.fetch(way)), arm)
        else:
            self.fetch(way)
        self.arm = arm

    def let_down(self, way):
        """Do what upend() planned."""
        self.begin(way)
        self.lower_in(way)

    def next_in(self, held, way):
        """The thing in one hand goes into its place; where there is room, the other hand takes the next one at the same time."""
        if held is None:
            self.begin(way)
            return
        a, b = held[1], way[1]
        side = -1 if b == "left" else 1
        if a != b and all(side * (x[0][0] - held[5][0]) > .15 for x in way[2][:3]):
            together(self, lambda: self.lower_in(held), a, lambda: self.fetch(way), b)
            self.log(event="both_at_once", arm=b)
            self.arm = b
        else:
            self.lower_in(held)
            self.begin(way)

    def into_openings(self, t, S, rough=.05):
        """Each long thing into an opening of its own that it fits. Returns what could not be done."""
        O = yield from self.openings(t, rough)
        if not O:
            return list(S)
        top, H = O
        used, left = getattr(self, "filled", []), []
        used0 = bool(used)
        E = [(ends(s.pts)[1], *taper(s.pts)) for s in S]                            # things of one kind and length are equally thick: a poor view shows them too thin
        for s, e in zip(S, E):
            like = [o for o in E if .75 < o[0] / e[0] < 1.33]
            s.radii = max(o[1] for o in like), max(o[2] for o in like)
        # those from the left go to the left part, those from the right to the right part, the innermost place first: none passes over one that already stands
        X, goto = np.array([h[0][0] for h in H]), {}
        for own in (-1, 1):
            Q = [s for s in S if (np.sign(s.xy[0]) or 1) == own]
            for i, s in enumerate(Q):
                goto[id(s)] = float(np.interp((i + len(Q) * 0 + (len(S) - len(Q))) / max(len(S) - 1, 1), (0, 1), (X.min(), X.max()) if own > 0 else (X.max(), X.min()))) if len(S) > 1 else float(X.mean())
        held, sides = None, [[s for s in S if ((np.sign(s.xy[0]) or 1) == own)] for own in (-1, 1)]
        sides.sort(key=len, reverse=True)
        S = [s for k in range(len(S)) for q in sides for s in q[k:k + 1]]               # by turns from the left and from the right: the hands can work at the same time
        for s in S:
            a, L, w, _, tell = ends(s.pts)
            slits = getattr(self, "slits", [])
            if slits and max(q[2] / q[3] for q in slits) > 1.5:                       # it has to go in the right way round
                m, span, side = blade(s.pts)
                q = min((q for q in slits if q[2] / q[3] > 1.5), key=lambda q: abs(q[2] - span))
                spot = q[0] - q[1] * abs(m)
                turn = np.deg2rad(-75) if getattr(self, "then_turn", False) else 0.
                way = self.upend(s, [spot], top, used, [(spot, np.r_[q[1] * side, 0.])], turn)
                self.log(event="slit", at=s.xy, long=L, middle=m, span=span, side=side, into=q[0], along=q[1], size=q[2:], top=top, found=way is not None)
                if way is None:
                    left.append(s)
                    continue
                self.log(event="let_down", arm=way[1], src=s.xy, into=way[5], width=w, long=L, deep=way[4], cost=way[0], hand=way[2][1][1][:, 0])
                self.let_down(way)
                self.turned_it = bool(turn)
                used.append(way[5])
                yield
                continue
            least = .93 * max(w / 2, s.radii[0])                       # how thick such things are shows best in the clearest of them
            if not any(h[2] > least for h in H):
                least = .93 * w / 2
            fit = [h for h in H if h[2] > least and all(np.linalg.norm(h[0] - u) > .012 for u in used)]
            if not fit:
                self.log(event="fits_nowhere", width=w, sizes=[h[1] for h in H])
                left.append(s)
                continue
            small = min(h[2] for h in fit)
            fit = [h for h in fit if h[2] < small + .002]
            mid, own = np.mean([h[0] for h in H], 0), np.sign(s.xy[0]) or 1.              # from the middle outwards, so that none has to pass over one that already stands
            if not used0:
                fit.sort(key=lambda h: abs(h[0][0] - goto[id(s)]) + .2 * np.linalg.norm(h[0] - mid))
            else:
                fit.sort(key=lambda h: sum(5 * max(.065 - abs(h[0][0] - u[0]), 0) + .5 * ((u - h[0])[0] * own > .01) for u in used) + (1. if not used else .1) * np.linalg.norm(h[0] - mid))
            way = self.upend(s, [h[0] for h in fit[:8]], top, used)
            if way is None:
                self.log(event="no_way_in", at=s.xy, width=w, long=L)
                left.append(s)
                continue
            self.log(event="let_down", arm=way[1], src=s.xy, into=way[5], radius=small, width=w, long=L, radii=s.radii, tell=tell, deep=way[4], cost=way[0], hand=way[2][1][1][:, 0])
            self.next_in(held, way)
            held = way
            used.append(way[5])
            self.tall.append((way[5], w / 2, L + top - way[4]))
            yield
        self.filled = used
        if held is not None:
            self.lower_in(held)
        self.home()
        yield
        return left
