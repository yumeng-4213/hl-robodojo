"""An open flat case (a laptop): shut its lid from behind, lift it by its front edge, take it over by a side edge and stand it into a narrow rack, hinge up."""
import itertools

import cv2
import numpy as np

from . import carry, hinged, kin, whole
from .base import ARMS, HOME, QMAX, QMIN, TABLE, UP, grip, solve, together

Z = np.array([0, 0, 1.])


def aim(eye, at, roll):
    """Hand pose (fingertips, rotation) that puts the wrist camera at `eye`, looking at `at`."""
    b = (eye - at) / np.linalg.norm(eye - at)
    r = np.cross(Z, b)
    r = r / np.linalg.norm(r) if np.linalg.norm(r) > 1e-3 else np.array([1., 0, 0])
    u = np.cross(b, r)
    c, s = np.cos(roll), np.sin(roll)
    C = np.stack([c * r + s * u, -s * r + c * u, b], 1)
    R = C @ kin._WL.T
    return eye - R @ kin._WP + kin.TIP * R[:, 0], R


STRAIGHT = .75
SWEEP_FIRST = False


def follow(T, r):
    """Where a point of the lid, r from the hinge, is touched at these angles: (from the hinge towards the rim, height, across the lid's outer face, up it).
    Once the lid leans over, straight down: what still moves sideways there takes the case along."""
    y = np.where(T > STRAIGHT, -r * np.cos(T), -r * np.cos(STRAIGHT))
    z = np.where(T > STRAIGHT, r * np.sin(T), r * np.cos(STRAIGHT) * np.tan(np.minimum(T, STRAIGHT)))
    return y, z


class Folder:
    def off_pole(self, arm, Q):
        """Room between the arm in these poses and a stand with something on it."""
        if getattr(self, "pole", None) is None:
            return 9.
        P, top = self.pole
        C, r = kin.chains(arm, np.atleast_2d(Q))[:2]
        d = np.linalg.norm(C[:, :, None, :2] - P[None, None, :, :2], axis=3) - .02
        return float((np.hypot(np.maximum(d, 0.), np.maximum(C[:, :, None, 2] - top, 0.)) - r[None, :, None]).min())

    def clear_way(self, arm, q):
        """Joints on the way to q, chosen so that the arm stays clear of a stand with something on it."""
        a, way = self.last()[0][arm], [q]
        if getattr(self, "pole", None) is not None:
            p, M = kin.fk(arm, q)[:2]
            top = [k[0] for u in (.07, .14, .21) for k in [kin.ik(arm, p + Z * u, M, q)] if k[1] < .004]
            p, M = kin.fk(arm, a)[:2]
            off = [k[0] for u in (.06, .12) for k in [kin.ik(arm, p + Z * u, M, a)] if k[1] < .004]
            best = None
            for w in [[q]] + [[h, q] for h in top] + [[UP[arm], q]] + [[UP[arm], h, q] for h in top] + [[o, UP[arm], q] for o in off] + [[o, h, q] for o in off for h in top]:
                P, b, c = [], a, 0.
                for k in w:
                    n = max(2, int(np.abs(k - b).max() / .08))
                    P += [b + (k - b) * i / n for i in range(1, n + 1)]
                    c, b = c + np.abs(k - b).max(), k
                room = self.off_pole(arm, P)                                   # both ends are as they are
                c += 60 * max(0., min(.04, self.off_pole(arm, [a]), self.off_pole(arm, [q])) - room) + .02 * len(w)
                if best is None or c < best[0]:
                    best = c, w, room
            way = best[1]
            if len(way) > 1:
                self.log(event="past", arm=arm, stops=len(way) - 1, room=best[2])
        return way

    def past(self, arm, q, g, v=None):
        for k in self.clear_way(arm, q):
            self.joints(arm, k, g, *(() if v is None else (v,)))

    def back(self, *arms):
        """Back to rest the same way."""
        for arm in arms or ARMS:
            for k in self.clear_way(arm, HOME)[:-1] if np.abs(self.last()[0][arm]).max() > .05 else ():
                self.joints(arm, k, 1.)
        self.home(*arms)

    def peer(self, arm, P, ways, seen=(), clear=None):
        """Best (cost, joints) for the wrist camera to see all points P. ways: (azimuths, elevations, distances) of the eye. clear: points the arm keeps away from."""
        c, G = P.mean(0), []
        for az, el, r, roll in itertools.product(*ways, np.deg2rad(np.arange(-180, 180, 45))):
            e = c + r * np.array([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)])
            if all(np.linalg.norm(e - s) > .07 for s in seen):
                G.append(aim(e, c, roll))
        if not G:
            return None
        q, ok = solve(arm, [g[0] for g in G], [g[1] for g in G], [self.last()[0][arm]] + [np.array(s, float) for s in ((0, 1.2, 1.2, .5, 0, 0), (0, 1.8, 1.4, .8, 0, 0), (0, 1.0, 1.6, 1.2, 0, 0))])
        best = None
        for i in np.flatnonzero(ok):
            cam = kin.wrist(arm, q[i])
            u, body = cam.project(P), kin.chain(arm, q[i])
            if (u[:, 0] < 40).any() or (u[:, 0] > 600).any() or (u[:, 1] < 40).any() or (u[:, 1] > 440).any() or (body[0][:, 2] - body[1]).min() < TABLE + .01:
                continue
            if self.off_pole(arm, q[i]) < .02:
                continue
            if clear is not None and (np.linalg.norm(body[0][:, None] - clear[None], axis=2) - body[1][:, None]).min() < .02:
                continue
            k = np.abs(q[i] - self.last()[0][arm]).max() + np.linalg.norm(u.mean(0) - [320, 220]) / 300 + 2 * cam.depth(P).mean()
            if best is None or k < best[0]:
                best = float(k), q[i]
        return best

    def rack_among(self, T, p):
        """The thing with a narrow slot between two plates, by its rims in the head picture: [(where, fit)], best first."""
        hull, out = cv2.convexHull(np.float32(kin.HEAD.project(hinged.corners(p)[0]))), []
        for t in [*T, *getattr(self, "pieces", ())]:                         # the whole things first, then the first look's: one may have grown together with what is beside it
            if t.mask is None or t.base is not None or not 120 < t.mask.sum() < 9000:
                continue
            y, x = np.nonzero(t.mask)
            c = float(x.mean()), float(y.mean())
            at = kin.unproject(np.array(c), TABLE + .025)[:2]
            if cv2.pointPolygonTest(hull, c, True) > -8 or abs(at[0]) > .5 or not -.4 < at[1] < .2 or any(np.linalg.norm(np.array(c) - k) < 70 for k in getattr(self, "laden", ())) or any(np.linalg.norm(at - o[0]) < .04 for o in out):
                continue
            v = hinged.slot([(self.first, self.see, kin.HEAD)], at)
            self.log(event="slot_like", thing=t.xy, score=v[0], fit=v[1])
            if v[0] > 1.6:
                out.append((at, v))
        return sorted(out, key=lambda k: -k[1][0])

    def look_at(self, jobs):
        """Hands go to these joints and each takes a picture: {arm: view}."""
        f = {arm: (lambda arm=arm, q=q: (self.past(arm, q, 1., .13), self.hold(arm, 1., 4))) for arm, q in jobs.items()}
        if len(f) == 2:
            together(self, f["left"], "left", f["right"], "right")
        else:
            next(iter(f.values()))()
        yield
        out = {}
        for arm in jobs:
            v = self.wrist_view(arm)
            out[arm] = self.picture(f"cam_{arm}_wrist"), self.free_of_fingers(arm), v.cam
        return out

    @staticmethod
    def free_of_fingers(arm):
        from . import mind
        return ~(cv2.dilate((mind.FINGERS[..., ARMS.index(arm)] > 0).astype(np.uint8), np.ones((9, 9))) > 0)

    def fold_up(self, a, acts):
        """An open case is shut; where it goes afterwards is looked at on the way. Returns whether it is shut."""
        T = yield from self.scene()
        head = self.first, self.see, kin.HEAD
        case = hinged.spot(*head, whole.masks(self.first, self.see))
        if case is None:
            self.log(event="no_open_case")
            return False
        _, s, p = case
        self.log(event="hinged", score=s, at=p)
        rest = any(x.do == "place" and x.on is not None and x.things and x.things[0].noun == a.things[0].noun for x in acts)
        racks = self.rack_among(T, p) if rest else []
        C = hinged.corners(p)[0]
        lid = np.concatenate([C[4:], C[4:].mean(0)[None], C[2:4]])
        from_front = np.deg2rad((-90, -110, -70, -130, -50, -150, -30)), np.deg2rad((35, 50, 65)), (.24, .29)
        over = np.deg2rad(np.arange(-180, 180, 30)), np.deg2rad((60, 75, 88, 45)), (.17, .21, .25)
        hull = cv2.convexHull(np.float32(kin.HEAD.project(C)))
        W, seen, slot = [], [], None
        for look in range(4):
            if look and (slot is not None and len(W) > 1 or not racks):
                break
            if not W and racks:
                g = hinged.rims(racks[0][1][1])[0]
            wc = {arm: self.peer(arm, C[:4], from_front, (), lid) for arm in ARMS} if not look else {}
            wr = {arm: self.peer(arm, g, over, seen) for arm in ARMS} if racks else {}
            ways = [(sum(k[0] for k in v), n) for n, v in (((x, y), [k for k in (wc.get(x) if x else None, wr.get(y) if y else None) if k]) for x in (*ARMS, None) for y in (*ARMS, None) if x != y) if len(v) == sum(k is not None for k in n)]
            ways = [w for w in ways if w[1] != (None, None)]
            if not ways:
                break
            most = max(sum(k is not None for k in n) for _, n in ways)
            x, y = min((w for w in ways if sum(k is not None for k in w[1]) == most), key=lambda w: w[0])[1]
            jobs = {arm: w[arm][1] for arm, w in ((x, wc), (y, wr)) if arm}
            self.log(event="peer", case=x, rack=y)
            if y:
                seen.append(kin.wrist(y, wr[y][1]).pos)
            V = yield from self.look_at(jobs)
            if x:
                b = lambda k: [(hinged.edges(rgb, k), see, cam) for rgb, see, cam in (head, V[x])]
                st = [(b(4.), .06), (b(2.5), .12), (b(1.2), .30)]
                q, s = hinged.outline(p, st)
                self.log(event="hinged_near", score=s, at=q)
                if s > .98:
                    p = q
            if y:
                W.append(V[y])
                s, q = hinged.slot([head, *W], racks[0][0])
                self.log(event="slot", score=s, at=q, looks=len(W))
                g = hinged.rims(q)[0]
                if s < 2.15 or cv2.pointPolygonTest(hull, tuple(float(v) for v in kin.HEAD.project(np.r_[q[:2], TABLE + q[3]])), True) > -8:                                                 # from near by it is no such thing: the next one
                    racks, W, seen, slot = racks[1:], [], [], None
                    continue
                slot = dict(mid=q[:2], dir=np.array([np.cos(q[2]), np.sin(q[2])]), top=TABLE + q[3], floor=TABLE + .006, gap=q[5], long=q[4])
        p0 = np.array(p, float)
        for go in range(3):
            half = getattr(self, "leaning", None) if go else None
            if half is not None:
                f = np.array([-np.sin(half[2]), np.cos(half[2]), 0])
                yield from self.press_shut("right" if half[0] > 0 else "left", np.r_[half[:2], TABLE + half[3]] + half[5] * f, f, half[5], half[6], True)
                p = half
            elif go > 1 or not (yield from self.shut_lid(p)):
                break
            q = self.shut_case(p)
            if q is not None and slot is not None:
                came = float((p0[:2] - q[:2]) @ [-np.sin(q[2]), np.cos(q[2])])           # pushed back while it was shut its front edge no longer stands over what it lies on, and the lower finger would not get under it
                if came < -self.PUSHED and (yield from self.tug(q, .010 - came)):
                    q = self.shut_case(q)
            if q is not None:
                self.shut_one = dict(noun=a.things[0].noun, p=q, slot=slot)
                return True
        self.back()
        yield
        return False

    # ---------- the lid ----------
    def shut_lid(self, p):
        """Pinch the open lid at its rim, swing it over about its hinge, let go before the fingers touch the lower part, and press it down from above."""
        f = np.array([-np.sin(p[2]), np.cos(p[2]), 0])
        W, D, al = p[4], p[5], p[6] - .06                                    # it may stand at the stop of its hinge: the finger behind it is to touch first
        side = np.cross(f, Z)
        hinge = np.r_[p[:2], TABLE + p[3]] + D * f

        def lid(t):                                                          # its frame: along the hinge, from the hinge to the rim, out of its face
            y = np.sin(t) * Z - np.cos(t) * f
            return np.stack([side, y, np.cross(side, y)], 1)
        if SWEEP_FIRST and (yield from self.sweep_lid(hinge, side, f, W, D, p[6])):
            return True
        best, n, ends = None, 0, np.deg2rad((30, 42))
        G = [(e * (W / 2 - .020), k * D, np.array([-e * np.cos(w), -np.sin(w)])) for e in (1, -1) for k in (.75, .88, .65, .55) for w in np.deg2rad((0, 15, 30, 50, 70, -12))]
        G += [(x * W, D - .020, np.array([np.sin(w), -np.cos(w)])) for x in (0., .25, -.25) for w in np.deg2rad((0, 25, -25, 50, -50))]
        for arm in ARMS:
            K = [(g, r, b) for g in G for r in (1, -1) for b in np.deg2rad((0, 12, -12))]
            P = [carry.hand(lid(al + b), hinge, np.array(g[:2]), g[2], r) for g, r, b in K]
            P = [(carry.hand(lid(al), hinge, np.array(g[:2]), g[2], r)[0], M) for (g, r, b), (_, M) in zip(K, P)]              # the fingers may lie a little askew to it
            Q0, ok = carry.many(arm, [(x - M[:, 0] * b, M) for x, M in P for b in (0., .055)])
            for i in range(len(K)):
                if not ok[2 * i:2 * i + 2].all() or np.abs(Q0[2 * i] - Q0[2 * i + 1]).max() > 1.2:
                    continue
                g, r, lean = K[i]
                q, way, worst, room = Q0[2 * i], [], 0., 9.
                for t in np.arange(al, ends[0] - .01, -.15):
                    x, M = carry.hand(lid(t), hinge, np.array(g[:2]), g[2], r)[0], carry.hand(lid(t + lean), hinge, np.array(g[:2]), g[2], r)[1]
                    q2, ep, er = kin.ik(arm, x, M, q)
                    if ep > .003 or er > .03 or (q2 < QMIN).any() or (q2 > QMAX).any():
                        break
                    worst, q = max(worst, np.abs(q2 - q).max()), q2
                    body, radius = kin.chain(arm, q)
                    on = np.abs((body - hinge) @ f + D / 2) < D / 2 + .02                       # above the lower part and what it stands on
                    room = min(room, float((body[:-2, 2] - radius[:-2]).min()) - TABLE, float(np.where(on, body[:, 2] - .6 * radius - hinge[2], 1.)[4:].min()) + .025)
                    if room < 0 or worst > .9:
                        break
                    way.append((x, M))
                if al - .15 * (len(way) - 1) > ends[1]:
                    continue
                if self.off_pole(arm, [Q0[2 * i], Q0[2 * i + 1], q]) < .015:
                    continue
                x, M = way[-1]                                               # out sideways and up, clear of what stands there
                out = next((v for v in ([(x - M[:, 0] * b, M), (x - M[:, 0] * b + Z * h, M)] for b in (.045, .06, .075) for h in (.12, .08)) if self.free_way(arm, v, q)), None)
                if out is None:
                    continue
                n += 1
                c = np.abs(Q0[2 * i + 1] - self.last()[0][arm]).max() + worst + .5 * abs(g[2][1]) + abs(lean) - .1 * len(way) + 5 * max(0., .02 - room)
                if best is None or c < best[0]:
                    best = float(c), arm, way, Q0[2 * i + 1], g, room, out
        self.log(event="lid", open=np.rad2deg(al), ways=n, arm=best and best[1], cost=best and best[0], grip=best and [*best[4][:2], *best[4][2]], room=best and best[5])
        if best is None:
            return not SWEEP_FIRST and (yield from self.sweep_lid(hinge, side, f, W, D, p[6]))
        _, arm, way, q0, _, _, out = best
        o = carry.OTHER[arm]
        if np.abs(self.last()[0][o]).max() > .05:
            together(self, lambda: self.back(o), o, lambda: (self.hold(arm, 1., 10), self.past(arm, q0, 1.)), arm)
        else:
            self.past(arm, q0, 1.)
        self.line(arm, *way[0], 1., .012)
        self.hold(arm, 1., 1)
        for w in (.6, .4, .25, .15, .08):
            self.hold(arm, w, 1)
        self.hold(arm, 0., 5)
        yield
        self.log(event="lid_held", width=self.held_width(arm))
        for x, M in way[1:]:
            self.line(arm, x, M, 0., .012)
        self.hold(arm, .27, 3)                                               # no wider: the inner finger would push the case away
        self.line(arm, *out[0], .27, .012)
        self.line(arm, *out[1], .27, .022)
        yield
        return (yield from self.press_shut(arm, hinge, f, D, al - .15 * (len(way) - 1)))

    def sweep_lid(self, hinge, side, f, W, D, al):
        """Shut fingers reach behind the open lid from beside it and take it all the way down in one go. The other hand keeps the lower part in its place,
        in line with the push, until the lid comes near. Returns whether there was a way."""
        T = np.r_[np.arange(al + .14, .12, -.2), 0.]
        back = np.sin(T)[:, None] * f + np.cos(T)[:, None] * Z               # out of the lid's outer face
        up = np.sin(T)[:, None] * Z - np.cos(T)[:, None] * f
        near, C = int((T > .85).sum()), []                                       # so many poses until the other hand leaves
        n, off = 0, np.interp(T, (0., .5, 1.8, 2.), (.006, .014, .014, .018))[:, None]
        for wide, arm in itertools.product((0, 1), ARMS):
            if wide and arm == ARMS[0] and C:
                break
            K = []
            for e, w, a, c, k in itertools.product((1, -1), np.deg2rad((60, -60, 40, -40, 20, 0) if wide else (0, 20, -20, 40, -40)), np.deg2rad((40, 55, 70, 85) if wide else (10, 25, 40, 0)), (.045, .020, .075), (.80, .92, .65)):
                h = -e * np.cos(w) * side + np.sin(w) * f
                d = np.cos(a) * h - np.sin(a) * Z
                y, z = follow(T, k * D)
                Y = hinge + e * (W / 2 - c) * side + y[:, None] * f + z[:, None] * Z + off * np.where(T[:, None] > STRAIGHT, back, Z)
                r = Y[:, None] - np.arange(0, .13, .01)[None, :, None] * d - hinge                         # the shaft may not cut through the lid
                on = (np.abs(r @ side) < W / 2 + .004) & (np.einsum("ijk,ik->ij", r, up) < D + .004)
                if np.where(on, np.einsum("ijk,ik->ij", r, back), 1.).min() < .003:
                    continue
                x = np.cross(d, Z)
                x /= np.linalg.norm(x)
                for o in np.deg2rad(np.arange(0, 360, 45)):
                    y = np.cos(o) * x + np.sin(o) * np.cross(d, x)
                    K.append((.4 * abs(w) + .2 * abs(a - .3) + 3 * abs(c - .045) + abs(k - .8), np.stack([d, y, np.cross(d, y)], 1), [Y[0] - d * .08, *Y, Y[-1] + Z * .08]))
            m = len(T) + 2
            for u in (1, m // 2, m - 2):
                ok = carry.many(arm, [(k[2][u], k[1]) for k in K], carry.MORE[:4])[1] if K else ()
                K = [k for k, g in zip(K, ok) if g]
            K = sorted(K, key=lambda k: k[0])[:60]
            if not K:
                continue
            q, ok = carry.many(arm, [(y, k[1]) for k in K for y in k[2]])
            for i, (c, M, Y) in enumerate(K):
                v = q[m * i:m * i + m]
                if not ok[m * i:m * i + m].all() or np.abs(np.diff(v, axis=0)).max() > .8 or self.off_pole(arm, v) < .015 or min(carry.low(arm, u) for u in v) < .01:
                    continue
                b, r = kin.chain(arm, v[-2])                                 # at the end the palm is beside the case: what that lies on may be wider
                part = bool((b[7:, 2] - r[7:])[1:].min() < hinge[2] - .012)                 # then only half the way, and the rest from above
                c += 1. * part
                n += 1
                c += np.abs(v[0] - self.last()[0][arm]).max() + .3 * np.abs(np.diff(v, axis=0)).max()
                C.append((float(c), arm, M, Y, v, part))
        best, H = None, {}
        for c in sorted(C, key=lambda c: c[0])[:40]:
            if best is not None and c[0] >= best[0]:
                break
            o, x = carry.OTHER[c[1]], round(float((c[3][1] - hinge) @ side), 3)
            if (o, x) not in H:
                H[o, x] = self.held_down(o, hinge, side, f, D, x)
            for h, M, Y, v in H[o, x]:
                if c[0] + h < (best[0] if best else 99.) and min(carry.apart(q, c[1], v[1], o) for q in c[4][:near + 1]) > .010:
                    best = c[0] + h, *c[1:5], M, Y, v, c[5]
        self.log(event="sweep_lid", ways=[n, sum(len(h) for h in H.values())], arm=best and best[1], cost=best and best[0], along=best and best[2][:, 0], held=best and best[6][1], part=best and best[8])
        if best is None:
            return False
        _, arm, M, P, v, Mo, Po, vo, part = best
        o = carry.OTHER[arm]

        def keep():
            self.hold(o, 0., 5)
            self.past(o, vo[0], 0.)
            self.line(o, Po[1], Mo, 0., .010)
            self.line(o, Po[1] - Z * .008, Mo, 0., .004)
            self.hold(o, 0., 2)

        def leave():
            self.line(o, Po[2], Mo, 0., .022)
            self.back(o)
        together(self, keep, o, lambda: (self.hold(arm, 0., 5), self.past(arm, v[0], 0.)), arm)
        for y in P[1:near + 1]:
            self.line(arm, y, M, 0., .012)
        if part:
            self.line(arm, P[near + 1], M, 0., .012)
            together(self, leave, o, lambda: self.line(arm, P[near + 1] + Z * .08, M, 0., .022), arm)
            yield
            return (yield from self.press_shut(arm, hinge, f, D, .8))
        together(self, leave, o, lambda: (self.hold(arm, 0., 5), [self.line(arm, y, M, 0., .010) for y in P[near + 1:-1]]), arm)
        yield
        free, down = self.lag(arm)[2], 0.                                    # on down until it bears
        while down < .030:
            down += .005
            self.line(arm, P[-2] - Z * down, M, 0., .005)
            self.hold(arm, 0., 1)
            yield
            if self.lag(arm)[2] - free > .008:
                break
        self.log(event="lid_down", down=down, lag=self.lag(arm), free=free)
        self.hold(arm, 0., 1)
        self.line(arm, P[-1], M, 0., .022)
        self.back(arm)
        yield
        return True

    def held_down(self, arm, hinge, side, f, D, x):
        """Shut fingers on the lower part, in front of the lid, about in line with x: [(cost, hand, points, joints)], the best few."""
        K = []
        for dx, k, tilt, turn, r in itertools.product((0., .02, -.02, .045, -.045), (.72, .80), np.deg2rad((15, 30, 45)), np.deg2rad((0, 30, -30)), (1, -1)):
            h = np.cos(turn) * f + np.sin(turn) * side
            d = np.sin(tilt) * h - np.cos(tilt) * Z
            w = r * np.cross(h, Z)
            y = hinge + (x + dx) * side - k * D * f + Z * .002
            K.append((4 * abs(dx) + .2 * abs(turn), np.stack([d, w, np.cross(d, w)], 1), [y + Z * .06 - h * .02, y, y + Z * .07 - h * .05]))
        q, ok = carry.many(arm, [(y, k[1]) for k in K for y in k[2]])
        out = []
        for i, (c, M, Y) in enumerate(K):
            v = q[3 * i:3 * i + 3]
            if ok[3 * i:3 * i + 3].all() and np.abs(np.diff(v, axis=0)).max() < .9 and self.off_pole(arm, v) > .015:
                out.append((float(c + .5 * np.abs(v[0] - self.last()[0][arm]).max()), M, Y, v))
        return sorted(out, key=lambda k: k[0])[:12]

    def free_way(self, arm, way, q):
        """These poses can be reached one after the other from q, clear of a stand with something on it."""
        Q = []
        for x, M in way:
            q2, ep, er = kin.ik(arm, x, M, q)
            if ep > .003 or er > .03 or (q2 < QMIN).any() or (q2 > QMAX).any() or np.abs(q2 - q).max() > .9:
                return False
            q = q2
            Q.append(q)
        return self.off_pole(arm, Q) > .015

    def press_shut(self, arm, hinge, f, D, t0, again=False):
        """Shut fingers follow the lid down from outside: where it was left (at t0) it may still stand, and straight from above they would come in front of it."""
        self.pull = 0. if again else .022
        o, w, T = carry.OTHER[arm], None, np.r_[np.arange(min(t0 + .25, 1.3), .10, -.22), 0.]
        side = np.cross(f, Z)
        for a in (arm, o):
            K = []
            for k, x, tilt, r in itertools.product((.75, .62, .88), (0., .03, -.03), np.deg2rad((0, 20, 40, -20)), (1, -1)):
                d = np.sin(tilt) * f - np.cos(tilt) * Z
                M = np.stack([d, r * side, np.cross(d, r * side)], 1)
                Y = [hinge + x * side + (y + .012 * np.sin(max(t, STRAIGHT))) * f + z * Z for t, y, z in zip(T, *follow(T, k * D))]
                out = np.sin(T[0]) * f + np.cos(T[0]) * Z
                K.append((abs(k - .75) + 2 * abs(x) + .3 * abs(tilt), M, [Y[0] + out * .05, *Y]))
            n = len(T) + 1
            q, ok = carry.many(a, [(y, k[1]) for k in K for y in k[2]])
            for i, (c, M, Y) in enumerate(K):
                v = q[n * i:n * i + n]
                if not ok[n * i:n * i + n].all() or np.abs(np.diff(v, axis=0)).max() > .9 or self.off_pole(a, v) < .015:
                    continue
                c += np.abs(v[0] - self.last()[0][a]).max() + .5 * (a != arm)
                if w is None or c < w[0]:
                    w = c, a, M, Y, v[0]
        self.log(event="press", arm=w and w[1], cost=w and w[0], start=np.rad2deg(T[0]))
        if w is not None:
            _, a, M, Y, q0 = w
            if a != arm:
                self.back(arm)
            self.past(a, q0, 0.)
            for y in Y[1:]:
                self.line(a, y, M, 0., .010)
            on = Y[-1]
            self.line(a, on - Z * .004, M, 0., .004)
            self.hold(a, 0., 2)
            self.line(a, on - Z * .007, M, 0., .004)
            self.line(a, on - Z * .006, M, 0., .002)                         # then lightly and a little towards the front: its edge has to stand over for the fingers, a strong or long pull takes it off
            self.line(a, on - Z * .006 - f * self.pull, M, 0., .003)
            self.line(a, on + Z * .08 - f * self.pull, M, 0., .022)
        self.back()
        yield
        return True

    PUSHED = .005

    def tug(self, p, by):
        """Shut fingers lie lightly on the shut case and draw it `by` metres to its front. Returns whether they did."""
        f, best = np.array([-np.sin(p[2]), np.cos(p[2]), 0]), None
        side, mid = np.cross(f, Z), np.r_[p[:2], TABLE + p[3]] + f * p[5] / 2
        for a in ARMS:
            K = []
            for k, x, tilt, r in itertools.product((0., .03, -.03), (0., .04, -.04), np.deg2rad((0, 20, -20, 40)), (1, -1)):
                d = np.sin(tilt) * f - np.cos(tilt) * Z
                on = mid + k * f + x * side
                K.append((abs(k) * 4 + abs(x) * 4 + .3 * abs(tilt), np.stack([d, r * side, np.cross(d, r * side)], 1), on, [on + Z * .06, on - Z * .006, on - Z * .006 - f * by, on + Z * .08 - f * by]))
            q, ok = carry.many(a, [(y, k[1]) for k in K for y in k[3]])
            for i, (c, M, on, Y) in enumerate(K):
                v = q[4 * i:4 * i + 4]
                if ok[4 * i:4 * i + 4].all() and np.abs(np.diff(v, axis=0)).max() < .9 and self.off_pole(a, v) > .015:
                    c += np.abs(v[0] - self.last()[0][a]).max()
                    if best is None or c < best[0]:
                        best = float(c), a, M, on, v[0]
        self.log(event="tug", by=by, arm=best and best[1], cost=best and best[0])
        if best is None:
            return False
        _, a, M, on, q0 = best
        self.past(a, q0, 0.)
        self.line(a, on + Z * .004, M, 0., .012)
        self.line(a, on - Z * .006, M, 0., .004)
        self.line(a, on - Z * .006 - f * by, M, 0., .003)
        self.line(a, on + Z * .08 - f * by, M, 0., .022)
        self.back(a)
        yield
        return True

    def shut_case(self, p):
        """Where the case lies now, shut; None if the lid still stands."""
        v = lambda b: [(hinged.edges(self.picture(), b), self.see, kin.HEAD)]
        if self.dump:
            np.savez_compressed(f"{self.dump}_t{self.t}_lid.npz", rgb=self.picture())
        q = np.r_[p[:3], p[3] + .003 * (p[6] > .5), p[4:6], 0.]
        best = None
        for n, r in ((20000, (.05, .05, .25)), (90000, (.12, .10, .60))):    # it may have been pushed further
            rng = np.random.default_rng(0)
            k = q + rng.uniform(-1, 1, (n, 7)) * [*r, 0, 0, 0, 0]
            v0 = hinged.score(k, v(3.), hinged.SHUT, .05)
            for i in ([v0.argmax()] if n < 50000 else [m[v0[m].argmax()] for m in np.array_split(np.argsort(-v0)[:600], 6)]):
                u, s, _ = hinged.narrow(k[i], [.008, .008, .05, 0, 0, 0, 0], [(v(3.), .05), (v(2.), .12), (v(1.1), .30)], lines=hinged.SHUT, rng=rng)
                if best is None or s > best[1]:
                    best = u, s
            if best[1] > 1.42:
                break
        q, s = best
        lid = hinged.score(p[None], v(1.1), ((2, 4), (3, 5), (4, 5)), .30)[0] if p[6] > 1.2 else 0.                 # does the lid still show where it stood
        self.log(event="shut_case", at=q, score=s, lid=lid, moved=q[:3] - p[:3])
        self.leaning = np.r_[q[:3], p[3:6], .95] if lid < .3 and 1.05 < s <= 1.42 else None                # only its lower part fits: the lid is half shut
        return q if s > 1.47 or s > 1.42 and lid < .3 else None              # a clear fit needs no second sign

    # ---------- into the rack ----------
    def lag(self, arm):
        return kin.fk(arm, np.asarray(self.obs["state"][f"{arm}_arm_joint_state"], float))[0] - kin.fk(arm, self.last()[0][arm])[0]

    def held_width(self, arm):
        return .112 * float(np.ravel(self.obs["state"][f"{arm}_ee_joint_state"])[0])

    def stand_up(self, p, slot):
        """The shut case p into the slot. Returns whether it stands there."""
        for go in range(2):
            if go:                                                           # it was pushed, not taken: look where it lies now
                p = self.shut_case(p)
                if p is None:
                    return False
            v = yield from self.stand_once(p, slot)
            if v is not None:
                return v
        return False

    def stand_once(self, p, slot):
        """None if the first hand did not get it."""
        g, why = carry.plan(p, slot, self.last()[0])
        self.log(event="carry", ways=why, cost=g and g["cost"], first=g and g["first"], take=g and g["take"][:4], hold=g and [*g["hold"][0][:4], g["hold"][1]], at=g and g["at"][0])
        if g is None:
            return False
        a, b, wide = g["first"], g["second"], 1.
        q = g["take"][6]
        # the first hand takes it by the front edge
        self.past(a, q[0], wide)
        x, M = kin.fk(a, q[1])
        self.line(a, x, M, wide, .010)
        self.hold(a, wide, 1)
        self.hold(a, 0., 7)
        self.line(a, x + Z * .08, M, 0., .012, ease=2)
        yield
        w = self.held_width(a)
        still = hinged.score(p[None], [(hinged.edges(self.picture(), 1.1), self.see, kin.HEAD)], hinged.SHUT, .30)[0]            # a thin case reads as nothing between the fingers: does it still lie there
        self.log(event="front_edge", width=w, still=still)
        if w < .0002 or w > .025 or still > .85:                             # nothing between the fingers, or not this, or it lies where it was
            self.line(a, x - M[:, 0] * .08 + Z * .08, M, wide, .02)
            self.back(a)
            yield
            return None
        # hand over in the air
        ps, Ms = g["pose_second"]
        together(self, lambda: self.joints(a, g["q_first"], 0., .09), a, lambda: self.past(b, g["q_back"], wide), b)
        self.hold(a, 0., 3)
        self.line(b, ps, Ms, wide, .012)
        self.hold(b, wide, 1)
        self.hold(b, 0., 8)
        yield
        w = self.held_width(b)
        self.log(event="side_edge", width=w)
        for deeper in (.010, .018):                                          # the first hand lets go only when the second one holds it
            if w >= .0002:
                break
            self.hold(b, wide, 5)
            self.line(b, ps + Ms[:, 0] * deeper, Ms, wide, .006)
            self.hold(b, 0., 8)
            yield
            w = self.held_width(b)
            self.log(event="side_edge", width=w, deeper=deeper)
        if w < .0002:                                                        # back to where it was taken
            self.hold(b, wide, 5)
            self.line(b, ps - Ms[:, 0] * .10, Ms, wide, .014)
            together(self, lambda: self.back(b), b, lambda: self.hold(a, 0., 2), a)
            self.joints(a, q[2], 0., .08)
            self.line(a, x + Z * .004, M, 0., .012, ease=2)
            self.hold(a, wide, 6)
            self.line(a, x - M[:, 0] * .09, M, wide, .014)
            self.back(a)
            yield
            return None
        self.hold(a, wide, 6)
        pf, Mf = g["pose_first"]
        self.line(a, pf - Mf[:, 0] * .09, Mf, wide, .014)
        # upright over the slot
        q0, q1, q2 = g["hold"][2]
        out = self.aside if abs(kin.fk(a, np.zeros(6))[0][0] - slot["mid"][0]) < .20 else self.back                 # at rest its fingers would be in the way there
        together(self, lambda: out(a), a, lambda: self.joints(b, q0, 0., .08), b)
        self.hold(b, 0., 4)
        yield
        if self.dump:
            np.savez_compressed(f"{self.dump}_t{self.t}_over.npz", rgb=self.picture())
        x0, M = kin.fk(b, q0)
        down = float(x0[2] - kin.fk(b, q2)[0][2])
        n = np.array([-slot["dir"][1], slot["dir"][0], 0])
        rest, at, off = self.lag(b), 0., 0.
        hits, felt, tries = [], [], iter([.002, -.002, .004, -.004, .006, -.006])
        deep = lambda: x0 + n * off - Z * at
        at = max(0., down - (slot["top"] - slot["floor"]) - .006)            # to just above the rims it goes in one move
        self.line(b, deep(), M, 0., .010)
        while at < down + .006:                                              # down until something bears it: the floor, or the rim beside the slot
            at += .005
            self.line(b, deep(), M, 0., .004)
            self.hold(b, 0., 1)
            yield
            lag = self.lag(b) - rest
            felt.append(round(float(lag[2]) * 1000, 1))
            if lag[2] > .003:
                hits.append((at, off, *lag))
                if at > down - .014:
                    break
                k = next(tries, None)
                if k is None:
                    break
                at, off = at - .009, k
                self.line(b, deep(), M, 0., .004)
        in_ = at > down - .014
        self.log(event="lowered", at=at, of=down, off=off, inside=in_, hits=hits, felt=felt)
        self.hold(b, grip(.016), 6)
        self.line(b, deep() - M[:, 0] * .10, M, grip(.016), .010)
        self.back()
        yield
        return in_
