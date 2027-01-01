"""A small thing exactly into a matching narrow opening: a flat or square thing end first, or a round flat one on its edge.

The openings are dark marks in the top of the goal; how the thing lies, which end goes in and which way round it fits show in the close-up. One hand does it alone,
or the first one sets the thing upright in the air and the other one takes it by its far end. What does not go in is tried again a little beside."""
import itertools
import re

import cv2
import numpy as np

from . import kin, mind, slots
from .base import ARMS, TABLE, expm, grasp_R, grip, solve, together
from .path import choose

UP3 = np.array([0, 0, 1.])
HEIGHTS = (.055, .045), (.035, .025)       # so far above the opening, and above the thing in the other hand, a hand comes in (the lower one near the middle, where high up is out of reach)
OTHER = {"left": "right", "right": "left"}
TELLS = re.compile(r"\b(insert|plug|slot|deposit|drop)\w*\b", re.I)


def strip(m):
    """Middle line of a long pixel mask: (centre, direction)."""
    y, x = np.nonzero(m)
    p = np.stack([x, y], 1).astype(float)
    for _ in range(3):
        c = p.mean(0)
        d = np.linalg.eigh(np.cov((p - c).T))[1][:, 1]
        off = (p - c) @ [-d[1], d[0]]
        p = p[np.abs(off) < max(2.5, 2 * off.std())]
    return p.mean(0), d * np.sign(d[1] or 1.), float(np.ptp(np.percentile((p - p.mean(0)) @ d, (1, 99))))


def outline(poly, shape):
    m = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull(np.float32(poly)).astype(np.int32), 1)
    return m > 0


def disc(x, y, w, r, z, cam, shape, thick=.002, low=-1.):
    a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    a = a[np.sin(a) > low]
    e, n = np.array([np.cos(w), np.sin(w), 0]), np.array([-np.sin(w), np.cos(w), 0])
    P = np.concatenate([np.array([x, y, z]) + r * np.cos(a)[:, None] * e + r * np.sin(a)[:, None] * UP3 + s * thick / 2 * n for s in (-1, 1)])
    return outline(cam.project(P), shape)


def box_views(p, views):
    """Overlap of an upright box (x, y, yaw, length, width, height) with the outlines in several pictures."""
    x, y, w, l, b, h = p
    c, s = np.cos(w), np.sin(w)
    F = np.array([[i * l / 2, j * b / 2] for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]) @ np.array([[c, s], [-s, c]]) + [x, y]
    V = np.array([[*f, TABLE + z] for z in (0, h) for f in F])
    q = []
    for m, see, cam in views:
        o = outline(cam.project(V), m.shape) & see
        q.append((o & m).sum() / max((o | m).sum(), 1))
    return float(np.mean(q)), q


def off_stand(poses):
    """Whether a hand in these poses keeps clear of the post of the head camera, which stands in the middle of the near edge."""
    return all(not (abs(q[0]) < .11 and q[1] < -.36) for p, M in poses for q in (p - s * M[:, 0] for s in (.08, .16, .24, .30)))


class Fitter:
    """What goes in where, for acts like "insert A into B", "plug A into B"."""

    # ---------- the way in ----------
    def fits(self, a, text):
        """Whether this act may be about a tight fit: one thing, and a word for putting it into something."""
        return a.do == "place" and a.on is not None and len(a.things) == 1 and a.things[0].count in (None, 1) and not a.things[0].many and TELLS.search(text) is not None

    def do_fit(self, a, acts, text):
        """Returns whether it was taken care of."""
        for self.quick in (True, False):                        # first with the parked arms still in the picture: they often hide nothing that matters
            T = yield from self.scene()
            if self.quick:
                T = [t for t in T if not (t.xy[1] < -.27 and abs(t.xy[0]) < .33)]      # the parked hands
            C = self.cast(T, a.things[:1], [a.on])
            what, goals = C.get(id(a.things[0]), []), C.get(id(a.on), [])
            H = self.head_openings(what, goals)
            if not self.quick:
                break
            edge = cv2.dilate((~self.see).astype(np.uint8), np.ones((5, 5))) > 0
            cut = lambda t: t.mask is not None and (cv2.dilate(t.mask.astype(np.uint8), np.ones((3, 3))) > 0)[edge].any()
            if what and not cut(what[0]) and (H or (len(goals) == 1 and not cut(goals[0]))):
                break
        self.quick = False
        self.log(event="fit", what=[t.xy for t in what], goal=[t.xy for t in goals], openings=[(o["uv"], o["slim"], o["deep"], o["area"]) for o in H[:4]])
        if not what or what[0].mask is None or not H and (len(goals) != 1 or goals[0].mask is None):
            return False
        t, g = what[0], goals[0] if goals else None
        size = self.usual(a.things[0])
        flat = size is not None and size[2] < .25 * size[1]
        self.gold = None
        stands = flat and re.search(r"\bfrom (?:the|its|a) (?:\w+ )?(?:holder|stand|rack|slot|base)\b", text, re.I) is not None
        if stands:
            self.gold = slots.golden(self.first, self.see)
        near = yield from self.look_both(t, g, H[0]["uv"] if H else None)
        if near is None:
            return False
        vt, vg = near
        S = self.see_slots(vg, H[0]["uv"] if H else None)
        seen = [vg.cam.pos]
        for h in [H[0], *H[:2]] if H and not S else []:                  # from another side, then the next best mark
            vg = yield from self.look_again(h["uv"], seen)
            S = vg and self.see_slots(vg, h["uv"])
            if S:
                break
        if not S:
            return False
        if H and not stands and len(S["all"]) == 1 and S["all"][0]["odd"] < 1.15:      # both ends look much alike: once more from another side
            vg = yield from self.look_again(H[0]["uv"], seen)
            S2 = vg and self.see_slots(vg, H[0]["uv"])
            if S2 and S2["all"][0]["odd"] > S["all"][0]["odd"]:
                S = S2
        turn = any(x.do == "turn" for x in acts[[x is a for x in acts].index(True) + 1:])
        if stands:
            X = self.see_disc(t, vt, size)
            ok = X is not None and (yield from self.fit_disc(X, S))
        else:
            X = self.see_long(t, vt, S)
            ok = X is not None and (yield from self.fit_long(X, S, turn, re.search(r"\b(?:other|second) (?:hand|arm|gripper)\b", text, re.I) is not None))
        self.log(event="fitted", ok=bool(ok))
        if ok and turn:
            self.turned_it = True
        return bool(ok)

    # ---------- seeing ----------
    def head_openings(self, what, goals):
        """Openings that show in the head picture, the likeliest first: in the goal, or where there is none anywhere but on the thing."""
        near = cv2.dilate(what[0].mask.astype(np.uint8), np.ones((9, 9))) > 0 if what and what[0].mask is not None else np.zeros_like(self.see)
        O = [o for o in slots.openings(self.first, self.see) if not (o["mask"] & near).any()]
        O = [o for o in O if abs(kin.unproject(o["uv"], TABLE + .06)[0]) < .5]
        for g in goals:
            if g.mask is not None:
                m = cv2.dilate(g.mask.astype(np.uint8), np.ones((31, 31))) > 0
                on = [o for o in O if m[int(o["uv"][1]), int(o["uv"][0])]]
                if on:
                    return on
        return O

    def look_from(self, P, arm, seen=()):
        """Best (cost, joints) for the wrist camera of this arm to see all the points P from close by, more or less from above."""
        p, b = P.mean(0), kin.BASE[arm][:2]
        fwd = np.r_[(p[:2] - b) / np.linalg.norm(p[:2] - b), 0]
        G, M = [], []
        for back, up, tilt, turn, f in itertools.product((.03, .06, .09, .12, .15), (.07, .10, .13), np.deg2rad((0, 15, 30)), np.deg2rad((0, 40, -40)), (1, -1)):
            d = kin.rot(2, turn) @ fwd
            R = grasp_R([-d[1], d[0], 0], d, tilt)
            G.append(p - back * d + [0, 0, up])
            M.append(np.stack([R[:, 0], f * R[:, 1], np.cross(R[:, 0], f * R[:, 1])], 1))
        q, ok = solve(arm, np.array(G), np.array(M), [self.last()[0][arm]] + [np.array(s, float) for s in ((0, 1.2, 1.2, .5, 0, 0), (0, 1.8, 1.4, .8, 0, 0), (0, 1.0, 1.6, 1.2, 0, 0))])
        own = cv2.dilate((mind.FINGERS[..., ARMS.index(arm)] > 0).astype(np.uint8), np.ones((61, 61))) > 0
        best = None
        for i in np.flatnonzero(ok):
            cam = kin.wrist(arm, q[i])
            u, d = cam.project(P), cam.depth(P)
            if (d < .09).any() or (d > .32).any() or (u[:, 0] < 60).any() or (u[:, 0] > 580).any() or (u[:, 1] < 60).any() or (u[:, 1] > 420).any() or own[u[:, 1].astype(int), u[:, 0].astype(int)].any():
                continue
            ray = (p - cam.pos) / np.linalg.norm(p - cam.pos)
            m = u.mean(0)
            c = np.abs(q[i] - self.last()[0][arm]).max() + np.hypot(m[0] - 320, m[1] - 190) / 200 + 2 * max(0, d.mean() - .22) + 1.5 * max(0, .93 + ray[2])
            c += sum(3 * max(0, 1 - np.linalg.norm(cam.pos - s) / .08) for s in seen)       # not again from where it did not show
            if best is None or c < best[0]:
                best = float(c), q[i]
        return best

    def look_both(self, t, g, uv):
        """Close-ups of the thing and of the goal, at the same time where the hands do not get in each other's way. Returns the two views."""
        pt = np.r_[self.stand(t) if not hasattr(t, "lies") else t.lies[0], TABLE + .01][None]
        if getattr(self, "gold", None) is not None:
            pt = np.r_[kin.unproject(self.gold, TABLE + .02)[:2], TABLE + .02][None]
        h = float(np.clip(self.top_height(g), .02, .12)) if g is not None else .07
        if uv is None:
            y, x = np.nonzero(g.mask)
            Q = kin.unproject(np.c_[x, y].astype(float), TABLE + h)[:, :2]
            box = cv2.boxPoints(cv2.minAreaRect(np.float32(Q * 1000))) / 1000
            pg = np.c_[box * .5 + box.mean(0) * .5, np.full(4, TABLE + h)]
        else:
            pg = np.array([np.r_[kin.unproject(uv, TABLE + z)[:2], TABLE + z] for z in (.045, .085, .125)])
        W = {(k, a): self.look_from(p, a) for k, p in (("t", pt), ("g", pg)) for a in ARMS}
        self.log(event="goal_guess", at=pg.mean(0), ways={k + a: w and w[0] for (k, a), w in W.items()})
        ways = []
        for a in ARMS:
            w, v = W["t", a], W["g", OTHER[a]]
            side = -1 if a == "left" else 1
            if w and v and side * (pt[0, 0] - pg[:, 0].mean()) > .12:
                ways.append((max(w[0], v[0]) + .2 * min(w[0], v[0]), a))
        out = {}
        if ways:
            a = min(ways)[1]
            jobs = [[("t", a), ("g", OTHER[a])]]
        else:
            one = [min(((W[k, a][0], (k, a)) for a in ARMS if W[k, a]), default=None) for k in "gt"]
            if None in one:
                self.log(event="cannot_watch", spots=[pt.mean(0), pg.mean(0)])
                return None
            jobs = [[one[0][1]], [one[1][1]]]
        for job in jobs:
            f = {a: (lambda a=a, q=W[k, a][1]: (self.joints(a, q, .55, .13), self.hold(a, .55, 5))) for k, a in job}
            A = list(f)
            if len(A) == 2:
                together(self, f[A[0]], A[0], f[A[1]], A[1])
            else:
                o = OTHER[A[0]]
                if np.abs(self.last()[0][o]).max() > .05:
                    together(self, lambda: self.home(o), o, f[A[0]], A[0])
                else:
                    f[A[0]]()
            yield
            for k, a in job:
                v = self.wrist_view(a)
                v.rgb, v.arm = self.picture(f"cam_{a}_wrist"), a
                out[k] = v
        self.goal_guess, self.thing_guess = pg.mean(0), pt.mean(0)
        return out["t"], out["g"]

    def look_again(self, uv, seen):
        """Another close-up of what shows at uv in the head picture, from a new place."""
        P = np.array([np.r_[kin.unproject(uv, TABLE + z)[:2], TABLE + z] for z in (.045, .085, .125)])
        a, w = min(((a, self.look_from(P, a, seen)) for a in ARMS), key=lambda k: 9 if k[1] is None else k[1][0])
        if w is None:
            return None
        o = OTHER[a]
        if (self.last()[0][o] != 0).any() and abs(kin.fk(o, self.last()[0][o])[0][0]) < .2:
            self.home(o)
        self.joints(a, w[1], .55, .13)
        self.hold(a, .55, 5)
        yield
        v = self.wrist_view(a)
        v.rgb, v.arm = self.picture(f"cam_{a}_wrist"), a
        seen.append(v.cam.pos)
        self.goal_guess = P.mean(0)
        self.log(event="look_again", arm=a, at=P.mean(0), cost=w[0])
        return v

    def top_height(self, g):
        """How high the top of the goal is, roughly, from the head picture: from the usual size of such things or its outline."""
        r, h = self.stature(g)
        return float(np.clip(h if not hasattr(g, "lies") else g.lies[1], .015, .14))

    @staticmethod
    def closed_up(m):
        out = np.zeros(m.shape, np.uint8)
        cv2.drawContours(out, cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, 1, -1)
        return out > 0

    def blob_at(self, v, p):
        """The outline in a close-up that shows what stands at p."""
        u = v.cam.project(p)
        n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(v.fg.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5))), connectivity=8)
        best = None
        for i in range(1, n):
            if st[i, 4] < 300:
                continue
            y, x = np.nonzero(lab == i)
            d = np.hypot(x - u[0], y - u[1]).min()
            if best is None or d - .02 * np.sqrt(st[i, 4]) < best[0]:
                best = d - .02 * np.sqrt(st[i, 4]), i
        return None if best is None or best[0] > 90 else self.closed_up(lab == best[1])

    def see_slots(self, v, uv):
        """Openings in the top of the goal, in the close-up: dict(top, all, pairs). uv: the opening in the head picture, if it shows there."""
        if uv is not None:
            best = None
            G = slots.gashes(v.rgb, v.see, 101, 80, 6000, dark=.6, black=130, slim=1.5)
            for o in G:
                p, miss = slots.crossing(v.cam, o["uv"], kin.HEAD, uv)
                if .005 < p[2] - TABLE < .20 and miss < .006 and (best is None or miss - .001 * o["deep"] < best[0]):
                    best = miss - .001 * o["deep"], o, p[2] - TABLE, miss
            if best is None:
                self.log(event="no_opening", seen=[(o["uv"], *[x if np.isscalar(x) else x - [0, 0, TABLE] for x in slots.crossing(v.cam, o["uv"], kin.HEAD, uv)]) for o in G[:4]])
                return None
            _, o, z, miss = best
            z2, q, _ = slots.height((v.rgb, v.cam), (self.first, kin.HEAD), o["mask"], np.arange(max(z - .02, 0), z + .02, .002))
            if q > .85 and abs(z2 - z) < .015:
                z = (z + z2) / 2
            s, s0 = slots.slit(slots.grown(o, v.rgb, v.see), v.cam, z), slots.slit(o["mask"], v.cam, z)
            if s["long"] > 1.3 * s0["long"]:
                s = s0
            self.log(event="slots", top=z, miss=miss, sweep=z2, agree=q, at=[s["mid"]], round=[s["round"]], long=[s["long"]], wide=[s["wide"]], odd=[s["odd"]], dir=[s["dir"]])
            return dict(top=z, all=[s], pairs=[])
        O = slots.slits(v.rgb, v.see)
        P, I, S, q = [], [], [], None
        for z in (.02, .035, .05):                                    # how far apart they are shows only when the height is about right
            S = [slots.slit(o["mask"], v.cam, z) for o in O]
            I = [i for i, s in enumerate(S) if np.linalg.norm(s["mid"] - self.goal_guess[:2]) < .14 and np.linalg.norm(s["mid"] - self.thing_guess[:2]) > .05]
            if slots.pairs([S[i] for i in I]):
                break
        for k in range(2):
            S = [slots.slit(o["mask"], v.cam, z) for o in O]
            I = [i for i, s in enumerate(S) if .003 < s["long"] < .03 and .0005 < s["wide"] < .006 and np.linalg.norm(s["mid"] - self.goal_guess[:2]) < .14 and np.linalg.norm(s["mid"] - self.thing_guess[:2]) > .05]
            P = slots.pairs([S[i] for i in I])
            if not P:
                break
            on = [o["mask"] for o, s in zip(O, S) for p in P if np.linalg.norm(s["mid"] - p[0]) < .55 * p[2] + .001]
            if k == 0:
                z, q, _ = slots.height((v.rgb, v.cam), (self.first, kin.HEAD), np.any(on, 0), np.arange(.006, .08, .002))
        self.log(event="slots", top=z, agree=q if P else None, found=len(O), at=[S[i]["mid"] for i in I], long=[S[i]["long"] for i in I], pairs=[(p[0], p[1], p[2]) for p in P])
        if not P:
            return None
        P = [(m, d * np.sign(d @ P[0][1]), r) for m, d, r in P]
        far = max(((a, b) for a in P for b in P), key=lambda k: np.linalg.norm(k[1][0] - k[0][0]))
        row = far[1][0] - far[0][0]
        if np.linalg.norm(row) > .025 and abs(row @ far[0][1]) > .99 * np.linalg.norm(row):       # several in a row show the direction much better
            row = row / np.linalg.norm(row) * np.sign(row @ P[0][1])
            P = [(m, row, r) for m, d, r in P]
        return dict(top=z, all=[S[i] for i in I], pairs=P)

    def see_disc(self, t, v, size):
        """A coin-like thing that stands on its edge: (centre, direction of its plane, radius)."""
        rgb = cv2.GaussianBlur(v.rgb, (3, 3), 0).astype(float)
        r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        u = v.cam.project(self.thing_guess)
        Y, X = np.indices(r.shape)
        m = v.see & (g > 1.5 * b) & (g > .6 * r) & (r > 60) & (np.hypot(X - u[0], Y - u[1]) < 130)
        n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(m.astype(np.uint8), np.ones((3, 3))), connectivity=8)
        if n < 2 or st[1:, 4].max() < 100:
            self.log(event="no_disc", most=int(st[1:, 4].max()) if n > 1 else 0)
            return None
        m &= lab == 1 + st[1:, 4].argmax()
        c, d, L = strip(m)
        ends = v.cam.unproject(np.array([c - d * L / 2, c + d * L / 2]), TABLE + .5 * size[0] + .002)[:, :2]
        rad = float(np.clip(np.linalg.norm(ends[1] - ends[0]) / 2, .4 * size[0], .7 * size[0]))
        x, y = ends.mean(0)
        w = float(np.arctan2(*(ends[1] - ends[0])[::-1]))
        z = TABLE + rad + .003

        def err(q):
            k = disc(*q, rad, z, v.cam, m.shape, low=0.)                        # the lower part is in the holder
            if k.sum() < 20:
                return np.full(3, 99.)
            e, f, _ = strip(k)
            f = f * np.sign(f @ d)
            n_ = np.array([-d[1], d[0]])
            return np.array([(e - c) @ n_, (e - c) @ d, 60 * (d[0] * f[1] - d[1] * f[0])])
        q = np.array([x, y, w])
        for _ in range(8):
            e0 = err(q)
            J = np.stack([(err(q + h) - e0) / np.abs(h).max() for h in np.diag([.001, .001, .05])], 1)
            if not np.isfinite(J).all() or abs(np.linalg.det(J)) < 1e-9:
                break
            s = -np.linalg.solve(J, e0)
            q = q + s * min(1, .006 / max(np.abs(s[:2]).max(), 1e-9), .25 / max(abs(s[2]), 1e-9))
        e0 = err(q)
        self.log(event="disc", at=q[:2], yaw=q[2], radius=rad, off=np.abs(e0).max(), pixels=int(m.sum()))
        if np.abs(e0).max() > 4 or np.linalg.norm(q[:2] - self.thing_guess[:2]) > .05:
            return None
        return dict(c=np.r_[q[:2], z], way=float(q[2]), r=rad)

    def prongs(self, o, u, v, z, views):
        """How much it looks like two thin parallel rods in front of this end: (score, distance between them)."""
        best = (0., .012)
        for rgb, see, cam in views:
            lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
            a, b = np.arange(-.016, .0161, .0005), np.arange(.004, .0115, .0005)
            P = np.concatenate([(o + b[:, None, None] * u + a[None, :, None] * v), np.full((len(b), len(a), 1), z)], 2)
            uv = cam.project(P).astype(np.float32)
            if (uv < 4).any() or (uv[..., 0] > rgb.shape[1] - 5).any() or (uv[..., 1] > rgb.shape[0] - 5).any():
                continue
            ok = cv2.remap(see.astype(np.uint8), uv[..., 0], uv[..., 1], cv2.INTER_NEAREST)
            if ok.mean() < .9:
                continue
            I = cv2.remap(lab, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR)
            ground = np.median(I.reshape(-1, 3), 0)
            D = np.linalg.norm((I - ground)[..., 1:], axis=2).mean(0) + .3 * np.abs(I[..., 0] - ground[0]).mean(0)      # how unlike the table, along the end
            at = lambda x: np.interp(x, a, D)
            for s, c in itertools.product(np.arange(.008, .0181, .0005), np.arange(-.0015, .0016, .0005)):
                q = min(at(c - s / 2), at(c + s / 2)) - max(at(c), .5 * (at(c - s) + at(c + s)))
                if q > best[0]:
                    best = float(q), float(s)
        return best

    def see_long(self, t, v, S):
        """A lying thing that goes in end first. Its frame: u towards the end that goes in, v across, w = u x v."""
        m = self.blob_at(v, self.thing_guess)
        if m is None:
            self.log(event="no_thing_there")
            return None
        y, x = np.nonzero(t.mask)
        uv = v.cam.project(np.c_[kin.unproject(np.c_[x, y].astype(float), TABLE + .008)[:, :2], np.full(len(x), TABLE + .008)]).round().astype(int)
        uv = uv[(uv[:, 0] >= 0) & (uv[:, 0] < 640) & (uv[:, 1] >= 0) & (uv[:, 1] < 480)]
        zone = np.zeros(m.shape, np.uint8)
        zone[uv[:, 1], uv[:, 0]] = 1
        zone = cv2.dilate(cv2.morphologyEx(zone, cv2.MORPH_CLOSE, np.ones((15, 15))), np.ones((61, 61))) > 0
        if (m & ~zone).sum() > .15 * m.sum():
            m = slots.stands_out(v.rgb, zone & v.see)
            if m is None:
                self.log(event="no_thing_there")
                return None
        body = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((13, 13))) > 0
        head = cv2.morphologyEx(t.mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5))) > 0
        sharp = slots.stands_out(self.first, (cv2.dilate(t.mask.astype(np.uint8), np.ones((11, 11))) > 0) & self.head.see, t.mask)
        if sharp is not None and .6 < sharp.sum() / t.mask.sum() < 1.6:
            head = cv2.morphologyEx(sharp.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5))) > 0
        best = None
        if body.sum() > .6 * m.sum() and head.sum() > .5 * t.mask.sum():
            views = [(body, cv2.erode(v.see.astype(np.uint8), np.ones((5, 5))) > 0, v.cam), (head, self.head.see, kin.HEAD)]
            y, x = np.nonzero(body)
            P = v.cam.unproject(np.c_[x, y].astype(float), TABLE + .02)[:, :2]
            (cx, cy), (l, b), ang = cv2.minAreaRect(np.float32(P * 1000))
            q = np.array([cx / 1000, cy / 1000, np.deg2rad(ang), l / 1000, b / 1000, .02])
            step = np.array([.004, .004, .12, .004, .004, .006])
            slope = [np.r_[(q[:2] - k.pos[:2]) / (k.pos[2] - TABLE), 0, 0, 0, 1] for k in (v.cam, kin.HEAD)]      # taller and further back looks much the same from there
            ways = [e * s for e in np.eye(6) for s in (1, -1)] + [np.r_[k[:2] * a, 0, 0, 0, 1] * s for k in slope for a in (.5, 1.) for s in (1, -1)]
            val = box_views(q, views)[0]
            while step[0] > .0002:
                old = val
                for e in ways:
                    p = q + (e * step if abs(e).sum() == 1 else e * step[5])
                    if p[3:].min() > .004:
                        w = box_views(p, views)[0]
                        if w > val:
                            q, val = p, w
                if val <= old:
                    step = step / 2
            best = q, box_views(q, views)
            self.log(event="box", at=q[:2], yaw=q[2], size=q[3:], fit=best[1][1])
        if best is not None and min(best[1][1]) > .65 and np.mean(best[1][1]) > .78 and best[0][5] > .010:
            x, y, w, l, b, h = best[0]
            c, e = np.array([x, y]), np.array([np.cos(w), np.sin(w)])
            f = np.array([-e[1], e[0]])
            views = [(v.rgb, v.see, v.cam), (self.first, self.head.see, kin.HEAD)]
            E = []
            for u, a_, half, wide in ((e, f, l / 2, b), (-e, -f, l / 2, b), (f, -e, b / 2, l), (-f, e, b / 2, l)):
                E.append((*self.prongs(c + u * half, u, a_, TABLE + h / 2, views), u, a_, half, wide))
            i = int(np.argmax([k[0] for k in E]))
            self.log(event="prongs", scores=[k[0] for k in E], apart=[k[1] for k in E], end=E[i][2])
            score, apart, u, a_, half, wide = E[i]
            p = .015                                                          # how far such prongs reach out
            u, a_ = np.r_[u, 0.], np.r_[a_, 0.]
            o = np.r_[c, TABLE + h / 2 + .002] + u * (half + p)              # rounded edges make it look a little lower than it is
            if score > 4 and max(half * 2, wide) < 2.4 * min(half * 2, wide):
                return dict(o=o, A=np.stack([u, a_, np.cross(u, a_)], 1), L=2 * half + p, D=p, wide=wide, thick=h, apart=apart, block=True)
        # flat, of any outline
        h = .010
        y, x = np.nonzero(slots.stands_out(v.rgb, cv2.dilate(m.astype(np.uint8), np.ones((25, 25))) > 0, m))
        P = v.cam.unproject(np.c_[x, y].astype(float), TABLE + h / 2)[:, :2]
        c = P.mean(0)
        d = np.linalg.eigh(np.cov((P - c).T))[1][:, 1]
        for k in range(4):
            n = np.array([-d[1], d[0]])
            a, b = (P - c) @ d, (P - c) @ n
            lo, hi = np.percentile(a, (.2, 99.8))
            Q = np.linspace(lo, hi, 41)
            W = [(np.ptp(np.percentile(b[s], (1, 99))), np.percentile(b[s], (1, 99)).mean(), (Q[i] + Q[i + 1]) / 2) if s.sum() > 5 else (9, 0, 0) for i in range(40) for s in [(a >= Q[i]) & (a < Q[i + 1])]]
            W = np.array(W)
            thin = np.percentile(W[2:-2, 0], 15)
            stem = W[2:-2][W[2:-2, 0] < 1.25 * thin]                              # the slim part tells the true axis
            if len(stem) < 5 or np.ptp(stem[:, 2]) < .2 * (hi - lo):
                break
            lines = [(np.abs(stem[:, 1] - stem[i, 1] - (stem[j, 1] - stem[i, 1]) / (stem[j, 2] - stem[i, 2]) * (stem[:, 2] - stem[i, 2])) < .0006)
                     for i in range(len(stem)) for j in range(i + 4, len(stem))]
            on = max(lines, key=lambda k: k.sum()) if lines else np.ones(len(stem), bool)      # the line most of the slim pieces agree on
            s, off = np.polyfit(stem[on, 2], stem[on, 1], 1)
            d = d + s * n
            d /= np.linalg.norm(d)
            c = c + off * n
        n = np.array([-d[1], d[0]])
        a, b = (P - c) @ d, (P - c) @ n
        lo, hi = np.percentile(a, (.2, 99.8))
        L = hi - lo
        wide = [np.ptp(np.percentile(b[k], (1, 99))) for k in (a < lo + .33 * L, a > hi - .33 * L)]
        if wide[1] > wide[0]:                                                     # the slim end goes in, the broad one is to hold it by
            d, a, lo, hi, n, b = -d, -a, -hi, -lo, -n, -b
        tip = (a > hi - .4 * L)
        v0, v1 = np.percentile(b[tip], (1, 99))
        if v0 + v1 < 0:                                                           # v towards the side that reaches out
            n, v0, v1 = -n, -v1, -v0
        u, a_ = np.r_[d, 0.], np.r_[n, 0.]
        prof = [np.ptp(np.percentile(b[k], (1, 99))) if k.sum() > 5 else 0 for q in np.linspace(hi, lo, 30) for k in [np.abs(a - q) < .02 * L]]
        thin = float(np.percentile([q for q in prof if q > 0], 20))
        slim = [i for i in range(8, 27) if prof[i] <= 1.9 * thin]                      # broad from there on to the rear end (teeth near the tip do not count)
        neck = (slim[-1] + 1 if slim and slim[-1] < 26 else 22) / 29 * L
        self.log(event="flat", at=c, along=d, long=L, thin=thin, tip=(v0, v1), broad=max(wide), neck=neck, pixels=len(x))
        if L < 1.8 * max(wide):
            return None
        return dict(o=np.r_[c + d * hi, TABLE + h / 2], A=np.stack([u, a_, np.cross(u, a_)], 1), L=float(L), D=float(neck), wide=max(wide), thick=.004, tip=(v0, v1), thin=thin, neck=neck, block=False)

    # ---------- end first ----------
    def goals_long(self, X, S):
        """[(cost, where the axis goes, direction of v)]"""
        if X["block"]:
            P = sorted(S["pairs"], key=lambda p: abs(p[2] - X["apart"]))
            if not P:
                return []
            mid = np.mean([p[0] for p in P], 0)
            return [(.05 * (np.linalg.norm(p[0] - mid) > .01) + 40 * abs(p[2] - P[0][2]), p[0], s * p[1]) for p in P for s in (1, -1)]
        s = max(S["all"], key=lambda s: s["long"] * s["wide"])
        v0, v1 = X["tip"]
        both = s["odd"] < 1.06 or v1 + v0 < .15 * (v1 - v0)
        by_ends = s["mid"] - s["dir"] * (v0 + v1) / 2
        out = [(0., (by_ends + s["round"]) / 2 if s["odd"] > 1.06 else by_ends, s["dir"])]
        return out + ([(.1, s["mid"] + s["dir"] * (v0 + v1) / 2, -s["dir"])] if both else [])

    def plan_long(self, X, S, turn, pass_on):
        o, A, L, D, top = X["o"], X["A"], X["L"], X["D"], TABLE + S["top"]
        G = self.goals_long(X, S)
        if not G:
            return None
        start, u = getattr(self, "start_from", None) or self.last()[0], A[:, 0]
        high = .055                                                               # above everything while the hand still turns
        frame = lambda w: np.stack([-UP3, np.r_[w, 0.], np.cross(-UP3, np.r_[w, 0.])], 1)

        def first(s, f, t):
            M = grasp_R(f * A[:, 1], u, np.deg2rad(t))
            g = o - u * s
            g[2] = max(TABLE + .0025, g[2] - .007)
            return g, M, A.T @ (g - o), A.T @ M

        def turned(p, M, c, w):
            R = kin.rot(2, w)
            return c + R @ (p - c), R @ M
        w = -np.pi / 3
        best = None
        hold = L - .015
        # alone
        C = []
        for arm, (cost, c, d), f, t, s in itertools.product(ARMS, G, (1, -1), (15, 30, 45, 60) if X["block"] else (0, 15, 30, 45), (L - .019,)):
            over = max(0, (c[0] if arm == "left" else -c[0]) + .08, (o[0] if arm == "left" else -o[0]) + .02)
            if s < D + .010:
                continue
            g, M, rp, rM = first(s, f, t)
            U, c3 = frame(d), np.r_[c, top]
            at = lambda z: (c3 + [0, 0, z] + U @ rp, U @ rM)
            e = at(-D)
            C.append((cost + .004 * abs(t - (45 if X["block"] else 15)) + min(1.2, 8 * over), arm, [(g - M[:, 0] * .06, M), (g, M), (g + [0, 0, .10], M), at(high), e, *([turned(*e, c3, w)] if turn else []), (e[0] - e[1][:, 0] * .06, e[1])], ("one", c3, d, rp, rM)))
        a = choose(C, start, 2.6, key=4) if C else None
        if a:
            best = a[0] + (1.2 if pass_on else .4), a
        # from hand to hand
        K = "left" if o[0] < 0 else "right"
        places = sorted(itertools.product((0, .08, -.08, .15, -.15), (-.19, -.25, -.13, -.07), (.075, .115)), key=lambda m: m[2] > .1 or abs(m[0]) > .1)
        for (over, near), K in itertools.product(HEIGHTS, (K, OTHER[K])):
            if best and over < HEIGHTS[0][0]:
                break
            for x, y, z in places:
                if best and best[0] < (1.3 if y > -.26 and z < .1 and abs(x) < .1 else 2.6):
                    break
                H, P1, P2 = np.array([x, y, TABLE + z]), [], []
                for psi in np.deg2rad(np.arange(0, 360, 30)):
                    U = frame(np.array([np.cos(psi), np.sin(psi)]))
                    for f, t in itertools.product((1, -1), (0, 15, 30)):
                        g, M, rp, rM = first(max(hold - .020, D * .6), f, t)
                        h = H + U @ rp, U @ rM
                        if not off_stand([h, (h[0] - .065 * h[1][:, 0], h[1])]):
                            continue
                        P1.append((.5 * (h[1][2, 2] < 0) + .003 * t + .6 * (t > 15) + (1.5 if abs(x) > .1 and y < -.2 else 0), K, [(g - M[:, 0] * .06, M), (g, M), (g + [0, 0, .07], M), h, (h[0] - .065 * h[1][:, 0], h[1])], (psi, rp, rM)))
                    for h, (cost, c, d), lean in itertools.product((1, -1), G, (0,) if X["block"] else (0, 20, -20)):
                        a_ = np.array([np.cos(np.deg2rad(lean)), np.sin(np.deg2rad(lean)), 0.])       # it may lean over in the plane of the thing
                        rM = np.stack([a_, [0, 0, h], np.cross(a_, [0, 0, h])], 1)
                        cost = cost + .02 * abs(lean)
                        rp = np.array([-hold - (.005 if lean else 0.), 0, 0])                  # leaning, one side of the fingers hangs lower
                        V, c3 = frame(d), np.r_[c, top]
                        at = lambda z: (c3 + [0, 0, z] + V @ rp, V @ rM)
                        q = H + U @ rp, U @ rM
                        P2.append((cost, OTHER[K], [(q[0] + [0, 0, near], q[1]), q, at(over), at(-D), *([turned(*at(-D), c3, w)] if turn else [])], (psi, c3, d, rp, rM)))
                if not P1:
                    continue
                a = choose(P1, start, 2.6, many=12, key=3)
                b = choose(P2, start, 2.8, many=24, key=1) if a else None
                for i, j in itertools.product(a or [], b or []):
                    if i[3][0] == j[3][0] and (best is None or i[0] + j[0] < best[0]):
                        best = i[0] + j[0], i, j, H
        self.log(event="fit_plan", cost=best and best[0], arms=best and [k[1] for k in best[1:3]], goal=best and best[-1 if len(best) == 2 else 2][3][1], mid=best[3] if best and len(best) > 3 else None, goals=len(G))
        return best

    def lay_new(self, X, S, turn):
        """Put it down again where, and pointing where, a hand can then take it and put it in. Returns how it lies then."""
        o, A, L = X["o"], X["A"], X["L"]
        start, C = self.last()[0], []
        busy = np.array([s["mid"] for s in S["all"]])
        for (x, y), psi, f, t, arm in itertools.product([(i, j) for i in (0, .1, -.1, .2, -.2, .3, -.3) for j in (-.08, -.16, -.24)], np.deg2rad(np.arange(0, 360, 45)), (1, -1), (0, 15), ARMS):
            if np.linalg.norm(busy - [x, y], axis=1).min() < .10 or np.hypot(x - o[0], y - o[1]) < .04:
                continue
            M = grasp_R(f * A[:, 1], A[:, 0], np.deg2rad(t))
            g = o - A[:, 0] * (X["D"] + .45 * (L - X["D"]))
            g[2] = max(TABLE + .0025, g[2] - .007)
            Q = kin.rot(2, psi)
            c = np.array([x, y, o[2]])
            p, N = c + Q @ (g - o), Q @ M
            C.append((.3 * np.hypot(x - o[0], y - o[1]) + .4 * (min(np.linalg.norm(kin.BASE[k][:2] - [x, y]) for k in ARMS) < .26), arm, [(g - M[:, 0] * .06, M), (g, M), (g + [0, 0, .06], M), (p + [0, 0, .06], N), (p, N), (p + [0, 0, .07], N)], (c, Q)))
        found = choose(C, start, 2.6, many=30, key=4) if C else []
        best, seen = None, []
        for k in found or []:
            c, Q = k[3]
            if any(np.allclose(c, u) and np.allclose(Q, v) for u, v in seen):
                continue
            seen.append((c, Q))
            Y = dict(X, o=c, A=Q @ A)
            self.start_from = {**start, k[1]: k[2][-1]}
            w = self.plan_long(Y, S, turn, False)
            self.start_from = None
            if w and (best is None or k[0] + w[0] < best[0]):
                best = k[0] + w[0], k, Y
                if w[0] < 1.:
                    break
            if len(seen) > 7:
                break
        self.log(event="lay_new", found=len(found or []), tried=len(seen), at=best and best[2]["o"])
        if best is None:
            return None
        _, (_, arm, Q, _), Y = best
        op, P = grip(min(X["wide"] / 2 + .012, .043)), [kin.fk(arm, q)[:2] for q in Q]

        def go():
            self.up_from_here(arm)
            self.joints(arm, Q[0], op, .11)
            self.take_long(arm, P, op)
            self.joints(arm, Q[3], 0., .09)
            self.line(arm, P[4][0] + [0, 0, .001], P[4][1], 0., .008)
            self.hold(arm, 0., 2)
        together(self, go, arm, lambda: self.home(OTHER[arm]), OTHER[arm])
        yield
        p, M = self.reached(arm)
        d = kin.rotvec(M @ P[4][1].T)
        R = kin.rot(2, float(d[2]))
        Y["o"], Y["A"] = np.r_[(p + R @ (Y["o"] - P[4][0]))[:2], Y["o"][2]], R @ Y["A"]
        self.hold(arm, op, 4)
        self.line(arm, *P[5], op, .014)
        yield
        return Y

    def shut(self, arm, op, n=5):
        for f in np.linspace(op, 0, n + 1)[1:]:
            self.hold(arm, float(f), 1)
        self.hold(arm, 0., 4)

    def fit_long(self, X, S, turn, pass_on):
        way = self.plan_long(X, S, turn, pass_on)
        if way is None or way[0] > 2.4:
            Y = yield from self.lay_new(X, S, turn)
            if Y:
                X, way = Y, self.plan_long(Y, S, turn, pass_on)
            if not way:
                return False
        op = grip(min(X["wide"] / 2 + .012, .043))
        op2 = grip(min(X["thick"] / 2 + .013, .043))
        if len(way) == 2:
            _, arm, Q, (_, c3, d, rp, rM) = way[1]
            P = [kin.fk(arm, q)[:2] for q in Q]
            o = OTHER[arm]

            def go():
                self.up_from_here(arm)
                self.joints(arm, Q[0], op, .11)
                self.take_long(arm, P, op)
                self.joints(arm, Q[3], 0., .09)
            far = (c3[0] if arm == "left" else -c3[0]) > -.08 or (X["o"][0] if arm == "left" else -X["o"][0]) > -.02
            together(self, go, arm, (lambda: self.aside(o)) if far else (lambda: self.home(o)), o)
            S_ = arm
        else:
            _, a, b, H = way
            K, S_, Qa, Qb = a[1], b[1], a[2], b[2]
            (_, c3, d, rp, rM) = b[3]
            P, R = ([kin.fk(k, q)[:2] for q in Q] for k, Q in ((K, Qa), (S_, Qb)))

            def one():
                self.up_from_here(K)
                self.joints(K, Qa[0], op, .11)
                self.take_long(K, P, op)
                self.joints(K, Qa[3], 0., .09)
                self.hold(K, 0., 2)
            together(self, one, K, lambda: (self.up_from_here(S_), self.wait_far(S_)), S_)
            self.joints(S_, Qb[0], op2, .11)
            self.line(S_, *R[1], op2, .010)
            self.hold(S_, op2, 2)
            self.shut(S_, op2)
            yield
            (pk, Mk), (ps, Ms) = self.reached(K), self.reached(S_)
            U = Mk @ a[3][2].T
            tip = pk - U @ a[3][1]
            r = Ms.T @ (tip - ps)
            r[1] = 0.                                                 # its fingers put it in their middle
            new = -(Ms.T @ U).T @ r, U.T @ Ms
            self.log(event="swap", moved=new[0] - rp, turned=float(np.linalg.norm(kin.rotvec(new[1] @ rM.T))))
            if np.linalg.norm(new[0] - rp) < .025 and np.linalg.norm(kin.rotvec(new[1] @ rM.T)) < .3:
                rp, rM = new
            self.hold(K, grip(X["wide"] / 2 + .006), 4)
            self.line(K, *P[4], grip(X["wide"] / 2 + .006), .012)

            def on():
                self.hold(S_, 0., 1)
                p, M = kin.fk(S_, self.last()[0][S_])
                self.line(S_, p + [0, 0, .02], M, 0., .012)
                self.joints(S_, Qb[2], 0., .09)
            together(self, on, S_, lambda: self.home(K), K)
        self.fit_arm = S_
        U = np.stack([-UP3, np.r_[d, 0.], np.cross(-UP3, np.r_[d, 0.])], 1)
        at = lambda z, off=(0, 0): (c3 + np.r_[off, z] + U @ rp, U @ rM)
        yield from self.push_in(S_, at, X["D"], c3)
        if turn:
            p, M = kin.fk(S_, self.last()[0][S_])
            R = kin.rot(2, -np.pi / 3)
            c = np.r_[self.fit_at, 0]
            n = 11
            for i in range(1, n + 1):
                r = kin.rot(2, -np.pi / 3 * i / n)
                self.line(S_, c + r @ (p - c), r @ M, 0., .02)
            self.hold(S_, 0., 5)
            yield
        g = grip(max(X["thick"] if len(way) > 2 else X["wide"], .004) / 2 + .010)
        p, M = kin.fk(S_, self.last()[0][S_])
        self.hold(S_, g, 5)
        self.line(S_, p - .06 * M[:, 0], M, g, .012)
        self.home(*ARMS)
        yield
        return True

    def up_from_here(self, arm):
        """Off the look-out without sweeping over the table."""
        p, M = kin.fk(arm, self.last()[0][arm])[:2]
        if np.abs(self.last()[0][arm]).max() > .05 and p[2] < TABLE + .07:
            self.line(arm, p + [0, 0, .04], M, self.last()[1][arm], .02)

    def wait_far(self, arm):
        """Out of the other hand's way."""
        p, M = kin.fk(arm, self.last()[0][arm])[:2]
        if (p[0] if arm == "left" else -p[0]) > -.12:
            from .base import UP
            self.joints(arm, UP[arm], self.last()[1][arm])

    def take_long(self, arm, P, op):
        g, M = P[1]
        self.line(arm, g - M[:, 0] * .012, M, op, .012)
        self.line(arm, g, M, op, .005)
        self.hold(arm, op, 1)
        self.shut(arm, op)
        self.line(arm, *P[2], 0., .012)

    # ---------- going in ----------
    def reached(self, arm):
        return kin.fk(arm, np.asarray(self.obs["state"][f"{arm}_arm_joint_state"], float))[:2]

    def push_in(self, arm, at, deep, c, first=.004):
        """Down into the opening. at(z, off): hand pose with the end of the thing at height z over the opening. What does not go in is slid about under light
        pressure in a slowly widening spiral until it drops. A thing that is stopped may also slide back through the fingers instead: then the next bit down is not free."""
        self.line(arm, *at(.012), 0., .010)
        self.hold(arm, 0., 3)
        yield
        fix = np.zeros(2)
        for k in range(2):                                           # the arm hangs a little: take that out before touching
            e = self.reached(arm)[0] - at(.012, fix)[0]
            if np.abs(e[:2]).max() < .0004:
                break
            fix = fix - np.clip(e[:2], -.003, .003)
            self.line(arm, *at(.012, fix), 0., .002)
            self.hold(arm, 0., 2)
            yield
        lag = float(np.clip((self.reached(arm)[0] - at(.012, fix)[0])[2], -.004, .004))
        self.line(arm, *at(.002, fix), 0., .005)
        self.line(arm, *at(-first, fix), 0., .002)
        self.hold(arm, 0., 3)
        yield
        gap = lambda off, z: self.reached(arm)[0][2] - at(z, off)[0][2] - lag
        g0, n, off, up = gap(fix, -first), 0, fix, 0.                  # up: so far the thing has slipped up in the hand
        g, top = g0, 150
        for again in range(6):
            while g > (.0006 if n < 60 else .0015) and g > g0 - .0018 and n < top:
                for _ in range(5):
                    n += 1
                    r, a = .0003 * np.sqrt(n), 2.4 * np.sqrt(n)
                    off = fix + r * np.array([np.cos(a), np.sin(a)])
                    p, M = at(-first - up, off)
                    q, _, _ = kin.ik(arm, p, M, self.last()[0][arm])
                    self.push(arm, q, 0.)
                yield
                g = gap(off, -first - up)
            self.log(event="entered" if n < top else "stopped", gap=g, first_gap=g0, off=off - fix, fix=fix, lag=lag, tries=n, up=up)
            z = min(deep, first + .006)
            self.line(arm, *at(-z - up, off), 0., .002)
            self.hold(arm, 0., 2)
            yield
            g = gap(off, -z - up)
            self.log(event="checked", gap=g)
            if z >= deep or g < .0009 or n >= top:                    # free on its way down there is nothing to feel
                break
            up = z + up - g                                           # it is still on top, so it has gone back by all the rest: go on looking
            self.line(arm, *at(.001 - up, off), 0., .004)
            self.line(arm, *at(-first - up, off), 0., .002)
            self.hold(arm, 0., 1)
            yield
            g0 = gap(off, -first - up)
            g, n = max(g0, .002), max(n, 5)
            g0 = g
        self.line(arm, *at(-deep - up, off), 0., .0035)
        self.hold(arm, 0., 4)
        yield
        g = gap(off, -deep - up)
        self.log(event="depth", gap=g, want=deep, up=up)
        self.fit_at = c[:2] + off
        if g > .003:                                              # as deep as it goes: do not press on it while it turns
            self.line(arm, *at(-deep - up + g - .001, off), 0., .003)

    # ---------- on its edge ----------
    def disc_hand(self, c, way, s, tilt, f, hold):
        """Hand pose that holds a disc with centre c standing along `way`; s = 1: the fingers point towards +way when tilted."""
        e = np.array([np.cos(way), np.sin(way), 0])
        M = grasp_R(f * np.array([-e[1], e[0], 0]), s * e, np.deg2rad(tilt))
        return np.asarray(c) - hold * M[:, 0], M

    def fit_disc(self, X, S):
        s = max((k for k in S["all"] if k["long"] > 1.4 * X["r"]), key=lambda k: k["long"], default=None)
        if s is None:
            self.log(event="no_slot_for", radius=X["r"])
            return False
        top, way = np.r_[s["mid"], TABLE + S["top"]], float(np.arctan2(s["dir"][1], s["dir"][0]))
        c, r, start = X["c"], X["r"], self.last()[0]
        h1, h2, lift = .27 * r, .37 * r, .045

        def take(tilts, hold):
            for t, k, f in itertools.product(tilts, (1, -1), (1, -1)):
                if t or k > 0:
                    g, M = self.disc_hand(c, X["way"], k, t, f, hold)
                    yield .004 * t + .001 * abs(t - 15), [(g - M[:, 0] * .05, M), (g, M), (g + [0, 0, .05], M)]

        def put(tilts, hold, arm):
            far = 6 * max(0, np.linalg.norm(top[:2] - kin.BASE[arm][:2]) - .5)
            for t, k, f in itertools.product(tilts, (1, -1), (1, -1)):
                if t or k > 0:
                    g, M = self.disc_hand(top - [0, 0, .001], way, k, t, f, hold)
                    yield .005 * t + .02 * max(0, t - 40) + far, [(g + [0, 0, lift], M), (g, M)]
        T = (0, 15, 30, 45)
        one = choose([(a + b, arm, P + Q, None) for arm in ARMS for a, P in take(T, h1) for b, Q in put((0, 15, 30, 40, 50), h1, arm)], start, 2.6)
        two = None
        if one is None or one[0] > 1.:
            for x, y in itertools.product((0, -.07, .07, -.14, .14), (-.19, -.12, -.06)):
                mid = np.array([x, y, TABLE + .15])
                for arm in ARMS:
                    k, A, B = 1 if arm == "left" else -1, [], []
                    for t, f in itertools.product((60, 70), (1, -1)):
                        e = self.disc_hand(mid, 0., k, t, f, h2)
                        A += [(a, arm, P + [e, (e[0] - .06 * e[1][:, 0], e[1])], None) for a, P in take(T, h2)]
                        e = self.disc_hand(mid, 0., -k, t, f, h2)
                        B += [(b, OTHER[arm], [(e[0] - e[1][:, 0] * .06, e[1]), e] + Q, None) for b, Q in put((0, 15, 30, 40), h2, OTHER[arm])]
                    a = choose(A, start, 2.6)
                    b = a and choose(B, start, 2.6)
                    if b and (two is None or a[0] + b[0] < two[0]):
                        two = a[0] + b[0], a, b
                if two and abs(x) > .05:
                    break
        if one is None and two is None:
            self.log(event="fit_plan", cost=None)
            return False
        alone = one is not None and (two is None or one[0] < two[0] + .5)
        self.log(event="fit_plan", cost=one[0] if alone else two[0], arms=[one[1]] if alone else [two[1][1], two[2][1]], slot=top, way=way, long=s["long"])
        op = grip(.014)
        a = one if alone else two[1]
        arm, Q = a[1], a[2]
        P = [kin.fk(arm, q)[:2] for q in Q]
        o = OTHER[arm]

        def pick():
            self.up_from_here(arm)
            self.joints(arm, Q[0], op, .11)
            self.line(arm, P[1][0] - .012 * P[1][1][:, 0], P[1][1], op, .012)
            self.line(arm, *P[1], op, .005)
            self.hold(arm, op, 2)
            self.shut(arm, op, 6)
            self.line(arm, P[1][0] + [0, 0, .012], P[1][1], 0., .003)
            self.line(arm, *P[2], 0., .012)
        together(self, pick, arm, (lambda: self.home(o)) if alone else (lambda: (self.up_from_here(o), self.wait_far(o))), o)
        last, Qe = arm, Q[3:5]
        if not alone:
            b = two[2]
            last, Qb = b[1], b[2]
            R = [kin.fk(last, q)[:2] for q in Qb]
            self.joints(arm, Q[3], 0., .09)
            self.hold(arm, 0., 2)
            self.joints(last, Qb[0], op, .11)
            self.line(last, *R[1], op, .010)
            self.hold(last, op, 3)
            self.shut(last, op)
            self.hold(arm, op, 4)
            self.line(arm, *P[4], op, .012)
            Qe = Qb[2:4]
        (h, M) = kin.fk(last, Qe[1])[:2]

        def drop():
            self.hold(last, 0., 1)
            p, M0 = kin.fk(last, self.last()[0][last])[:2]
            z = h[2] + lift
            if p[2] < z and np.hypot(*(h - p)[:2]) < .36 and solve(last, [np.r_[p[:2], z]], [M0], [self.last()[0][last]])[1][0]:
                self.line(last, np.r_[p[:2], z], M0, 0., .016)
            self.joints(last, Qe[0], 0., .09)
            self.line(last, h + [0, 0, .015], M, 0., .010)
            self.hold(last, 0., 3)
        together(self, drop, last, lambda: self.home(OTHER[last]), OTHER[last])
        yield
        e, n = np.array([np.cos(way), np.sin(way), 0]), np.array([-np.sin(way), np.cos(way), 0])
        low = -.35 * r                                                          # so far down the fingers do not touch yet
        ring = [(0., 0.)] + [(i, j) for j in (.0012, -.0012, .0024, -.0024) for i in (0., .002, -.002)]
        for k, (i, j) in enumerate(ring):
            d = i * e + j * n
            self.line(last, h + d + [0, 0, .010], M, 0., .008)
            self.line(last, h + d + [0, 0, low], M, 0., .003)
            self.hold(last, 0., 2)
            yield
            gap = self.reached(last)[0][2] - (h[2] + low)
            self.log(event="entered" if gap < .004 else "stopped", gap=gap, off=(i, j), tries=k)
            if gap < .004:
                break
        W = expm(np.deg2rad(5) * e)                                            # leaning a little, so that it does not stay on its edge inside
        self.line(last, top + d + W @ (h + [0, 0, low] - top), W @ M, 0., .002)
        self.hold(last, 0., 1)
        for f in np.linspace(0, grip(.012), 5)[1:]:
            self.hold(last, float(f), 1)
        self.hold(last, grip(.012), 4)
        self.line(last, h - M[:, 0] * .06, M, grip(.012), .014)
        self.home(*ARMS)
        yield
        return True
