"""plug_in_charger: turn the lying charger so that its pins point down and plug it into an outlet of the power strip.
When strip and charger lie on different sides the charger changes hands, and the second hand holds it from above."""
import itertools

import cv2
import numpy as np

from .. import kin, shape
from ..base import ARMS, TABLE, Base, grasp_R, grip, together
from ..plan import choose
from ..tempo import quicken

LIE_Z = TABLE + .0135                # middle of the lying charger
STRIP_Z = TABLE - .001              # origin of the strip
FACE = STRIP_Z + .0202              # its upper face
OUTLETS = np.array([[-.02943, .0063], [.00712, .0063], [.0436, .0063]])    # middle of the two parallel slots of each outlet
PIN = .0152                          # length of the pins; they start at the charger's origin
GRIP = {"alone": .026, "first": .015}     # height of the grip over the charger's origin (where the pins start)
TOPG = .034                          # the same for the second hand, which holds from above
UP = np.array([[1., 0, 0], [0, 0, -1.], [0, 1., 0]])          # upright charger at heading 0: pins down, its flat side (z) towards -y
DEBUG = None
OPEN1, OPEN2 = .030, .022


def _slots():
    """All openings in the strip's face, as flat pieces."""
    V, F = [], []
    for x, _ in OUTLETS:
        for cx, cy, w, h, t in ((-.00593, .0063, .0017, .0066, 0), (.00593, .0063, .0017, .0066, 0), (0, .00545, .0017, .0068, 0), (-.0066, -.0074, .0017, .0062, 35), (.0066, -.0074, .0017, .0062, -35)):
            R, n = kin.rot(2, np.deg2rad(t))[:2, :2], len(V)
            V += [[*([x + cx, cy] + R @ [a * w / 2, b * h / 2]), .0202] for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            F += [[n, n + 1, n + 2], [n, n + 2, n + 3]]
    return np.array(V), np.array(F)


shape._Z["v_outlets"], shape._Z["f_outlets"] = _slots()


def see(rgb):
    """charger (q, x, y, heading) and strip (q, x, y, heading)."""
    a = cv2.GaussianBlur(rgb, (3, 3), 0).astype(float)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    top, low = a.max(2), a.min(2)
    zone = cv2.fillConvexPoly(np.zeros(top.shape, np.uint8), shape.Head.project(np.array([(x, y, TABLE) for x, y in ((-.58, -.34), (.58, -.34), (.58, .06), (-.58, .06))])).astype(np.int32), 1) > 0
    m = zone & (g > .80 * r) & (b > .76 * r) & (top > 60)
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5)))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3))) > 0
    best = {}
    pieces = [s[0] for s in shape.blobs(m, 250)[:5]]
    t = ((g + b) / 2 - r) / np.maximum(top, 1)
    for k in list(pieces):                                                    # they nearly touch: the charger is bluish, the strip white
        blue = k & (t > .03)
        if blue.sum() > 250 and (k & (t < .02)).sum() > 900:
            parts = [shape.blobs(cv2.morphologyEx(p.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3))) > 0, 250) for p in (blue, k & (t <= .03) & (g > .80 * r) & (b > .76 * r))]
            if all(parts):
                pieces = [p for p in pieces if p is not k] + [p[0][0] for p in parts]
    for k in pieces:
        yy, xx = np.nonzero(k)
        c = kin.unproject(np.array([(xx.min() + xx.max()) / 2, (yy.min() + yy.max()) / 2]), TABLE + .012)
        P = shape.Head.unproject(np.stack([xx, yy], 1).astype(float), TABLE + .015)[:, :2]
        teal = np.median((g + b)[k] / 2 - r[k]) / np.median(top[k])
        (_, (l1, l2), _) = cv2.minAreaRect((P * 1000).astype(np.float32))
        if max(l1, l2) > 95:
            d = np.linalg.eigh(np.cov(P.T))[1][:, 1]
            w = np.arctan2(d[1], d[0])
            f = max(shape.fit(k, np.ones_like(k), "socket", *P.mean(0), STRIP_Z, [w, w + np.pi], up=3, step=.004, end=.0001), (0, 0, 0, 0))
            name = "strip"
            f = (f[0] - teal, *f[1:3], (f[3] + np.pi / 2) % np.pi - np.pi / 2)
        else:
            f = max(shape.fit(k, np.ones_like(k), "charger", c[0] + .018 * -np.sin(w), c[1] + -.018 * np.cos(w), LIE_Z, [w], up=3, step=.004, keep=1, end=.0001) for w in np.deg2rad(np.arange(0, 360, 20)))
            name = "charger"
            # which end has the pins? Two grey stripes, more grey than the table between and beside them
            sat = 1 - low / np.maximum(top, 1)

            def pins(x, y, w):
                R = kin.rot(2, w)
                u = [shape.Head.project(np.array([R @ [i + s, j, 0] + [x, y, LIE_Z] for j in np.arange(-.0145, -.004, .001)])).astype(np.float32) for s in np.arange(-.003, .0031, .0005) for i in (-.0126, -.0063, 0, .0063, .0126)]
                v = np.array([cv2.remap(sat.astype(np.float32), p[None, :, 0], p[None, :, 1], cv2.INTER_LINEAR).mean() for p in u]).reshape(-1, 5)
                return ((v[:, 0] + 2 * v[:, 2] + v[:, 4]) / 4 - (v[:, 1] + v[:, 3]) / 2).max()
            o = (f[0], f[1] - .0479 * np.sin(f[3]), f[2] + .0479 * np.cos(f[3]), f[3] + np.pi)
            if DEBUG is not None:
                DEBUG.append((pins(*f[1:]), pins(*o[1:])))
            if pins(*o[1:]) > pins(*f[1:]):
                f = max(shape.fit(k, np.ones_like(k), "charger", *o[1:3], LIE_Z, [o[3]], up=3, step=.002, keep=1, end=.0001), (0, 0, 0, 0))
            f = (f[0] + teal, *f[1:])
        if name not in best or f[0] > best[name][0]:
            best[name] = f
    return best.get("charger"), best.get("strip")


BACK = .06                    # how far the first hand draws back from the charger


class Policy(Base):
    stage = 0
    seen = frozenset()

    def decide(self, obs):
        self.obs = obs
        stage = self.stage
        [self.start, self.look, self.swap, self.above, self.search, self.sit, self.leave, self.lay, self.laid, self.gripped][stage]()
        if stage not in (3, 4, 5) and self.queue:
            quicken(self, TABLE + .075)

    def joints_of(self, arm):
        return np.asarray(self.obs["state"][f"{arm}_arm_joint_state"], float)

    # ---------- poses ----------
    def outlet(self, i):
        R = kin.rot(2, self.strip[2])
        return np.r_[self.strip[:2] + (R @ [*OUTLETS[i], 0])[:2], FACE]

    def first(self, f, t, where):
        """Hand on the lying charger: (tip, directions, tip in the charger's frame, directions in it)."""
        x, y, w = self.charger
        R = kin.rot(2, w)
        o = np.array([x, y, LIE_Z])
        M = grasp_R(f * R[:, 0], -R[:, 1], np.deg2rad(t))
        g = o + R[:, 1] * GRIP[where] + [0, 0, -.007]
        return g, M, R.T @ (g - o), R.T @ M

    def held(self, c, psi, rel):
        """Hand pose that brings the held charger upright with its origin at c."""
        U = kin.rot(2, psi) @ UP
        return np.asarray(c) + U @ rel[0], U @ rel[1]

    def second(self, c, psi, h):
        U = kin.rot(2, psi) @ UP
        return np.asarray(c) + [0, 0, TOPG], grasp_R(h * U[:, 2])

    # ---------- planning ----------
    def start(self):
        if self.t < 5 and not self.queue and not getattr(self, "looked", False):
            self.looked = True
            self.aside()
            return
        self.snap(self.obs, "see")
        c, s = see(np.asarray(self.obs["vision"]["cam_head"]["color"]).astype(np.uint8))
        self.log(event="see", charger=c, strip=s)
        good = min(c[0] + .1 if c else 0., s[0] + .3 if s else 0.)           # measured: charger .94 and more, strip .67 and more in good pictures
        if self.seen_ is None or good > self.seen_[0]:
            self.seen_ = good, c, s
        if good < .92 and self.looks < 5:                                        # a spoilt picture (seen once: wrong colours on the table): look again
            self.looks += 1
            self.hold("left", self.last()[1]["left"], 8)
            return
        _, c, s = self.seen_
        if c is None or s is None or not self.plan(np.array(c[1:4]), np.array(s[1:4])):
            self.done = True
            self.home(*ARMS)
            return
        if self.relay:
            K, q = self.K, self.relay[0][2][0]
            other = "left" if K == "right" else "right"
            together(self, lambda: self.joints(K, q, grip(OPEN1), .10), K, lambda: self.home(other), other)
            self.hold(K, grip(OPEN1), 3)
            self.stage = 7
            return
        if self.S:
            q = self.way["second"][2][0]
            together(self, lambda: self.joints(self.K, self.way["first"][2][0], grip(OPEN1), .10), self.K, lambda: self.joints(self.S, q, grip(OPEN1), .10), self.S)
        else:
            q = self.way["look"][2][0]
            self.joints(self.K, q, grip(OPEN1), .10)
            other = "left" if self.K == "right" else "right"
            together(self, lambda: self.hold(self.K, grip(OPEN1), 3), self.K, lambda: self.home(other), other)
        self.hold(self.K, grip(OPEN1), 3)
        self.stage = 1

    seen_, looks = None, 0

    def alone(self, arms, start, tilts=(0, 15, 30, 45)):
        """One hand takes the lying charger, turns it upright and plugs it in."""
        A, T = [], self.strip[2]
        for arm, i, f, t, k in itertools.product(arms, range(3), (1, -1), tilts, (0, 1)):
            g, M, *rel = self.first(f, t, "alone")
            psi, c = T + k * np.pi, self.outlet(i)
            up, dn = self.held(c + [0, 0, PIN + .025], psi, rel), self.held(c, psi, rel)
            A.append((.004 * abs(t - 15) + .05 * (i != 1), arm, [(g - M[:, 0] * .06, M), (g, M), (g + [0, 0, .07], M), up, dn, (dn[0] - dn[1][:, 0] * .07, dn[1])], (i, psi, f, t)))
        a = choose(A, start, 2.6, key=4)
        v = a and choose([(0., a[1], [(self.outlet(a[3][0]) + [0, 0, .075], grasp_R([np.cos(b), np.sin(b), 0]))], b) for b in np.deg2rad(np.arange(0, 360, 30))], start)
        return (a[0], {"first": a, "look": v}, a[1]) if v else None

    def lay_again(self, start, wide=False):
        """The hand cannot plug it in from this side: first lay the charger down with its pins pointing away."""
        old, K, best = self.charger, "left" if self.charger[0] < 0 else "right", None
        side = -1 if K == "left" else 1
        spots = [(side * x, y, np.pi + np.deg2rad(w)) for x, y, w in itertools.product((.16, .24, .32), (-.13, -.20, -.07), (0, 40, -40))]
        if wide:                                                              # last resort: more places and headings
            spots = [(x, y, np.deg2rad(w)) for x, y, w in itertools.product((side * .08, 0, side * .16, -side * .08, side * .24, side * .32), (-.20, -.12, -.04), range(0, 360, 30))]
            spots = [s for s in spots if abs(s[0]) < .33]
        d = [np.abs(kin.rot(2, self.strip[2])[:2, :2].T @ (np.array(s[:2]) - self.strip[:2])) for s in spots]
        spots = [s for s, e in zip(spots, d) if e[0] > .135 or e[1] > .085]
        A = []
        for s, f, t in itertools.product(spots, (1, -1), (0, 15)):
            g, M, *rel = self.first(f, t, "first")
            Q = kin.rot(2, s[2])
            p, N = np.array([*s[:2], LIE_Z]) + Q @ rel[0], Q @ rel[1]
            A.append((0., K, [(g - M[:, 0] * .06, M), (g, M), (g + [0, 0, .06], M), (p + [0, 0, .06], N), (p, N), (p + [0, 0, .07], N)], (s, f, t)))
        for a in choose(A, start, 2.6, many=60 if wide else 10, key=3) or []:
            self.charger = np.array(a[3][0])
            one = self.alone(ARMS if wide else (K,), {**start, K: a[2][-1]}, (15, 30, 45, 60) if wide else (30, 45, 60))
            if one and (best is None or a[0] + one[0] < best[0]):
                best = a[0] + one[0], one[1], K, None, None
                self.relay = a, a[3]
            if best:
                break
        self.charger = old
        return best

    def plan(self, charger, strip):
        self.charger, self.strip = charger, strip
        start, best = self.last()[0], None
        near = "left" if strip[0] < 0 else "right"
        T = strip[2]
        self.relay = None
        one = self.alone(ARMS, start)
        if one:
            best = one[0] + .5, one[1], one[2], None, None
        # with a change of hands
        K = "left" if charger[0] < 0 else "right"
        S = "right" if K == "left" else "left"
        for x, y, z in itertools.product((0, .08, -.08), (-.19, -.25, -.13), (.855,)):
            if best and best[0] < 1.3:
                break
            H = np.array([x, y, z])
            A, B = [], []
            for psi in np.deg2rad(np.arange(0, 360, 30)):
                for f, t in itertools.product((1, -1), (0, 15)):
                    g, M, *rel = self.first(f, t, "first")
                    u = self.held(H, psi, rel)
                    A.append((.5 * (u[1][2, 2] < 0), K, [(g - M[:, 0] * .06, M), (g, M), (g + [0, 0, .07], M), u, (u[0] - BACK * u[1][:, 0], u[1])], (psi, f, t)))
                for h, i, k in itertools.product((1, -1), range(3), (0, 1)):
                    c = self.outlet(i)
                    u = self.second(c, T + k * np.pi, h)
                    s = self.second(H, psi, h)
                    B.append((.05 * (i != 1), S, [(c + [0, 0, .075], u[1]), (s[0] + [0, 0, .045], s[1]), s, (u[0] + [0, 0, PIN + .025], u[1]), u], (psi, i, k, h)))
            a = choose(A, start, 2.6, many=12, key=3)
            b = a and choose(B, start, 2.8, many=24, key=2)
            for i, j in itertools.product(a or [], b or []):
                if i[3][0] == j[3][0] and (best is None or i[0] + j[0] < best[0]):
                    best = i[0] + j[0], {"first": i, "second": j}, K, S, H
        if best is None:
            best = self.lay_again(start) or self.lay_again(start, True)
        self.log(event="plan", relay=self.relay and self.relay[1], cost=best and best[0], K=best and best[2], S=best and best[3], mid=best and best[4], first=best and list(best[1]["first"][3]), second=best and best[3] and list(best[1]["second"][3]))
        if best is None:
            return False
        _, self.way, self.K, self.S, self.H = best
        return True

    # ---------- wrist pictures ----------
    def view(self, arm):
        rgb = np.asarray(self.obs["vision"][f"cam_{arm}_wrist"]["color"]).astype(np.uint8)
        return cv2.GaussianBlur(rgb, (3, 3), 0).astype(float), shape.Wrist(arm, self.joints_of(arm))

    def look_charger(self, arm):
        a, cam = self.view(arm)
        x, y, w = self.charger
        V, F = shape.shape("charger")
        near = cv2.dilate(shape.draw(V @ kin.rot(2, w).T + [x, y, LIE_Z], F, cam), np.ones((41, 41))) > 0
        m = near & (a[..., 1] > .80 * a[..., 0]) & (a[..., 2] > .76 * a[..., 0]) & (a.max(2) > 60)
        m = cv2.morphologyEx(cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9))), cv2.MORPH_OPEN, np.ones((5, 5))) > 0
        B = shape.blobs(m, 1500)
        got = B and shape.fit(B[0][0], np.ones_like(m), "charger", x, y, LIE_Z, w + np.deg2rad([-4, 0, 4]), cam=cam, up=1, step=.002, dstep=np.deg2rad(2), keep=2, end=.00005)
        self.log(event="wrist_charger", old=self.charger, new=got or None)
        if got and got[0] > .8 and np.hypot(got[1] - x, got[2] - y) < .01:
            self.charger = np.array(got[1:4])

    def look_strip(self, arm):
        a, cam = self.view(arm)
        x, y, w = self.strip
        V, F = shape.shape("outlets")
        V, F0 = V.copy(), shape.shape("socket")[1]
        face = shape.draw(shape.shape("socket")[0] @ kin.rot(2, w).T + [x, y, STRIP_Z], F0, cam) > 0
        face = cv2.erode(face.astype(np.uint8), np.ones((15, 15))) > 0
        near = face & (cv2.dilate(shape.draw(V @ kin.rot(2, w).T + [x, y, STRIP_Z], F, cam), np.ones((25, 25))) > 0)
        t = a.max(2)
        m = near & (t < .72 * cv2.medianBlur(t.astype(np.uint8), 31))
        got = None
        if m.sum() > 150:
            got = shape.fit(m, near, "outlets", x, y, STRIP_Z, w + np.deg2rad([-1, 0, 1]), cam=cam, up=2, step=.0015, dstep=np.deg2rad(.7), keep=3, end=.00004)
        self.log(event="wrist_strip", old=self.strip, new=got, n=int(m.sum()))
        if got and got[0] > .35 and np.hypot(got[1] - x, got[2] - y) < .006:
            self.strip = np.array(got[1:4])

    # ---------- the motion ----------
    def lay(self):
        self.look_charger(self.K)
        K, (a, (s, f, t)), op = self.K, self.relay, grip(OPEN1)
        g, M, *rel = self.first(f, t, "first")
        Q = kin.rot(2, s[2])
        p, N = np.array([*s[:2], LIE_Z + .001]) + Q @ rel[0], Q @ rel[1]
        self.line(K, g - M[:, 0] * .015, M, op, .010)
        self.line(K, g, M, op, .006)
        for v in np.linspace(op, 0, 6)[1:]:
            self.hold(K, float(v), 1)
        self.hold(K, 0., 4)
        self.line(K, g + [0, 0, .06], M, 0., .012)
        self.reach(K, p + [0, 0, .06], N, 0., .018, a[2][3])
        self.line(K, p, N, 0., .008)
        self.hold(K, 0., 2)
        self.rel = rel
        self.stage = 8

    def laid(self):
        """It lies again: note where, and go on as if it had been there from the beginning."""
        K, op = self.K, grip(OPEN1)
        p, M = kin.fk(K, self.joints_of(K))
        Q = M @ self.rel[1].T
        o = p - Q @ self.rel[0]
        self.charger = np.r_[o[:2], np.arctan2(Q[1, 0], Q[0, 0])]
        self.relay = None
        self.hold(K, op, 4)
        c = kin.fk(K, self.last()[0][K])
        self.line(K, c[0] + [0, 0, .07], c[1], op, .014)
        one = self.alone((K,), self.last()[0], (30, 45, 60)) or self.alone(ARMS, self.last()[0], (15, 30, 45, 60))
        self.log(event="laid", at=self.charger, ok=bool(one))
        if not one:
            self.home(K)
            self.done = True
            return
        self.way = one[1]
        if one[2] != K:                                                       # it lies where the other hand can do it
            self.home(K)
            self.K = K = one[2]
        self.joints(K, self.way["look"][2][0], op, .10)
        self.hold(K, op, 3)
        self.stage = 1

    def look(self):
        self.snap(self.obs, f"look{len(self.seen)}")
        if self.S:
            self.look_charger(self.K)
            self.look_strip(self.S)
        elif "strip" not in self.seen:
            self.look_strip(self.K)
            self.seen = {"strip"}
            self.joints(self.K, self.way["first"][2][0], grip(OPEN1), .10)
            self.hold(self.K, grip(OPEN1), 3)
            return
        else:
            self.look_charger(self.K)
        K, qk, op = self.K, self.way["first"][2], grip(OPEN1)
        if self.S:
            psi, f, t = self.way["first"][3]
            g, M, *rel = self.first(f, t, "first")
            to = self.held(self.H, psi, rel)
        else:
            i, psi, f, t = self.way["first"][3]
            g, M, *rel = self.first(f, t, "alone")
            psi = min((self.strip[2], self.strip[2] + np.pi), key=lambda a: np.cos(a - psi) * -1)
            to = self.held(self.outlet(i) + [0, 0, PIN + .012], psi, rel)
        self.rel, self.psi = rel, psi

        def take():
            self.line(K, g - M[:, 0] * .015, M, op, .010)
            self.line(K, g, M, op, .006)
            self.hold(K, op, 1)
            for v in np.linspace(op, 0, 6)[1:]:
                self.hold(K, float(v), 1)
            self.hold(K, 0., 5)
            if self.S:
                self.line(K, g + [0, 0, .07], M, 0., .010)
                self.reach(K, *to, 0., .014, qk[3])

        def lift():
            self.line(K, g + [0, 0, .07], M, 0., .010)
            self.reach(K, to[0] + [0, 0, .013], to[1], 0., .014, qk[3])
            self.line(K, *to, 0., .004)
            self.hold(K, 0., 4)
        if self.S:
            S, qs = self.S, self.way["second"][2]
            psi, i, k, h = self.way["second"][3]
            s = self.second(self.H, psi, h)
            o2 = grip(OPEN2)

            take()
            self.hold(K, 0., 4)
            self.reach(S, s[0] + [0, 0, .045], s[1], o2, .016, qs[1])
            self.line(S, *s, o2, .008)
            self.hold(S, o2, 2)
            for v in np.linspace(o2, 0, 6)[1:]:
                self.hold(S, float(v), 1)
            self.hold(S, 0., 5)
            self.stage = 2
        else:
            take()
            self.arm, self.goal = K, self.outlet(i)
            self.grip_ = g, M, i, qk, lift
            self.stage = 9

    def gripped(self):
        """The hand has closed on the lying charger. A steep hand touches the table and stops up to 8 mm early: count with where it really is."""
        g, M, i, qk, lift = self.grip_
        K = self.K
        p, N = kin.fk(K, self.joints_of(K))
        off = float(np.linalg.norm(p - g))
        self.log(event="gripped", off=M.T @ (p - g))
        if off > .003:
            R = kin.rot(2, self.charger[2])
            side = N[:, 1] * (N[:, 1] @ (p - g))                             # the closing fingers draw the charger along to the middle between them
            self.rel = R.T @ (p - side - np.array([*self.charger[:2], LIE_Z])), R.T @ N
            p2, N2 = self.held(self.outlet(i) + [0, 0, PIN + .012], self.psi, self.rel)

            self.line(K, p + [0, 0, .07], N, 0., .010)
            self.reach(K, p2 + [0, 0, .013], N2, 0., .014, qk[3])
            self.line(K, p2, N2, 0., .004)
            self.hold(K, 0., 4)
        else:
            lift()
        self.stage = 3

    def swap(self):
        """The second hand has closed: where exactly is the charger in it? Then the first hand lets go."""
        K, S = self.K, self.S
        pk, Mk = kin.fk(K, self.joints_of(K))
        ps, Ms = kin.fk(S, self.joints_of(S))
        U = Mk @ self.rel[1].T
        o = pk - U @ self.rel[0]
        # across the second hand's opening the charger is centred by its fingers
        rel = Ms.T @ (o - ps)
        rel[1] = 0.
        self.rel = (-(Ms.T @ U).T @ rel, U.T @ Ms)
        psi, i, k, h = self.way["second"][3]
        self.psi = self.strip[2] + k * np.pi
        self.log(event="swap", origin=o, rel=self.rel[0], turn=np.rad2deg(kin.rotvec(U @ (kin.rot(2, psi) @ UP).T)))
        self.goal = self.outlet(i)
        to = self.held(self.goal + [0, 0, PIN + .012], self.psi, self.rel)
        self.hold(K, grip(OPEN1), 4)
        k0 = kin.fk(K, self.last()[0][K])
        self.line(K, k0[0] - BACK * k0[1][:, 0], k0[1], grip(OPEN1), .012)

        def on():
            self.hold(S, 0., 1)
            self.reach(S, to[0] + [0, 0, .013], to[1], 0., .014, self.way["second"][2][3])
            self.line(S, *to, 0., .004)
            self.hold(S, 0., 4)
        together(self, on, S, lambda: self.home(K), K)
        self.arm = S
        self.stage = 3

    def tip(self):
        """Measured origin of the held charger."""
        p, M = kin.fk(self.arm, self.joints_of(self.arm))
        return p - M @ self.rel[1].T @ self.rel[0]

    def move(self, off, z, v=.004, n=0):
        p, M = self.held(self.goal + np.r_[self.fix + off, z], self.psi, self.rel)
        self.line(self.arm, p, M, 0., v)
        if n:
            self.hold(self.arm, 0., n)

    def above(self):
        """Take out the lag of the arm, then touch down."""
        want = self.goal + [0, 0, PIN + .012]
        self.fix = np.zeros(2)
        e = self.tip() - want
        self.log(event="above", lag=e)
        self.fix = -np.clip(e[:2], -.004, .004)
        self.dz = float(np.clip(-e[2], -.004, .004))
        self.off, self.n, self.low = np.zeros(2), 0, None
        self.move(self.off, PIN + .004 + self.dz, .004)
        self.move(self.off, PIN - .002 + self.dz, .002, 3)
        self.stage = 4

    def search(self):
        """The pins stand on the face or are already in: slide in a widening spiral until they drop."""
        e = self.tip() - self.goal
        z = e[2]
        self.low = z if self.low is None else self.low
        inside = z < PIN - .0045 or z < self.low - .0018
        if self.n % 4 == 0 or inside:
            self.log(event="search", at=e, n=self.n, off=self.off)
        if inside or self.n > 45:
            self.off = e[:2] - 0. if inside and np.hypot(*(e[:2])) < .003 else self.off
            self.stage = 5
            self.push_down = 0
            self.move(self.off - (e[:2] - self.off if False else 0), .004 + self.dz, .003)
            self.move(self.off, -.002 + self.dz, .003, 3)
            return
        if z < PIN - .0015:                           # keep pressing 2-3 mm below what is reached
            pass
        for _ in range(5):
            self.n += 1
            # across the narrow direction of the tolerance quickly, along the other slowly
            r = .00012 * self.n ** .5 * 2.2
            a = 2.4 * self.n ** .5
            self.off = r * np.array([np.cos(a), np.sin(a)])
            p, M = self.held(self.goal + np.r_[self.fix + self.off, PIN - .003 + self.dz], self.psi, self.rel)
            q, ep, _ = kin.ik(self.arm, p, M, self.last()[0][self.arm])
            self.push(self.arm, q, 0.)

    def sit(self):
        z = self.tip()[2] - self.goal[2]
        self.log(event="sit", z=z, k=self.push_down)
        if z > .0025 and self.push_down < 4:
            self.push_down += 1
            s = .0004 * (1 if self.push_down % 2 else -1)
            self.move(self.off + [s, 0], -.004 + self.dz, .004)
            self.move(self.off + [-s, s], -.005 + self.dz, .004, 2)
            return
        self.hold(self.arm, 0., 3)
        self.stage = 6

    def leave(self):
        arm = self.arm
        self.log(event="leave", at=self.tip() - self.goal)
        self.hold(arm, grip(OPEN1 if self.S is None else OPEN2), 5)
        p, M = kin.fk(arm, self.last()[0][arm])
        self.line(arm, p - .07 * M[:, 0], M, grip(OPEN1 if self.S is None else OPEN2), .012)
        self.home(*ARMS)
        self.done = True
