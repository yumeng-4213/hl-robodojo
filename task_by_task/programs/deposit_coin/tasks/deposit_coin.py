"""deposit_coin: take the coin standing in its holder and drop it through the slot of the coin bank.
If the arm that reaches the coin cannot reach the slot from above, the coin is passed to the other hand first."""
import itertools

import cv2
import numpy as np

from .. import kin, shape
from ..base import ARMS, TABLE, Base, expm, grasp_R, grip, together
from ..plan import choose

COIN_Z = .7806                     # centre of the standing coin
HOLD, HOLD2 = .0038, .0052 # distance fingertip - coin centre, for one hand and for passing it on
SLOT_Z = TABLE + .1105             # height of the slot opening
LIFT = .045
DROP = -.001                        # coin centre above the slot when it is let go
OPEN = .016


def see(rgb, aside=True):
    """Slot (x, y, direction, length) and coin (score, x, y, yaw)."""
    fg, vis = shape.foreground(rgb, aside, 20, True)
    a = rgb.astype(float)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    pink = (r > 1.12 * g) & (b > .8 * g) & (r > 90) & (fg | ~vis)
    pink = cv2.morphologyEx(pink.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5))) > 0
    m, u, v, _ = max(shape.blobs(pink, 200), key=lambda t: (t[0] & fg).sum())
    out = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    m = cv2.drawContours(np.zeros(m.shape, np.uint8), out, -1, 1, -1) > 0
    best = None
    for k, cu, cv, n in shape.blobs((a.max(2) < 85) & m, 12):
        P = shape.Head.unproject(np.argwhere(k)[:, ::-1], SLOT_Z)[:, :2]
        c = P.mean(0)
        _, s, e = np.linalg.svd(P - c, full_matrices=False)
        s = s / np.sqrt(len(P))
        long, wide = s[0] * 3.46, s[1] * 3.46
        if .02 < long < .05 and wide < .014 and (best is None or long / wide > best[0]):
            best = long / wide, c, e[0], long
    slot = None
    if best:
        _, c, e, long = best
        W = np.maximum(110 - a.max(2), 0)
        for _ in range(2):
            n = np.argwhere((W > 0) & m)[:, ::-1]
            P = shape.Head.unproject(n, SLOT_Z)[:, :2]
            L = (P - c) @ np.array([e, [-e[1], e[0]]]).T
            k = (np.abs(L[:, 0]) < .024) & (np.abs(L[:, 1]) < .005)
            w = W[n[k, 1], n[k, 0]]
            h, b_ = np.histogram(L[k, 0], np.arange(-.024, .0241, .001), weights=w)
            h = np.convolve(h, np.ones(3) / 3, "same")
            on = np.flatnonzero(h > .5 * np.median(h[h > .2 * h.max()]))
            mid = (b_[on[0]] + b_[on[-1] + 1]) / 2
            fitl = np.polyfit(L[k, 0], L[k, 1], 1, w=np.sqrt(w))
            c = c + mid * e + np.polyval(fitl, mid) * np.array([-e[1], e[0]])
            e = e + fitl[0] * np.array([-e[1], e[0]])
            e /= np.linalg.norm(e)
            long = b_[on[-1] + 1] - b_[on[0]]
        slot = (*c, float(np.arctan2(e[1], e[0])), float(long))
    pig = shape.Head.unproject(np.array([u, v]), TABLE + .06)[:2]
    far = cv2.dilate(m.astype(np.uint8), np.ones((7, 7))) == 0
    coin = None
    ref = (shape._REF_ASIDE if aside else shape._REF)[..., 2::-1].astype(float)
    sat = lambda c: 1 - c.min(2) / np.maximum(c.max(2), 1)
    gold = far & (np.abs(a - ref).max(2) > 14) & (g > 2.1 * b) & (r > 1.1 * g) & (r > 60)
    metal = far & (np.abs(a - ref).max(2) > 14) & (sat(a) < .7 * sat(ref))
    for k, cu, cv, n in shape.blobs(cv2.dilate(gold.astype(np.uint8), np.ones((3, 3))) > 0, 25)[:25]:
        p = shape.Head.unproject(np.array([cu, cv]), .787)[:2]
        yy, xx = np.nonzero(k & gold | metal & (cv2.dilate(k.astype(np.uint8), np.ones((7, 7))) > 0))
        if len(yy) < 12:
            continue
        k = cv2.fillConvexPoly(np.zeros(k.shape, np.uint8), cv2.convexHull(np.stack([xx, yy], 1).astype(np.int32)), 1) > 0
        if n > 500 or np.hypot(*(p - pig)) < .11 or not (abs(p[0]) < .52 and -.3 < p[1] < .05):
            continue
        f = shape.fit(k, vis, "coin_holder", *p, .774, np.deg2rad(np.arange(-40, 41, 10)), up=4, step=.004)
        if coin is None or f[0] > coin[0]:
            coin = f
    return slot, coin



def strip(m):
    """Middle line of a long pixel mask: (centre, direction angle)."""
    yy, xx = np.nonzero(m)
    p = np.stack([xx, yy], 1).astype(float)
    for _ in range(3):
        c = p.mean(0)
        d = np.linalg.eigh(np.cov((p - c).T))[1][:, 1]
        off = (p - c) @ [-d[1], d[0]]
        p = p[np.abs(off) < max(2.5, 2 * off.std())]
    return c, d * np.sign(d[1] or 1.)


def closer(rgb, cam, coin, way):
    """Coin plane from a wrist picture: the coin's golden edge must lie on the line where the picture shows it."""
    a = rgb.astype(float)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    ang = np.linspace(0, 2 * np.pi, 49)[:-1]
    V = np.array([[.01425 * np.cos(t), s * .00097, .01425 * np.sin(t)] for s in (-1, 1) for t in ang])
    F = np.array([[0, i, i + 1] for i in range(1, 47)] + [[48, 48 + i, 49 + i] for i in range(1, 47)] + [[i, (i + 1) % 48, 48 + i] for i in range(48)] + [[(i + 1) % 48, 48 + i, 48 + (i + 1) % 48] for i in range(48)])
    model = lambda x, y, w: shape.draw(V @ kin.rot(2, w).T + [x, y, COIN_Z], F, cam) > 0
    zone = cv2.dilate(model(*coin[:2], way).astype(np.uint8), np.ones((25, 25))) > 0
    gold = zone & (g > 1.6 * b) & (g > .6 * r) & (r > 1.05 * g) & (r > 70)
    B = shape.blobs(cv2.dilate(gold.astype(np.uint8), np.ones((3, 3))) > 0, 60)
    if not B:
        return None
    gold &= B[0][0]
    if gold.sum() < 80:
        return None
    c, d = strip(gold)
    x, y, w = *coin[:2], way

    def err(x, y, w):
        m = model(x, y, w)
        e, f = strip(m)
        f = f * np.sign(f @ d)
        n = np.array([-d[1], d[0]])
        e = e + f * ((c - e) @ d) / (f @ d)            # the model line where the golden pixels are centred
        return np.array([(e - c) @ n, 40 * (d[0] * f[1] - d[1] * f[0])])
    for _ in range(6):
        n = np.array([-np.sin(w), np.cos(w)])
        e0 = err(x, y, w)
        J = np.stack([(err(x + .001 * n[0], y + .001 * n[1], w) - e0) / .001, (err(x, y, w + .05) - e0) / .05], 1)
        if abs(np.linalg.det(J)) < 1e-6:
            return None
        s = -np.linalg.solve(J, e0)
        s = s * min(1, .004 / max(abs(s[0]), 1e-9), .2 / max(abs(s[1]), 1e-9))
        x, y, w = x + s[0] * n[0], y + s[0] * n[1], w + s[1]
    e0 = err(x, y, w)
    return np.array([x, y, coin[2]]), w, float(np.abs(e0).max())


def gold(rgb, arm, q):
    """Number of golden pixels just between the fingertips in the wrist picture."""
    p, M = kin.fk(arm, q)
    cam = shape.Wrist(arm, q)
    n = np.zeros(rgb.shape[:2], np.uint8)
    line = cam.project(np.array([p - .008 * M[:, 0], p + .010 * M[:, 0]])).round().astype(int)
    cv2.line(n, tuple(int(v) for v in line[0]), tuple(int(v) for v in line[1]), 1, 13)
    r, g, b = (rgb[..., i].astype(float) for i in range(3))
    return int(((n > 0) & (g > .62 * r) & (b < .38 * r) & (r > 60)).sum())


class Policy(Base):
    looked = False
    then = None
    tried = False
    again_planned = False

    def decide(self, obs):
        if self.then:
            f, self.then = self.then, None
            f(obs)
            return
        if not self.looked:
            self.looked = True
            self.aside()
            return
        slot, c = see(np.asarray(obs["vision"]["cam_head"]["color"]).astype(np.uint8))
        self.log(event="see", slot=slot, coin=c)
        if c is None or slot is None:
            self.done = True
            self.home(*ARMS)
            return
        self.coin, self.way = np.r_[c[1:3], COIN_Z], c[3]
        self.top, self.dir = np.r_[slot[:2], SLOT_Z], (slot[2] + np.pi / 2) % np.pi - np.pi / 2
        self.think()

    def think(self):
        start = self.last()[0]
        T = [0, 15, 30, 45]
        one = [(a + b, arm, P + Q, (P, Q)) for arm in ARMS for a, P in self.take(arm, T, HOLD) for b, Q in self.put(arm, [0, 15, 30, 40, 50], HOLD)]
        best = self.firm(one, start)
        two = None
        if best is None or best[0] > 1.:
            for x, y in itertools.product((0, -.07, .07, -.14, .14), (-.19, -.12, -.06)):
                mid = np.array([x, y, .915])
                for arm in ARMS:
                    other = "left" if arm == "right" else "right"
                    s = 1 if arm == "left" else -1
                    A, B = [], []
                    for t, f in itertools.product((60, 70), (1, -1)):
                        A += [(a + .02 * (t > 60), arm, P + [self.at(mid, 0., s, t, f, HOLD2)], (P, t, f)) for a, P in self.take(arm, T, HOLD2)]
                        M = self.at(mid, 0., -s, t, f, HOLD2)
                        B += [(b + .02 * (t > 60), other, [(M[0] - M[1][:, 0] * .06, M[1]), M] + Q, (M, Q, t)) for b, Q in self.put(other, [0, 15, 30, 40], HOLD2)]
                    a = self.firm(A, start)
                    b = a and choose(B, start, 2.4)
                    if b and (two is None or a[0] + b[0] < two[0]):
                        two = a[0] + b[0], a, b, mid
                if two and abs(x) > .05:
                    break
        if best and (two is None or best[0] < two[0] + .5):
            cost, arm, q, (P, Q) = best
            self.log(event="plan", arm=arm, hand=P[1][1][:, 0], put=Q[-1][1][:, 0], cost=cost)
            self.near(arm, q, P)
            self.then = lambda o: self.single(o, arm, P, Q, q[3])
        elif two:
            _, a, b, mid = two
            self.log(event="plan2", first=a[1], hand=a[3][0][1][1][:, 0], tilt=[a[3][1], b[3][2]], put=b[3][1][-1][1][:, 0], mid=mid, cost=[a[0], b[0]])
            self.then = lambda o: self.passing(o, a, b)
            self.near(a[1], a[2], a[3][0], (b[1], b[2][0]))
        else:
            self.done = True
            self.log(event="no_plan")
            self.home(*ARMS)

    def at(self, c, way, s, tilt, f, hold):
        """Hand pose holding a coin with centre c, whose plane is upright along `way`. s = 1: the fingers point towards +way when tilted."""
        e = np.array([np.cos(way), np.sin(way), 0])
        M = grasp_R(f * np.array([-e[1], e[0], 0]), s * e, np.deg2rad(tilt))
        return np.asarray(c) - hold * M[:, 0], M

    def take(self, arm, tilts, hold):
        out = []
        for t, s, f in itertools.product(tilts, (1, -1), (1, -1)):
            if t == 0 and s < 0:
                continue
            g, M = self.at(self.coin, self.way, s, t, f, hold)
            out.append((.004 * t + .01 * abs(t - 15) / 15, [(g - M[:, 0] * .05, M), (g, M), (g + [0, 0, .035], M)]))
        return out

    def put(self, arm, tilts, hold):
        out = []
        for t, s, f in itertools.product(tilts, (1, -1), (1, -1)):
            if t == 0 and s < 0:
                continue
            h, M = self.at(self.top + [0, 0, DROP], self.dir, s, t, f, hold)
            out.append((.005 * t + .02 * max(0, t - 40), [(h + [0, 0, LIFT], M), (h, M)]))
        return out

    def shut(self, arm, op, n=5):
        for f in np.linspace(op, 0, n + 1)[1:]:
            self.hold(arm, float(f), 1)

    def near(self, arm, q, P, other=None):
        """Bring the open hand close to the coin; the other hand may take its waiting place meanwhile."""
        op = grip(OPEN)
        if other:
            together(self, lambda: self.joints(arm, q[0], op), arm, lambda: self.joints(*other, op), other[0])
        else:
            self.joints(arm, q[0], op)
        self.hold(arm, op, 3)

    def look(self, obs, arm, P):
        """Correct the way to the coin with the wrist picture. Returns the new hand poses."""
        q = np.asarray(obs["state"][f"{arm}_arm_joint_state"], float)
        self.snap(obs, f"near_{arm}")
        c = closer(np.asarray(obs["vision"][f"cam_{arm}_wrist"]["color"]).astype(np.uint8), shape.Wrist(arm, q), self.coin, self.way)
        self.log(event="closer", old=[*self.coin[:2], self.way], new=c and [*c[0][:2], c[1]], q=c and c[2])
        if c is None or c[2] > 1.5 or np.hypot(*(c[0] - self.coin)[:2]) > .008 or abs(c[1] - self.way) > .4:
            return P
        self.better = np.r_[c[0][:2], COIN_Z], c[1]
        T = kin.rot(2, c[1] - self.way)
        return [(c[0] + T @ (p - self.coin), T @ M) for p, M in P]

    def single(self, obs, arm, P, Q, q):
        P = self.look(obs, arm, P)
        off = self.slack(arm, P)
        if off > .0015 and not self.again_planned:                          # with the corrected heading the arm does not get there any more
            self.again_planned = True
            self.log(event="replan", off=off)
            self.coin, self.way = self.better
            p, M = kin.fk(arm, self.last()[0][arm])
            self.line(arm, p - .05 * M[:, 0] + [0, 0, .04], M, grip(OPEN), .015)
            self.think()
            return
        self.grab(arm, P)

        def on(o):
            self.drop(arm, Q, q)
            self.home(*ARMS)
            self.done = True
        self.then = lambda o: on(o) if self.held(o, arm) else self.again(arm, P, lambda o2: self.single(o2, arm, P, Q, q))

    def held(self, obs, arm):
        """Is something golden between the fingertips? (Only asked once.)"""
        q = np.asarray(obs["state"][f"{arm}_arm_joint_state"], float)
        n = gold(np.asarray(obs["vision"][f"cam_{arm}_wrist"]["color"]).astype(np.uint8), arm, q)
        self.log(event="held", gold=n)
        ok = n > 25 or self.tried
        return ok

    def again(self, arm, P, f):
        self.tried = True
        self.line(arm, P[2][0] + [0, 0, .03], P[2][1], grip(OPEN), .012)
        self.line(arm, *P[0], grip(OPEN), .02)
        self.hold(arm, grip(OPEN), 3)
        self.then = f

    def firm(self, C, start):
        """The best plan in which the arm really gets to the coin and up again on the wanted way."""
        for _ in range(6):
            c = choose(C, start, 2.4)
            if c is None:
                return None
            P = c[3][0]
            if self.slack(c[1], P, c[2][0]) < .0015:
                return c
            C = [k for k in C if k[1] != c[1] or np.abs(k[3][0][1][1] - P[1][1]).max() > .01]
        return None

    def slack(self, arm, P, q=None):
        """How far the arm would stray from the wanted way into the coin and up again."""
        q, off = self.last()[0][arm] if q is None else np.asarray(q, float), 0.
        p0, _ = kin.fk(arm, q)
        for a, b, M in ((p0, P[1][0], P[1][1]), (P[1][0], P[1][0] + [0, 0, .012], P[2][1]), (P[1][0] + [0, 0, .012], P[2][0], P[2][1])):
            for s in np.linspace(0, 1, 8)[1:]:
                q = kin.ik(arm, a + s * (b - a), M, q)[0]
                p, R = kin.fk(arm, q)
                if a is not p0 or s == 1:
                    off = max(off, float(np.linalg.norm(p - a - s * (b - a))), .01 * float(np.linalg.norm(kin.rotvec(M @ R.T))))
        return off

    def grab(self, arm, P):
        op = grip(OPEN)
        self.line(arm, P[1][0] - .012 * P[1][1][:, 0], P[1][1], op, .010)
        self.line(arm, P[1][0], P[1][1], op, .006)
        self.hold(arm, op, 2)
        self.shut(arm, op, 7)
        self.hold(arm, 0., 5)
        self.line(arm, P[1][0] + [0, 0, .012], P[2][1], 0., .002)
        self.line(arm, P[2][0], P[2][1], 0., .010)

    def drop(self, arm, Q, q):
        (h1, M), (h, _) = Q
        p, M0 = kin.fk(arm, self.last()[0][arm])                             # up first, so that the coin does not touch the bank on its way
        n, miss = len(self.queue), self.miss
        if np.hypot(*(h1 - p)[:2]) < .36:                                   # from far away the slanting way is high enough when it gets to the bank
            self.line(arm, np.r_[p[:2], h1[2]], M0, 0., .016)
        if self.miss > miss:                                                # out of reach up there: slantwise; halfway ways bend the wrist so far that it jams while it turns
            del self.queue[n:]
            self.miss = miss
        self.reach(arm, h1, M, 0., .016, q)
        self.line(arm, h + [0, 0, .018], M, 0., .009)
        self.hold(arm, 0., 4)
        self.line(arm, h, M, 0., .004)
        self.hold(arm, 0., 2)
        # lean the coin a little in the slot: dropped quite upright it can stay standing on its edge inside
        W = expm(np.deg2rad(5) * np.array([np.cos(self.dir), np.sin(self.dir), 0]))
        self.line(arm, self.top + W @ (h - self.top), W @ M, 0., .002)
        self.hold(arm, 0., 2)
        for f in np.linspace(0, grip(.012), 6)[1:]:
            self.hold(arm, float(f), 1)
        self.hold(arm, grip(.012), 5)
        self.line(arm, h - M[:, 0] * .06, M, grip(.012), .012)

    def passing(self, obs, a, b):
        op = grip(OPEN)
        arm, other = a[1], b[1]
        P, _, _ = a[3]
        (g, M), Q, _ = b[3]
        hand = self.look(obs, arm, a[3][0])
        end = self.at(b[3][0][0] + HOLD2 * M[:, 0], 0., 1 if arm == "left" else -1, a[3][1], a[3][2], HOLD2)


        def on(o):
            self.line(arm, end[0], end[1], 0., .015)
            self.hold(arm, 0., 3)
            self.hand_over(arm, other, end, g, M, Q, b, op)
            self.done = True
        self.grab(arm, hand)
        self.then = lambda o: on(o) if self.held(o, arm) else self.again(arm, hand, lambda o2: self.passing(o2, a, b))

    def hand_over(self, arm, other, end, g, M, Q, b, op):
        self.line(other, g, M, op, .008)
        self.hold(other, op, 3)
        self.shut(other, op)
        self.hold(other, 0., 4)
        self.hold(arm, op, 5)
        self.line(arm, end[0] - end[1][:, 0] * .07, end[1], op, .010)

        def second():
            self.hold(other, 0., 2)
            self.drop(other, Q, b[2][2])
            self.home(other)
        together(self, second, other, lambda: self.home(arm), arm)
