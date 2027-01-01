"""Put recognised things into the three baskets behind them, look again, repair."""
import itertools
import re
import time

import cv2
import numpy as np

from . import body, kin, scene, things
from .base import ARMS, ASIDE, SEEDS, solve, together
from .hand import Hand, grips, own, solid

TABLE = .765
BASKETS = ((-.28, "basket_2"), (0., "basket_3"), (.28, "basket_4"))
BY, RIM, HX, HY = .05, .0775, .126, .084       # basket middle, height, half sizes (outside)


HEAVY = ("car", "toy_car")


def group(n):
    return re.sub(r"_\d+~?$", "", n)


def baskets():
    m = np.zeros((480, 640), bool)
    for x, n in BASKETS:
        R, h = things.rests(n)[0]
        w = scene.draw(scene.obj(n), R, np.array([x, BY, TABLE + h]), flat=True, pad=2)
        m[w[0], w[1]] |= w[2]
    return m


def region():
    return scene.area(-.5, .5, -.32, .02) & ~baskets()


def outline(x):
    a, b = np.linspace(-HX, HX, 25), np.linspace(-HY, HY, 17)
    return np.vstack([np.c_[a, a * 0 - HY], np.c_[b * 0 - HX, b], np.c_[b * 0 + HX, b]]) + [x, BY]


def tip_height(P, deep=.030):
    """Fingertip height for a thing given by its points: a little below the middle, off the table."""
    h = P[:, 2].max() - TABLE
    return TABLE + float(np.clip(h * .45 - .010, .004, deep))


# counted over all practice runs: which cars hold better when gripped higher up, and at which widths a grip slips
RAISED = ("car_11", "car_15", "toy_car_0")
LEVEL = dict(toy_car_0=.030)          # its weight sits high (seen from how it hangs in the fingers): held low it turned over in 32 of 74 carries
SLIPS = dict(car_14=(.046, .058), toy_car_0=(0., .09))


def high(f):
    """Fingertip height for a heavy thing: some turn over in the fingers when pressed below their balance point."""
    if f["name"].rstrip("~") not in RAISED:
        return tip_height(f["P"])
    n = f["name"].rstrip("~")
    if n in LEVEL and f["P"][:, 2].max() - TABLE > LEVEL[n] + .008:          # standing on its wheels
        return TABLE + LEVEL[n]
    h = f["P"][:, 2].max() - TABLE
    return TABLE + float(h * .5 - (0. if h > .034 else .003))


class Sorter(Hand):
    stage, dropped = 0, 0
    seen, total, more = (), None, None
    BG, LIMIT, STEPS_LEFT = "classify", 1100, 140
    MARGIN = .012
    EMPTY = 1.4
    LEAVE = .045       # way out of a basket that is slow, until the fingers are clear: a thing touched there jumps out
    LOW = .045         # things are let go this much lower than the rim where the floor is free

    def home(self, *arms, g=1.):
        if self.REST is not ASIDE:
            return super().home(*arms, g=g)
        for arm in arms or ARMS:
            self.joints(arm, ASIDE[arm], g)
        self.hold((arms or ARMS)[-1], g, 2)

    def assign(self, F, obs):
        """List of basket numbers for the found things (None: leave it)."""
        raise NotImplementedError

    def decide(self, obs):
        if self.more:          # planning took too long: go on without another look
            a, self.more = self.more, None
            self.work(*a)
            return
        rgb = np.asarray(obs["vision"]["cam_head"]["color"]).astype(np.uint8)
        self.stage += 1
        if self.stage % 2 == 1:
            self.aside()
            return
        ref = self.ground(rgb)
        F = things.find(rgb, self.seen or self.names(), ref, region(), group, see=~baskets() if self.seen else None)
        self.seen = self.seen or (list(self.names()) if self.stained else sorted({f["name"] + "~" for f in F}))          # later only these can lie about, perhaps on their side
        F += self.faint(rgb, F, self.names(), ref)
        F = [f for f in F if not self.in_basket(f)]          # nothing can lie there: the edge of the basket looked like it
        F = self.remember(rgb, F)
        B = self.assign(F, obs)
        self.log(event="see", things=[[f["name"], f["x"], f["y"], f["yaw"], f["score"], f["other"], b] for f, b in zip(F, B)])
        todo = [(f, b) for f, b in zip(F, B) if b is not None]
        if not todo or self.t > self.LIMIT - self.STEPS_LEFT or self.stage > 8:
            f = {a: (lambda a=a: Hand.home(self, a)) for a in ARMS}
            together(self, f["left"], "left", f["right"], "right")
            self.done = True
            return
        self.arm = None
        self.work(F, todo)

    def remember(self, rgb, F):
        """What we put down ourselves a moment ago is known already: a near tie must not turn it into another kind of thing."""
        out = []
        for f in F:
            n = [n for p, n in getattr(self, "laid", []) if np.hypot(p[0] - f["x"], p[1] - f["y"]) < .06]
            if len(set(map(group, n))) == 1 and group(n[0]) != group(f["name"]) and f["other"] > f["score"] - .15:
                u, v = kin.project(np.array([[f["x"], f["y"], TABLE + .01]]))[0]
                Y, X = np.mgrid[:480, :640]
                names = [m for m in self.seen or self.names() if group(m) == group(n[0])]
                g = things.find(rgb, names, things.background(self.BG), region() & (np.hypot(X - u, Y - v) < 45), group) if names else []
                g = [q for q in g if np.hypot(q["x"] - f["x"], q["y"] - f["y"]) < .05]
                if g:
                    self.log(event="known", was=f["name"], now=g[0]["name"])
                    f = max(g, key=lambda q: q["score"])
            out.append(f)
        self.laid = []
        return out

    def ground(self, rgb):
        """The empty picture. Later looks: the shadow an arm left in it is gone, the table there is evenly brighter and no thing."""
        ref = things.background(self.BG)
        if not self.seen:
            return self.untint(rgb, ref)
        a, b = (cv2.GaussianBlur(v.astype(np.float32), (3, 3), 0) + 4 for v in (rgb, ref))
        r = np.log(a / b)
        m = r.mean(2)
        sd = np.sqrt(np.maximum(cv2.blur(m * m, (9, 9)) - cv2.blur(m, (9, 9)) ** 2, 0))
        k = (m > .05) & (m < .55) & (sd < .05) & (np.ptp(r, axis=2) < .13)
        k = cv2.morphologyEx(k.astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8)) > 0
        ref = ref.copy()
        ref[k] = rgb[k]
        return ref

    def untint(self, rgb, ref):
        """First look: now and then the picture still carries a smooth stain of the scene before. If most of the free table looks unlike
        the empty picture, that stain is taken from the pixels that still look like wood and put on the empty picture."""
        free = region() & ~baskets()
        if (things.foreground(rgb, ref) & free).sum() < self.STAIN:
            return ref
        a, b = (cv2.GaussianBlur(v.astype(np.float32), (3, 3), 0) for v in (rgb, ref))
        r = a - b
        s, table = 0., cv2.dilate(baskets().astype(np.uint8), np.ones((7, 7), np.uint8)) == 0
        for wide, near in ((14, 60.), (8, 18.)):          # first roughly, then only what comes close to that
            q = r - s
            k = (table & (np.ptp(q, axis=2) < near) & (np.abs(q.mean(2)) < .8 * near)).astype(np.float32)
            w = cv2.GaussianBlur(k, (0, 0), wide)
            s = np.dstack([cv2.GaussianBlur(r[..., i] * k, (0, 0), wide) for i in range(3)]) / np.maximum(w, .02)[..., None]
        new = np.clip(ref.astype(np.float32) + s, 0, 255)
        new = np.where(((w > .05) & table)[..., None], new, ref).astype(ref.dtype)
        self.stained = True
        self.log(event="stain", before=int((things.foreground(rgb, ref) & free).sum()), after=int((things.foreground(rgb, new) & free).sum()))
        return new

    stained = False
    STAIN = 12000          # pixels; seven or eight things cover up to 9000
    FAINT = .87

    def faint(self, rgb, F, names, ref=None):
        """Things with nearly the colour of the table, of which hardly anything stands out: every name tried at the leftover specks."""
        ref = (things.background(self.BG) if ref is None else ref).astype(np.float32)
        a, b = (cv2.GaussianBlur(v.astype(np.float32), (3, 3), 0) + 4 for v in (rgb, ref))
        r = np.log(a / b)
        m = r.mean(2)
        d = np.maximum(np.abs(r[..., 0] - r[..., 1] + .40 * m), np.abs(r[..., 1] - r[..., 2] + .26 * np.minimum(m, 0)))
        far = lambda q: q - cv2.boxFilter(q, -1, (31, 31))          # against what is around it: the light on the table is never quite the same
        W, blind = (far(d) > .045) | (np.abs(far(m)) > .15), np.zeros(m.shape, np.uint8)
        for f in F:
            g = scene.draw(scene.obj(f["name"]), f["R"], f["t"], flat=True, pad=4)
            blind[g[0], g[1]] |= cv2.dilate(g[2].astype(np.uint8), np.ones((9, 9), np.uint8))
        W &= region() & (blind == 0)
        W = cv2.morphologyEx(W.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0
        P = [p for p in things.parts(W, 40, 9) if p.sum() < 3000 and max(np.ptp(np.nonzero(p)[0]), np.ptp(np.nonzero(p)[1])) > 11]
        out = []
        for p in sorted(P, key=lambda p: -p.sum())[:5]:
            v, u = np.nonzero(p)
            c = kin.unproject(np.array([(u.min() + u.max()) / 2, (v.min() + v.max()) / 2]), TABLE + .01)[:2]
            at = np.array([c + [i, j] for i in (-.03, -.015, 0, .015, .03) for j in (-.03, -.015, 0, .015, .03)])
            D = things.spots(rgb, names, ref, region(), blind > 0, at=at)[0]
            D = [q for q in D if np.hypot(*(np.array(q[1:3]) - c)) < .05 and q[2] < BY - HY and abs(q[1]) < .49]
            self.log(event="faint", at=c, px=int(p.sum()), best=[[q[4], q[1], q[2], q[0]] for q in D[:3]])
            if D and D[0][0] > self.FAINT and all(np.hypot(D[0][1] - f["x"], D[0][2] - f["y"]) > .04 for f in F + out):
                s, x, y, w, n, k = D[0]
                R0, h = things.rests(n)[k]
                out.append(dict(name=n, k=k, R=scene.yawR(w) @ R0, t=np.array([x, y, TABLE + h]), x=x, y=y, yaw=w, score=.6, other=0.))
        return out

    @staticmethod
    def in_basket(f):
        x, y = (scene.obj(f["name"]).p @ f["R"].T + f["t"]).mean(0)[:2]
        return y > BY - HY - .009 and abs(x) < .28 + HX

    def names(self):
        return self.NAMES

    def work(self, F, todo, wait=()):
        wait, blind = list(wait), False          # wait: put down for the other hand
        for f in F:
            f["P"] = scene.obj(f["name"]).p @ f["R"].T + f["t"]
        walls = np.vstack([outline(x) for x, _ in BASKETS])
        n = [sum(v[1] == i for v in todo + wait) for i in range(3)]
        self.total = [max(a, b) for a, b in zip(self.total or n, n)]
        count = [a - b + 100 * a for a, b in zip(self.total, n)]          # how many are in already, and will be
        acts, before = [], (len(self.queue), self.arm, set(self.out))
        wall = things.clock()
        while todo or wait:
            if not todo:
                if self.t + .82 * len(self.queue) + 105 + 90 * len(wait) < self.LIMIT - 10:
                    break
                self.log(event="blind", names=[f["name"] for f, _ in wait])          # no time for another look
                todo, wait, blind = wait, [], True
            if acts and things.clock() - wall > 330:          # one answer must not take longer than the simulator waits
                self.log(event="slow")
                self.more = F, todo, wait
                break
            best, J = None, []
            for f, b in todo:
                near = np.vstack([walls] + [k["P"][::25, :2] for k in F if k is not f])
                J.append((type(self), (self.arm, {a: self.last()[0][a] for a in ARMS}), getattr(self, "tries", []), f, b, near, count[b], self.around(F, f)))
            for (f, b), g in zip(todo, things.spread(single, J)):
                if g and (best is None or g["cost"] < best[0]["cost"]):
                    best = (g, f, b)
            if not blind and (best is None or best[0]["cost"] > 1. and things.clock() - wall < 200):      # far away grips slip: rather hand it over
                r = self.relay(F, todo, walls, count)
                if r and (best is None or r[0][0]["cost"] + r[0][1]["cost"] < best[0]["cost"] + .3):
                    best = r
            if best is None:
                self.log(event="no_plan", left=[f["name"] for f, _ in todo])
                w = self.drag([f for f, _ in todo], F)
                acts += [w] if w else []
                break
            g, f, b = best
            if isinstance(g, list):         # first to a place where the other hand can take it
                self.log(event="relay", name=f["name"])
                self.do(g[0], back=.05)
                acts.append(g[0])
                if self.t + .82 * len(self.queue) < self.LIMIT - 300:          # it never lies exactly as planned, a pen rolls: the other hand takes it after the next look
                    v, Q = g[0], scene.yawR(g[0]["turn"])
                    t = Q @ (f["t"] - v["p0"]) + v["p1"]
                    f.update(P=(f["P"] - v["p0"]) @ Q.T + v["p1"], R=Q @ f["R"], t=t, x=t[0], y=t[1], yaw=f["yaw"] + v["turn"], laid=True)
                    todo = [w for w in todo if w[0] is not f]
                    wait.append((f, b))
                    self.laid = getattr(self, "laid", []) + [(f["P"].mean(0)[:2], f["name"])]
                    continue
                g = dict(g[1], after=True)
            self.tries = getattr(self, "tries", []) + [(f["P"].mean(0)[:2], np.array(g["p0"][:2]), np.array(g["M0"][:2, 1]))]
            if f.get("laid"):
                g["after"] = True
            self.do(g, back=.05)
            acts.append(g)
            count[b] += 1
            F = [k for k in F if k is not f]
            todo = [v for v in todo if v[0] is not f]
            if self.t + .82 * len(self.queue) > self.LIMIT - 130:
                break
        if len(acts) > 1:
            self.weave(acts, before)
        left = len(todo) + len(wait)
        end = self.t + len(self.queue)
        no_more = self.t + .82 * len(self.queue) + 35 > self.LIMIT - self.STEPS_LEFT          # even then there is no time for a repair: fast only if it must be
        aim = self.LIMIT - (25 if no_more else 130 + 105 * (left + 1))          # time for one more, should one fall
        k = min(1.3 if no_more else 1.2, 1.04 * (end - self.t) / max(1, aim - self.t))
        if acts and k > 1.04 and self.queue[before[0]:]:          # too long: the same faster
            old = {k: getattr(self, k) for k in ("FAST", "SPEED", "HOLD", "WAIT")}
            n, self.arm, self.out = before
            self.log(event="hurry", steps=len(self.queue), factor=k)
            del self.queue[n:]
            self.FAST, self.SPEED, self.HOLD, self.WAIT = k, .015 * (1 + 1.33 * (k - 1)), (1, 5, 0, 1, 4) if k > 1.15 else (2, 6, 0, 1, 4), 9 if k > 1.15 else 12
            for g in acts:
                if isinstance(g, tuple):
                    self.tugs -= 1
                    self.tug(*g)
                else:
                    new = {v: getattr(self, v) for v in old}
                    if g.get("heavy"):          # falls out of a hurried hand
                        self.__dict__.update(old)
                    self.do(g, back=.05)
                    self.__dict__.update(new)
            if len(acts) > 1:
                self.weave(acts, before, old)
            self.__dict__.update(old)
            self.log(event="hurried", steps=len(self.queue))
        if self.arm and not self.more:
            self.home(self.arm)

    APART = .055        # the arms keep this far from each other when both work

    def weave(self, acts, before, calm=None):
        """The motions in acts are queued one after the other: let both arms work at the same time where they stay clear of each other. calm: speeds for the heavy things."""
        if any(isinstance(g, tuple) for g in acts) or len({g["arm"] for g in acts}) < 2:
            return
        n, wall = before[0], things.clock()
        first = self.queue[n - 1] if n else (self.q, self.g)
        keep = self.queue, self.q, self.g
        def P(a, S, g=None, m=0):
            """Points of the arm for every third step, and 24 of the thing it carries (else the same point again)."""
            A = body.points(a, np.array([v[0] for v in S[::3]]), np.array([.054 * v[1] - .01 for v in S[::3]]).clip(0))[:, ::12].astype(np.float32)
            B = np.repeat(A[:, :1], 24, 1)
            if g and "load" in g:
                p = (g["load"] - g["p0"]) @ g["M0"]
                p = p[np.linspace(0, len(p) - 1, 24).astype(int)]
                for i, v in enumerate(S[::3]):
                    if 3 * i >= m and v[1] <= .02:
                        e, R = kin.fk(a, v[0])
                        B[i] = e + p @ R.T
            return np.concatenate([A, B], 1)

        def run(a, pose, fun):
            self.queue, (self.q, self.g) = [], ({**first[0], a: pose[0]}, {**first[1], a: pose[1]})
            fun()
            S = [(q[a], g[a]) for q, g in self.queue]
            self.queue, self.q, self.g = keep
            return S

        def job(g, pose):
            new = {v: getattr(self, v) for v in (*(calm or ()), "SPEED")}
            self.SPEED = g.get("speed", self.SPEED)
            if calm and g.get("heavy"):
                self.__dict__.update(calm)
            m = len(run(g["arm"], pose, lambda: self.take(g)))
            S = run(g["arm"], pose, lambda: self._do(g, back=g.get("back", .05)))
            self.__dict__.update(new)
            m = -(-m // 3) * 3
            return S + [S[-1]] * (-len(S) % 3), m

        def room(A, B, s):
            """Least distance of the arms when the motion A starts at step s; the other arm rests where B ends."""
            i = np.minimum(np.arange(len(A)) + s // 3, len(B) - 1)
            still = {k: np.abs(B[k] - B[0]).max() < 1e-3 for k in set(i.tolist())}          # waiting beside its base: less room will do
            return min(float((((a[:, None] - B[k][None]) ** 2).sum(2)).min()) ** .5 + .023 * still[k] for a, k in zip(A, i.tolist()))
        T = {a: [(first[0][a], first[1][a])] * 3 for a in ARMS}
        X = {a: P(a, T[a]) for a in ARMS}
        home, up = {a: a not in before[2] for a in ARMS}, {a: 0 for a in ARMS}
        back = lambda a: (lambda S: S + [S[-1]] * (-len(S) % 3))(run(a, T[a][-1], lambda: self.home(a)))
        try:
            for g in acts:
                a = g["arm"]
                b = ARMS[a == "left"]
                S, m = job(g, T[a][-1])
                A, best = P(a, S, g, m), None
                lo = -(-(len(T[b]) - m) // 3) * 3 if g.get("after") else 0          # lies there only then
                for away in (False, True)[:1 if home[b] else 2]:
                    H = back(b) if away else []
                    B = np.concatenate([X[b], P(b, H)]) if H else X[b]
                    if H and room(P(b, H), X[a], len(T[b])) < self.APART:
                        continue
                    for s in range(max(len(T[a]), lo, -(-(up[b] - m + 24) // 3) * 3), len(T[b]) + len(H) + 1 if len(T[b]) + len(H) > len(T[a]) else len(T[a]) + 1, 3):
                        if best and s >= best[0]:
                            break
                        if room(A, B, s) > self.APART and (s == len(T[a]) or room(np.repeat(X[a][-1:], (s - len(T[a])) // 3, 0), B, len(T[a])) > self.APART):
                            best = s, H, B
                            break
                if best is None:
                    self.log(event="no_weave", done=[len(T[v]) for v in ARMS])
                    return
                s, H, B = best
                if H:
                    T[b], X[b], home[b] = T[b] + H, B, True
                X[a] = np.concatenate([X[a], np.repeat(X[a][-1:], (s - len(T[a])) // 3, 0), A])
                T[a] = T[a] + [T[a][-1]] * (s - len(T[a]))
                up[a] = len(T[a]) + m
                T[a] += S
                home[a] = False
            for a in sorted(ARMS, key=lambda a: len(T[a])):          # both home again
                b = ARMS[a == "left"]
                if not home[a]:
                    H = back(a)
                    A = P(a, H)
                    s = next((s for s in range(len(T[a]), len(T[b]) + 4, 3) if room(A, X[b], s) > self.APART), None)
                    if s is None:
                        s = max(len(T[a]), len(T[b]))
                    X[a] = np.concatenate([X[a], np.repeat(X[a][-1:], (s - len(T[a])) // 3, 0), A])
                    T[a] = T[a] + [T[a][-1]] * (s - len(T[a])) + H
            N = max(map(len, T.values()))
            T = {a: S + [S[-1]] * (N - len(S)) for a, S in T.items()}
            Q = [({a: T[a][i][0] for a in ARMS}, {a: T[a][i][1] for a in ARMS}) for i in range(3, N)]
            self.log(event="weave", steps=len(Q), before=len(self.queue) - n, wall=things.clock() - wall)
            if len(Q) < len(self.queue) - n + 20:          # the other one still has to bring the last hand home
                self.queue[n:] = Q
                self.arm, self.out = None, set()
        finally:
            self.queue, self.q, self.g = (self.queue if self.queue is keep[0] else keep[0]), keep[1], keep[2]

    def pull(self, f, others, near):
        """Ways to press on the thing f from above with closed fingertips and pull it away from the baskets. Returns (cost, arm, M, a, b) or None."""
        P, C = f["P"], []
        x, y = P.mean(0)[:2]
        top = P[np.hypot(*(P[:, :2] - [x, y]).T) < .010, 2].max()
        flat = lambda v: P[np.hypot(*(P[:, :2] - v).T) < .010, 2].max(initial=0.)
        behind = [0.] if not getattr(self, "tugs", 0) else [v for v in (.010, .016, .022, .028, .034) if TABLE + .008 < flat([x, y + v]) < top - .004] or [0.]          # slid over it the last time: behind its highest part there is something to pull at
        for bh, px, far, tilt, az, s in itertools.product(behind, (0., -.4, .4), (.075, .055), (0., .3, .6), (90, 45, 135, 0, 180), (1, -1)):
            low = flat([x, y + bh]) if bh else top
            u, d = np.array([np.cos(np.radians(az)), np.sin(np.radians(az))]), np.array([px, -1.]) * far
            if (tilt == 0 and az > 90) or (len(near) and np.hypot(*((P[::20, :2] + d)[:, None] - near[None]).transpose(2, 0, 1)).min() < .010):
                continue
            X, Y = np.r_[u * np.sin(tilt), -np.cos(tilt)], s * np.array([-u[1], u[0], 0.])
            C.append((.3 * tilt + .2 * abs(px) + 4 * (.075 - far) - 20 * min(top - low, .015), np.c_[X, Y, np.cross(X, Y)], np.array([x, y + bh, low - .006]), np.r_[np.array([x, y + bh]) + d, low - .006]))
        best = None
        if not C:
            return None
        A, B, M = (np.array([c[i] for c in C]) for i in (2, 3, 1))
        for arm in ARMS:
            Q, ok, last = [], np.ones(len(C), bool), []
            for T in (A + [0, 0, .06], A, .5 * (A + B), B, B + [0, 0, .08]):
                q, o = solve(arm, T, M, last or SEEDS)
                Q.append(q)
                ok &= o & (np.abs(q - Q[max(0, len(Q) - 2)]).max(1) < .9)
                last = [q]
            I = np.nonzero(ok)[0]
            self.count("pull_" + arm, len(I))
            if len(I):
                gap = np.min([body.gap_arm(arm, q[I], 0., others) for q in Q], axis=0)
                self.count("gap", round(float(gap.max()), 3))
                for i, g in zip(I, gap):
                    c = C[i][0] + .2 * (self.arm not in (None, arm)) + 20 * max(0, .008 - g)
                    if g > .002 and (best is None or c < best[0]):
                        best = (float(c), arm, C[i][1], A[i], B[i])
        return best

    def drag(self, L, F):
        """Nothing can be gripped. If something stands close to a basket, press on it from above with closed fingertips and pull it towards us."""
        for f in L:
            if f["P"][:, 1].max() < BY - HY - .045:
                continue
            near = np.vstack([k["P"][::25, :2] for k in F if k is not f] or [np.zeros((0, 2))])
            w = self.pull(f, self.around(F, f), near)
            if w is None:
                continue
            self.tug(f, w)
            return f, w

    def tug(self, f, w):
        """Do what pull() found."""
        _, arm, M, a, b = w
        self.tugs = getattr(self, "tugs", 0) + 1          # slipped off the last time: press harder
        a, b = a - [0, 0, .008 * min(self.tugs, 3)], b - [0, 0, .008 * min(self.tugs, 3)]
        self.log(event="drag", name=f["name"], arm=arm, to=b, hand=M[:, 0])
        if self.arm not in (None, arm):
            self.home(self.arm)
        self.above(arm, a + [0, 0, .06], M, 0., 0.)
        self.line(arm, a, M, 0., .008)
        self.hold(arm, 0., 3)
        self.line(arm, b, M, 0., .005)
        self.line(arm, b + [0, 0, .08], M, 0., .012)
        self.arm, self.out = arm, {arm}

    def relay(self, F, todo, walls, count):
        """No hand can do it alone: put the thing down in the middle for the other hand. Returns ([motion, motion], thing, basket) or None."""
        J = []
        for f, b in todo:
            near = np.vstack([walls] + [k["P"][::25, :2] for k in F if k is not f])
            J.append((type(self), (self.arm, {a: self.last()[0][a] for a in ARMS}), getattr(self, "tries", []), f, b, near, count[b], self.around(F, f)))
        best = None
        for (f, b), g in zip(todo, things.spread(two, J)):
            if g and (best is None or g[0]["cost"] + g[1]["cost"] < best[0][0]["cost"] + best[0][1]["cost"]):
                best = (g, f, b)
        return best

    def around(self, F, f):
        """What the arm must not touch: baskets and the other things."""
        return [(n, x, BY, 0.) for x, n in BASKETS] + [("%s#%d" % (k["name"], k["k"]), k["x"], k["y"], k["yaw"]) for k in F if k is not f] + [("arm:" + a, 0., 0., 0.) for a in ARMS]

    def carry(self, f, b, near, n):
        m, n = divmod(n, 100)
        S = self.spots(n)
        if 3 <= m and n < m:          # three or more side by side: one on top of another would stick out
            S = [(-.068, 0.), (.068, 0.), (0., 0.), (0., .03), (0., -.03)][min(n, 4)]
            S = [S, (S[0] * .85, S[1] + .012), (S[0] * .85, S[1] - .012)]
        cx = BASKETS[b][0]
        at = lambda S: [(cx + dx, BY + dy) for dx, dy in S]
        z = TABLE + RIM + .012
        if n < max(2, m):            # the place below is free: let go lower, or it jumps out again
            D = [self.drop(f, at(S[:3]), [], z - self.LOW, near, over=z)]
            if D[0] is None or D[0]["cost"] > .85:          # a poor grip slips: turned on the way, or let go higher
                D.append(self.drop(f, [], at(S[:3]), z - self.LOW, near, over=z))
                D.append(self.drop(f, at(S), at(S + [(-.07, -.03), (.07, -.03)]), z, near))
            D = [g for g in D if g]
            return min(D, key=lambda g: g["cost"]) if D else None
        return self.drop(f, at(S), at(S + [(-.07, -.03), (.07, -.03)]), z, near)

    def _do(self, g, *a, **k):
        old = self.SPEED
        if g.get("gentle"):          # low, its sides run together upwards: it turns over in the fingers with every jerk
            self.SPEED = min(old, .0105)
        super()._do(g, *a, **k)
        self.SPEED = old

    def drop(self, f, spots, more, z, near, prev=None, **k):
        """Plan: take the thing f and let it go over one of the spots, its lowest point at height z. more: spots to try with the thing turned if nothing else works."""
        g = self.drop1(f, spots, more, z, near, prev, high(f), **k) if f["name"].rstrip("~") in RAISED else None
        if g is None or g["cost"] > 1.2:
            g = min([v for v in (g, self.drop1(f, spots, more, z, near, prev, tip_height(f["P"]), **k)) if v], key=lambda v: v["cost"], default=None)
        h = f["P"][:, 2].max() - TABLE
        if g is None and self.walls is not None and h < .045:      # close to a basket: fingertips higher, so that the palm stays above its rim
            for room in (self.ROOM, .0015):
                self.ROOM, old = room, self.ROOM
                g = self.drop1(f, spots, more, z, near, prev, TABLE + (min(.016, .5 * h + .001) if h > .02 else .0055), **k)
                self.ROOM = old
                if g:
                    break
        return g

    def drop1(self, f, spots, more, z, near, prev, zt, **k):
        P = f["P"]
        mid = P.mean(0)
        low = P[:, 2].min()
        k = dict(up=max(z, k.pop("over", 0.)) + .010 + zt - TABLE, near0=near, prev=prev or self.arm, park_cost=.5, **k)
        if self.walls is not None:
            k["thing"], k["own"] = P, own(f)
        G = self.pinch(f, P, zt, mid)
        old = [v for v in getattr(self, "tries", []) if np.hypot(*(v[0] - mid[:2])) < .015]
        if old:                    # this grip did not work: another one, with the hand more upright
            G = [g for g in G if all(np.hypot(*(g[1] - v[1])) > .004 or abs(g[2] @ v[2]) < .9 for v in old)] or G
            k["tilts"] = (0, 15, 30)
        def goals(turns, S):
            out = []
            for w in turns:
                d = scene.yawR(w) @ (f["t"] - mid)
                out += [(w, np.r_[d[:2] + p, z + f["t"][2] - low], .12 * i) for i, p in enumerate(S)]
            return out
        def go(t, S):
            g = self.plan(G, zt, f["t"], goals(t, S), **k)
            return g and dict(g, heavy=group(f["name"]) in HEAVY, gentle=f["name"].startswith("car_12"))
        return spots and go((0.,), spots) or more and go((-.5, .5, -1., 1., -1.5, 1.5), more) or None

    @staticmethod
    def pinch(f, P, zt, mid):
        q = scene.obj(f["name"]).skin()
        r = .048 if P[:, 2].max() < TABLE + .02 and np.ptp(P[:, :2], axis=0).max() > .08 else .030          # a pen: also nearer one end, away from the basket
        heavy = group(f["name"]) in HEAVY          # these swing and fall if not held at their balance
        G = grips(P, zt, centre=f["t"], off=np.arange(-.024, .025, .004), far=40.) if heavy else grips(P, zt, centre=mid, far=15. if group(f["name"]) == "chocolate_bar" else 6., off=np.arange(-r, r + .001, .006 if r < .04 else .012))
        if heavy and zt > tip_height(P) + .001:          # held by its rounded ends it slides down there
            G = [g for g in G if g[3] < .046]
        G = [g[:4] for g in solid(G, (q[0] @ f["R"].T + f["t"], q[1] @ f["R"].T), zt)]
        a, b = SLIPS.get(f["name"].rstrip("~"), (0., 0.))
        if f["name"].rstrip("~") in LEVEL and zt > tip_height(P) + .001:
            a = b = 0.
        return sorted([(g[0] + .4 * (a <= g[3] < b) + 40 * max(0., g[3] - .067), *g[1:]) for g in G], key=lambda g: g[0])

    def spots(self, n):
        S = [(-.05, 0.), (.05, 0.), (0., -.01), (0., .02)]
        return S[n % 2:] + S[:n % 2]


def single(a):
    kind, arm, tries, f, b, near, n, walls = a
    s = kind()
    (s.arm, s.start), s.tries, s.walls = arm, tries, walls
    return s.carry(f, b, near, n)


def resting(f, S, near, turns, room=.012):
    """Goals (turn, place, cost) for putting the thing f down with its middle over one of the places S, where its outline has room between the points near."""
    P, mid, out = f["P"], f["P"].mean(0), []
    q = P[::max(1, len(P) // 150), :2] - mid[:2]
    for p in S:
        n = near[np.hypot(*(near - p).T) < .2]
        for t in turns:
            o = q @ scene.yawR(t)[:2, :2].T + p
            if len(n) == 0 or np.hypot(*(o[:, None] - n[None]).transpose(2, 0, 1)).min() > room:
                out.append((t, np.r_[(scene.yawR(t) @ (f["t"] - mid))[:2] + p, f["t"][2]], .1 * abs(t)))
    return out


def two(a):
    kind, arm, tries, f, b, near, n, walls = a
    s = kind()
    (s.arm, s.start), s.tries, s.walls = arm, tries, walls
    P, mid, zt = f["P"], f["P"].mean(0), high(f) if group(f["name"]) in HEAVY else tip_height(f["P"])
    side = np.sign(BASKETS[b][0] - mid[0]) or 1.
    S = [np.array([x, y]) for y in (-.17, -.23, -.12) for x in (0., .05 * side, -.05 * side, .1 * side, .15 * side, -.1 * side)]
    S = [p for p in S if resting(f, [p], near, (0., .8, -.8, 1.57, -1.57))]
    if not S:
        return None
    G = s.pinch(f, P, zt, mid)
    if len(G) < 3 and zt != tip_height(P):
        zt = tip_height(P)
        G = s.pinch(f, P, zt, mid)
    tried, best = 0, None
    for i in range(0, len(S), 2):
        goals = resting(f, S[i:i + 2], near, (0., .8, -.8, 1.57, -1.57))
        g = s.plan(G, zt, f["t"], goals, TABLE + .09, near0=near, near1=near, prev=s.arm, park_cost=.5, thing=P, own=own(f))
        g = g and dict(g, heavy=group(f["name"]) in HEAVY, gentle=f["name"].startswith("car_12"))
        if g is None:
            continue
        tried += 1
        Q = scene.yawR(g["turn"])
        t = g["p1"] + Q @ (f["t"] - g["p0"])
        s.start = {**s.start, g["arm"]: g["qm"]}
        h = s.carry(dict(f, R=Q @ f["R"], t=t, P=(P - f["t"]) @ Q.T + t), b, near, n)
        if h and (best is None or max(g["cost"], h["cost"]) < best[0]):
            best = max(g["cost"], h["cost"]), [g, h]
        if best and (best[0] < .85 or tried > 3) or tried > 5:
            break
    return best and best[1]

