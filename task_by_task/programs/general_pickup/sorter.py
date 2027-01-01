"""Put recognised things into the three baskets behind them, look again, repair."""
import itertools
import re
import time

import numpy as np

from . import body, kin, scene, things
from .base import ARMS, SEEDS, solve, together
from .hand import Hand, grips, own, solid

TABLE = .765
BASKETS = ((-.28, "basket_2"), (0., "basket_3"), (.28, "basket_4"))
BY, RIM, HX, HY = .05, .0775, .126, .084       # basket middle, height, half sizes (outside)


def group(n):
    return re.sub(r"_\d+$", "", n)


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


class Sorter(Hand):
    stage, dropped = 0, 0
    seen, total, more = (), None, None
    BG, LIMIT, STEPS_LEFT = "classify", 1100, 140
    MARGIN = .012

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
        F = things.find(rgb, self.seen or self.names(), things.background(self.BG), region(), group)
        self.seen = self.seen or sorted({f["name"] for f in F})          # later only these can lie about
        F = [f for f in F if not self.in_basket(f)]          # nothing can lie there: the edge of the basket looked like it
        B = self.assign(F, obs)
        self.log(event="see", things=[[f["name"], f["x"], f["y"], f["yaw"], f["score"], f["other"], b] for f, b in zip(F, B)])
        todo = [(f, b) for f, b in zip(F, B) if b is not None]
        if not todo or self.t > self.LIMIT - self.STEPS_LEFT or self.stage > 8:
            f = {a: (lambda a=a: self.home(a)) for a in ARMS}
            together(self, f["left"], "left", f["right"], "right")
            self.done = True
            return
        self.arm = None
        self.work(F, todo)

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
        wall = time.time()
        while todo or wait:
            if not todo:
                if self.t + .82 * len(self.queue) + 105 + 90 * len(wait) < self.LIMIT - 10:
                    break
                self.log(event="blind", names=[f["name"] for f, _ in wait])          # no time for another look
                todo, wait, blind = wait, [], True
            if acts and time.time() - wall > 330:          # one answer must not take longer than the simulator waits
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
            if not blind and (best is None or best[0]["cost"] > 1. and time.time() - wall < 200):      # far away grips slip: rather hand it over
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
                    f.update(P=(f["P"] - v["p0"]) @ Q.T + v["p1"], R=Q @ f["R"], t=t, x=t[0], y=t[1], yaw=f["yaw"] + v["turn"])
                    todo = [w for w in todo if w[0] is not f]
                    wait.append((f, b))
                    continue
                g = g[1]
            self.tries = getattr(self, "tries", []) + [(f["P"].mean(0)[:2], np.array(g["p0"][:2]), np.array(g["M0"][:2, 1]))]
            self.do(g, back=.05)
            acts.append(g)
            count[b] += 1
            F = [k for k in F if k is not f]
            todo = [v for v in todo if v[0] is not f]
            if self.t + .82 * len(self.queue) > self.LIMIT - 130:
                break
        left = len(todo) + len(wait)
        if acts and (self.t + len(self.queue) > self.LIMIT - 160 or left and self.t + len(self.queue) + 105 * (left + 1) > self.LIMIT - 25) and self.queue[before[0]:]:          # too long: the same again, faster
            old = {k: getattr(self, k) for k in ("FAST", "SPEED", "HOLD", "WAIT")}
            n, self.arm, self.out = before
            self.log(event="hurry", steps=len(self.queue))
            del self.queue[n:]
            self.FAST, self.SPEED, self.HOLD, self.WAIT = 1.3, .021, (1, 5, 0, 1, 4), 9
            for g in acts:
                if isinstance(g, tuple):
                    self.tugs -= 1
                    self.tug(*g)
                else:
                    self.do(g, back=.05)
            self.__dict__.update(old)
            self.log(event="hurried", steps=len(self.queue))
        if self.arm and not self.more:
            self.home(self.arm)

    def pull(self, f, others, near):
        """Ways to press on the thing f from above with closed fingertips and pull it away from the baskets. Returns (cost, arm, M, a, b) or None."""
        P, C = f["P"], []
        x, y = P.mean(0)[:2]
        top = P[np.hypot(*(P[:, :2] - [x, y]).T) < .010, 2].max()
        for px, far, tilt, az, s in itertools.product((0., -.4, .4), (.075, .055), (0., .3, .6), (90, 45, 135, 0, 180), (1, -1)):
            u, d = np.array([np.cos(np.radians(az)), np.sin(np.radians(az))]), np.array([px, -1.]) * far
            if (tilt == 0 and az > 90) or (len(near) and np.hypot(*((P[::20, :2] + d)[:, None] - near[None]).transpose(2, 0, 1)).min() < .010):
                continue
            X, Y = np.r_[u * np.sin(tilt), -np.cos(tilt)], s * np.array([-u[1], u[0], 0.])
            C.append((.3 * tilt + .2 * abs(px) + 4 * (.075 - far), np.c_[X, Y, np.cross(X, Y)], np.array([x, y, top - .006]), np.r_[np.array([x, y]) + d, top - .006]))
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
        return [(n, x, BY, 0.) for x, n in BASKETS] + [("%s#%d" % (k["name"], k["k"]), k["x"], k["y"], k["yaw"]) for k in F if k is not f]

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
            D = [self.drop(f, at(S[:3]), [], z - .035, near, over=z)]
            if D[0] is None or D[0]["cost"] > .85:          # a poor grip slips: turned on the way, or let go higher
                D.append(self.drop(f, [], at(S[:3]), z - .035, near, over=z))
                D.append(self.drop(f, at(S), at(S + [(-.07, -.03), (.07, -.03)]), z, near))
            D = [g for g in D if g]
            return min(D, key=lambda g: g["cost"]) if D else None
        return self.drop(f, at(S), at(S + [(-.07, -.03), (.07, -.03)]), z, near)

    def drop(self, f, spots, more, z, near, prev=None, **k):
        """Plan: take the thing f and let it go over one of the spots, its lowest point at height z. more: spots to try with the thing turned if nothing else works."""
        g = self.drop1(f, spots, more, z, near, prev, tip_height(f["P"]), **k)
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
        go = lambda t, S: self.plan(G, zt, f["t"], goals(t, S), **k)
        return spots and go((0.,), spots) or more and go((-.5, .5, -1., 1., -1.5, 1.5), more) or None

    @staticmethod
    def pinch(f, P, zt, mid):
        q = scene.obj(f["name"]).skin()
        r = .048 if P[:, 2].max() < TABLE + .02 and np.ptp(P[:, :2], axis=0).max() > .08 else .030          # a pen: also nearer one end, away from the basket
        return [g[:4] for g in solid(grips(P, zt, centre=mid, off=np.arange(-r, r + .001, .006 if r < .04 else .012)), (q[0] @ f["R"].T + f["t"], q[1] @ f["R"].T), zt)]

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
    P, mid, zt = f["P"], f["P"].mean(0), tip_height(f["P"])
    side = np.sign(BASKETS[b][0] - mid[0]) or 1.
    S = [np.array([x, y]) for y in (-.17, -.23, -.12) for x in (0., .05 * side, -.05 * side, .1 * side, .15 * side, -.1 * side)]
    S = [p for p in S if resting(f, [p], near, (0., .8, -.8, 1.57, -1.57))]
    if not S:
        return None
    G = s.pinch(f, P, zt, mid)
    tried, best = 0, None
    for i in range(0, len(S), 2):
        goals = resting(f, S[i:i + 2], near, (0., .8, -.8, 1.57, -1.57))
        g = s.plan(G, zt, f["t"], goals, TABLE + .09, near0=near, near1=near, prev=s.arm, park_cost=.5, thing=P, own=own(f))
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

