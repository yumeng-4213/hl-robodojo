"""play_stacking_toy: count the pieces of every shape, that tells the peg; carry each piece over its peg, feel with the
measured joints whether it has gone on, search in small rings if not, then let it fall."""
import cv2
import numpy as np

from .. import kin, scene, things
from ..base import ARMS, grip, solve
from ..hand import Hand, grips

TABLE = .765
KIND = dict(stackingblocks_0="purple", stackingblocks_1="yellow", stackingblocks_2="blue", stackingblocks_3="red")
PEG_X = (-.0962, -.0312, .0332, .0981)
SHIFT = (.0003, .0004, -.0007, -.0002)        # the pegs' nominal places, seen from where the pieces settle
PEG_Z = (.0653, .0553, .0453, .0293)        # tips above the table
FLOOR, THICK = .0112, .0130
OVER = TABLE + .0653 + .005 + .010           # fingertip height at which a piece passes over the tallest peg


def masks(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = [hsv[..., i].astype(int) for i in range(3)]
    ok = scene.area(-.54, .54, -.34, .10)
    a = rgb.astype(int)
    M = dict(purple=(h > 128) & (h < 160) & (s > 110) & (v > 60),
             yellow=(h > 20) & (h < 36) & (s > 110) & (v > 90),
             blue=(h > 108) & (h < 128) & (s > 120) & (v > 45),
             red=(((h < 9) | (h > 174)) & (s > 175) & (a[..., 0] > 125) & (a[..., 0] > 2.6 * a[..., 1])) | ((h < 14) & (s > 140) & (a[..., 0] > 200)),
             white=(s < 70) & (v > 120))
    return {k: cv2.morphologyEx((m & ok).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0 for k, m in M.items()}


def outline_fit(a):
    """Exact pose of one piece from its colour mask."""
    m, name, yaws = a
    ob, h = scene.obj(name), things.rests(name)[0][1]
    v, u = np.nonzero(m)
    c = kin.unproject(np.array([u.mean(), v.mean()]), TABLE + .008)[:2]
    see = np.ones(m.shape, bool)
    f = lambda x, y, w: scene.iou(m, see, ob, scene.yawR(w), np.array([x, y, TABLE + h]), up=3, out=.5)
    S = sorted(((f(*c, w), *c, w) for w in yaws), key=lambda q: -q[0])[:3]
    b = max((scene.refine(f, *q[1:], step=.004, dw=.12, end=.00025) for q in S), key=lambda q: q[0])
    return (b[0], b[1] + .0010, b[2] - .0013, b[3], name)       # steady offset of the drawn outlines, measured on practice pictures


class Policy(Hand):
    LIMIT = 1200
    LEAN = 1.
    MARGIN, OUT = .010, .012
    HOLD = (1, 6, 0, 1, 3)
    WAIT = 10
    gen = None
    looks = 0
    wide_at = {}
    last_at = {}

    def decide(self, obs):
        self.obs = obs
        if self.gen is None:
            self.gen = self.script()
        n = len(self.queue)
        while not self.done and len(self.queue) == n:
            try:
                next(self.gen)
            except StopIteration:
                self.done = True

    # ---------- the program ----------
    def script(self):
        self.on = [0, 0, 0, 0]
        self.off = {a: np.zeros(2) for a in ARMS}
        while True:
            self.aside()
            self.out = set(ARMS)
            yield
            rgb = np.asarray(self.obs["vision"]["cam_head"]["color"]).astype(np.uint8)
            self.looks += 1
            T = self.see(rgb)
            if not T or self.looks > 4 or self.t > self.LIMIT - 180:
                break
            self.arm, self.out = None, set(ARMS)
            late = False
            while T and self.t < self.LIMIT - 150:
                best = None
                for f in T:
                    near = np.vstack([k["P"][::9, :2] for k in T if k is not f] + [self.board[::9, :2]])
                    g = self.way(f, near)
                    if g and (best is None or g["cost"] < best[0]["cost"]):
                        best = (g, f)
                if best is None:
                    self.log(event="no_plan", left=[f["name"] for f in T])
                    break
                g, f = best
                T = [k for k in T if k is not f]
                yield from self.put(g, f)
                if not T and all(np.equal(self.on, (4, 3, 2, 1))):          # the piles drift apart again while the rest is done
                    self.again([i for i in (0, 1, 2) if i != self.peg[f["name"]]], g["arm"], g["M1"], 40)
                    late = self.t + len(self.queue) > self.LIMIT - 200          # no time for another round: straight home
            if best is None or late:
                break
        self.out = self.out or set(ARMS)
        self.finish()
        yield
        self.hold("left", 1., 6)
        yield
        if len(self.last_at) == 4 and self.t < self.LIMIT - 110:          # still running: a pile is not straight
            arm, M1 = max(((v[0], v[1]) for v in self.last_at.values()), key=lambda v: sum(w[0] == v[0] for w in self.last_at.values()))
            self.again([0, 1, 2], arm, M1, 45)
            self.finish()
            yield

    def see(self, rgb):
        M = masks(rgb)
        J = []
        for n, c in KIND.items():
            for m in things.parts(M[c], 60, 1):
                for q in self.split(m, n):
                    J.append((q, n, np.arange(12) * np.pi / 6 if n[-1] == "0" else np.arange(6) * np.pi / 12 if n[-1] == "1" else np.arange(12) * np.pi / 12 if n[-1] == "2" else (0.,)))
        if self.looks == 1:
            b = max(things.parts(M["white"], 200, 1), key=lambda m: m.sum())
            J.append((b, "stack_base_0", np.deg2rad((-14, -7, 0, 7, 14))))
        D = things.spread(outline_fit, J)
        if self.looks == 1:
            s, x, y, w, _ = D.pop()
            R = scene.yawR(w)
            self.base = np.array([x, y, w])
            self.board = scene.obj("stack_base_0").p @ R.T + [x, y, TABLE]
            self.pegs = [np.array([x, y]) + R[:2, 0] * p for p in PEG_X]
            self.row = R[:2, 0]
            n = {k: sum(d[4] == k for d in D) for k in KIND}
            order = sorted(KIND, key=lambda k: -n[k])
            self.peg = {k: i for i, k in enumerate(order)}
            self.total = n
            self.log(event="base", at=self.base, score=s, count=n)
        out = []
        for s, x, y, w, n in D:
            h = things.rests(n)[0][1]
            t = np.array([x, y, TABLE + h])
            q = scene.yawR(self.base[2]).T[:2, :2] @ (t[:2] - self.base[:2])
            if self.looks > 1 and abs(q[0]) < .135 and abs(q[1]) < .045:
                continue                                        # on the board
            out.append(dict(name=n, yaw=w, t=t, score=s, P=scene.obj(n).p @ scene.yawR(w).T + t))
        if self.looks > 1:                                      # what lies about is missing on its peg
            tot = (4, 3, 2, 1)
            for k, i in self.peg.items():
                self.on[i] = tot[i] - sum(f["name"] == k for f in out)
        self.log(event="see", things=[[f["name"], f["t"][0], f["t"][1], f["yaw"], f["score"]] for f in out], on=self.on)
        return out

    @staticmethod
    def split(m, n):
        """A patch of one colour may hold several pieces."""
        v, u = np.nonzero(m)
        c = np.r_[kin.unproject(np.array([u.mean(), v.mean()]), TABLE + .008)[:2], TABLE + things.rests(n)[0][1]]
        w = scene.draw(scene.obj(n), np.eye(3), c, flat=True)
        k = max(1, int(round(m.sum() / max(1, w[2].sum()))))
        if k == 1:
            return [m]
        p = np.c_[u, v].astype(np.float32)
        _, l, _ = cv2.kmeans(p, k, None, (3, 50, .1), 5, cv2.KMEANS_PP_CENTERS)
        out = []
        for i in range(k):
            q = np.zeros(m.shape, bool)
            q[v[l[:, 0] == i], u[l[:, 0] == i]] = True
            out.append(q)
        return out

    def way(self, f, near):
        n, w, i = f["name"], f["yaw"], self.peg[f["name"]]
        yaws = {"0": w + np.pi / 2 + np.arange(5) * 2 * np.pi / 5, "1": w + np.array([0, np.pi / 2]), "2": w + np.array([0, np.pi / 2]), "3": w + np.arange(12) * np.pi / 12}[n[-1]]
        zt = TABLE + .005
        G = grips(f["P"], zt, yaws=yaws, off=(0.,), centre=f["t"], reach=.012)
        side = self.base[2] + np.pi / 2
        best = None
        z = TABLE + PEG_Z[i] + .010
        for g in G:
            a = np.arctan2(g[2][1], g[2][0])
            goals = []
            for d in (0., .15, -.15):
                for s in (0, np.pi, -np.pi):
                    t = side + d - a + s
                    t = (t + 2 * np.pi) % (4 * np.pi) - 2 * np.pi
                    if abs(t) < 3.5:
                        goals.append((t, np.r_[self.pegs[i], z + things.rests(n)[0][1]], .3 * abs(d)))
            p = self.plan([g], zt, f["t"], goals, max(z + .005, OVER), tilts=(0, 12, 24), near0=near, prev=self.arm, park_cost=1., up0=OVER)
            if p and abs(p["w"] - self.wide_at.get(i, p["w"])) > .01:
                p["cost"] += .4          # would lie across those already there: the hand cannot line them up then
            if p and (best is None or p["cost"] < best["cost"]):
                best = p
        return best

    # ---------- straight piles ----------
    def press(self, arm, p, M, og, i):
        """Squeeze the pile whose middle is at fingertip place p; the hand is open above it."""
        self.line(arm, p, M, og, .010)
        self.hold(arm, 0., 5)
        s = .001 * np.array([-M[1, 1], M[0, 1], 0]) / np.hypot(*M[:2, 1])          # the squeeze lines them up one way only: all against one side of the peg, then back to its middle
        self.line(arm, p + 1.5 * s, M, 0., .001)
        self.hold(arm, 0., 2)
        back = np.clip(.75 - SHIFT[i] * 1000 * float(s[:2] @ self.row) * 1000, .1, 1.4)
        self.line(arm, p + (1.5 - back) * s, M, 0., .001)
        self.hold(arm, 0., 2)
        self.hold(arm, og, 4)

    def again(self, piles, arm, M0, spare):
        og, n = grip(.042), 0
        far = max(PEG_Z) + .02
        for i in piles:
            a, M1, low, d = self.last_at[i]
            for M in ([M1] if a == arm else []) + [M0]:
                p = np.r_[self.pegs[i] + self.off[arm] + (d if a == arm else 0.), low]
                q, ok = solve(arm, [p + [0, 0, far], p + [0, 0, FLOOR + .004]], [M, M])
                if np.all(ok):
                    break
            else:
                continue
            if self.t + len(self.queue) + 34 + (0 if self.arm == arm else 30) + spare > self.LIMIT:
                break
            if self.arm != arm:
                self.joints(arm, q[0], og, .08)
                self.arm, self.out = arm, self.out | {arm}
            else:
                self.line(arm, p + [0, 0, far], M, og, .016)
            self.press(arm, p + [0, 0, FLOOR + .004], M, og, i)
            self.line(arm, p + [0, 0, far], M, og, .016)
            n += 1
        self.log(event="again", arm=arm, piles=n)

    # ---------- one piece ----------
    def tip(self, arm):
        """Fingertip position from the measured joints."""
        return kin.fk(arm, np.asarray(self.obs["state"][f"{arm}_arm_joint_state"], float))[0]

    def put(self, g, f):
        i = self.peg[f["name"]]
        arm, M1 = g["arm"], g["M1"]
        low = g["p1"][2] - (PEG_Z[i] + .010)                 # fingertip height for a piece whose bottom is on the table
        P = lambda bottom, d=(0., 0.): np.r_[g["p1"][:2] + self.off[arm] + d, low + bottom]
        self.log(event="move", arm=arm, name=f["name"], peg=i, level=self.on[i], src=g["p0"], to=g["p1"], width=g["w"], turn=g["turn"], cost=g["cost"])
        old = "left" if arm == "right" else "right"

        def carry():
            self.take(g)
            a, b = self.last()[0][arm], g["qm"]
            if abs(g["turn"]) > 1. or np.abs(b - a)[:5].max() > 1.:
                self.joints(arm, b, 0., .08)
            else:
                self.line(arm, np.r_[g["p1"][:2], g["up"]], M1, 0., .018)
            self.line(arm, P(PEG_Z[i] + .004), M1, 0., .006)
            self.hold(arm, 0., 3)
        if old in self.out:
            from ..base import together

            def late():
                self.hold(arm, self.last()[1][arm], self.WAIT)
                carry()
            together(self, lambda: self.home(old), old, late, arm)
        else:
            carry()
        self.arm, self.out = arm, {arm}
        yield
        rest = self.tip(arm) - kin.fk(arm, self.last()[0][arm])[0]      # how far the arm hangs away from its orders when free
        press = PEG_Z[i] - .006
        ring = [(0., 0.)] + [(r * np.cos(a), r * np.sin(a)) for r, n in ((.0013, 6), (.0026, 10), (.0039, 14)) for a in np.arange(n) * 2 * np.pi / n]
        on, k, tries = False, 0, 0
        d = np.zeros(2)
        self.line(arm, P(press), M1, 0., .0025)
        self.hold(arm, 0., 2)
        while True:
            yield
            lag = self.tip(arm) - kin.fk(arm, self.last()[0][arm])[0] - rest
            tries += 1
            if lag[2] < .0022:
                on = True
                break
            if k >= len(ring) - 1 or self.t > self.LIMIT - 90:
                break
            for _ in range(2):
                k = min(k + 1, len(ring) - 1)
                d = np.array(ring[k])
                self.line(arm, P(press + .0015, d), M1, 0., .002)
            self.hold(arm, 0., 1)
        self.log(event="feel", on=on, lag=lag, rest=rest, at=d, tries=tries)
        end = max(FLOOR + THICK * self.on[i] + .002, PEG_Z[i] - .013)
        if on:
            self.line(arm, P(end, d), M1, 0., .004)
            self.hold(arm, 0., 1)
            self.on[i] += 1
            self.wide_at = {i: g["w"], **self.wide_at}
            self.last_at = {**self.last_at, i: (arm, M1, low, d)}
        og = grip(g["w"] / 2 + self.OUT)
        self.hold(arm, og, self.HOLD[4] + 1)
        if on and self.on[i] == self.total[f["name"]] > 1 and self.t < self.LIMIT - 110:          # the last one here: press the whole pile together once, so that all lie exactly above each other
            og = grip(.042)          # the pieces below may lie crosswise; the hand opens across the row, there is room
            self.hold(arm, og, 3)
            self.press(arm, P(FLOOR + .004, d), M1, og, i)
        self.line(arm, P(PEG_Z[i] + .035, d), M1, og, .014)
