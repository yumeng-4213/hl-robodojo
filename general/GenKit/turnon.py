"""Rings that go over standing posts of the same colour and are then turned down, like a nut on a bolt.

Which things belong together, which of the two has a hole and how large they are is taken from the pictures: simple solids are fitted to the outlines in the head
picture and in close-ups. The two arms work at the same time, each on the posts of its side; a ring out of reach is first laid in the middle by the other hand."""
import itertools
import re

import cv2
import numpy as np

from . import kin, slots
from .base import ARMS, TABLE, UP, Base, grasp_R, grip, solve

TIGHT = re.compile(r"\b(?:tighten|fasten|thread)(?:s|es|ing)?\b|(?:^|\band |\bthen |, )\s*screw\b", re.I)          # the verb, not the thing
OTHER = {"left": "right", "right": "left"}
SPOTS = [(0., -.10), (0., -.17), (0., -.05), (0., -.24), (-.06, -.10), (.06, -.10)]
TURN = np.deg2rad(300)             # so far one grip turns; then the hand goes back and takes hold again


def column(x, y, w, r, lo, hi, n):
    a = w + np.arange(n) * 2 * np.pi / n
    c = np.stack([x + r * np.cos(a), y + r * np.sin(a)], 1)
    return np.concatenate([np.c_[c, np.full(n, TABLE + z)] for z in (lo, hi)])


def ring(p):                       # x, y, yaw, corner radius, height
    return [column(*p[:4], 0., p[4], 6)]


def post(p):                       # x, y, yaw, corner radius of the foot, its height, radius of the shaft, whole height
    return [column(*p[:4], 0., p[4], 6), column(p[0], p[1], 0., p[5], 0., p[6], 20)]


def drawn(parts, cam, shape):
    m = np.zeros(shape, np.uint8)
    for V in parts:
        cv2.fillConvexPoly(m, (cv2.convexHull(np.float32(cam.project(V))) * 16).round().astype(np.int32), 1, shift=4)
    return m > 0


def overlap(solid, p, views):
    q = []
    for m, see, cam in views:
        o = drawn(solid(p), cam, m.shape) & see
        q.append((o & m).sum() / max((o | m).sum(), 1))
    return float(np.mean(q)), q


def fitted(solid, p, views, step, least, end=.0001):
    """Coordinate search for the best overlap."""
    p, step = np.array(p, float), np.array(step, float)
    val = overlap(solid, p, views)[0]
    while step[0] > end:
        old = val
        for i, s in itertools.product(range(len(p)), (1, -1)):
            if step[i]:
                q = p.copy()
                q[i] += s * step[i]
                if (q[3:] > least).all() and (len(q) < 7 or (q[5] < q[3] and q[4] < q[6])):
                    v = overlap(solid, q, views)[0]
                    if v > val:
                        p, val = q, v
        if val <= old:
            step = step / 2
    return p, overlap(solid, p, views)


def full(m):
    out = np.zeros(m.shape, np.uint8)
    cv2.drawContours(out, cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, 1, -1)
    return out > 0


class Solo(Base):
    """One arm with its own queue; its programme is a generator that queues motions and yields when it wants a new picture."""

    def __init__(self, boss, arm):
        super().__init__(None)
        self.boss, self.arm, self.zone, self.prog = boss, arm, 0. * 1, None
        self.zone, self.holding, self.old = None, False, []
        self.log = lambda **k: boss.log(arm=k.pop("arm", arm), **k)

    @property
    def now(self):
        return self.last()[0][self.arm]

    def leave(self):
        """On its way out of its place: that stays closed to the other hand until the moves planned so far are done."""
        if self.zone is not None:
            self.old.append((self.zone, self.boss.t + len(self.queue) + 10))
        self.zone = None

    def zones(self):
        return [z for z, t in self.old if self.boss.t < t] + ([] if self.zone is None else [self.zone])


class Turner:
    """What the pictures show as rings and posts of the same colours, for sentences about fastening."""

    def tightens(self, a, text):
        return a.do == "place" and a.on is not None and TIGHT.search(text) is not None

    def ring_pairs(self, T):
        """Things of the same colour, two and two; the one that shows more of something else in its middle comes first."""
        lab = cv2.cvtColor(self.first, cv2.COLOR_RGB2LAB).astype(np.float32)
        S = []
        for t in T:
            if t.mask is None or not 60 < t.mask.sum() < 3000:
                continue
            m = cv2.morphologyEx(t.mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5))) > 0
            f = full(m)
            core = cv2.erode(f.astype(np.uint8), np.ones((3, 3))) > 0
            c = np.median(lab[core], 0)
            far = core & (np.linalg.norm((lab - c) * [.6, 1, 1], axis=2) > 28)
            n, l, st, mid = cv2.connectedComponentsWithStats(far.astype(np.uint8), connectivity=8)
            y, x = np.nonzero(f)
            hole = max([st[i, 4] for i in range(1, n) if np.hypot(mid[i][0] - x.mean(), mid[i][1] - y.mean()) < .28 * np.sqrt(f.sum())], default=0) / f.sum()
            S.append((t, c, hole, f))
        self.log(event="coloured", things=[(s[0].xy, s[1], s[2], int(s[3].sum())) for s in S])
        out, left = [], list(range(len(S)))
        P = sorted((float(np.linalg.norm((S[i][1] - S[j][1]) * [.4, 1, 1])), i, j) for i in left for j in left if i < j)
        for d, i, j in P:
            if i in left and j in left and d < 45:
                left = [k for k in left if k not in (i, j)]
                a, b = (S[i], S[j]) if S[i][2] > S[j][2] else (S[j], S[i])
                out.append((a, b))
        return out

    def do_tighten(self, text):
        self.quick = False
        T = yield from self.scene()
        P = self.ring_pairs(T)
        if not P:
            return False
        rgb, see = self.first, self.see
        self.rings, self.posts, self.shown, self.fine = {}, {}, {}, {}
        def fit(s, solid):
            more, step = ([.020, .015], [.002, .003]) if solid is ring else ([.020, .012, .009, .045], [.002, .003, .002, .004])
            zone = cv2.dilate(s[3].astype(np.uint8), np.ones((13, 13))) > 0
            m = slots.stands_out(rgb, zone & see, s[3])
            m = full(m if m is not None else s[3])
            y, x = np.nonzero(m)
            foot = kin.unproject(np.array([x.mean(), y.mean()]), TABLE + more[-1] / 2)[:2]
            view = m, see, kin.HEAD
            p, q = max((fitted(solid, [*foot, w, *more], [view], [.004, .004, .25, *step], .004) for w in (0., .5)), key=lambda k: k[1][0])
            odd = max(0, p[4] - 1.1 * p[3]) if solid is ring else max(0, .3 * p[3] - p[5]) + max(0, 1.6 * p[3] - p[6])      # a ring is flat, a post is slender
            return q[0] - 20 * odd, p, view

        for i, (a, b) in enumerate(P):
            ways = [(fit(a, ring), fit(b, post)), (fit(b, ring), fit(a, post))]
            r, s = max(ways, key=lambda w: w[0][0] + w[1][0])
            self.rings[i], self.shown[i, ring], self.posts[i], self.shown[i, post] = r[1], r[2], s[1], s[2]
            self.fine[i] = min(r[0], s[0]) > .7                 # partly hidden ones still count; the close-ups measure again
            self.log(event="solids", pair=i, ring=r[1], post=s[1], fits=[(w[0][0], w[1][0]) for w in ways])
        good = [i for i in self.rings if self.rings[i][3] < .04 and self.posts[i][6] > 1.3 * self.rings[i][4] and self.fine[i]]
        if not good:
            return False
        todo = {a: [i for i in good if (self.posts[i][0] < 0) == (a == "left")] for a in ARMS}
        self.passing, self.laid, self.kept = {}, {}, {}
        self.work, self.undone = {}, {a: list(todo[a]) for a in ARMS}
        for a in ARMS:
            far = [i for i in todo[a] if not self.ring_near(a, i)]
            self.passing[OTHER[a]] = far
            todo[a].sort(key=lambda i: (i in far, abs(self.rings[i][0])))
        self.log(event="jobs", todo=todo, passing=self.passing)
        W = self.solo = {a: Solo(self, a) for a in ARMS}
        q, g = self.last()
        for a, w in W.items():
            w.q, w.g = {k: v.copy() for k, v in q.items()}, dict(g)
            w.prog = self.fastening(w, a, todo[a])
        while any(w.prog is not None or w.queue for w in W.values()):
            for w in W.values():
                if not w.queue and w.prog is not None:
                    w.obs, w.t = self.obs, self.t
                    try:
                        next(w.prog)
                    except StopIteration:
                        w.prog = None
            for _ in range(5):
                for w in W.values():
                    if w.queue:
                        w.q, w.g = w.queue.pop(0)
                self.queue.append(({a: W[a].q[a].copy() for a in ARMS}, {a: W[a].g[a] for a in ARMS}))
            yield
        return True

    # ---------- helpers ----------
    def ring_near(self, arm, i):
        p = self.rings[i]
        return self.ring_grasp(arm, i) is not None and (p[0] < .14 if arm == "left" else p[0] > -.14)

    def claim(self, w, x):
        """Wait until the other hand is well away from x."""
        o, side = self.solo[OTHER[w.arm]], -1 if w.arm == "left" else 1
        clear = lambda: all((x - z) * side > .19 for z in o.zones())
        if not clear():
            g = w.last()[1][w.arm] if w.holding else 1.
            w.joints(w.arm, UP[w.arm], g, .06 if w.holding else .09)
            w.leave()
            w.log(event="wait", x=x, other=o.zones())
            while not clear():
                w.hold(w.arm, g, 5)
                yield
        w.leave()
        w.zone = x

    def ring_grasp(self, arm, i):
        """Across two flats, away from the neighbours: (cost, hand directions, joints)."""
        p = self.rings[i]
        near_ = [q[:2] for d in (self.rings, self.posts) for k, q in d.items() if not (d is self.rings and k == i)]
        best = None
        for k, d, tilt in itertools.product(range(6), (0, 12, -12), (0, 15, -15)):
            if best is not None and (d or tilt) and best[0] < 5:
                continue
            a = p[2] + np.pi / 6 + k * np.pi / 3 + np.deg2rad(d)
            o = np.array([np.cos(a), np.sin(a)])
            near = min([np.linalg.norm(p[:2] + s * (p[3] + .016) * o - q) for q in near_ for s in (-1, 1)] + [.08])
            M = grasp_R([*o, 0], [-np.sign(tilt) * o[1], np.sign(tilt) * o[0], 0], np.deg2rad(abs(tilt))) if tilt else grasp_R([*o, 0])
            q, ok = solve(arm, [[*p[:2], TABLE + .003], [*p[:2], TABLE + .075]], [M, M])
            if ok.all():
                c = 30 * (.08 - near) + abs(q[0][5]) * .3 + 5 * (d != 0) + 5 * (tilt != 0)
                if best is None or c < best[0]:
                    best = c, M, q
        return best

    def close_fit(self, w, i, solid):
        """The measures again with a close-up."""
        store = self.rings if solid is ring else self.posts
        p = store[i]
        rgb = np.asarray(w.obs["vision"][f"cam_{w.arm}_wrist"]["color"])[..., :3].astype(np.uint8)
        cam = kin.wrist(w.arm, np.asarray(w.obs["state"][f"{w.arm}_arm_joint_state"], float))
        from .mind import FINGERS
        see = ~(cv2.dilate((FINGERS[..., ARMS.index(w.arm)] > 0).astype(np.uint8), np.ones((9, 9))) > 0)
        about = drawn(solid(p), cam, see.shape)
        zone = cv2.dilate(about.astype(np.uint8), np.ones((71, 71))) > 0
        got = None
        if about.sum() > 300:
            m = slots.stands_out(rgb, zone & see)
            if m is not None:
                m = full(m)
                views = [(m, see, cam)] + ([self.shown[i, solid]] if (i, solid) in self.shown else [])
                c = np.argwhere(m).mean(0) - np.argwhere(about).mean(0)
                z = p[4 if solid is ring else 6] / 2
                sh = cam.unproject(cam.project(np.array([*p[:2], TABLE + z])) + c[::-1], TABLE + z)[:2] - p[:2]
                got = max((fitted(solid, [*(p[:2] + sh), p[2] + d, *p[3:]], views, [.002, .002, .08, *([.0015] * (len(p) - 3))], .004, .00005) for d in (-.3, 0., .3)), key=lambda k: k[1][0])
        w.log(event="close_fit", what=solid.__name__, pair=i, old=p, new=got and got[0], fit=got and got[1][1])
        if got and got[1][1][0] > .8 and np.hypot(*(got[0] - p)[:2]) < .025:
            store[i] = got[0]
            return True
        return False

    def way_to(self, w, p, M, g):
        q, ok = solve(w.arm, [p], [M], [w.now] + [np.array(s, float) for s in ((0, 1.6, 1.2, -1., 0, 0), (0, 1.2, 1.2, .5, 0, 0))])
        if not ok[0]:
            w.log(event="unreachable", p=p)
            return False
        w.joints(w.arm, q[0], g, .10)
        return True

    # ---------- the work of one arm ----------
    def fastening(self, w, arm, todo):
        w.joints(arm, UP[arm], 1.)
        for i in self.passing[arm]:
            yield from self.lay_mid(w, arm, i)
        o, side = OTHER[arm], -1 if arm == "left" else 1
        while self.undone[arm]:
            tries = 0
            ready = lambda: [i for i in self.undone[arm] if i not in self.passing[o] or i in self.laid]
            while not ready() and tries < 200:
                if tries == 0:
                    w.joints(arm, UP[arm], 1.)
                    w.leave()
                w.hold(arm, 1., 5)
                tries += 1
                yield
            # a post at which this hand does not keep the other one from its next rings comes first, and before it a ring far from where the other hand works
            shut = lambda i: any((self.posts[i][0] - self.rings[d][0]) * side < .195 for d in self.undone[o][self.work.get(o) is None:] if d in self.rings)
            busy = [self.posts[d][0] for d in [*self.undone[o], self.work.get(o)] if d in self.posts]
            late = lambda i: i in self.rings and any((self.rings[i][0] - x) * side < .195 for x in busy)
            i = min(ready() or self.undone[arm], key=lambda i: (shut(i), late(i), todo.index(i)))
            yield from self.turn_down(w, arm, i)
            if i in self.undone[arm]:
                self.undone[arm].remove(i)
            self.work[arm] = None
        w.joints(arm, UP[arm], 1.)
        w.leave()
        w.home(arm)

    def take_ring(self, w, arm, i):
        """Leaves the hand with it 7 cm above the table."""
        yield from self.claim(w, self.rings[i][0])
        best = self.ring_grasp(arm, i)
        if best is None:
            w.log(event="no_grasp", pair=i)
            return False
        op = grip(min(self.rings[i][3] + .007, .043))
        self.way_to(w, np.array([*self.rings[i][:2], TABLE + .080]), best[1], op)
        w.hold(arm, op, 3)
        yield
        self.close_fit(w, i, ring)
        best = self.ring_grasp(arm, i) or best
        p, M = self.rings[i], best[1]
        z = TABLE + max(.25 * p[4], .003)
        w.line(arm, np.array([*p[:2], TABLE + .035]), M, op, .012)
        w.line(arm, np.array([*p[:2], z]), M, op, .008)
        w.hold(arm, op, 1)
        for f in np.linspace(op, 0, 6)[1:]:
            w.hold(arm, float(f), 1)
        w.hold(arm, 0., 4)
        w.line(arm, np.array([*p[:2], TABLE + .07]), M, 0., .012)
        w.holding = True
        return True

    def lay_mid(self, w, arm, i):
        if not (yield from self.take_ring(w, arm, i)):
            self.laid[i] = True
            return
        yield from self.claim(w, 0.)
        others = [q[:2] for d in (self.rings, self.posts) for k, q in d.items() if not (d is self.rings and k == i)] + list(self.kept.values())
        s = np.array(max(SPOTS, key=lambda s: min(.085, min(np.linalg.norm(np.array(s) - q) for q in others)) - .0001 * SPOTS.index(s)))
        self.kept[i] = s
        W = np.deg2rad(np.arange(0, 360, 30))
        Ms = [grasp_R([np.cos(a), np.sin(a), 0]) for a in W]
        q, ok = solve(arm, [[*s, TABLE + .05]] * 12, Ms)
        if not ok.any():
            w.log(event="no_spot")
            self.laid[i] = True
            return
        k = min(np.flatnonzero(ok), key=lambda k: np.abs(q[k] - w.now).max())
        p, free = self.rings[i], grip(min(self.rings[i][3] + .004, .043))
        w.joints(arm, q[k], 0., .08)
        w.line(arm, np.array([*s, TABLE + max(.25 * p[4], .003) + .001]), Ms[k], 0., .008)
        w.hold(arm, 0., 2)
        w.hold(arm, free, 5)
        w.holding = False
        w.line(arm, np.array([*s, TABLE + .08]), Ms[k], free, .014)
        w.joints(arm, UP[arm], 1.)
        self.rings[i] = np.r_[s, W[k] + np.pi / 6, p[3:]]
        self.shown.pop((i, ring), None)
        w.hold(arm, 1., 1)
        yield
        w.zone = None
        self.laid[i] = True
        w.log(event="laid_mid", pair=i, at=s)

    def turn_down(self, w, arm, i):
        yield from self.claim(w, self.posts[i][0])
        b, n = self.posts[i], self.rings[i]
        # the hand starts with its last joint near one end, so that it can turn a long way in one go
        W = np.deg2rad(np.arange(0, 360, 5))
        Ms = np.array([grasp_R([np.cos(a), np.sin(a), 0]) for a in W])
        top = TABLE + b[6] + n[4]
        q, ok = solve(arm, [[*b[:2], top + .02]] * len(W), Ms, [np.array([0, 1.6, 1.2, -1., 0, 0])])
        if not ok.any():
            w.log(event="no_way", pair=i)
            return
        k = min(np.flatnonzero(ok), key=lambda k: abs(q[k][5] + 2.62))
        M0, q0 = Ms[k], q[k]
        mid = min(np.flatnonzero(ok), key=lambda k: abs(q[k][5] + 1.0))
        self.way_to(w, np.array([*b[:2], top + .055]), Ms[mid], grip(.04))
        w.hold(arm, grip(.04), 3)
        yield
        self.close_fit(w, i, post)
        if not (yield from self.take_ring(w, arm, i)):
            return
        yield from self.claim(w, self.posts[i][0])
        b, n = self.posts[i], self.rings[i]
        h, c = n[4], b[:2]
        z = TABLE + b[6] + max(.25 * h, .003)                    # the fingertips when it stands on the end of the post
        free = grip(min(n[3] + .003, .043))
        drop = .17 * 2 * b[5] * TURN / (2 * np.pi)                # coarse threads go down about a sixth of their width each turn
        cycles = int(np.clip(np.ceil(.9 * h / drop), 4, 6)) - (self.t > 1300)
        q, ok = solve(arm, [[*c, z + .03]], [M0], [q0])
        self.undone[arm].remove(i)
        self.work[arm] = i
        w.log(event="start", pair=i, post=b, ring=n, z=z, drop=drop, cycles=cycles, q6=q[0][5], ok=bool(ok[0]))
        w.line(arm, kin.fk(arm, w.now)[0] + [0, 0, .06], kin.fk(arm, w.now)[1], 0., .016)
        w.joints(arm, q[0], 0., .10)
        w.hold(arm, 0., 3)
        yield
        lag = np.asarray(w.obs["state"][f"{arm}_arm_joint_state"], float)
        e = kin.fk(arm, lag)[0] - np.array([*c, z + .03])
        c = c - np.clip(e[:2], -.003, .003)
        w.log(event="lag", e=e)
        w.line(arm, np.array([*c, z + .003]), M0, 0., .008)
        w.line(arm, np.array([*c, z - .0005]), M0, 0., .001)
        z -= .0005
        for k in range(cycles):
            self.spin(w, arm, c, z, z - drop, M0, TURN, 0., .16)
            z -= drop
            M1 = kin.rot(2, -TURN) @ M0
            w.hold(arm, 0., 1)
            w.hold(arm, free, 4)
            w.holding = False
            if k == cycles - 1:
                w.line(arm, np.array([*c, z + .05]), M1, free, .012)
                break
            self.spin(w, arm, c, z, z, M1, -TURN, free, .24)
            for f in np.linspace(free, 0, 5)[1:]:
                w.hold(arm, float(f), 1)
            w.hold(arm, 0., 3)
        yield
        self.rings.pop(i)
        w.log(event="turned_down", pair=i)

    def spin(self, w, arm, c, z0, z1, M, turn, g, v):
        """Turn the upright hand about its own axis (positive: clockwise from above)."""
        q = w.now
        n = int(np.ceil(abs(turn) / v))
        for i in range(1, n + 1):
            q, ep, er = kin.ik(arm, np.array([*c, z0 + (z1 - z0) * i / n]), kin.rot(2, -turn * i / n) @ M, q)
            if ep > .003 or er > .05:
                w.log(event="spin_miss", e=[ep, er])
            w.queue.append(({**w.last()[0], arm: q}, {**w.last()[1], arm: g}))
