"""fasten_screws: put each nut on the bolt of its colour and turn it down the thread. The arms work independently, each on the bolts of its side;
a nut that lies out of reach is first laid in the middle by the other hand. Both nut and bolt are measured with the wrist camera."""
import itertools

import cv2
import numpy as np

from .. import kin, shape
from ..base import ARMS, TABLE, UP, Base, grasp_R, grip, solve
from ..plan import chains

NUT_Z = TABLE + .0086              # centre of a nut lying on the table
BOLT_Z = TABLE + .0263             # centre of a bolt
TOP = BOLT_Z + .0263 + .0086       # centre of a nut that just touches the end of the bolt
TIPS = -.0045                      # fingertips relative to the nut's centre
PITCH = .003
OPEN, FREE = .027, .0235           # half opening for the first grasp and between turns
TURN = np.deg2rad(300)             # one grip turns the nut this far; then the hand goes back and takes the next flats
CYCLES = 6
SPOTS = [(0., -.10), (0., -.17), (0., -.05), (0., -.24), (-.06, -.10), (.06, -.10)]


def colours(rgb):
    p = cv2.GaussianBlur(rgb, (3, 3), 0).astype(float)
    r, g, b = p[..., 0], p[..., 1], p[..., 2]
    top, low = p.max(2), p.min(2)
    return {"yellow": (g > .75 * r) & (b < .62 * r) & (r > 90), "red": (r > 2.6 * g) & (r > 2.6 * b) & (r > 95) | (r > 200) & (g < .5 * r) & (np.abs(g - b) < 25), "blue": (b > 1.6 * r) & (b > 70),
            "white": (low > .85 * top) & (top > 125), "purple": (b > .9 * r) & (g < .93 * r) & (g < .93 * b) & (b < 1.4 * r) & (top > 100)}


def fits(rgb, m, name, x, y, z, cam=shape.Head, up=4):
    s = 6 if name == "nut" else 6
    yaws = np.deg2rad(np.arange(0, 60, 15))
    return shape.fit(m, np.ones_like(m), name, x, y, z, yaws, cam=cam, up=up, step=.004, dstep=np.deg2rad(8), keep=2, end=.0001)


def see(rgb):
    """[(colour, nut (x, y, yaw), bolt (x, y, yaw))] and the scores."""
    zone = cv2.fillConvexPoly(np.zeros(rgb.shape[:2], np.uint8), shape.Head.project(np.array([[-.56, -.34, TABLE], [.56, -.34, TABLE], [.56, .05, TABLE], [-.56, .05, TABLE]])).astype(np.int32), 1) > 0
    out, q = [], {}
    for name, m in colours(rgb).items():
        m = cv2.morphologyEx((m & zone).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3))) > 0
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3))) > 0
        N, B = [], []
        for k, u, v, n in shape.blobs(m, 90)[:4]:
            a = shape.Head.unproject(np.array([u, v]), NUT_Z)
            b = shape.Head.unproject(np.array([u, v]), BOLT_Z)
            N.append((*fits(rgb, k, "nut", *a[:2], NUT_Z, up=3), n))
            B.append((*fits(rgb, k, "bolt", *b[:2], BOLT_Z, up=3), n))
        best = None
        for i in range(len(N)):
            for j in range(len(B)):
                if i != j and (best is None or N[i][0] + B[j][0] > best[0]):
                    best = N[i][0] + B[j][0], N[i], B[j]
        if best and best[0] > 1.3:
            out.append((best[0], name, best[1][1:4], best[2][1:4]))
        q[name] = best and [best[1][0], best[2][0]]
    out.sort(reverse=True)
    return [o[1:] for o in out[:3]], q


class Solo(Base):
    """One arm with its own queue; its programme is a generator that queues motions and yields when it wants a new picture."""

    def __init__(self, boss, arm):
        super().__init__(None)
        self.boss, self.arm, self.zone, self.prog = boss, arm, 0. if False else None, None
        self.holding, self.old = False, []
        self.log = lambda **k: boss.log(arm=k.pop("arm", arm), **k)

    @property
    def now(self):
        return self.last()[0][self.arm]

    def leave(self):
        """The hand is on its way out of its zone: it stays closed until the moves planned so far are done."""
        if self.zone is not None:
            self.old.append((self.zone, self.boss.t + len(self.queue) + 10))
        self.zone = None

    def zones(self):
        return [z for z, t in self.old if self.boss.t < t] + ([] if self.zone is None else [self.zone])


class Policy(Base):
    solo = None

    def act(self, obs, n):
        if self.q is None:
            s = obs["state"]
            self.q = {a: np.asarray(s[f"{a}_arm_joint_state"], float).copy() for a in ARMS}
            self.g = {"left": 1., "right": 1.}
        if self.solo is None:
            return super().act(obs, n)
        out = [{} for _ in range(n)]
        for a, w in self.solo.items():
            for i in range(n):
                if not w.queue and w.prog is not None and i == 0:
                    try:
                        w.obs = obs
                        next(w.prog)
                    except StopIteration:
                        w.prog = None
                if w.queue:
                    w.q, w.g = w.queue.pop(0)
                    self.t_end = self.t + i
                out[i][f"{a}_arm_joint_state"], out[i][f"{a}_ee_joint_state"] = w.q[a].copy(), np.array([w.g[a]])
            w.t = self.t
        if self.t % 25 == 0:
            s = obs["state"]
            self.log(event="follow", **{a: np.r_[self.solo[a].q[a] - np.asarray(s[f"{a}_arm_joint_state"], float)] for a in ARMS})
        self.t += n
        self.done = all(w.prog is None and not w.queue for w in self.solo.values())
        return out

    def decide(self, obs):
        if not self.queue and self.t < 5:
            self.aside()
            return
        self.snap(obs, "see")
        jobs, q = see(np.asarray(obs["vision"]["cam_head"]["color"]).astype(np.uint8))
        self.log(event="see", jobs=[(j[0], *np.round(np.r_[j[1], j[2]], 4).tolist()) for j in jobs], q=str(q))
        self.objects = {}
        for c, n, b in jobs:
            self.objects[c, "nut"], self.objects[c, "bolt"] = np.array(n[:2]), np.array(b[:2])
        self.yaw = {**{(c, "nut"): n[2] for c, n, b in jobs}, **{(c, "bolt"): b[2] for c, n, b in jobs}}
        todo = {a: [c for c, n, b in jobs if (b[0] < 0) == (a == "left")] for a in ARMS}
        self.work = {}
        self.passing, self.moved, self.kept, self.rest = {}, {}, {}, {a: list(todo[a]) for a in ARMS}
        for a in ARMS:
            other = "right" if a == "left" else "left"
            far = [c for c in todo[a] if not self.reach_nut(a, (c, "nut"))]
            self.passing[other] = far
            todo[a].sort(key=lambda c: (c in far, abs(self.objects[c, "nut"][0])))
        self.log(event="jobs", todo=str(todo), passing=str(self.passing))
        self.solo = {}
        for a in ARMS:
            self.solo[a] = Solo(self, a)
            self.solo[a].q, self.solo[a].g = {k: v.copy() for k, v in self.q.items()}, dict(self.g)
        for a in ARMS:
            self.solo[a].prog = self.programme(self.solo[a], a, todo[a])

    # ---------- helpers ----------
    def reach_nut(self, arm, key):
        p = self.objects[key]
        return self.pick_yaw(arm, key) is not None and (p[0] < .14 if arm == "left" else p[0] > -.14)

    def claim(self, w, x):
        """Wait until the other hand is well away from x. Yields while waiting."""
        o = self.solo["right" if w.arm == "left" else "left"]
        side = -1 if w.arm == "left" else 1
        clear = lambda: all((x - z) * side > .19 for z in o.zones())
        if not clear():
            g = w.last()[1][w.arm] if w.holding else 1.                 # a nut in the hand stays there
            w.joints(w.arm, UP[w.arm], g, .06 if w.holding else .09)
            w.leave()
            w.log(event="wait", x=x, other=o.zones())
            while not clear():
                w.hold(w.arm, g, 5)
                yield
        w.leave()
        w.zone = x

    def pick_yaw(self, arm, key, last=None):
        """Direction of the opening for taking a nut: across two flats, away from the neighbours."""
        p, w = self.objects[key], self.yaw[key]
        best = None
        for i, d, tilt in itertools.product(range(6), (0, 12, -12), (0, 15, -15)):
            if best is not None and (d or tilt) and best[0] < 5:
                continue
            a = w + np.pi / 2 + i * np.pi / 3 + np.deg2rad(d)
            o = np.array([np.cos(a), np.sin(a)])
            near = min([np.linalg.norm(p + s * .036 * o - q) for k, q in self.objects.items() if k != key for s in (-1, 1)] + [.08])
            M = grasp_R([*o, 0], [-np.sign(tilt) * o[1], np.sign(tilt) * o[0], 0], np.deg2rad(abs(tilt))) if tilt else grasp_R([*o, 0])
            q, ok = solve(arm, [[*p, TABLE + .003], [*p, TABLE + .075]], [M, M])
            if ok.all():
                c = 30 * (.08 - near) + abs(q[0][5]) * .3 + 5 * (d != 0) + 5 * (tilt != 0)
                if best is None or c < best[0]:
                    best = c, M, q
        return best

    def measure(self, w, key, name, z):
        """Correct the place of a nut or bolt with the wrist picture."""
        rgb = np.asarray(w.obs["vision"][f"cam_{w.arm}_wrist"]["color"]).astype(np.uint8)
        cam = shape.Wrist(w.arm, np.asarray(w.obs["state"][f"{w.arm}_arm_joint_state"], float))
        p = self.objects[key]
        m = colours(rgb)[key[0]]
        near = cv2.dilate(shape.draw(shape.shape(name)[0] + [*p, z], shape.shape(name)[1], cam), np.ones((61, 61))) > 0
        m = cv2.morphologyEx(cv2.morphologyEx((m & near).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7))), cv2.MORPH_OPEN, np.ones((5, 5))) > 0
        B = shape.blobs(m, 300)
        got = None
        if B:
            k = B[0][0]
            see_ = np.ones_like(k)
            got = shape.fit(k, see_, name, *p, z, self.yaw[key] + np.deg2rad([-15, 0, 15]), cam=cam, up=1, step=.004, dstep=np.deg2rad(6), keep=2, end=.00005)
        w.log(event="measure", what=key, old=p, new=got)
        if got and got[0] > .75 and np.hypot(got[1] - p[0], got[2] - p[1]) < .015:
            self.objects[key], self.yaw[key] = np.array(got[1:3]), got[3]
            return True
        return False

    def go(self, w, p, M, g, v=.016):
        """Travel at a safe height, then down to p."""
        arm = w.arm
        q, ok = solve(arm, [p], [M], [w.now] + [np.array(s, float) for s in ((0, 1.6, 1.2, -1., 0, 0), (0, 1.2, 1.2, .5, 0, 0))])
        if not ok[0]:
            w.log(event="unreachable", p=p)
            return False
        w.joints(arm, q[0], g, .10)
        return True

    # ---------- the work of one arm ----------
    def programme(self, w, arm, todo):
        w.joints(arm, UP[arm], 1.)
        for c in self.passing[arm]:
            yield from self.hand_over(w, arm, c)
        other = "right" if arm == "left" else "left"
        side = -1 if arm == "left" else 1
        self.rest[arm] = list(todo)
        while self.rest[arm]:
            tries = 0
            ready = lambda: [c for c in self.rest[arm] if c not in self.passing[other] or c in self.moved]
            while not ready() and tries < 200:
                if tries == 0:
                    w.joints(arm, UP[arm], 1.)
                    w.leave()
                w.hold(arm, 1., 5)
                tries += 1
                yield
            # a bolt at which this hand does not keep the other one from its next nuts comes first
            shut = lambda c: any((self.objects[c, "bolt"][0] - self.objects[d, "nut"][0]) * side < .195 for d in self.rest[other][self.work.get(other) is None:] if (d, "nut") in self.objects)      # the one it takes just now is out of the way soon
            # and before it a nut that is not too close to where the other hand works or is going to work
            busy = [self.objects[d, "bolt"][0] for d in [*self.rest[other], self.work.get(other)] if (d, "bolt") in self.objects]
            late = lambda c: (c, "nut") in self.objects and any((self.objects[c, "nut"][0] - x) * side < .195 for x in busy)
            c = min(ready() or self.rest[arm], key=lambda c: (shut(c), late(c), todo.index(c)))
            yield from self.screw(w, arm, c)
            if c in self.rest[arm]:
                self.rest[arm].remove(c)
            self.work[arm] = None
        w.joints(arm, UP[arm], 1.)
        w.zone = None
        w.home(arm)
        w.zone = None

    def take(self, w, arm, key):
        """Pick up the nut. Leaves the hand 7 cm above the table."""
        yield from self.claim(w, self.objects[key][0])
        best = self.pick_yaw(arm, key)
        if best is None:
            w.log(event="no_pick", key=key)
            return
        p = self.objects[key]
        op = grip(OPEN)
        self.go(w, np.array([*p, TABLE + .072]), best[1], op)
        w.hold(arm, op, 3)
        yield
        self.measure(w, key, "nut", NUT_Z)
        best = self.pick_yaw(arm, key) or best
        p, M = self.objects[key], best[1]
        w.line(arm, np.array([*p, TABLE + .03]), M, op, .012)
        w.line(arm, np.array([*p, NUT_Z + TIPS]), M, op, .008)
        w.hold(arm, op, 1)
        for f in np.linspace(op, 0, 6)[1:]:
            w.hold(arm, float(f), 1)
        w.hold(arm, 0., 4)
        w.line(arm, np.array([*p, TABLE + .07]), M, 0., .012)
        w.holding = True

    def hand_over(self, w, arm, c):
        key = (c, "nut")
        others = [q for k, q in self.objects.items() if k != key]
        side = 1 if arm == "right" else -1
        yield from self.take(w, arm, key)
        yield from self.claim(w, 0.)
        others = [q for k, q in self.objects.items() if k != key] + list(self.kept.values())
        s = np.array(max(SPOTS, key=lambda s: min(.085, min(np.linalg.norm(np.array(s) - q) for q in others)) - .0001 * SPOTS.index(s)))
        self.kept[key] = s
        W = np.deg2rad(np.arange(0, 360, 30))
        Ms = [grasp_R([np.cos(a), np.sin(a), 0]) for a in W]
        q, ok = solve(arm, [[*s, TABLE + .05]] * 12, Ms)
        if not ok.any():
            w.log(event="no_spot")
            return
        i = min(np.flatnonzero(ok), key=lambda i: np.abs(q[i] - w.now).max())
        w.joints(arm, q[i], 0., .08)
        w.line(arm, np.array([*s, NUT_Z + TIPS + .0008]), Ms[i], 0., .008)
        w.hold(arm, 0., 2)
        w.hold(arm, grip(FREE), 5)
        w.holding = False
        w.line(arm, np.array([*s, TABLE + .08]), Ms[i], grip(FREE), .014)
        w.joints(arm, UP[arm], 1.)
        self.objects[key], self.yaw[key] = s, W[i] - np.pi / 2
        w.hold(arm, 1., 1)
        yield
        w.zone = None
        self.moved[c] = True
        w.log(event="moved", what=c, to=s)

    def screw(self, w, arm, c):
        op = grip(FREE)
        bolt = (c, "bolt")
        yield from self.claim(w, self.objects[bolt][0])
        b = self.objects[bolt]
        # the hand starts with joint 6 near its lower end, so that it can turn the nut down in one go
        W = np.deg2rad(np.arange(0, 360, 5))
        Ms = np.array([grasp_R([np.cos(a), np.sin(a), 0]) for a in W])
        q, ok = solve(arm, [[*b, TOP + .02]] * len(W), Ms, [np.array([0, 1.6, 1.2, -1., 0, 0])])
        i = min(np.flatnonzero(ok), key=lambda i: abs(q[i][5] + 2.62))
        M0, q0 = Ms[i], q[i]
        # look at the bolt from above first
        mid = min(np.flatnonzero(ok), key=lambda i: abs(q[i][5] + 1.0))
        self.go(w, np.array([*b, TOP + .055]), Ms[mid], grip(.04))
        w.hold(arm, grip(.04), 3)
        yield
        self.measure(w, bolt, "bolt", BOLT_Z)
        yield from self.take(w, arm, (c, "nut"))
        yield from self.claim(w, self.objects[bolt][0])
        b = self.objects[bolt]
        q, ok = solve(arm, [[*b, TOP + .035]], [M0], [q0])
        self.rest[arm].remove(c)
        self.work[arm] = c
        w.log(event="start", what=c, bolt=b, q6=q[0][5], ok=bool(ok[0]))
        w.line(arm, kin.fk(arm, w.now)[0] + [0, 0, .06], kin.fk(arm, w.now)[1], 0., .016)
        w.joints(arm, q[0], 0., .10)
        w.hold(arm, 0., 3)
        z = TOP + TIPS
        w.line(arm, np.array([*b, z + .003]), M0, 0., .008)
        w.line(arm, np.array([*b, z - .0005]), M0, 0., .001)
        z -= .0005
        cycles = CYCLES - (self.t + 460 > 1770)                    # one turn less when time is short
        for k in range(cycles):
            self.spin(w, arm, b, z, z - PITCH * TURN / (2 * np.pi), M0, TURN, 0., .16)
            z -= PITCH * TURN / (2 * np.pi)
            M1 = kin.rot(2, -TURN) @ M0
            w.hold(arm, 0., 1)
            w.hold(arm, op, 4)
            w.holding = False
            if k == cycles - 1:
                w.line(arm, np.array([*b, z + .05]), M1, op, .012)
                break
            self.spin(w, arm, b, z, z, M1, -TURN, op, .24)
            for f in np.linspace(op, 0, 5)[1:]:
                w.hold(arm, float(f), 1)
            w.hold(arm, 0., 3)
        yield
        self.objects.pop((c, "nut"))
        w.log(event="screwed", what=c)

    def spin(self, w, arm, b, z0, z1, M, turn, g, v):
        """Turn the vertical hand about its own axis by `turn` (positive: clockwise from above)."""
        q = w.now
        n = int(np.ceil(abs(turn) / v))
        for i in range(1, n + 1):
            q, ep, er = kin.ik(arm, np.array([*b, z0 + (z1 - z0) * i / n]), kin.rot(2, -turn * i / n) @ M, q)
            if ep > .003 or er > .05:
                w.log(event="spin_miss", e=[ep, er])
            w.queue.append(({**w.last()[0], arm: q}, {**w.last()[1], arm: g}))
