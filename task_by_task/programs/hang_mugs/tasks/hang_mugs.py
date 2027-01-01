"""hang_mugs: each mug is pinched at the rim opposite its handle, turned so that the handle points up and slid over a hook of the rack."""
import itertools

import cv2
import numpy as np

from .. import kin, shape
from ..base import ARMS, HOME, TABLE, UP, ASIDE, Base, expm, grasp_R, grip, together
from ..plan import choose

# geometry of the ten mug models: hole centre in the handle plane (x, z), wall middle opposite the handle, rim height, how deep the fingers go
HOLE = np.array([(55, 16), (47.5, 0), (33, 0), (39, 9), (29, 0), (34, 0), (34, 12), (25, 0), (37.5, 5), (26, 6)]) / 1000
# a cup held at its rim hangs a little lower than planned: where the handle then is, in the axes of the cup (measured in practice runs)
SAG = np.array([(-2, -4.5), (-3, -6.5), (0, 0), (0, 10), (0, 0), (0, 0), (0, 0), (-1, -.5), (-.5, -6), (0, 0)]) / 1000
WALL = np.array([-70.5, -61.3, -47.5, -48.3, -44, -39, -50, -56, -54.0, -40]) / 1000
RIM = np.array([37, 34, 34, 34, 38, 34, 33, 34, 34, 38]) / 1000
ROUND = np.array([55.1, 46.3, 34, 41.3, 29.9, 31, 36, 33.4, 41, 27.8]) / 1000  # radius of the wall's middle
DEEP = np.array([16, 17, 16, 16, 16, 7.5, 12, 16, 17, 16]) / 1000
ALONG = np.deg2rad([0, -11, 0, 10, 0, 0, 0, 0, 14, 0])       # the wall's own slope: the fingers follow it
HUG = {2: .0365, 4: .0325, 5: .0365, 6: .0365, 9: .0313}                          # narrow mugs with a difficult rim are held round the body: half width
# measured on 220 mugs: how the mug turns in the fingers when a hand closes that leans 0, 10, 20, 40 deg to the side: about the vertical (away from the lean) and about the closing direction
TURN = {0: ([0, .5, 1, 8], [0, 0, 0, 0]), 1: ([0, 5, 9, 10], [0, 0, 1, 7]), 3: ([0, 3.5, 7, 13], [0, 0, 4, 7]), 7: ([0, 8.5, 9, 3.5], [0, 0, 0, 16.5]), 8: ([0, 2, 4.5, 8], [0, 0, 2, 5])}
TIGHT = (1, 3)                                                # little room in the handle
LOW = {2: -.016, 4: -.014, 5: -.014, 6: -.010, 9: -.014}                          # height of the fingertips then: the pads lie round the centre of mass
IN = {(6, "top"): .004, (6, "low"): .010, (6, "front"): .012, (0, "front"): .010, (9, "front"): .014, (1, "low"): .008, (1, "front"): .006}   # these hang nearer to the pole
REST = np.array([.0373, .0343, .0343, .0343, .038, .0343, .0343, .0343, .0343, .038]) + TABLE
RACK_Z = .9395
# hooks: support point, direction (outward), in the rack frame
HOOKS = {"low_left": ((-.055, 0, -.010), np.pi), "low_right": ((.058, 0, -.010), 0.), "front": ((0, -.057, .076), -np.pi / 2),
         "top_left": ((-.050, 0, .156), np.pi), "top_right": ((.050, 0, .152), 0.)}
OPEN = .016



KINDS = {"yellow": (5, 7), "orange": (7, 5), "purple": (6,), "black": (2,), "white": (0, 1, 3, 4, 8), "brown": (9,)}


def classes(rgb):
    p = np.maximum(cv2.GaussianBlur(rgb, (3, 3), 0).astype(float), 1)
    r, g, b = p[..., 0], p[..., 1], p[..., 2]
    top, low = p.max(2), p.min(2)
    sat = 1 - low / top
    ground = cv2.medianBlur(top.astype(np.uint8), 61).astype(float)
    return {"yellow": (((b < .18 * r) & (g > .70 * r)) | ((g > .98 * r) & (b < .55 * g))) & (top > 50), "orange": (b < .15 * r) & (g > .45 * r) & (g < .70 * r) & (top > 45),
            "purple": (b > 1.05 * g) & (b > .6 * r) & (top > 60) & (sat > .12), "black": (top < 50) & (top - low < 15),
            "white": (g > .88 * r) & (b > .33 * r) & (b < 1.1 * g) & (top > 70), "brown": (g > np.where(top < .62 * ground, .55, .615) * r) & (g < .78 * r) & (b > .22 * r) & (b < .55 * r) & (top < 125),
            "red": (r > 2.2 * g) & (r > 2.2 * b) & (r > 165)}


ALSO = {"yellow": ("orange",), "orange": ("yellow",), "purple": ("white", "black"), "black": ("white",), "white": ("red",), "brown": ("black",)}


def edges(rgb, u, v, r=44, up=3, blur=.6):
    """Slopes of the log picture round (u, v), enlarged."""
    a = np.log(np.maximum(cv2.GaussianBlur(rgb, (0, 0), blur).astype(np.float32), 6))
    u0, v0 = max(int(u) - r, 0), max(int(v) - r, 0)
    c = cv2.resize(a[v0:v0 + 2 * r, u0:u0 + 2 * r], None, fx=up, fy=up, interpolation=cv2.INTER_LINEAR)
    gx, gy = (np.stack([cv2.Sobel(c[..., k], cv2.CV_32F, *d, ksize=3, scale=1 / 8) for k in range(3)], -1) for d in ((1, 0), (0, 1)))
    return gx, gy, u0, v0, up


def edge_score(i, x, y, w, E, cam=shape.Head):
    """How well the outline of the mug, with the hole of its handle, lies on edges of the picture."""
    gx, gy, u0, v0, up = E
    V, F = shape.shape(f"mug{i}")
    f = shape.draw(V @ kin.rot(2, w).T + [x, y, REST[i]], F, cam, u0, v0, gx.shape[:2], up) > 0
    s = n = 0
    for c in cv2.findContours(f.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)[0]:
        c = c[:, 0]
        if len(c) <= 12:
            continue
        t = np.roll(c, -3, 0) - np.roll(c, 3, 0)
        t = t / np.maximum(np.linalg.norm(t, axis=1), .1)[:, None]
        nx, ny = -t[:, 1], t[:, 0]
        G = []
        for d in (-6, -4.5, -3, -1.5, -.7, 0, .7, 1.5, 3, 4.5, 6):
            p = (c[:, 1] + d * ny).round().astype(int).clip(0, gx.shape[0] - 1), (c[:, 0] + d * nx).round().astype(int).clip(0, gx.shape[1] - 1)
            G.append(np.abs(gx[p] * nx[:, None] + gy[p] * ny[:, None]).max(1))
        G = np.array(G)
        g = G[4:7].max(0)
        s += (.5 * g / np.maximum(G.max(0), .04) + .5 * np.minimum(g / .12, 1)).sum()
        n += len(c)
    return s / max(n, 1)


def sharpen(k, see, t, rgb):
    """Search the heading (and the model, if it does not fit well) again with the edges of the picture."""
    u, v = shape.Head.project(np.array([[*t[1:3], .8]]))[0]
    E = edges(rgb, u, v)
    turn = lambda w: np.array([np.cos(w), np.sin(w)])

    def search(i, step):
        ax = WALL[i] + ROUND[i]
        ax0 = WALL[t[4]] + ROUND[t[4]]
        c = np.array(t[1:3]) + ax0 * turn(t[3])                          # axis of the cup
        R = []
        for w in t[3] + np.deg2rad(np.arange(0, 360, step)):
            R.append(shape.fit(k, see, f"mug{i}", *(c - ax * turn(w)), REST[i], [w], up=2, step=.002, dstep=0, end=.001))
        top = max(r[0] for r in R)
        out, seen = None, []
        for q in R:
            if q[0] < top - .03:
                continue
            f = lambda c, w: edge_score(i, *(c - ax * turn(w)), w, E)
            c1 = np.array(q[1:3]) + ax * turn(q[3])
            b, st, dw = (f(c1, q[3]), c1, q[3]), .002, .05
            while st > .0004:
                m = max(((f(b[1] + [x, y], b[2] + d), b[1] + [x, y], b[2] + d) for x, y, d in ((st, 0, 0), (-st, 0, 0), (0, st, 0), (0, -st, 0), (0, 0, dw), (0, 0, -dw))), key=lambda z: z[0])
                if m[0] > b[0] + 1e-4:
                    b = m
                else:
                    st, dw = st / 2, dw / 2
            s = b[0] + q[0] * (1.5 if i == 9 else .5)                    # the brown one has faint edges
            seen.append((s, b[2]))
            if out is None or s > out[0]:
                out = s, b[0], q[0], *(b[1] - ax * turn(b[2])), b[2], i
        other = [s for s, w in seen if np.cos(w - out[5]) < .985]
        return *out, out[0] - max(other, default=0.)                       # last: how much better than any other heading
    best = search(t[4], 7.5)
    if best[1] < .78 and t[4] in KINDS["white"]:
        best = max([best] + [search(i, 15) for i in KINDS["white"] if i != t[4]])
    return float(best[2]), *(float(z) for z in best[3:6]), best[6], float(best[7])


def close_up(rgb, cam, mug):
    """Heading of a mug seen from above with the wrist camera: (score, x, y, yaw, margin to any other heading)."""
    _, x, y, w0, i = mug[:5]
    turn = lambda w: np.array([np.cos(w), np.sin(w)])
    ax = WALL[i] + ROUND[i]
    c = np.array([x, y]) + ax * turn(w0)
    u, v = cam.project(np.array([[*c, .80]]))[0]
    E = edges(rgb, u, v, 190, 1, 1.)
    f = lambda c, w: edge_score(i, *(c - ax * turn(w)), w, E, cam)
    seen = []
    for w in np.deg2rad(np.arange(0, 360, 6)):
        seen.append(max((f(c + [a, b], w), *(c + [a, b]), w) for a in (-.004, 0, .004) for b in (-.004, 0, .004)))
    done = []
    N = len(seen)
    tops = [s for k, s in enumerate(seen) if s[0] >= max(seen[k - 1][0], seen[(k + 1) % N][0])]                 # one start per hill, the head camera's heading always
    k0 = int(round(np.rad2deg(w0) / 6)) % N
    for s in sorted(seen, reverse=True)[:8] + sorted(tops, reverse=True)[:8] + [seen[k0], seen[(k0 + 1) % N], seen[k0 - 1]]:
        b, st, dw = (s[0], np.array(s[1:3]), s[3]), .002, .05
        while st > .0004:
            m = max(((f(b[1] + [p, q], b[2] + d), b[1] + [p, q], b[2] + d) for p, q, d in ((st, 0, 0), (-st, 0, 0), (0, st, 0), (0, -st, 0), (0, 0, dw), (0, 0, -dw))), key=lambda z: z[0])
            if m[0] > b[0] + 1e-4:
                b = m
            else:
                st, dw = st / 2, dw / 2
        done.append(b)
    b = max(done, key=lambda z: z[0])
    other = [s[0] for s in done if np.cos(s[2] - b[2]) < .95] + [s[0] for s in seen if np.cos(s[3] - b[2]) < .8]
    return float(b[0]), *(float(z) for z in b[1] - ax * turn(b[2])), float(b[2]), float(b[0] - max(other, default=0.))


def see(rgb):
    """(rack (q, x, y, yaw), mugs [(q, x, y, yaw, kind)])."""
    a = rgb.astype(float)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    fg, vis = shape.foreground(rgb, aside=True)
    fg |= ~vis
    fg[400:] = False
    table = cv2.fillConvexPoly(np.zeros(fg.shape, np.uint8), shape.Head.project(np.array([[-.66, -.38, TABLE], [.66, -.38, TABLE], [.66, .2, TABLE], [-.66, .2, TABLE]])).astype(np.int32), 1) > 0
    table[390:] = False
    wood = fg & (g > .66 * r) & (g < .93 * r) & (b < .82 * g) & (b > .4 * g) & (r > 120)
    best = None
    join = cv2.morphologyEx(wood.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((25, 9))) > 0
    for m, u, v, n in shape.blobs(join, 1200):
        m = cv2.morphologyEx((m & wood).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3))) > 0
        yy, xx = np.nonzero(m)
        if yy.max() - yy.min() < 90:
            continue
        low = yy > yy.max() - 25
        x, y = kin.unproject(np.array([xx[low].mean(), yy.max() - 12.]), TABLE + .01)[:2]
        t = shape.fit(m, np.ones_like(m), "cup_holder", x, y, RACK_Z, np.deg2rad(np.arange(-40, 41, 10)), up=2, step=.006)
        if best is None or t[0] > best[0]:
            best = t
    if best is None:
        return None, []
    V, F = shape.shape("cup_holder")
    rack = cv2.dilate(shape.draw(V @ kin.rot(2, best[3]).T + [*best[1:3], RACK_Z], F, shape.Head), np.ones((5, 5))) > 0
    out, poor, C = [], [], classes(rgb)
    taken = np.zeros_like(rack)
    ell = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))
    for name, kinds in KINDS.items():
        own = C[name] & table & ~rack & ~taken
        if name in ("yellow", "orange"):
            own |= C["orange"] & cv2.dilate(own.astype(np.uint8), ell(5)).astype(bool) & table & ~rack & ~taken
        if name == "black":
            own |= C["white"] & cv2.dilate(own.astype(np.uint8), ell(5)).astype(bool) & table & ~rack & ~taken
        core = cv2.morphologyEx(cv2.morphologyEx(own.astype(np.uint8), cv2.MORPH_CLOSE, ell(5 if name in ("brown", "white") else 13)), cv2.MORPH_OPEN, ell(9 if name != "brown" else 13)) > 0
        for m, u, v, n in shape.blobs(core, 250):
            if len(out) >= 6:
                break
            full = own.copy()
            for k in ALSO[name]:
                full |= C[k] & table & ~rack & ~taken
            near = cv2.dilate(m.astype(np.uint8), ell(27)) > 0
            if name == "brown":                                            # its handle is only darker than the table around it
                ring = near & table & ~rack & ~(cv2.dilate(m.astype(np.uint8), ell(5)) > 0)
                full |= table & ~rack & ~taken & (a.max(2) < np.where((g > .55 * r) & (b < .6 * r), .68, .50) * np.median(a.max(2)[ring]))
            full = cv2.morphologyEx((full & near).astype(np.uint8), cv2.MORPH_CLOSE, ell(3 if name != "black" else 5))
            hull = cv2.convexHull(np.stack(np.nonzero(m)[::-1], 1).astype(np.int32))
            full = cv2.fillConvexPoly(full, hull, 1)
            k = [q for q in shape.blobs(full, 250) if (q[0] & m).any()][0][0]
            yy, xx = np.nonzero(k)
            mid = np.array([(xx.min() + xx.max()) / 2, (yy.min() + yy.max()) / 2])
            tries = []
            for i in kinds:
                V, F = shape.shape(f"mug{i}")
                for w in np.deg2rad(np.arange(0, 360, 15)):              # lay the outline of each heading over the middle of the seen one
                    c = kin.unproject(mid, .80)[:2]
                    for _ in range(2):
                        P = shape.Head.project(V @ kin.rot(2, w).T + [*c, REST[i]])
                        c = c + kin.unproject(mid, .80)[:2] - kin.unproject((P.min(0) + P.max(0)) / 2, .80)[:2]
                    tries.append(shape.fit(k, ~rack, f"mug{i}", *c, REST[i], [w], up=1, end=1.) + (i,))
            tries.sort(reverse=True)
            some, seen = [], {}
            for t in tries:                                              # a few headings of the likely models
                if seen.get(t[4], 0) < (3 if len(kinds) > 1 else 6):
                    seen[t[4]] = seen.get(t[4], 0) + 1
                    some.append(shape.fit(k, ~rack, f"mug{t[4]}", *t[1:3], REST[t[4]], [t[3]], up=1, step=.004, dstep=.12, end=.001) + (t[4],))
            top = None
            for t in sorted(some, reverse=True)[:4]:
                w = shape.fit(k, ~rack, f"mug{t[4]}", *t[1:3], REST[t[4]], [t[3]], up=3, step=.002, dstep=.05, end=.0002) + (t[4],)
                top = max(top or w, w)
            if top[0] > .45:
                top = sharpen(k, ~rack, top, rgb)
            if top[0] > .66:
                out.append(top)
                V, F = shape.shape(f"mug{top[4]}")
                taken |= cv2.dilate(shape.draw(V @ kin.rot(2, top[3]).T + [*top[1:3], REST[top[4]]], F, shape.Head), np.ones((3, 3))) > 0
            elif top[0] > .45:
                poor.append(top)
    out.sort(reverse=True)
    for t in sorted(poor, reverse=True):                                   # one is missing: rather a doubtful one, to be looked at again
        if len(out) < 3 and min([1.] + [np.hypot(t[1] - o[1], t[2] - o[2]) for o in out]) > .06:
            out.append((*t[:5], 0.))
    spare = [(*t[:5], 0.) for t in sorted(out[3:] + poor, reverse=True) if min([1.] + [np.hypot(t[1] - o[1], t[2] - o[2]) for o in out[:3]]) > .06]
    return best, out[:3] + (spare if len(out) >= 3 else [])


SLOPE = np.tan(np.deg2rad(22))
HALF_W = np.array([58, 51, 38, 44, 32, 38, 40, 36, 47, 30]) / 1000


class Policy(Base):
    looked = False
    mugs = None
    eye = None

    def decide(self, obs):
        if not self.looked:
            self.looked = True
            self.aside()
            self.hold("left", 1., 6)                       # the picture lags a little: no shadows of the hands should be left in it
            return
        if self.mugs is None:
            self.snap(obs, "see")
            rack, self.mugs = see(np.asarray(obs["vision"]["cam_head"]["color"]).astype(np.uint8))
            self.log(event="see", rack=rack, mugs=self.mugs)
            if rack is None:
                self.done = True
                self.home(*ARMS)
                return
            self.rack = rack
            self.mugs, self.spare = self.mugs[:3], self.mugs[3:]
            sure = [0. if m[4] == 9 and m[0] < .77 and m[5] < .6 else m[5] for m in self.mugs]      # the brown one can melt into the table
            self.doubt = [n for n in np.argsort(sure).tolist() if sure[n] < .045][:2]          # there is time for two
        elif self.eye:
            self.settle(obs)
        while self.doubt:
            if self.peek(self.doubt.pop(0)):
                return
        self.go([m[:5] for m in self.mugs])

    def peek(self, n):
        """The handle is hidden from the head camera: look at this mug from above with a wrist camera."""
        m = self.mugs[n]
        c = np.array([m[1] + (WALL[m[4]] + ROUND[m[4]]) * np.cos(m[3]), m[2] + (WALL[m[4]] + ROUND[m[4]]) * np.sin(m[3]), .80])
        around = np.array([c + [.075 * np.cos(t), .075 * np.sin(t), 0] for t in np.linspace(0, 2 * np.pi, 9)[:-1]])
        C = []
        for arm in ARMS:
            for f, t, up, sx, sy in itertools.product(np.linspace(0, 2 * np.pi, 17)[:-1], np.deg2rad([15, 25, 35, 45]), (.24, .20, .28), (0, -.03, .03), (0, -.03, .03)):
                e = np.array([np.cos(f), np.sin(f), 0])
                a, b = np.sin(t) * e - [0, 0, np.cos(t)], np.cos(t) * e + [0, 0, np.sin(t)]
                M = np.stack([a, np.cross(b, a), b], 1)
                cam = shape.Wrist.at(np.zeros(3), M)
                p = c + [sx, sy, up] - cam.p
                if p[2] < TABLE + .13:
                    continue
                uv = shape.Wrist.at(p, M).project(around)
                out = max((20 - uv).max(), (uv - [620, 330]).max(), 0)
                if out > 40:
                    continue
                C.append((.3 * ((c[0] < 0) != (arm == "left")) + 5 * np.hypot(sx, sy) + .01 * out + 2 * abs(up - .24) + .2 * (np.sin(f) < -.5), arm, [(p, M)], None))
        r = choose(C, self.last()[0], 3.4, wide=True) if C else None
        self.log(event="peek", mug=n, arm=r and r[1], cost=r and r[0])
        if r is None:
            return False
        self.eye = r[1], n
        self.swing(r[1], r[2][0], 1.)
        self.hold(r[1], 1., 3)
        return True

    def settle(self, obs):
        arm, n = self.eye
        self.eye = None
        self.snap(obs, f"mug{n}_{arm}")
        cam = shape.Wrist(arm, np.asarray(obs["state"][f"{arm}_arm_joint_state"], float))
        s, x, y, w, more = close_up(np.asarray(obs["vision"][f"cam_{arm}_wrist"]["color"]).astype(np.uint8), cam, self.mugs[n])
        m = self.mugs[n]
        self.log(event="settle", mug=n, old=m[1:4], new=[x, y, w], score=s, margin=more)
        if s < .5 and self.spare:                          # there is no mug at all
            self.mugs[n] = self.spare.pop(0)
        elif more > .035:
            self.mugs[n] = (m[0], x, y, w, m[4], 1.)
        self.swing(arm, ASIDE[arm], 1.)

    def go(self, mugs):
        self.done = True
        self.gaps = {}
        self.arm = None
        start = self.last()[0]
        ways = {}
        for n, m in enumerate(mugs):
            for h in HOOKS:
                rest = [k for k in mugs if k is not m]
                c = self.plan(m, h, start, rest) or self.plan(m, h, start, rest, (30, -30, 60, -60, 90, -90) if m[4] not in HUG else (40, -40))
                if c:
                    ways[n, h] = c
        best = None
        for hooks in itertools.permutations(HOOKS, len(mugs)):
            got = [(n, h) for n, h in enumerate(hooks) if (n, h) in ways]
            cost = 10 * (len(mugs) - len(got)) + sum(ways[k][0] for k in got)
            sides = [h.split("_")[-1] for h in hooks]
            cost += .5 * ("front" in hooks)
            line = sorted(got, key=lambda k: list(HOOKS).index(k[1]))
            for a, b in itertools.combinations(line, 2):                    # a cup on its way must miss those still standing and those already hanging
                cost += min(3., 100 * max(0, .020 - self.clear_of(ways[a], mugs[a[0]], mugs[b[0]]))) + min(3., 80 * max(0, .035 - self.clear_of(ways[b], mugs[b[0]], mugs[a[0]], a[1])))
            if best is None or cost < best[0]:
                best = cost, got
        order = list(HOOKS)
        jobs = sorted(best[1], key=lambda k: order.index(k[1]))
        gaps = [[round(float(self.clear_of(ways[a], mugs[a[0]], mugs[b[0]])), 3), round(float(self.clear_of(ways[b], mugs[b[0]], mugs[a[0]], a[1])), 3)] for a, b in itertools.combinations(jobs, 2)]
        self.log(event="plan", gaps=gaps, cost=best[0], hooks=[h for _, h in jobs], arms=[ways[k][1] for k in jobs], kinds=[mugs[n][4] for n, _ in jobs])
        for k in jobs:
            self.run(ways[k], k)
        for a in ARMS:
            if np.abs(self.last()[0][a]).max() > .02:
                self.swing(a, HOME, 1.)
        self.home("left")

    def clear_of(self, way, mug, other, hung=None):
        """Smallest gap between the carried cup and another one that stands on the table or hangs at a hook."""
        _, arm, q, (P, i) = way
        key = (id(way), id(other), hung)
        if key in self.gaps:
            return self.gaps[key]
        r = P[1][1].T @ (np.array([mug[1], mug[2], REST[i]]) - P[1][0])
        J = [q[a] + s * (q[b] - q[a]) for a, b in ((2, 3), (3, 4), (4, 5)) for s in np.linspace(0, 1, 12)]
        F = [kin.fk(arm, j) for j in J]
        C = np.array([p + M @ r for p, M in F])
        size = HALF_W[i] + HALF_W[other[4]]
        if hung:
            s, az = HOOKS[hung]
            a = az + self.rack[3]
            o = np.array([self.rack[1] + .07 * np.cos(a), self.rack[2] + .07 * np.sin(a), RACK_Z + s[2] - .035])
            g = np.linalg.norm(C - o, axis=1)[:-8].min() - size
        else:
            low = np.maximum(0, C[:, 2] - .045 - (TABLE + .095))
            g = np.hypot(np.hypot(*(C[:, :2] - other[1:3]).T), 2 * low).min() - size
            for back, fat in ((.07, .05), (.11, .08), (.15, .085), (.19, .085)):    # the body of the hand itself
                H = np.array([p - back * M[:, 0] for p, M in F])
                side = np.maximum(0, np.hypot(*(H[:, :2] - other[1:3]).T) - HALF_W[other[4]])
                g = min(g, np.hypot(side, np.maximum(0, H[:, 2] - REST[other[4]] - RIM[other[4]])).min() - fat)
        self.gaps[key] = g
        return g

    def plan(self, mug, hook, start, others, turn=(0,)):
        _, x, y, w, i = mug
        s, az = HOOKS[hook]
        Rr = kin.rot(2, self.rack[3])
        base = np.array([self.rack[1], self.rack[2], RACK_Z])
        h = Rr @ np.array([np.cos(az), np.sin(az), 0])
        z = s[2]
        wide = HALF_W[i]
        point = lambda r: base + h * r + [0, 0, z + (r - .055) * SLOPE]        # on the middle line of the hook
        R0, p0 = kin.rot(2, w), np.array([x, y, REST[i]])
        hug = i in HUG
        g0 = np.array([WALL[i] + ROUND[i], 0, LOW[i]]) if hug else np.array([WALL[i], 0, RIM[i] - DEEP[i]])
        hole = np.array([HOLE[i, 0] + SAG[i, 0], 0, HOLE[i, 1] + SAG[i, 1]])
        ups = [np.pi / 2] if hook != "front" else [0, np.pi]                   # where the handle points, before it is turned up
        seat = .062 if wide < .042 else .070
        seat -= IN.get((i, hook.split("_")[0]), 0.)
        C = []
        for tu, sg, t, up, th, al, out, sl in itertools.product(turn, (1, -1), (0, 20, -20, 40, -40) if hug or not any(turn) else (0, 10, -10, 20, -20, 30, -30), ups, (60, 48, 75), (1, .4, -.2) if ALONG[i] else (1,), (.07,) if hook != "front" else (.13, .07), (22, 0) if i in TIGHT else (0,)):
            if hug:
                G = grasp_R([0, sg, 0], [1. if t >= 0 else -1., 0, 0], np.deg2rad(abs(t)))
                Gh = G
            else:
                G = kin.rot(1, -al * ALONG[i]) @ grasp_R([sg, 0, 0], [0, 1. if t >= 0 else -1., 0], np.deg2rad(abs(t)))
                Gh = kin.rot(1, -ALONG[i]) @ grasp_R([sg, 0, 0], [0, 1. if t >= 0 else -1., 0], np.deg2rad(abs(t)))                 # once closed, the fingers lie flat on the wall: the mug has turned that much
                if i in TURN:
                    yaw_, roll_ = (np.deg2rad(np.interp(abs(G[1, 0]), [0, .17, .34, .64], v)) * np.sign(G[1, 0]) for v in TURN[i])
                    Gh = expm(np.array([-roll_, 0, yaw_])) @ Gh
            if tu:                                                       # another place along the round rim
                Q = kin.rot(2, np.deg2rad(tu))
                G, Gh = Q @ G, Q @ Gh
                g = g0 if hug else np.array([WALL[i] + ROUND[i], 0, g0[2]]) - Q[:, 0] * ROUND[i]
            else:
                g = g0
            M0 = R0 @ G
            f = np.deg2rad(th)
            R1 = Rr @ kin.rot(2, up) @ kin.rot(1, -f)
            if sl:                                                       # square to the hook, which slopes up outwards
                R1 = expm(np.deg2rad(sl) * np.cross(h, [0, 0, 1.])) @ R1
            M1 = R1 @ Gh
            at = lambda c: c + R1 @ (g - hole)                                 # fingertip place for a place of the hole's middle
            tip = p0 + R0 @ g
            inn, low = at(point(seat)), at(point(seat) - [0, 0, .007])
            pre = at(point(.125))
            via = pre + ([0, -.11, 0] if hook != "front" else h * out)          # come from the front, clear of the other hooks
            path = [(tip - M0[:, 0] * .06, M0), (tip, M0), (tip + [0, 0, .12], M0), (via, M1), (pre, M1), (inn, M1), (low, M1), (low - M1[:, 0] * .07, M1)]
            if min(q[2] for q, _ in path) < TABLE + .01:
                continue
            for arm in ARMS:
                cross = hook != "front" and (h[0] < 0) != (arm == "left")
                over = 3 * max(0., -M1[2, 0] - .6) if hug else 0.              # a finger coming down on the side of the handle would meet the hook
                if hook.startswith("top"):
                    over += 1.5 * max(0., M1[2, 0] + .4) * (hug and HUG[i] > .035)       # a wide level hand meets the tip of the front hook
                    over += 8 * max(0., .05 - (low - base) @ h)                         # and one close to the pole as well
                over += 1.5 * (hook == "front" and i == 9)
                over += (2.5 if i == 1 else .6) * max(0., M1[2, 0] + .35) * (not hug)          # with a level hand a heavy mug turns down in the fingers
                cost = over + .3 * (i in TIGHT and not sl) + .25 * (out < .1 and hook == "front") + .35 * cross + (3. * (tu != 0 and not hug) + .06 * abs(t) * (tu != 0 and not hug) + (.003 if hug else .015) * abs(tu)) + .15 * (1 - al) + .003 * abs(t) + (.07 * max(0, abs(t) - 20) if not hug else 0) + .01 * abs(th - 60) + .4 * (hook.startswith("top")) + (6 * max(0, wide - .040) * 10 if hook.startswith("top") else 0) + .3 * ((x > 0) == (arm == "left")) * min(1, abs(x) / .1)
                C.append((cost, arm, path, (path, i)))
        return choose(C, start, 2.8, key=5)

    def run(self, c, k):
        cost, arm, q, (P, i) = c
        self.log(event="run", arm=arm, hook=k[1], kind=i, at=P[1][0], hand=P[1][1][:, 0], to=P[5][0], hand1=P[5][1][:, 0], cost=cost)
        go = lambda: self.carry(arm, q, P, i)
        if self.arm and self.arm != arm:
            old = self.arm

            def late():
                self.hold(arm, self.last()[1][arm], 14)
                go()
            together(self, lambda: self.swing(old, HOME, 1.), old, late, arm)
        else:
            go()
        self.arm = arm

    def room(self, arm, qs, held=False):
        """Smallest distance of the hand and forearm from the rack along a joint path."""
        low = 1.
        pts = [(0, 0, 0), (.04, 0, 0), (.08, .08, 0), (.08, -.08, 0), (.08, 0, .05), (.13, .04, 0), (.13, -.04, 0), (.2, 0, 0), (.27, 0, 0)]
        if held:
            pts += [(-.03, .03, 0), (-.03, -.03, 0), (-.03, 0, .03), (-.03, 0, -.03)]
        for a, b in zip(qs[:-1], qs[1:]):
            for s in np.linspace(0, 1, 16):
                p, M = kin.fk(arm, a + s * (b - a))
                for k, w, h in pts:
                    d = p - k * M[:, 0] + w * M[:, 1] + h * M[:, 2] - [*self.rack[1:3], 1.12]
                    low = min(low, np.hypot(max(np.hypot(*d[:2]) - .105, 0), max(d[2], 0)))
        return low

    def swing(self, arm, q1, g, v=.09, held=False):
        """Joint move that keeps clear of the rack, by way of the raised hand if necessary."""
        q0 = self.last()[0][arm]
        ways = [[q0, q1]]
        if held:
            for back in (.5, 1.):                                   # draw the arm in while it turns
                m = (q0 + q1) / 2
                m[1:3] += back * (UP[arm][1:3] - m[1:3])
                ways.append([q0, m, q1])
        else:
            ways += [[q0, UP[arm], q1], [q0, q0 * [1, 0, 0, 0, 0, 0] + UP[arm] * [0, 1, 1, 1, 1, 1], UP[arm], q1],
                     [q0, UP[arm] * [0, 1, 1, 1, 1, 1] + np.r_[q1[0], np.zeros(5)], q1]]
        room = [min(self.room(arm, w, held), .03) - .003 * len(w) for w in ways]
        w = ways[int(np.argmax(room))]
        self.log(event="swing", room=room)
        for q in w[1:]:
            self.joints(arm, q, g, v)

    def carry(self, arm, q, P, kind):
        op, let = (grip(HUG[kind] + .0055), grip(HUG[kind] + .005)) if kind in HUG else (grip(OPEN), grip(.012))
        self.swing(arm, q[2], op)                                    # first high above the table, clear of the other mugs
        self.line(arm, *P[0], op, .016)
        self.line(arm, *P[1], op, .012)
        self.hold(arm, op, 2)
        for f in np.linspace(op, 0, 6)[1:]:
            self.hold(arm, float(f), 1)
        self.hold(arm, 0., 4)
        self.line(arm, *P[2], 0., .010)
        self.swing(arm, q[3], 0., .035 if kind in HUG else .06, held=True)
        self.line(arm, *P[4], 0., .010)
        self.hold(arm, 0., 3)
        self.line(arm, *P[5], 0., .006)
        self.hold(arm, 0., 2)
        self.line(arm, *P[6], 0., .004)
        self.hold(arm, 0., 2)
        for f in np.linspace(0, let, 5)[1:]:
            self.hold(arm, float(f), 1)
        self.hold(arm, let, 3)
        self.line(arm, *P[7], let, .010)
        n, miss = len(self.queue), self.miss
        self.line(arm, P[7][0] - P[7][1][:, 0] * .06, P[7][1], let, .016)
        if self.miss > miss:
            del self.queue[n:]
            self.miss = miss
            self.hold(arm, let, 5 if kind in HUG else 2)             # the arm trails behind its commands: be out of the mug before it swings away
