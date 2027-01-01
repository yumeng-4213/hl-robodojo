"""fill_egg_holder: eggs lie in a basket; each goes upright into a cell of the holder, then the lid is pushed over.

An egg is taken across its long axis, turned about the opening direction until the long axis stands, and let go in the cell.
"""
import itertools

import cv2
import numpy as np

from .. import kin, shape
from ..base import ARMS, HOME, LIMIT, TABLE, UP, Base, expm, grasp_R, grip, together
from ..plan import choose

EGG_Z = .8028
PITCH = np.deg2rad(8)
CELL = .0273            # cells at (+-CELL, +-CELL) from the holder centre
RIM_Z, RIM_R = .8655, .104
OPEN = .031
HOLDER_Z = .7656
# outline of a finger: distance behind the tip, then from .. to along the opening direction and along the flat side of the hand (mm)
FINGER = np.array([(0, 0, 4, -7, 6), (10, 0, 6, -10, 7), (18, 0, 9, -12, 9), (26, 1, 12, -15, 10), (34, 3, 14, -19, 12), (42, 4, 18, -22, 14), (50, 5, 22, -25, 15),
                   (58, 6, 26, -28, 21), (66, 8, 30, -30, 30), (74, 9, 38, -31, 30)]) * .001


def hand(op):
    """Points on the open hand in its own frame: fingers, then body and camera."""
    f = [[-b, s * (op + y), h] for b, y0, y1, h0, h1 in FINGER for y in (y0, (y0 + y1) / 2, y1) for h in (h0, 0, h1) for s in (1, -1)]
    b = [[-x, y, h] for x, Y, H in ((.082, .085, .024), (.09, .087, .03), (.098, .085, .03), (.106, .028, .028), (.13, .028, .028), (.16, .028, .028)) for y in np.linspace(-Y, Y, 9) for h in (-H, 0, H)]
    b += [[-x, y, h] for x in (.09, .12, .16) for y in (-.03, 0, .03) for h in (.05, .075)]
    return len(f), np.array(f + b)


HANDS = {op: hand(op) for op in (OPEN, .027, .0245)}
BASES = np.array([[-.3, -.45], [.3, -.45]])
FINGERS = hand(.0235)[0]
SHUT, WIDE = hand(.0235)[1], hand(.028)[1]


def touch(pts, p, M, cells, lean):
    """How deep the hand is in eggs that stand in these cells. Their tops lean a little to any side."""
    q = p + pts @ M.T
    d = 0.
    for c in cells:
        v = q - c - [0, 0, .033]
        R = .0215 * np.sqrt(np.clip(1 - (v[:, 2] / .029) ** 2, 0, 1)) + lean * np.clip((v[:, 2] + .01) / .03, 0, 1) * (np.abs(v[:, 2]) < .029)
        d = max(d, (R - np.hypot(v[:, 0], v[:, 1])).max())
    return d


def edges(rgb):
    a = cv2.GaussianBlur(rgb.astype(np.float32), (3, 3), 0)
    gx = np.stack([cv2.Sobel(a[..., i], cv2.CV_32F, 1, 0) for i in range(3)], -1) / 8
    gy = np.stack([cv2.Sobel(a[..., i], cv2.CV_32F, 0, 1) for i in range(3)], -1) / 8
    return gx, gy


def outline(V, F, cam, c, a, tilt=0.):
    """Outline points, outward normals and inner points of an egg lying at c with its axis along a."""
    P = V @ (kin.rot(2, a) @ kin.rot(1, np.pi / 2)).T + c
    uv = cam.project(P).astype(np.float32)
    h = cv2.convexHull(uv)[:, 0]
    d = np.roll(h, -1, 0) - h
    L = np.linalg.norm(d, axis=1)
    s = np.linspace(0, L.sum(), 41)[:-1]
    k = np.searchsorted(np.cumsum(L), s, side="right")
    f = (s - np.r_[0, np.cumsum(L)][k]) / np.maximum(L[k], 1e-6)
    p = h[k] + d[k] * f[:, None]
    n = np.stack([d[k, 1], -d[k, 0]], 1) / np.maximum(L[k], 1e-6)[:, None]
    m = h.mean(0)
    n *= np.sign(((p - m) * n).sum(1))[:, None]
    inner = np.concatenate([m + (p[::2] - m) * r for r in (.35, .6, .8)])
    return p, n, inner


class Eggs:
    """Finds eggs: smooth inside, an edge all round, and egg-coloured."""
    def __init__(self, rgb, cam, z=EGG_Z, tols=(1,)):
        self.cam, self.z, self.tols, self.tol = cam, z, tols, tols[0]       # edge tolerances in pixels, coarse to fine
        self.V, self.F = shape.shape("egg")
        gx, gy = edges(rgb)
        self.gx, self.gy = gx, gy
        g = np.sqrt((gx ** 2 + gy ** 2).max(-1))
        a = cv2.GaussianBlur(rgb.astype(np.float32), (3, 3), 0)
        r = np.maximum(a[..., 0], 1)
        gr, br = a[..., 1] / r, a[..., 2] / r
        shine = (a.min(-1) > 215)
        shine = cv2.dilate(shine.astype(np.uint8), np.ones((5, 5))) > 0
        want = np.interp(gr, [.55, .74, .82, .88, .94, 1.], [.30, .47, .59, .685, .82, .95])   # shell colours, light to dark
        self.tex = np.where(shine, 4, np.minimum(g, 25.))
        self.col = np.where(shine, 0, np.clip(np.abs(br - want) / .06, 0, 2) + 2. * (gr < .62) + 2. * (a[..., 0] < 90))

    def take(self, m, uv):
        u, v = np.clip(np.round(uv[..., 0]).astype(int), 0, 639), np.clip(np.round(uv[..., 1]).astype(int), 0, 479)
        return m[v, u]

    def score(self, p, n, inner):
        """Arrays of shape (..., K, 2)."""
        e = 0
        for off in np.unique(np.round(np.linspace(-self.tol, self.tol, 2 * min(self.tol, 4) + 1)).astype(int)):
            q = p + off * n
            gx, gy = self.take(self.gx, q), self.take(self.gy, q)
            e = np.maximum(e, np.abs(gx * n[..., :1] + gy * n[..., 1:]).max(-1) * (1 - .3 * abs(off) / self.tol * (self.tol > 1)))
        out = p + 3 * n
        away = np.clip(self.take(self.col, out) + self.take(self.tex, out) / 12, 0, 1)
        return np.minimum(e, 14).mean(-1) / 14 + .5 * away.mean(-1) - .4 - .05 * self.take(self.tex, inner).mean(-1) - .35 * self.take(self.col, inner).mean(-1)

    def one(self, x, y, a):
        return float(self.score(*outline(self.V, self.F, self.cam, [x, y, self.z], a)))

    def refine(self, b, end=.0004):
        for i, self.tol in enumerate(self.tols):
            b = self.climb((self.one(*b[1:]), *b[1:]), .003 if i == 0 else .0015, .15, end if i == len(self.tols) - 1 else .001)
        self.tol = self.tols[0]
        return b

    def climb(self, b, st, dw, end):
        while st > end:
            new = max((self.one(b[1] + i, b[2] + j, b[3] + d), b[1] + i, b[2] + j, b[3] + d) for i, j, d in
                      ((st, 0, 0), (-st, 0, 0), (0, st, 0), (0, -st, 0), (0, 0, dw), (0, 0, -dw)))
            if new[0] > b[0]:
                b = new
            else:
                st, dw = st / 2, dw / 2
        return b

    def again(self, x, y, most=6):
        """Best place and direction of the egg near (x, y), begun from all directions."""
        self.tol = self.tols[0]
        S = sorted(((self.one(x + i, y + j, a), x + i, y + j, a) for a in np.arange(0, np.pi, np.pi / 12) for i, j in ((0, 0), (.008, 0), (-.008, 0), (0, .008), (0, -.008))), reverse=True)
        some = []
        for s in S:
            if len(some) < most and not any(np.hypot(s[1] - o[1], s[2] - o[2]) < .006 and abs((s[3] - o[3] + np.pi / 2) % np.pi - np.pi / 2) < .3 for o in some):
                some.append(s)
        return max(self.refine(s) for s in some)

    def find(self, centre, rad=.078, most=4, step=.003, least=.1):
        g = np.arange(-rad, rad + 1e-6, step)
        X = np.array([[x, y] for x in g for y in g if np.hypot(x, y) <= rad]) + centre[:2]
        o = self.cam.project(np.array([*centre[:2], self.z]))
        C = self.cam.project(np.c_[X, np.full(len(X), self.z)]) - o
        S = []
        for a in np.arange(0, np.pi, np.pi / 10):
            p, n, inner = outline(self.V, self.F, self.cam, np.array([*centre[:2], self.z]), a)
            S.append(self.score(p + C[:, None], np.broadcast_to(n, (len(X),) + n.shape), inner + C[:, None]))
        S = np.array(S)
        k, best = S.argmax(0), S.max(0)
        out, free = [], np.ones(len(X), bool)
        for _ in range(3 * most):
            if len(out) >= most or not free.any():
                break
            i = np.flatnonzero(free)[best[free].argmax()]
            b = self.refine((best[i], *X[i], k[i] * np.pi / 10))
            free &= np.hypot(*(X - X[i]).T) > .012
            if b[0] < least:
                continue
            if all(np.hypot(b[1] - c[1], b[2] - c[2]) > .034 for c in out):
                out.append(b)
                free &= np.hypot(*(X - b[1:3]).T) > .034
        return out


def see(rgb):
    """(holder (q, x, y, yaw), basket (q, x, y), eggs [(score, x, y, axis direction)])."""
    a = rgb.astype(float)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    fg, vis = shape.foreground(rgb, aside=True)
    fg |= ~vis
    fg[390:] = False
    top = a.max(2)
    sat = 1 - a.min(2) / np.maximum(top, 1)
    white = fg & (sat < .14) & (top > 95)
    white[:75] = False
    B = shape.blobs(cv2.morphologyEx(white.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3))) > 0, 400)
    holder = None
    if B:
        m, u, v = B[0][:3]
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7))) > 0
        x, y = kin.unproject(np.array([u, v]), .84)[:2]
        holder = shape.fit(m, np.ones_like(m), "egg_holder", x, y - .02, HOLDER_Z, np.deg2rad([-10, 0, 10]), dstep=.05)
    cane = fg & (g > .7 * r) & (sat > .15) & (top > 110) & (r >= g)
    if B:
        cane &= ~(cv2.dilate(B[0][0].astype(np.uint8), np.ones((5, 5))) > 0)
    C = shape.blobs(cv2.morphologyEx(cane.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9))) > 0, 800)
    if not C:
        return holder, None, []
    m = cv2.morphologyEx((C[0][0] & cane).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3)))
    yy, xx = np.nonzero(m)
    full = cv2.fillConvexPoly(np.zeros(m.shape, np.uint8), cv2.convexHull(np.stack([xx, yy], 1).astype(np.int32)), 1) > 0
    x, y = kin.unproject(np.array([(xx.min() + xx.max()) / 2, (yy.min() + yy.max()) / 2]), .83)[:2]
    basket = shape.fit(full, np.ones_like(full), "basket", x, y, 0., [0.], dstep=0)
    return holder, basket[:3], Eggs(rgb, shape.Head).find(basket[1:3])


END = 700                          # steps allowed

class Policy(Base):
    looked = False
    shut = False
    lids = 0
    missed = False
    way = None
    todo = None
    hand = None

    def decide(self, obs):
        self.quick = False
        self.step(obs)
        n = len(getattr(self, "eggs", ()))
        if self.done or self.quick or not n or len(self.queue) < 6:
            return
        # a little faster than planned, so that there is time to take one egg twice
        k = min(1., max(.8, (END - 90 - self.t) / (130 * n + 65 - (25 if self.hand else 60 if self.way else 0))))
        if k > .97:
            return
        Q, new = self.queue, []
        for t in np.linspace(0, len(Q) - 1, int(np.ceil(k * len(Q)))):
            i = min(int(t), len(Q) - 2)
            f, (q0, g0), (q1, g1) = t - i, Q[i], Q[i + 1]
            new.append(({a: (1 - f) * q0[a] + f * q1[a] for a in ARMS}, {a: (1 - f) * g0[a] + f * g1[a] for a in ARMS}))
        self.log(event="faster", steps=len(Q), now=len(new))
        self.queue = new

    def step(self, obs):
        if not self.looked:
            self.looked = True
            self.aside()
            return
        if not self.shut and not hasattr(self, "eggs"):
            self.snap(obs, "see")
            h, k, E = see(np.asarray(obs["vision"]["cam_head"]["color"]).astype(np.uint8))
            self.log(event="see", holder=h, basket=k, eggs=E)
            if h is None or k is None:
                self.done = True
                self.home(*ARMS)
                return
            self.h, self.k, self.eggs, self.free = np.array(h[1:4]), np.array(k[1:3]), [e[1:4] for e in E], [0, 1, 2, 3]
            self.vain = []                                       # grips that failed: (closing hand direction, opening direction, place)
            self.freed, self.dead = 0, None
        if self.lids == 0 and self.freed < 4:                    # an arm that has not come where it was sent is stuck: raise it and start again
            for arm in ARMS:
                J = np.asarray(obs["state"][f"{arm}_arm_joint_state"], float)
                lag = float(np.abs(self.last()[0][arm] - J).max())
                if lag < .25:
                    continue
                self.freed += 1
                self.log(event="stuck", arm=arm, lag=lag, hand=bool(self.hand), way=bool(self.way))
                if lag > 6.:                                       # thrown aside by the simulator, a joint turned round: this arm never comes back
                    self.dead = arm
                    self.hand = self.way = self.touch = None
                    continue
                self.q[arm] = J.copy()
                g, up = self.last()[1][arm], UP[arm].copy()
                up[0] = J[0]
                c, self.hand, self.way, self.touch = self.way or self.hand, None, self.way, None
                self.joints(arm, up, g, .10)
                self.joints(arm, UP[arm], g, .12)
                if self.way:
                    self.place(c)
                return
        if self.touch:
            self.around(obs)
            return
        if self.hand:
            self.check(obs)
            return
        if self.way:                                            # on the way to the holder: an egg can slip out of the fingers there
            c, self.way = self.way, None
            full = self.full(c, obs)
            self.log(event="way", full=full, egg=c[3][0])
            if full < .35 and self.t + 100 * len(self.eggs) + 66 < 700:
                self.search(c)
            else:
                self.place(c, False)
            return
        if self.eggs and self.todo:
            self.closer(obs)
            return
        if self.eggs:
            c = self.pick() or self.pick(least=.05) or self.pick(least=1.) or self.pick(least=2.)
            if c:
                self.hover(c)
                return
            self.log(event="no_plan", left=len(self.eggs))
        if self.lids:                                           # is it really shut?
            open_ = self.opened(np.asarray(obs["vision"]["cam_head"]["color"]).astype(np.uint8))
            self.log(event="shut", open=open_)
            self.snap(obs, f"shut{self.lids}")
            if open_ < .4 or self.lids > 2:
                self.done = True
                self.hold("left", 1., 2)
                return
        self.lids += 1
        self.lid(self.lids > 1)
        n = len(self.queue)
        self.home(*ARMS)
        self.hurry(n)

    def opened(self, rgb):
        """Share of white where the open lid stands; once it is shut the table is seen there."""
        a = rgb.astype(float)
        q = np.array([[x, .072, HOLDER_Z + z] for x in np.linspace(-.035, .035, 15) for z in np.linspace(.085, .115, 8)])
        q[:, :2] = self.h[:2] + q[:, :2] @ kin.rot(2, self.h[2])[:2, :2].T
        uv = shape.Head.project(q).round().astype(int)
        c = a[uv[:, 1].clip(0, 479), uv[:, 0].clip(0, 639)]
        return float((c.min(1) > .8 * c.max(1)).mean())

    def cell(self, i):
        d = np.array([(-CELL, CELL), (CELL, CELL), (-CELL, -CELL), (CELL, -CELL)][i])
        return np.r_[self.h[:2] + kin.rot(2, self.h[2])[:2, :2] @ d, HOLDER_Z]

    def bump(self, p, M, others, op, slack=1.):
        """How badly the open hand would touch the basket or other eggs; None if it would be stopped."""
        n, H = HANDS[op]
        q = p + H @ M.T
        r = np.hypot(*(q[:, :2] - self.k).T)
        lim = np.interp(q[:, 2], [.775, .786, .796, .806, .816, .826, .836, .866], [.070, .080, .086, .092, .096, .1, .102, .104])
        under = q[:, 2] < RIM_Z
        wall = np.where(under & (r > lim), np.minimum(r - lim, RIM_Z - q[:, 2]), 0)
        wall, palm = wall[:n].max(), wall[n:].max()
        rim = np.where(under & (r > RIM_R), RIM_Z - q[:, 2], 0)[n:].max()
        near = np.where(under & (r > RIM_R - .012), RIM_Z - q[:, 2], 0)[n:].max()                 # measured: from here on the hand often rests on the rim
        egg = down = 0.
        for e in others:
            d = q - [e[0], e[1], EGG_Z]
            ax = np.array([np.cos(e[2]), np.sin(e[2]), 0])
            l = d @ ax
            f = ((d - l[:, None] * ax) * [1, 1, 0]) ** 2
            f = (l / .029) ** 2 + f.sum(1) / .0215 ** 2
            egg = max(egg, .0215 * (1 - np.sqrt(f + (d[:, 2] / .0215) ** 2).min()))
            down = max(down, .0215 * (1 - np.sqrt(f + (np.where(d[:, 2] > 0, d[:, 2], np.minimum(0., d[:, 2] + .03)) / .0215) ** 2).min()))      # also on the way down
        if wall > (.005 if slack <= 1 else .008 * slack) or rim > .013 * slack or egg > .008 * slack:
            return None
        # measured on 965 grips: how often the hand is stopped on its way down, and then six in ten come up empty
        odds = -3.8 + np.interp(wall, [0., .0005, .002, .0047, .008], [0., .7, 1.4, 2.8, 4.2]) + np.interp(down, [0., .0015, .005, .009], [0., .5, 2., 2.7]) + .85 * (.0024 < palm < .010)
        return 8 / (1 + np.exp(-odds)) + 260 * wall + 250 * max(0., wall - .002) + 60 * rim + 120 * egg + 120 * max(0., egg - .005) + 2. * (near > .014) + 2. * (wall > .006) + 1.5 * (egg > .009)

    def room(self, arm, qs):
        """Smallest distance of the arm from the open lid along a joint path."""
        R, low = kin.rot(2, self.h[2]), 1.
        for a, b in zip(qs[:-1], qs[1:]):
            for s in np.linspace(0, 1, 13):
                p, K, J = kin.BASE[arm].copy(), kin.rot(2, np.pi / 2), []
                for (o, F, ax), v in zip(kin._FIX, a + s * (b - a)):
                    p = p + K @ o
                    K = K @ F @ kin.rot(ax, v)
                    J.append(p)
                t = p + kin.TIP * K[:, 0]
                Q = [(t - k * K[:, 0] + w * K[:, 1] + h * K[:, 2], r) for k, w, h, r in
                     ((0, 0, 0, .01), (.04, 0, 0, .02), (.08, .07, 0, .02), (.08, -.07, 0, .02), (.08, 0, .04, .02), (.13, 0, 0, .04))]
                Q += [(J[3] + (J[4] - J[3]) * f, .035) for f in (0, .5, 1)] + [(J[2] + (J[3] - J[2]) * f, .035) for f in np.linspace(0, 1, 7)]
                d = np.array([q for q, _ in Q]) - [*self.h[:2], .7656]
                e = np.maximum(np.abs(d @ R - [0, .078, .075]) - [.052, .028, .075], 0)
                low = min(low, float((np.linalg.norm(e, axis=1) - [r for _, r in Q]).min()))
        return low

    def swing(self, arm, q1, g, v):
        """Joint move that does not brush the open lid; by way of a raised hand if necessary."""
        q0 = self.last()[0][arm]
        ways = [[q0, q1]]
        if self.lids == 0:
            for f in (.35, .5, .7):
                for lift in (.35, .7, 1.):
                    m = q0 + f * (q1 - q0)
                    m[1:3] += lift * (UP[arm][1:3] - m[1:3])
                    ways.append([q0, m, q1])
            ways.append([q0, UP[arm], q1])
            first = self.room(arm, ways[0])
            if first < .045:
                R = [min(self.room(arm, w), .06) - .006 * sum(np.abs(b - a).max() for a, b in zip(w[:-1], w[1:])) for w in ways]
                n = int(np.argmax(R))
                self.log(event="lidroom", arm=arm, direct=first, way=n, room=self.room(arm, ways[n]))
                ways = [ways[n]]
        for q in ways[0][1:]:
            self.joints(arm, q, g, v)

    def view(self, arm, q0, p, M, points):
        """Joints for the same hand attitude, moved as little as possible, from which the wrist camera sees all the points."""
        P = np.asarray(points)
        C = []
        for up, x, y in itertools.product((.095, .115, .14, .165), (0, -.025, .025, -.05, .05, -.08, .08), (0, -.025, .025, -.05, .05, -.08, .08)):
            C.append((np.hypot(x, y) + .7 * (up - .095), arm, [(p + [x, y, up], M)], None))
        best = None
        mid = P.mean(0)
        for some in (C, None):
            if some is None:                                                  # other attitudes of the hand
                some = [(.2 + np.hypot(x, y), arm, [([mid[0] + x, mid[1] + y, p[2] + .11], grasp_R([-np.sin(f), np.cos(f), 0], [np.cos(f), np.sin(f), 0], t))], None)
                        for f in np.linspace(0, 2 * np.pi, 13)[:-1] for t in np.deg2rad([0, 15, 30, 45]) for x in (0, -.05, .05) for y in (0, -.05, .05)]
            for c in choose(some, {**self.last()[0], arm: q0}, 1.5 if some is C else 2.6, many=60) or []:
                uv = shape.Wrist(arm, c[2][0]).project(P)
                out = np.maximum(np.maximum(22 - uv, uv - [617, 275]), 0).max()
                if best is None or out + 200 * c[0] < best[0]:
                    best = out + 200 * c[0], c[2][0], out
            if best and best[2] < 12:
                break
        self.log(event="view", out=best and float(best[2]))
        return best[1] if best else q0

    def hover(self, c, points=None):
        arm, (n, i, p, M) = c[1], c[3][:4]
        if points is None:
            e = self.eggs[n]
            points = [[e[0] + .032 * np.cos(t), e[1] + .032 * np.sin(t), EGG_Z] for t in np.linspace(0, 2 * np.pi, 9)[:-1]]
        q = self.view(arm, c[2][0], p, M, points)
        other = [a for a in ARMS if a != arm][0]

        def go():
            self.swing(arm, q, grip(OPEN), .16)
        if np.abs(self.last()[0][other] - HOME).max() > .05:                # the hand that has just placed an egg goes away first
            def late():
                self.hold(arm, self.last()[1][arm], 10)
                go()
            together(self, lambda: self.home(other), other, late, arm)
        else:
            go()
        self.hold(arm, grip(OPEN), 2)
        self.todo = c

    def closer(self, obs):
        """The hand is above its egg: correct the places of the eggs with the wrist camera, then take it."""
        old, self.todo = self.todo, None
        arm, (n, i) = old[1], old[3][:2]
        self.snap(obs, f"egg{len(self.eggs)}")
        cam = shape.Wrist(arm, np.asarray(obs["state"][f"{arm}_arm_joint_state"], float))
        look = Eggs(np.asarray(obs["vision"][f"cam_{arm}_wrist"]["color"]).astype(np.uint8), cam, tols=(8, 3, 1))
        got = [np.array(e) for e in look.find(np.r_[self.k, 0], most=5)]
        before = [list(map(float, e)) for e in self.eggs]
        sure = np.zeros(len(self.eggs))
        for m in sorted(range(len(self.eggs)), key=lambda m: m == n):        # the wanted one last: after a miss it may be anywhere
            e = self.eggs[m]
            c = sorted((np.hypot(g[1] - e[0], g[2] - e[1]) + .01 * (np.hypot(*(g[1:3] - e[:2])) > .012) * (g[0] < .25), k) for k, g in enumerate(got))
            if c and c[0][0] < ((.2 if self.missed else .05) if m == n else .026):
                g = got.pop(c[0][1])
                if g[0] < .85:
                    g = np.array(look.again(*g[1:3]))
                if m == n or g[0] > .6:
                    self.eggs[m], sure[m] = g[1:4], g[0]
        if sure[n] == 0:
            g = np.array(look.again(*self.eggs[n][:2]))
            if g[0] > .4:
                self.eggs[n], sure[n] = g[1:4], g[0]
        self.log(event="closer", egg=n, old=before, new=self.eggs, sure=sure)
        self.missed = False
        c = None
        if sure[n] < .65 and sure.max() > .75:                               # rather take one that is seen well
            c = self.pick(int(sure.argmax()), arm, i)
        c = c or self.pick(n, arm, i) or self.pick(n, arm, i, least=1.) or self.pick(n, arm, i, least=2.)
        if c is None:
            self.log(event="same")
            c = old
        self.carry(c)

    def pick(self, only=None, hand=None, into=None, least=.02):
        start = self.last()[0]
        C = []
        row = [i for i in self.free if i < 2] or self.free                    # the back row first
        cells = [into] if into is not None else row
        for n, e in enumerate(self.eggs):
            if only not in (None, n):
                continue
            others = [f for m, f in enumerate(self.eggs) if m != n]
            for flip, off, t, low, (op, aside) in itertools.product((0, np.pi), (0, -.25, .25, -.5, .5), (-45, -30, -22, -15, -7, 0, 7, 15, 22), (.009, .003), ((OPEN, 0), (.027, 0), (.0245, 0), (OPEN, .005), (.027, .003))):
                w = e[2] + flip + off
                L = np.array([np.cos(w), np.sin(w), 0])
                e0 = np.cos(e[2]) < 0                                       # the slim end points to +x in the basket and is a little higher
                E = kin.rot(2, e[2] + np.pi * e0)[:, 0] * np.cos(PITCH) + [0, 0, np.sin(PITCH)]
                wrong = L @ E < 0                                           # the other end up: such an egg may lean too far in its cell
                E = E * (-1 if wrong else 1)                          # long axis; this end goes up
                k = np.cross(E, [0, 0, 1.])
                up = expm(k / np.linalg.norm(k) * np.arccos(E[2]))
                for s in (1, -1):
                    o = s * np.array([-L[1], L[0], 0])
                    M = grasp_R(o, L, np.deg2rad(t))
                    p = np.array([e[0], e[1], EGG_Z]) + M[:, 0] * low + o * np.sign(o[:2] @ (self.k - e[:2])) * aside      # a little to the middle: the finger has to fit between egg and wall
                    f = up @ M[:, 0]
                    if not (-.93 < f[2] < -.30 or least >= 1 and -.98 < f[2] < -.15 or least >= 2 and f[2] < .0):                               # neither lying on the holder nor straight down
                        continue
                    b = self.bump(p, M, others, op, 1. if least < 1 else 1.6 if least < 2 else 2.6)
                    if b is None:
                        continue
                    b += max([g[3] for g in self.vain if abs(o @ g[1]) > .97 and M[:, 0] @ g[0] > .97 and np.hypot(*(p - g[2])[:2]) < .015], default=0.)      # this grip has failed here
                    tip = np.abs((up @ M[:, 1])[2]) * .034                   # one finger lower than the other
                    for az, i, lift in itertools.product((45, 60, 75, 90, 105), cells, (.15, .115)):
                        for arm in ARMS if hand is None else (hand,):
                            if arm == self.dead:
                                continue
                            side = 1 if arm == "left" else -1
                            g = np.deg2rad(az if side > 0 else 180 - az)
                            N = kin.rot(2, g - np.arctan2(f[1], f[0])) @ up @ M
                            c = self.cell(i)
                            q = c + [0, -.003 if i < 2 else -.004, .060 + tip] + N[:, 0] * low + N[:, 0] * [.003, .003, 0]      # the egg sits a little deeper in the hand than planned
                            #       # the back row a little away from the open lid
                            to = N[0, 0] * (1 if i % 2 == 0 else -1) / .25                         # > 0: the fingers point at the other cell of the row
                            tight = .9 * max(0., min(1., to)) if i ^ 1 not in self.free else .5 * max(0., min(1., -to))      # they would meet the egg there, or the next one would
                            z = self.over(q, N)
                            if z > least:
                                continue
                            back = i < 2 and 2.5 * max(0., -f[2] - .42) + .8 * (abs(N[0, 0]) > .4) + 60 * max(0., low * N[1, 0] - .003)      # the open lid is in the way there
                            # with the camera side of the hand down it meets the holder in the back row and stops 2 cm too high
                            wrist = np.hypot(*(BASES - (q - .16 * N[:, 0])[:2]).T)[::side]
                            shoulder = 15 * max(0., .29 - wrist[1]) + 15 * max(0., .215 - wrist[0])      # the wrist gets stuck beside a shoulder
                            level_ = (1.4 if i < 2 else .7) * min(1., max(0., abs(N[2, 1]) - .08) / .12) + (1.6 if i < 2 else .7) * min(1., max(0., N[2, 0] + .365) / .04)      # measured on 690 eggs: one finger lower fails three times as often, a flat hand in the back row five times
                            C.append((b + level_ + shoulder + 5 * (i < 2 and N[2, 2] < 0) + tight + 2.3 * wrong + 40 * tip + back + .4 * (op < OPEN) + .4 * (op < .026) + .8 * (abs(t) > 40) + 20 * aside + 2. * abs(off) + 2.5 * (abs(off) > .3) + .001 * abs(t) + .5 * abs(f[2] + .6) + .002 * abs(az - 65) + .1 * (lift < .15) + .5 * (low < .006) + 8 * z, arm,
                                      [(p + [0, 0, .095], M), (p, M), (p + [0, 0, lift], M), (q + [0, 0, .09], N), (q, N)], (n, i, p, M, q, N, op)))
        near = {}

        def lid(c):                                                  # an arm that reaches across the holder must not touch the open lid
            k = c[1], *np.round(c[2][0], 3)
            if k not in near:
                near[k] = 50 * max(0., .045 - min(self.room(c[1], [q, q]) for q in c[2][:3]))
            return near[k]

        full = [i for i in range(4) if i not in self.free]

        def beside(c):                                               # nor may its fingers push the eggs that stand there already
            i, q, N = c[3][1], c[3][4], c[3][5]
            stand = [self.cell(j) for j in full if j != i]
            if not stand:
                return 0.
            down = max(touch(SHUT, q + [0, 0, z], N, stand, .008) for z in (0, .02, .04))
            wide = max(touch(WIDE, q, N, stand, .004), touch(WIDE, q - N[:, 0] * .03, N, stand, .004))
            return 350 * min(down, .012) + 250 * min(wide, .012)

        def level(c):                                                # next to the open lid the arm gets stuck
            i, q, N = c[3][1], c[3][4], c[3][5]
            cost = 0.
            if i < 2:
                gap = np.linalg.norm(np.maximum(np.abs((q + SHUT @ N.T - [*self.h[:2], .7656]) @ kin.rot(2, self.h[2]) - [0, .078, .075]) - [.052, .028, .075], 0), axis=1)
                cost += 120 * max(0., .003 - gap[:FINGERS].min()) + 120 * max(0., .03 - gap[FINGERS:].min())
            return cost
        if only is None:
            found = choose(C, start, 2.6, step=160, many=60)
            return self.able(sorted(found, key=lambda c: c[0] + lid(c) + beside(c) + level(c))) if found else None
        found = choose(C, start, 2.6, step=160, many=60)                 # the hand is there already: a big turn of the wrist would take long
        return self.able(sorted(found, key=lambda c: c[0] + lid(c) + beside(c) + level(c) + .8 * max(0., np.abs(c[2][0] - start[c[1]]).max() - .7))) if found else None

    def able(self, found):
        """The best plan whose way stays within the range of the joints. Measured: of those far beyond it almost every second one threw the egg out."""
        keep, best = (self.queue, self.miss, self.stray if hasattr(self, "stray") else 0., self.hand, self.way), None
        for c in found[:8]:
            self.queue, self.hand, self.way, self.log = list(keep[0]), None, None, lambda **_: None
            self.trial = True
            n = len(self.queue)
            try:
                self.carry(c)
                self.place(c)
                far = max(float((np.abs(q[c[1]]) - LIMIT).max()) for q, _ in self.queue[n:])
            finally:
                del self.log
                self.trial = False
                self.queue, self.miss, self.stray, self.hand, self.way = keep
            if best is None or far < best[0] - .05:
                best = far, c
            if far < .1:
                break
        if best[1] is not found[0]:
            self.log(event="other", far=best[0])
        return best[1]

    def over(self, p, M):
        """How deep the hand would be in the basket's rim when it stands at the holder."""
        a, o, w = M.T
        d = 0.
        for back, s, z in itertools.product((.075, .11, .15, .2), (-.087, -.045, 0, .045, .087), (-.03, .03)):
            if back > .16 and abs(s) > .05:
                continue
            q = p - back * a + s * o + z * w
            if np.hypot(*(q[:2] - self.k)) < RIM_R + .008:
                d = max(d, RIM_Z + .006 - q[2])
        return d

    def carry(self, c):
        cost, arm, q, (n, i, p, M, r, N, op) = c
        self.log(event="plan", arm=arm, egg=n, cell=i, at=p, a=M[:, 0], o=M[:, 1], to=r, to_a=N[:, 0], cost=cost, op=op, slim=float((N @ M.T)[2, 0]), up=float(N[2, 2]))
        op = grip(op)
        self.reach(arm, p + [0, 0, .06], M, op, .025, q[0], .14)
        self.line(arm, p, M, op, .013)
        self.hold(arm, op, 2)
        if not self.trial:
            self.touch = c
            return
        self.grab(c)

    trial, touch, refused = False, None, 0

    def around(self, obs):
        """The open hand should stand around the egg now. Measured on 846 grips: up to 6 mm off its place 5 of 100 fail, further off every third (stopped by the basket or another egg)."""
        c, self.touch = self.touch, None
        arm, (n, i, p, M, r, N, op) = c[1], c[3]
        off = float(np.linalg.norm(kin.fk(arm, np.asarray(obs["state"][f"{arm}_arm_joint_state"], float))[0] - p))
        again = off > .006 and self.refused < 3 and self.t + 110 * len(self.eggs) + 60 < 700
        self.log(event="touch", egg=n, off=off, again=again)
        if not again:
            self.grab(c)
            return
        self.refused += 1
        self.vain.append((M[:, 0], M[:, 1], p, 4.))
        self.line(arm, p + [0, 0, .06], M, grip(op), .02)
        self.hover(c)

    def grab(self, c):
        arm, q, (n, i, p, M, r, N, op) = c[1:]
        op = grip(op)
        for f in np.linspace(op, 0, 5)[1:]:
            self.hold(arm, float(f), 1)
        self.hold(arm, 0., 2)
        self.line(arm, kin.fk(arm, q[2])[0], M, 0., .016)
        self.hand = c

    def full(self, c, obs):
        """1 if there is an egg between the fingers. Without one they close, and the black fingers are seen where the egg should be."""
        arm = c[1]
        js = np.asarray(obs["state"][f"{arm}_arm_joint_state"], float)
        cam = shape.Wrist(arm, js)
        tip, W = kin.fk(arm, js)
        black = cv2.GaussianBlur(np.asarray(obs["vision"][f"cam_{arm}_wrist"]["color"]).astype(np.uint8), (5, 5), 0).max(2) < 62
        yy, xx = np.mgrid[:480, :640]
        share = []
        for back in (.009, .018):
            u = cam.project(tip - W[:, 0] * back)
            share.append(float(black[np.hypot(xx - u[0], yy - u[1]) < 35].mean()))
        self.log(event="black", share=share)
        return float(share[0] < .11 and share[1] < .3)

    def search(self, c):
        self.missed = True
        self.hover(c, [[self.k[0] + .062 * np.cos(t), self.k[1] + .062 * np.sin(t), EGG_Z] for t in np.linspace(0, 2 * np.pi, 9)[:-1]])

    def check(self, obs):
        """Is the egg really in the hand? If not, look and take it again as long as there is time."""
        c, self.hand = self.hand, None
        n = c[3][0]
        full = self.full(c, obs)
        self.log(event="check", full=full, egg=n)
        self.snap(obs, f"held{len(self.eggs)}")
        if full < .5:
            self.vain.append((c[3][3][:, 0], c[3][3][:, 1], c[3][2], 1.2))
        if full < .5 and self.t + 100 * len(self.eggs) + 52 < 700:
            self.search(c)
            return
        self.place(c)

    def place(self, c, first=True):
        arm, q, (n, i, p, M, r, N, _) = c[1:]
        side = np.sign(p[0] - r[0])
        if first:
            w = r + [side * .045, -.05, .09]
            self.reach(arm, w, N, 0., .024, kin.ik(arm, w, N, q[3])[0], .09)      # come in from the front, clear of the open lid
            self.way = c
            return
        start = len(self.queue), self.last()
        away = kin.rot(2, self.h[2]) @ [(-1 if i % 2 == 0 else 1) * .005 * (i ^ 1 not in self.free), -.005 * (i > 1 and i - 2 not in self.free), 0]      # the eggs beside it may lean this way
        self.line(arm, r + away + [0, 0, .09], N, 0., .022)
        self.line(arm, r + away + [0, 0, .022], N, 0., .016)
        self.line(arm, r, N, 0., .012)
        for k in range(1, 7):                                          # a small circle, so that the egg finds its cell
            w = np.pi * k / 3
            self.line(arm, r + [.004 * np.cos(w) * (k < 6), .004 * np.sin(w) * (k < 6), -.0006 * k], N, 0., .012)
        self.hold(arm, grip(.027), 3)
        self.line(arm, r - N[:, 0] * .05, N, grip(.028), .012)
        self.line(arm, r + [0, 0, .06] - N[:, 0] * .06, N, grip(.028), .024)
        def tight(back):                                               # measured: the wrist gets stuck beside the shoulder of this arm (.20) or of the other one (.25)
            w = (r + [0, -back, 0] - N[:, 0] * .22)[:2]
            d = np.hypot(*(BASES - w).T)[:: 1 if arm == "left" else -1]
            return 10 * max(0., .225 - d[0], .285 - d[1]) + abs(back - .07)
        far = min((.07, .045, .02, 0., -.015), key=tight)
        if far != .07:
            self.log(event="tight", back=far)
        for up, back in ((.14, far), (.11, far - .02 if far > .03 else far)):      # then higher than the open lid, or the arm may brush it shut when it swings away
            m, miss = len(self.queue), self.miss
            self.line(arm, r + [0, -back, up] - N[:, 0] * .06, N, grip(.028), .026)
            if self.miss == miss and self.stray < 1:
                break
            del self.queue[m:]
            self.miss = miss
        self.eggs.pop(n)
        self.free.remove(i)
        if not self.eggs:                                              # the other hand sets out for the lid while this one leaves
            self.lids += 1
            self.lid(leaving=arm, since=start)
            n = len(self.queue)
            self.home(*ARMS)
            self.hurry(n)

    def hurry(self, back):
        """Late: play the remaining motion faster, so that the lid is shut and the hands are open before the time is over."""
        self.quick = True
        for i in range(back + 3, len(self.queue)):                     # the hands open while they go home
            q, g = self.queue[i]
            self.queue[i] = q, {a: max(g[a], min(1., (i - back - 2) / 5)) for a in ARMS}
        Q, room = self.queue, END - 6 - self.t
        k = max(.66, room / max(1, len(Q)))
        if k >= 1 or room < 20:
            return
        at = np.linspace(0, len(Q) - 1, int(np.ceil(k * len(Q))))
        new = []
        for t in at:
            i = min(int(t), len(Q) - 2)
            f = t - i
            (q0, g0), (q1, g1) = Q[i], Q[i + 1]
            new.append(({a: (1 - f) * q0[a] + f * q1[a] for a in ARMS}, {a: (1 - f) * g0[a] + f * g1[a] for a in ARMS}))
        self.log(event="hurry", steps=len(Q), now=len(new))
        self.queue = new

    def lid(self, press=False, leaving=None, since=None):
        """Push the open lid over from behind with a closed hand; it falls shut by itself. Pressing it down can make it spring open again."""
        R = kin.rot(2, self.h[2])
        hinge = np.array([0, .058, .046])
        C = []
        path = lambda x: [np.array([x, hinge[1] + v[0], hinge[2] + v[1]]) for f in np.deg2rad([-12, 0, 15, 30, 45, 60] + [75, 88] * press)
                          for v in [np.array([[np.cos(f), -np.sin(f)], [np.sin(f), np.cos(f)]]) @ [.042 + (.010 if f < .9 else .002), .085]]]
        for arm in ARMS:
            if arm == leaving:
                continue
            for x, t, s in itertools.product((0, .02, -.02, .04, -.04), (0, 15, 30, 45), (1, -1)):
                M = R @ grasp_R([s, 0, 0], [0, 1. if t >= 0 else -1, 0], np.deg2rad(abs(t)))
                P = [np.r_[self.h[:2], HOLDER_Z] + R @ p for p in path(x)]
                P = [P[0] + [0, 0, .09]] + P
                C.append((.01 * t + .1 * abs(x), arm, [(p, M) for p in P], (P, M)))
        c = choose(C, self.last()[0], 2.2)
        if c is None:
            self.log(event="no_lid")
            if leaving:
                self.home(leaving)
                self.lid(press)
            return
        _, arm, q, (P, M) = c
        self.log(event="lid", arm=arm, M=M[:, 0])
        other = [a for a in ARMS if a != arm][0]

        def push():
            for p in P[1:]:
                self.line(arm, p, M, 0., .012)
            if press:
                self.line(arm, P[-1] - [0, 0, .005], M, 0., .004)
                self.hold(arm, 0., 5)
            self.line(arm, P[-1] + [0, 0, .06], M, 0., .015)
        if leaving == other:                                                 # sets out while the last egg is being put down
            n, (qs, gs) = since
            part, self.queue = self.queue[n:], self.queue[:n]
            if not self.queue:
                self.q, self.g = qs, gs
            t = max(2, int(np.ceil(1.5 * np.abs(q[0] - qs[arm]).max() / .14)))
            wait = max(8, len(part) - t - 2)

            def come():
                n = len(self.queue)
                self.hold(arm, gs[arm], wait)
                self.joints(arm, q[0], 0., .14)
                self.hold(arm, 0., max(0, len(part) + 5 - (len(self.queue) - n)))       # the other hand has left the holder by then
                push()
            together(self, lambda: (self.queue.extend(part), self.home(other)), other, come, arm)
        else:
            self.home(other)
            self.joints(arm, q[0], 0.)
            push()
