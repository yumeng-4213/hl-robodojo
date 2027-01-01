"""swap_T: exchange two T-shaped blocks, position and direction. Each is gripped across its stem."""
import cv2
import numpy as np

from .. import kin
from ..base import QMAX, QMIN, TABLE
from ..cubes import SEEN
from ..pick import Picker

HIGH = .015
# T frame: crossbar at the -x end, stem pointing to +x
PARTS = (((-.04, -.03), (-.02, .03)), ((-.02, -.01), (.04, .01)))
GRIP_X = .003


def place(p, yaw, q):
    c, s = np.cos(yaw), np.sin(yaw)
    q = np.asarray(q, float)
    return np.stack([p[0] + c * q[..., 0] - s * q[..., 1], p[1] + s * q[..., 0] + c * q[..., 1]], -1)


def draw(p, yaw, c0, r0, shape, up):
    f = np.zeros(shape, np.uint8)
    for (x0, y0), (x1, y1) in PARTS:
        Q = place(p, yaw, [[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        P = np.vstack([np.c_[Q, np.full(4, z)] for z in (TABLE, TABLE + HIGH)])
        h = cv2.convexHull(np.float32(kin.project(P)))[:, 0]
        cv2.fillConvexPoly(f, np.int32(np.round(((h - (c0, r0) + .5) * up - .5) * 16)), 1, shift=4)
    return f > 0


def masks(rgb):
    a = rgb.astype(int)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    red = (r > 150) & (b > .75 * g) & (r > 1.7 * g)
    blue = (b > 90) & (b > 1.5 * r)
    for m in (red, blue):
        m[:150] = False
    return red & SEEN, blue & SEEN


def fit(mask, up=3):
    """(x, y, yaw, overlap) of the T explaining the mask."""
    n, lab, st, cen = cv2.connectedComponentsWithStats(cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3))), connectivity=8)
    k = 1 + int(st[1:, 4].argmax())
    m = lab == k
    c0, r0 = max(0, st[k, 0] - 12), max(0, st[k, 1] - 12)
    w = m[r0:st[k, 1] + st[k, 3] + 12, c0:st[k, 0] + st[k, 2] + 12]
    big = cv2.resize(w.astype(np.uint8), None, fx=up, fy=up, interpolation=cv2.INTER_NEAREST) > 0
    p = kin.unproject(cen[k], TABLE + HIGH * .7)[:2]

    def q(x, y, a):
        f = draw((x, y), a, c0, r0, big.shape, up)
        return (f & big).sum() / max(1, (f | big).sum())
    S = []
    for a in np.deg2rad(np.arange(0, 360, 10)):
        x, y = p + .01 * np.array([np.cos(a), np.sin(a)])  # centre of area lies towards the crossbar
        S.append((q(x, y, a), x, y, a))
    out = None
    for b in sorted(S, reverse=True)[:4]:
        step, dw = .004, np.deg2rad(5)
        while step > .0002:
            new = max((q(b[1] + i, b[2] + j, b[3] + d), b[1] + i, b[2] + j, b[3] + d) for i, j, d in ((step, 0, 0), (-step, 0, 0), (0, step, 0), (0, -step, 0), (0, 0, dw), (0, 0, -dw)))
            if new[0] > b[0]:
                b = new
            else:
                step, dw = step / 2, dw / 2
        out = max(out or b, b)
    return np.array(out[1:3]), out[3], out[0]


def body(p, yaw):
    """The T as small squares, for finger clearance."""
    return [(*v, .010) for v in place(p, yaw, [[-.03, -.02], [-.03, 0], [-.03, .02], [-.01, 0], [.01, 0], [.03, 0]])]


class Policy(Picker):
    TIP, DROP, CARRY, BACK, MARGIN = .010, .001, .032, .045, .014
    SIDE = .02

    def decide(self, obs):
        if self.t:
            self.done = True
            return
        F = [fit(m) for m in masks(np.asarray(obs["vision"]["cam_head"]["color"]).astype(np.uint8))]
        self.log(event="see", red=F[0], blue=F[1])
        plans = []
        for i in (0, 1):  # which T goes to the side first
            a, b = F[i], F[1 - i]
            for spot in ((-.2, -.17), (.2, -.17), (-.2, -.08), (.2, -.08), (0., -.05), (0., -.29)):
                s = np.array(spot)
                if min(np.linalg.norm(s - F[0][0]), np.linalg.norm(s - F[1][0])) > .095:
                    for extra in np.deg2rad([0, 60, -60, 120, -120]):
                        plans.append((np.linalg.norm(s - a[0]) + np.linalg.norm(s - b[0]) + .12 * abs(extra), i, s, extra))
        best, direct = None, {}
        for n, (_, i, s, extra) in enumerate(sorted(plans, key=lambda v: v[0])):
            if best and n >= 10 or n >= 70:
                break
            if direct.get(i) is False:
                continue
            keep = self.queue, self.arm
            self.queue, self.arm = [], None
            a, b = F[i], F[1 - i]
            if i not in direct:  # the second T goes straight to its place: check that once
                direct[i] = self.shift(b[0], b[1], a[0], a[1], (), ()) is not None
                self.queue, self.arm = [], None
            ok = direct[i] and self.shift(a[0], a[1], s, a[1] + extra, body(*b[:2]), body(*b[:2])) \
                and self.shift(b[0], b[1], a[0], a[1], (), body(s, a[1] + extra)) \
                and self.shift(s, a[1] + extra, b[0], b[1], body(a[0], a[1]), body(a[0], a[1]))
            if ok:
                self.home(self.arm)
                if best is None or len(self.queue) < len(best[0]):
                    best = self.queue, i, s, extra
            self.queue, self.arm = keep
        self.log(event="direct", ok=str(direct), tried=n)
        if best is None:
            self.log(event="no_plan")
            self.done = True
            return
        self.queue = best[0]
        self.log(event="plan", first=best[1], spot=best[2], extra=np.rad2deg(best[3]), steps=len(self.queue))

    def shift(self, p, yaw, dst, yaw1, near, near1):
        """Move one T. yaw1 None: any direction will do, keep it."""
        turn = 0. if yaw1 is None else (yaw1 - yaw + np.pi) % (2 * np.pi) - np.pi
        turns = (turn,) if abs(turn) < 1.2 else (turn, turn - 2 * np.pi * np.sign(turn))
        g, d = place(p, yaw, [GRIP_X, 0]), place(dst, yaw + turn, [GRIP_X, 0])
        up = TABLE + self.TIP + self.CARRY
        G = self.grasp(g, yaw + np.pi / 2, TABLE, d, TABLE, self.SIDE, up, near, self.arm, (0, 15, 30), turns, quarter=(0, 2), near1=near1, every=True)
        n, arm = len(self.queue), self.arm
        for c in G[:12]:
            miss = self.miss
            self.carry(c, g, TABLE, d, TABLE, self.SIDE, up)
            Q = np.array([q[c[1]] for q, _ in self.queue[n:]])
            if self.miss == miss and (Q > QMIN - .02).all() and (Q < QMAX + .02).all() and np.linalg.norm(kin.fk(c[1], Q[-1])[1] - c[3]) < .1:
                return len(self.queue) - n
            self.queue, self.arm = self.queue[:n], arm
        return None
