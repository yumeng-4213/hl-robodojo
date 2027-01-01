"""play_Xylophone: take the mallet by its handle and strike the eight keys from left to right, lifting it in between."""
import itertools

import cv2
import numpy as np

from .. import kin, shape
from ..base import ARMS, TABLE, Base, expm, grasp_R, grip
from ..plan import choose

MALLET_Z, HALF = .7777, .0038        # height of the lying mallet (its ball rests on the table), half thickness of the handle
KEYS = np.array([[.147, -.02], [.104, -.017], [.062, -.016], [.019, -.015], [-.022, -.014], [-.066, -.013], [-.109, -.011], [-.152, -.006]])
HIT, HOVER = .791, .055               # ball centre: commanded lowest height (just inside the key), lift between strikes


def see(rgb, aside=True):
    """Xylophone (x, y, yaw, score) and mallet (ball x, y, direction ball -> handle end)."""
    fg, vis = shape.foreground(rgb, aside, 20, True)
    B = [b for b in shape.blobs(fg, 150) if -.33 < shape.Head.unproject(np.array(b[1:3]), .77)[1] < .12]
    c = shape.Head.unproject(np.array(B[0][1:3]), .78)[:2]
    q, x, y, w = shape.fit(B[0][0], vis, "xylophone", *c, TABLE, np.deg2rad([165, 180, 195]))
    a = rgb.astype(int)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    rest = fg & ~(cv2.dilate(shape.draw(shape.shape("xylophone")[0] @ kin.rot(2, w).T + [x, y, TABLE], shape.shape("xylophone")[1], shape.Head), np.ones((3, 3))) > 0)
    wood = rest & (r > 110) & (r - b > 30) & (g > .55 * r)
    ball = rest & (r > 90) & (r > 2.0 * g) & (b > .7 * g)
    best = None
    for m, u, v, n in shape.blobs(ball, 30)[:5]:
        p = shape.Head.unproject(np.array([u, v]), MALLET_Z)[:2]
        if not (abs(p[0]) < .55 and -.35 < p[1] < .15):
            continue
        near = np.argwhere(wood)[:, ::-1]
        P = shape.Head.unproject(near, MALLET_Z)[:, :2] - p
        d = np.linalg.norm(P, axis=1)
        P = P[(d > .015) & (d < .205)]
        if len(P) < 40:
            continue
        for k in np.deg2rad(np.arange(0, 360, 5)):
            e = np.array([np.cos(k), np.sin(k)])
            s = (np.abs(P @ [-e[1], e[0]]) < .006) & (P @ e > 0)
            if best is None or s.sum() > best[0]:
                best = s.sum(), p, e, P[s]
    if best is None:
        return (x, y, w, q), None
    n, p, e, P = best
    for _ in range(3):
        e = np.linalg.svd(P, full_matrices=False)[2][0] * np.sign((P @ e).sum()) if len(P) > 10 else e
        e = np.linalg.svd(P, full_matrices=False)[2][0]
        e = e * np.sign((P @ e).sum())
    return (x, y, w, q), (*p, *e, int(n))


class Policy(Base):
    looked = False

    def decide(self, obs):
        if not self.looked:
            self.looked = True
            self.aside()
            return
        X, m = see(np.asarray(obs["vision"]["cam_head"]["color"]).astype(np.uint8))
        self.log(event="see", xylophone=X, mallet=m)
        self.done = True
        if m is None:
            return
        h, e = np.r_[m[0], m[1], MALLET_Z], np.r_[m[2], m[3], 0]
        K = np.array([X[0], X[1]]) + KEYS @ kin.rot(2, X[2])[:2, :2].T
        C = []
        for arm, s, sg, tilt, lean, psi, beta in itertools.product(ARMS, (.150, .165), (1, -1), np.deg2rad([0, 20]), (1, -1), np.deg2rad([0, 25, -25, 50, -50]), np.deg2rad([10])):
            if tilt == 0 and lean < 0:
                continue
            o = sg * np.array([-e[1], e[0], 0])
            M = grasp_R(o, lean * e, tilt)
            g = h + s * e - [0, 0, .0072]
            to = np.array([np.sin(psi), -np.cos(psi), 0])               # handle direction while striking
            turn = np.arctan2(e[0] * to[1] - e[1] * to[0], e @ to)
            Q = kin.rot(2, turn)
            Q = expm(np.cross(to, [0, 0, 1.]) * beta) @ Q               # ball end down
            Ms, off = Q @ M, Q @ (g - h)
            cost = .3 * abs(turn) + .3 * tilt + .3 * abs(psi) + .4 * (arm == "right") * (h[0] < 0) + .4 * (arm == "left") * (h[0] > .1)
            T = [(g - M[:, 0] * .07, M), (g, M), (g + [0, 0, .06], M)] + [(np.r_[k, HIT + HOVER] + off, Ms) for k in K[[0, 3, 7]]] + [(np.r_[K[7], HIT] + off, Ms)]
            C.append((cost, arm, T, (M, g, Ms, off, turn)))
        best = choose(C, self.last()[0], 2.4)
        if best is None:
            self.log(event="no_plan")
            return
        cost, arm, q, (M, g, Ms, off, turn) = best
        self.log(event="plan", arm=arm, hand=M[:, 0], turn=np.rad2deg(turn), cost=cost)
        op = grip(HALF + .02)
        self.joints(arm, q[0], op)
        self.line(arm, g, M, op, .009)
        self.hold(arm, op, 2)
        for f in np.linspace(op, 0, 6)[1:]:
            self.hold(arm, float(f), 1)
        self.hold(arm, 0., 3)
        self.line(arm, g + [0, 0, .07], M, 0., .012)
        to2 = kin.rot(2, X[2])[:2, 1]
        a = np.r_[K[0], HIT + HOVER] + off
        self.line(arm, a, Ms, 0., .015)
        self.hold(arm, 0., 3)
        for k, d in itertools.product(K, (0, .004)):                    # each key twice: a weak first touch does not sound
            p = np.r_[k, HIT] + off + d * np.r_[to2, 0]
            self.line(arm, p + [0, 0, HOVER], Ms, 0., .016)
            self.hold(arm, 0., 1)
            self.line(arm, p, Ms, 0., .0185)
            self.line(arm, p + [0, 0, HOVER], Ms, 0., .0185)
        self.hold(arm, 0., 3)
