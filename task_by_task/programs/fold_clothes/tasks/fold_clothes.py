"""fold_clothes: find how the shirt lies, lay one sleeve and then the other across the chest, then both hands bring the lower edge up to the shoulders."""
import os

import cv2
import numpy as np

from .. import kin
from .. import shapes as S
from ..belt import hands_gap
from ..clear import body
from ..base import ARMS, ASIDE, Base, grip
from ..path import Path, frame, queue, reachable

UPW = np.array([0, 0, 1.])
CLOTH = .773
DOWN = .7715                                        # fingertips when they pinch cloth lying on the table
LOW = .7665                                         # the same for the lower edge: held higher, two thirds of them slip out on the way
IN = .022                                           # how far inside the edge
ACROSS = .060                                       # the cuffs are laid at most this far beyond the middle
PACE = .0075                                        # metres per step with cloth in the hand
LEANS = np.deg2rad((0, 10, -10, 17, -17, 30, -30, 45, -45, 58))
# points of each shirt in its own frame, left side (x < 0): cuff, where the sleeve starts, lower corner, shoulder, chest
SHIRTS = {1: ((-.2325, -.0405), (-.098, .096), (-.1166, -.0942), (-.0612, .1495), (-.0792, .0749)),
          4: ((-.2660, -.0520), (-.092, .112), (-.0884, -.1144), (-.0633, .1664), (-.0807, .1010)),
          9: ((-.2830, -.0615), (-.098, .1117), (-.1030, -.0888), (-.0637, .1705), (-.0880, .0883))}
S._D.update(np.load(os.path.join(os.path.dirname(os.path.dirname(__file__)), "shirts.npz")))       # outlines of the lying shirts


def apart(p, q):
    """Smallest gap (metres) between the two arms on their way."""
    n = max(len(p), len(q))
    X, r = zip(*[body(v.arm, *(np.array(c + (c[-1],) * (n - len(c)))[::6] for c in zip(*v.out))) for v in (p, q)])
    return float((np.linalg.norm(X[0][:, :, None] - X[1][:, None], axis=-1) - r[0][:, :, None] - r[1][:, None]).min())


def exact(p, q):
    """The same for the hands alone, with their real shape."""
    n = max(len(p), len(q))
    A, B = [[(*kin.fk(v.arm, w[0]), max(0., float(w[1]) * .054 - .01)) for w in (v.out + [v.out[-1]] * (n - len(v)))[::5]] for v in (p, q)]
    return hands_gap(A, B)


class Policy(Base):
    stage, at, again = 0, None, 0

    def decide(self, obs):
        if self.stage == 9:
            self.done = True
            return
        rgb = np.asarray(obs["vision"]["cam_head"]["color"]).astype(np.uint8)
        q, g = self.last()
        P = {a: Path(a, q[a], g[a]) for a in ARMS}
        for a in ARMS:
            P[a].quick = True
        if self.stage == 0:
            kind, (x, y, w, c) = self.look(rgb)
            self.at = kind, x, y, w
            self.log(event="see", kind=kind, at=(x, y), yaw=np.rad2deg(w), q=c)
            cuff, root, corner, shoulder, _ = SHIRTS[kind]
            d = np.subtract(cuff, root) / np.linalg.norm(np.subtract(cuff, root))
            todo = [(a, np.subtract(cuff, IN * d), d) for a in (ARMS if w < 0 else ARMS[::-1])]
            self.sleeves(P, todo)
            self.stage = 1
        else:
            todo = [] if self.now > 250 else self.left(rgb)          # one more sleeve and the lower edge take about 250 steps
            if todo:
                self.again += 1
                self.sleeves(P, todo[:1])
            else:
                self.hem(P)
                self.stage = 9
        self.log(event="plan", stage=self.stage, steps=[len(P[a]) for a in ARMS], ok=[P[a].ok for a in ARMS], why=[P[a].why for a in ARMS])
        queue(self, *P.values())

    def spot(self, a, u, v, z):
        """Table point of a shirt point; u is counted from the middle, negative on the arm's own side."""
        _, x, y, w = self.at
        s = 1. if a == "left" else -1.
        return kin.rot(2, w) @ np.array([s * u, v, 0]) + [x, y, z]

    def sleeves(self, P, todo):
        """Lay the sleeves across the chest, one after the other. todo: (arm, where to pinch, direction of the sleeve)."""
        w = self.at[3]
        for a, g, d in todo:
            s = 1. if a == "left" else -1.
            me, other = P[a], P["right" if a == "left" else "left"]
            me.hold(max(0, len(other) - 34 - len(me)))
            o = kin.rot(2, w) @ np.array([-d[1] * s, d[0], 0])
            root = np.array(SHIRTS[self.at[0]][1])
            long = .80 * np.linalg.norm(np.subtract(SHIRTS[self.at[0]][0], root)) - IN      # not quite as far as the sleeve reaches
            high = SHIRTS[self.at[0]][4][1] - .010
            u = min(ACROSS, root[0] + np.sqrt(max(0., long ** 2 - (root[1] - high) ** 2)))
            self.carry(me, self.spot(a, *g, DOWN), self.spot(a, u, high, .800), o, .040, .09)
            me.joints(ASIDE[a], 1.)
        n = max(len(P[a]) for a in ARMS)
        for a in ARMS:
            P[a].hold(n - len(P[a]))

    def hem(self, P):
        """Both hands bring the lower edge up to the shoulders."""
        kind, x, y, w = self.at
        cuff, root, corner, shoulder, _ = SHIRTS[kind]
        C = {a: self.carry(P[a], self.spot(a, corner[0] + .018, corner[1] + .018, LOW), self.spot(a, corner[0] + .020, shoulder[1] + .025, .805), kin.rot(2, w) @ np.array([1., 0, 0]), .030, .12, both=True) for a in ARMS}
        best = None
        for c, p in C["left"]:                       # the two hands must not touch each other
            for d, q in C["right"]:
                if best is None or c + d < best[0]:
                    gap = apart(p, q)
                    e = c + d + 4000 * max(0., .015 - gap)
                    if best is None or e < best[0]:
                        real = exact(p, q)
                        e += 4000 * max(0., .014 - real)
                        if best is None or e < best[0]:
                            best = e, p, q, gap, real
        if best is None:
            P["left"]._bad("hem")
        else:
            P["left"].take(best[1]), P["right"].take(best[2])
            self.log(event="hem", gap=best[3], real=best[4], n=[len(v) for v in C.values()])
        n = max(len(P[a]) for a in ARMS)
        for a in ARMS:
            P[a].hold(n - len(P[a])).home()

    def left(self, rgb):
        """Sleeves that still lie beside the shirt: (arm, where to pinch, direction)."""
        kind, x, y, w = self.at
        cuff, root = np.array(SHIRTS[kind][0]), np.array(SHIRTS[kind][1])
        fg = S.foreground(rgb) & S.SEEN
        fg[:75] = False
        v, u = np.nonzero(S.blobs(cv2.morphologyEx(np.uint8(fg), cv2.MORPH_OPEN, np.ones((5, 5))) > 0, 500)[0][2])      # only the shirt itself
        p = (kin.unproject(np.stack([u, v], 1), CLOTH) - [x, y, 0]) @ kin.rot(2, w)
        full = np.linalg.norm(cuff - root)
        d0 = (cuff - root) / full
        out = []
        for a in ARMS:
            s = 1. if a == "left" else -1.
            r = p[:, :2] * [s, 1] - root
            l, c = r @ d0, r @ [-d0[1], d0[0]]
            k = (l > .03) & (l < full + .03) & (np.abs(c) < .04 + .35 * l)
            far = np.sort(l[k])[-60] if k.sum() > 60 else 0.
            self.log(event="sleeve", arm=a, far=far, full=full)
            if far < .145:                          # laid over, but does its end stick out beside the body?
                corner = np.array(SHIRTS[kind][2])
                g = (corner - root) / np.linalg.norm(corner - root)
                t, b = r @ g, r @ [-abs(g[1]), g[0] * -np.sign(g[1])]
                m = (t > .0) & (t < .11)
                side = np.sort(b[m & (t > .02) & (t < .10)])[-15] if (m & (t > .02) & (t < .10)).sum() > 30 else 0.
                self.log(event="beside", arm=a, side=side)
                if .045 < side < .16 and not self.again:
                    e = root + r[m & (b > side - .025)].mean(0)
                    d = (e - root) / np.linalg.norm(e - root)
                    out.append((a, e, d))
                continue
            e = root + r[k & (l > far - .03) & (l < far + .02)].mean(0)
            d = (e - root) / np.linalg.norm(e - root)
            out.append((a, e - (IN - .013) * d, d))
        return out

    def carry(self, p, src, dst, o0, open_, high, both=False):
        """Pinch the cloth at src and lay it down at dst. o0: opening direction."""
        up = np.array([0, 0, high])
        best, every = None, []
        for b, v, more, sg in [(b, v, m, i) for b in LEANS for v in np.deg2rad((0, 25, -25, 45, -45) if both else (0, 25, -25)) for m in np.deg2rad((0, 20, -20, 40, -40)) for i in (1, -1)]:
            if best is not None and (abs(b) > .3 or v and best[0] < 125 + len(p) and not both):
                break
            o = kin.rot(2, v) @ o0
            side = np.cross(UPW, o)
            M = lambda u: frame(-np.cos(b + u * more) * UPW + np.sin(b + u * more) * side, sg * o)      # the hand may lean over on the way
            if not reachable(p.arm, [src, src + [0, 0, .06], .5 * (src + dst) + up, dst, dst + [0, 0, .08]], [M(0), M(0), M(.5), M(1), M(1)]).all():
                continue
            q = p.copy()
            q.go(src + [0, 0, .06], M(0), grip(open_))
            if both:                                 # the hands work together: same moment of closing
                q.hold(max(0, 34 - len(q)))
            q.line(src, M(0), None, .010).hold(2).hold(8, 0.).hold(3)
            n = max(8, int(np.linalg.norm(dst - src) / PACE))
            for i in range(1, n + 1):
                u = i / n
                u = .5 * u + .5 * u * u * (3 - 2 * u)
                q.pose(src + u * (dst - src) + up * np.sin(np.pi * u), M(u), 0.)
            q.hold(2).hold(5, grip(.03)).hold(2)
            q.line(dst + [0, 0, .10], M(1), None, .012)
            if q.ok:                                 # a hand leaning far while pinching touches the table with an edge and gets nothing
                c = len(q) - 60 * min(q.slack, .3) + 25 * abs(b) + 15 * abs(v) + 10 * abs(more) + 150 * (abs(b) > .3)
                every.append((c, q, (v, sg, np.sign(b))))
                if best is None or c < best[0]:
                    best = c, q
        if both:
            every, n = sorted(every, key=lambda v: v[0]), {}
            for c, q, k in every:                    # the best two of every way to hold the hand
                n.setdefault(k, []).append((c, q))
            return sorted((v for l in n.values() for v in l[:2]), key=lambda v: v[0])[:26]
        if best is None:
            p._bad("carry %s" % np.round(src, 2))
        else:
            p.take(best[1])
        return p

    def look(self, rgb):
        fg = S.foreground(rgb) & S.SEEN
        fg[:75] = False
        area, uv, m = S.blobs(cv2.morphologyEx(np.uint8(fg), cv2.MORPH_CLOSE, np.ones((5, 5))) > 0, 500)[0]
        best = None
        for k in SHIRTS:
            r = S.find(m, f"shirt_{k}", np.eye(3), yaws=np.deg2rad((-24, -12, 0, 12, 24)), z=CLOTH, uv=uv, dyaw=np.deg2rad(6))
            if best is None or r[3] > best[1][3]:
                best = k, r
        return best
