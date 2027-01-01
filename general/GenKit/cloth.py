"""Folding something soft from its outline alone: thin limbs are laid across the body, then the body is doubled over away from its open end."""
import cv2
import numpy as np

from . import kin, whole
from .base import ARMS, together
from .hands import Solid

TABLE, CELL = .765, .002


def outline(mask):
    """The thing's mask as a map of the table: (map, function from map x y to metres)."""
    y, x = np.nonzero(mask)
    P = kin.unproject(np.c_[x, y].astype(float), TABLE)[:, :2]
    lo, hi = P.min(0) - .04, P.max(0) + .04
    n = np.ceil((hi - lo) / CELL).astype(int)
    c = np.float32([[0, 0], [n[0], 0], [n[0], n[1]], [0, n[1]]])
    H = cv2.getPerspectiveTransform(np.float32(kin.HEAD.project(np.c_[lo + c * CELL, np.full(4, TABLE)])), c)
    m = cv2.warpPerspective(mask.astype(np.uint8) * 255, H, (int(n[0]), int(n[1]))) > 127
    return m, lambda p: lo + (np.asarray(p, float) + .5) * CELL


def anatomy(m):
    """Body and limbs of a flat garment: dict(body map, limbs [(tip, root, length)]) in map cells."""
    pad = cv2.copyMakeBorder(m.astype(np.uint8), 2, 2, 2, 2, cv2.BORDER_CONSTANT)
    r = float(cv2.distanceTransform(pad, cv2.DIST_L2, 5).max())
    k = lambda q: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(q) + 1,) * 2)
    body = cv2.morphologyEx(pad, cv2.MORPH_OPEN, k(.62 * r))[2:-2, 2:-2] > 0
    rest = m & ~cv2.dilate(body.astype(np.uint8), k(2)).astype(bool)
    n, lab, st, _ = cv2.connectedComponentsWithStats(rest.astype(np.uint8), connectivity=8)
    far = cv2.distanceTransform((~body).astype(np.uint8), cv2.DIST_L2, 5)
    limbs = []
    for i in range(1, n):
        g = lab == i
        if st[i, 4] < .03 * body.sum() or far[g].max() < .55 * r:
            continue
        ys, xs = np.nonzero(g)
        P, d = np.c_[xs, ys].astype(float), far[g]
        tip = P[d > .93 * d.max()].mean(0)
        root = P[d < 4].mean(0) if (d < 4).any() else P[d.argmin()]
        limbs.append((tip, root, float(np.linalg.norm(tip - root))))
    limbs.sort(key=lambda q: -q[2])
    return dict(body=body, limbs=limbs[:2], r=r)


def frame(A, m):
    """(middle, up = towards the end the limbs start from, half height, half width, the two corners of the far end) of the body: a garment is its own mirror image."""
    b = cv2.dilate(A["body"].astype(np.uint8), np.ones((3, 3), np.uint8), iterations=max(int(.12 * A["r"]), 1)) > 0
    b &= m
    ys, xs = np.nonzero(b)
    P = np.c_[xs, ys].astype(float)
    c = P.mean(0)
    Q, best = P[::max(len(P) // 1500, 1)] - c, None
    for t in np.deg2rad(np.arange(0, 180, 3)):
        n = np.array([np.cos(t), np.sin(t)])                       # mirror line along `up`, n across it
        for o in np.arange(-.24, .25, .06) * A["r"]:
            R = np.round(Q - 2 * np.outer(Q @ n - o, n) + c).astype(int)
            ok = (R[:, 0] >= 0) & (R[:, 1] >= 0) & (R[:, 0] < b.shape[1]) & (R[:, 1] < b.shape[0])
            hit = b[R[ok, 1], R[ok, 0]].sum() / len(R)
            tips = [q[0] - c for q in A["limbs"]]
            if len(tips) == 2:                                     # the limbs lie on either side of it
                x = sorted(q @ n - o for q in tips)
                hit -= .5 * (x[0] > 0 or x[1] < 0) + .1 * abs(x[0] + x[1]) / max(x[1] - x[0], 1e-6)
            if best is None or hit > best[0]:
                best = hit, n, o
    _, v, o = best
    c = c + v * o
    u = np.array([v[1], -v[0]])
    if A["limbs"]:
        u = u * (1 if np.mean([(q[1] - c) @ u for q in A["limbs"]]) >= 0 else -1)
    v = np.array([-u[1], u[0]])
    a, w = (P - c) @ u, (P - c) @ v
    lo, hi = np.percentile(a, (.5, 99.5))
    c, h = c + u * (lo + hi) / 2, (hi - lo) / 2
    corners = [P[np.argmax(-a + s * w)] for s in (1, -1)]
    return c, u, h, float(np.percentile(np.abs(w), 97)), corners


class Cloth:
    def pinch(self, p, q, arms=ARMS, z1=.02, not_along=None):
        """Way to take hold of the cloth at p and lay it down at q. not_along: closing the fingers in this direction, one of them comes down next to the cloth and it slips out."""
        a = np.linspace(0, 2 * np.pi, 12, endpoint=False)
        s = Solid(np.asarray(p, float), np.concatenate([np.c_[np.cos(a), np.sin(a)] * r for r in (.0055, .004, .0025, .001)]), .008)
        s.size = (.011, .011)
        if not_along is not None:
            s.slid = [np.asarray(not_along, float) / np.linalg.norm(not_along)]
        for lift in (.12, .08, .05):
            g = self.plan(s, np.asarray(q, float), 0., z1, arms=arms, lift=lift, free_turn=True)
            if g and not_along is not None and abs(np.asarray(g["M0"])[1, 1]) > .97:          # closing straight away from the robot the fingers have not kept hold of it: rather at a slant
                keep, s.slid = s.slid, [*s.slid, np.array([0., 1.])]
                other = self.plan(s, np.asarray(q, float), 0., z1, arms=arms, lift=lift, free_turn=True)
                s.slid = keep
                if other and abs(np.asarray(other["M0"])[1, 1]) < .97:
                    g = other
            if g:
                g["width"], g["tip"] = .04, .001
                return g
        return None

    def do_fold(self, a, T, acts):
        T = yield from self.scene()
        first, tries = None, {}
        for _ in range(5):                                            # one limb at a time, and look again after each
            M = whole.largest(self.first, self.see, None if first is None else cv2.dilate(first[5].astype(np.uint8), np.ones((5, 5), np.uint8), iterations=4) > 0)          # it only becomes smaller
            if (M is None or M.sum() < .3 * first[5].sum()) if first is not None else False:
                break
            if M is None:
                self.log(event="cannot", do="fold")
                return
            m, at = outline(M)
            A = anatomy(m)
            if first is None:
                c, u, h, w, ends = frame(A, m)
                first = at(c), u, h, w, [at(e) for e in ends], M
                began, known = self.first.copy(), [(at(q[0]), at(q[1]), q[2]) for q in A["limbs"]]
            c, u, h, w = (first[0] - at([0, 0])) / CELL, *first[1:4]
            v = np.array([-u[1], u[0]])
            self.log(event="cloth", middle=at(c), up=u, half=(h * CELL, w * CELL), limbs=[(at(q[0]), at(q[1])) for q in A["limbs"]])
            todo = []
            for tip, root, L in A["limbs"]:
                side = np.sign((root - c) @ v) or 1.
                n = tries.get(side, 0)
                if n < 2 and L * CELL > .06 and abs((tip - c) @ v) > .9 * w:
                    todo.append((n, -at(tip)[1], side, tip, root, L))
            for tip, root, L in known:                                 # a limb from the first look that nobody has touched since, even if it is hard to make out now
                a0, r0 = (tip - at([0, 0])) / CELL, (root - at([0, 0])) / CELL
                side = np.sign((r0 - c) @ v) or 1.
                if tries.get(side, 0) > 1 or side not in tries and any(q[2] == side for q in todo) or L * CELL <= .06 or abs((a0 - c) @ v) <= .9 * w:
                    continue
                x, y = np.round(kin.HEAD.project(np.r_[tip + .2 * (root - tip), TABLE])).astype(int)
                x, y = np.clip([x, y], 22, [617, 457])
                old, now = began[y - 8:y + 9, x - 8:x + 9], self.first[y - 22:y + 23, x - 22:x + 23]
                change = float(np.sqrt(max(cv2.matchTemplate(now, old, cv2.TM_SQDIFF).min(), 0) / old.size))          # it may have slid a little
                here, fit = whole.lab_of, cv2.matchTemplate(now, old, cv2.TM_SQDIFF)
                i, j = np.unravel_index(fit.argmin(), fit.shape)
                ring = ~(cv2.dilate(first[5].astype(np.uint8), np.ones((5, 5), np.uint8), iterations=3) > 0)[max(y - 30, 0):y + 31, max(x - 30, 0):x + 31]
                wood = here(began[max(y - 30, 0):y + 31, max(x - 30, 0):x + 31])[ring]
                look = np.median(here(now[i:i + 17, j:j + 17]).reshape(-1, 3), 0)
                bare = len(wood) > 100 and np.linalg.norm(look - np.median(wood, 0)) < .5 * np.linalg.norm(look - np.median(here(old).reshape(-1, 3), 0))         # where it lay there is table now
                self.log(event="remembered", tip=tip, change=change, bare=bare)
                if change >= 47 or bare:                                         # it lies elsewhere now: what still sticks out there is a crease
                    todo = [q for q in todo if q[2] != side or side not in tries or q[5] * CELL > .6 * L * CELL and np.hypot(*(at(q[3]) - tip)) < .11]        # (unless it slipped out of the fingers and lies out almost as before)
                elif not any(q[2] == side for q in todo):
                    todo.append((tries.get(side, 0), -tip[1], side, a0, r0, L))
            if not todo:
                break
            n, _, side, tip, root, L = min(todo, key=lambda q: q[:2])
            tries[side] = n + 1
            inward = tip + (root - tip) / max(L, 1e-6) * (.018 + .012 * n) / CELL        # a little inside the edge
            to = c + u * min((root - c) @ u, .6 * h) - v * side * min(L - abs((root - c) @ v) + .035 / CELL, .65 * w)               # it falls back a little when let go
            across = (tip - root)[::-1] * [1, -1]
            g = self.pinch(at(inward), at(to), not_along=across)
            self.log(event="limb", tip=at(inward), to=at(to), arm=g and g["arm"], again=n)
            if g:
                self.carry(g)
            self.home()
            yield
            yield from self.scene()
        ends = [(e - at([0, 0])) / CELL for e in first[4]]                        # the two corners of the far end
        low = [e + (c - e) / np.linalg.norm(c - e) * .022 / CELL for e in ends]
        up = [e + u * 1.35 * h for e in ends]
        k = sorted((0, 1), key=lambda i: at(low[i])[0])
        g = [self.pinch(at(low[i]), at(up[i]), (arm,), not_along=u) for i, arm in zip(k, ARMS)]
        self.log(event="double", corners=[at(low[i]) for i in k], to=[at(up[i]) for i in k], both=[x is not None for x in g])
        if all(g):
            n = max(len(self.queue), 0)
            together(self, lambda: self._carry("left", g[0]), "left", lambda: self._carry("right", g[1]), "right")
        else:
            for i in k:
                x = self.pinch(at(low[i]), at(up[i]), not_along=u)
                if x:
                    self.carry(x)
        self.home()
        yield
