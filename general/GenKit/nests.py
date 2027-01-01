"""Things that each have a recess of their own in a tray or case: "put each tool into its matching place in the toolbox".

The hands look straight down on the tray from many places, which gives its relief; what lies beside it is outlined from above as well. A thing belongs where
it can sink in deepest with nearly all of its outline; all of them together, because no two can have the same place.

What this takes for granted:
- Every thing lies turned by no more than about 8 degrees against its recess (`arrange` tries -8 to 8 degrees and prefers 0). One that lies askew gets a wrong place. Only
  what was dropped is looked at in all directions (`known_again`).
- The tray is not turned and has vertical walls of up to 6 cm. It was the very same toolbox in all practice runs: weights and limits here (humps of at most 10 cm2,
  evidence of .2, walls counted 1.5 times, recesses deeper than what lies beside them) were chosen on it and were never tried on another tray.
- The middle of an outline is near the middle of the weight, which is not so for a thing with one heavy end."""
import itertools
import re

import cv2
import numpy as np

from . import kin, mind
from .base import ARMS, ASIDE, TABLE, expm, grasp_R, grip, solve, together

OWN = re.compile(r"\b(match\w*|correspond\w*|respective|designated|dedicated|assigned|proper|own|fitting)\b[\w\s]*\b(positions?|places?|slots?|recess(?:es)?|spots?|compartments?|cut-?outs?|grooves?|locations?|nests?)\b", re.I)
TRAYS = {"toolbox", "box", "case", "tray", "organizer", "kit", "caddy", "container", "insert", "holder"}
STEP = .0015
TOP = .06


def disc(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def over(img, cam, X, Y, Z, border=0):
    """What a picture shows at the points (X, Y, Z above the table), and where it shows anything."""
    uv = cam.project(np.stack([X, Y, TABLE + Z], -1).reshape(-1, 3)).reshape(*X.shape, 2).astype(np.float32)
    h, w = img.shape[:2]
    return cv2.remap(img, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR, borderValue=border), (uv[..., 0] > 4) & (uv[..., 0] < w - 5) & (uv[..., 1] > 4) & (uv[..., 1] < h - 5)


def relief(V, X, Y, H=np.arange(0, .058, .002), win=(7, 13), keep=.7, apart=(.04, .2), soft=.1, jump=.7, flat=2.):
    """Height map (above the table) from pictures V = [(rgb, free of fingers, camera)] taken from above: at the right height they agree. Only the better pairs
    of pictures count, since walls hide things in some; steps in height are cheaper where the picture has an edge."""
    G = [cv2.GaussianBlur(cv2.cvtColor(v[0], cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), .7) for v in V]
    F, at = [v[1].astype(np.float32) for v in V], np.array([v[2].pos for v in V])
    pairs = [(i, j) for i in range(len(V)) for j in range(i) if apart[0] < np.linalg.norm(at[i] - at[j]) < apart[1]]
    if not pairs:
        return None
    C, guide = np.empty((*X.shape, len(H)), np.float32), np.zeros(X.shape, np.float32)
    for a, h in enumerate(H):
        W = []
        for v, g, f in zip(V, G, F):
            w, ok = over(g, v[2], X, Y, np.full_like(X, h))
            W.append((w, cv2.erode((ok & (over(f, v[2], X, Y, np.full_like(X, h))[0] > .5)).astype(np.float32), np.ones((win[0], win[0])))))
        total = 0
        for k in win:
            blur = lambda x, k=k: cv2.GaussianBlur(x, (k, k), 0)
            M = []
            for w, o in W:
                m = blur(w)
                M.append((w, m, np.sqrt(np.maximum(blur(w * w) - m * m, 0) + flat * flat), o))
            Q = np.stack([np.where(M[i][3] * M[j][3] > 0, (blur(M[i][0] * M[j][0]) - M[i][1] * M[j][1]) / (M[i][2] * M[j][2]), -9) for i, j in pairs])
            Q = -np.sort(-Q, 0)
            n = (Q > -5).sum(0)
            m = np.maximum(np.ceil(n * keep), 1).astype(int)
            total = total + np.take_along_axis(np.cumsum(np.where(Q > -5, Q, 0), 0), (m - 1)[None], 0)[0] / m
        C[..., a] = np.where(n >= 3, 1 - total / len(win), .9)
        if a == len(H) // 3:
            guide = np.nan_to_num(np.nanmedian(np.stack([np.where(o > 0, w, np.nan) for w, o in W] + [np.zeros_like(W[0][0])]), 0))

    def sweep(c, g):
        L = c.copy()
        for r in range(1, len(c)):
            p = L[r - 1]
            m = p.min(-1, keepdims=True)
            q = np.minimum(p, m + soft + jump * np.exp(-g[r - 1] / 8.)[:, None])
            q = np.minimum(q, np.pad(p, ((0, 0), (1, 0)), constant_values=9)[:, :-1] + soft)
            L[r] = c[r] + np.minimum(q, np.pad(p, ((0, 0), (0, 1)), constant_values=9)[:, 1:] + soft) - m
        return L

    gy, gx, U = np.abs(np.diff(guide, axis=0)), np.abs(np.diff(guide, axis=1)).T, C.transpose(1, 0, 2)
    S = sweep(C, gy) + sweep(C[::-1], gy[::-1])[::-1] + (sweep(U, gx) + sweep(U[::-1], gx[::-1])[::-1]).transpose(1, 0, 2)
    Z = proven(settled(cv2.medianBlur(H[S.argmin(-1)].astype(np.float32), 5)), C, H)
    return Z, doubted(Z, C, H)


def settled(Z, peak=1.5e-4, pit=1e-4, H=np.arange(0, .06, .002)):
    """Without tiny peaks and pits: these are mistakes."""
    Z = Z.copy()
    for least, up in ((peak, True), (pit, False)):
        for h in (H if up else H[::-1]):
            n, lab, st, _ = cv2.connectedComponentsWithStats(((Z > h + .001) if up else (Z < h - .001)).astype(np.uint8), connectivity=4)
            bad = np.flatnonzero(st[:, 4] * STEP * STEP < least)
            bad = bad[bad > 0]
            if len(bad):
                Z[np.isin(lab, bad)] = h
    return Z


def proven(Z, C, H, least=.2, most=1e-3):
    """Without smaller humps that the pictures hardly prefer to the ground around them: gloss on a smooth floor moves with the camera and looks like one."""
    Z, near = Z.copy(), lambda h: C[..., max(0, int(np.searchsorted(H, h - .003))):int(np.searchsorted(H, h + .003))].min(-1)
    for v in np.arange(.012, .05, .004)[::-1]:
        n, lab, st, _ = cv2.connectedComponentsWithStats((Z > v).astype(np.uint8), connectivity=4)
        for i in range(1, n):
            x, y, w, h, a = st[i]
            if a * STEP * STEP > most or x < 3 or y < 3 or x + w > Z.shape[1] - 3 or y + h > Z.shape[0] - 3:
                continue
            m = (lab == i).astype(np.uint8)
            ring = (cv2.dilate(m, disc(5)) > 0) & ~(cv2.dilate(m, disc(1)) > 0)
            floor, top, m = float(np.median(Z[ring])), float(np.median(Z[m > 0])), m > 0
            if top - floor > .005 and np.median((near(floor) - near(top))[m]) < least:
                Z[m] = floor
    return Z


def doubted(Z, C, H, least=.2, rad=10, win=7):
    """The same point by point: whatever the pictures do not clearly prefer to the lowest ground close by is taken as ground. Too bold for finding a place, good for its exact position."""
    Z, (I, J), E = Z.copy(), np.indices(Z.shape), np.pad(C, ((0, 0), (0, 0), (1, 1)), constant_values=9)
    E, at = np.minimum(np.minimum(E[..., :-2], E[..., 1:-1]), E[..., 2:]), lambda z: np.clip(np.round((z - H[0]) / (H[1] - H[0])).astype(int), 0, len(H) - 1)
    for _ in range(2):
        low = cv2.erode(cv2.medianBlur(Z.astype(np.float32), 5), disc(rad))
        sure = cv2.blur((E[I, J, at(low)] - E[I, J, at(Z)]).astype(np.float32), (win, win))
        bad = cv2.morphologyEx(((sure < least) & (Z - low > .005)).astype(np.uint8), cv2.MORPH_OPEN, disc(1)) > 0
        Z[bad] = low[bad]
    return settled(Z)


def fine(Z, m, c, reach=14):
    """The place c = (height, turn, row, column, outline, bottom) to the millimetre; m: the outline as it lies now."""
    m = turned(m, c[1]) if c[1] else m
    h = m.shape[0] // 2 + reach
    A, K = np.pad(Z, h, constant_values=TOP)[c[2]:c[2] + 2 * h + 1, c[3]:c[3] + 2 * h + 1].astype(np.float32), m.astype(np.float32)
    M = np.pad(m, 12)
    ring = (cv2.dilate(M, disc(9)) - cv2.dilate(M, disc(2)))[12:-12, 12:-12].astype(np.float32)
    f = lambda x, k: cv2.matchTemplate(x, k, cv2.TM_CCORR) / max(k.sum(), 1)
    s = .06 * f(np.clip((A - .014) / .014, 0, 1), K) + .3 * f(np.minimum(A, .045), K) - .5 * f(np.minimum(A, .035), ring)
    u, v = np.unravel_index(s.argmin(), s.shape)
    return (c[0], c[1], c[2] + u - reach, c[3] + v - reach, m, c[5])


def tinted(rgb, free, lit):
    """What has another tint than the table in a picture from above: shadows do not change a tint. lit: the same by brightness, for a table without a tint."""
    L = cv2.GaussianBlur(np.log(rgb.astype(np.float32) + 6), (0, 0), .8)
    F = np.stack([L[..., 0] - L[..., 1], L[..., 1] - L[..., 2]], -1)
    bare = free & ~(cv2.dilate(lit.astype(np.uint8), disc(12)) > 0)
    if bare.sum() < 5000:
        bare = free
    c = np.median(F[bare], 0)
    tint = float(np.hypot(*c))
    if tint < .25:
        return lit
    u = c / tint                                                 # the grain makes the tint stronger and weaker, but it does not vanish as on black, grey and white things, nor turn into another
    along, across = F @ u, np.abs(F @ np.array([-u[1], u[0]]))
    return ((along < .42 * tint) | (across > max(.2, 5 * float(np.median(across[bare]))))) & free


def turned(m, a):
    c = (m.shape[0] - 1) / 2
    return (cv2.warpAffine(m.astype(np.float32), cv2.getRotationMatrix2D((c, c), np.degrees(-a), 1), m.shape[::-1]) > .5).astype(np.uint8)


def mean_under(Z, k, cap):
    h = k.shape[0] // 2
    return cv2.filter2D(np.pad(np.minimum(Z, cap), h, constant_values=cap).astype(np.float32), -1, k.astype(np.float32), borderType=cv2.BORDER_CONSTANT)[h:-h, h:-h] / k.sum()


def sink(Z, k, shares, cap=TOP):
    """Height at which an outline k comes to rest with its middle at each place: so much of it lies over lower ground (the mean for several shares)."""
    h, n, K = k.shape[0] // 2, k.sum(), k.astype(np.float32)
    A, out = np.pad(np.minimum(Z, cap), h, constant_values=cap).astype(np.float32), np.full((len(shares), *Z.shape), cap)
    for v in np.arange(0, cap, .002)[::-1]:
        f = cv2.filter2D((A <= v + .001).astype(np.float32), -1, K, borderType=cv2.BORDER_CONSTANT)[h:-h, h:-h] / n
        for o, s in zip(out, shares):
            o[f >= s] = v
    return out.mean(0)


def fitting(Z, k, near=2, far=9, walls=1.):
    """How badly an outline fits at each place: a recess made for it is low all over, and its walls stand close around it; an open channel has no walls."""
    M = np.pad(k, far + 3)
    ring = (cv2.dilate(M, disc(far)) - cv2.dilate(M, disc(near)))[far + 3:-far - 3, far + 3:-far - 3]
    return sink(Z, k, (.97, .93, .88)) + .5 * mean_under(Z, k, .045) - walls * mean_under(Z, ring, .035) + (walls - 1) * .035


def arrange(Z, low, masks, turns, most=40, shared=.02, turn=0.):
    """The best places for all the outlines together: [(height, turn, row, column, outline)] or None."""
    L = []
    for m in masks:
        c = []
        for a in turns:
            k = turned(m, a)
            s = (fitting(Z, k, walls=2.) + fitting(low, k)) / 2     # the careful map invents humps in some recesses, the bold one digs holes into walls
            z = sink(Z, k, (.75,))               # z: where its bottom will be, on the floor of the recess
            pits = np.argwhere((s <= cv2.erode(s.astype(np.float32), np.ones((13, 13))) + 1e-7) & (s < .05))        # the bottom of each basin, not many places around the deepest one
            for u, v in pits[s[tuple(pits.T)].argsort()[:14]]:
                c.append((float(s[u, v]) * 1000 + turn * abs(a), a, int(u), int(v), k, float(z[u, v])))
        L.append(sorted(c, key=lambda t: t[0])[:most])
    order, best = sorted(range(len(L)), key=lambda i: -int(L[i][0][4].sum())), [1e9, None]

    def rec(q, taken, cost, chosen):
        if q == len(order):
            best[:] = [cost, list(chosen)]
            return
        for c in L[order[q]]:
            if cost + c[0] + sum(L[i][0][0] for i in order[q + 1:]) >= best[0]:
                break
            h = c[4].shape[0] // 2
            t = np.pad(taken, h)
            w = t[c[2]:c[2] + 2 * h + 1, c[3]:c[3] + 2 * h + 1]
            if (w * c[4]).sum() <= shared * c[4].sum():
                w |= c[4]
                rec(q + 1, t[h:-h, h:-h], cost + c[0], chosen + [c])
    rec(0, np.zeros(Z.shape, np.uint8), 0., [])
    return None if best[1] is None else (best[0], [best[1][order.index(i)] for i in range(len(L))])


class Nester:
    held_wrong = ()          # where and how a hand took hold in vain

    def nests(self, acts, text):
        """The act that gives each of several things a place of its own in a tray, or None."""
        A = [a for a in acts if a.do == "place"]
        if len(A) != 1 or any(a.do not in ("place", "reset") for a in acts) or A[0].on is None or A[0].on.noun not in TRAYS or len(A[0].things) != 1 or OWN.search(text) is None:
            return None
        return A[0]

    # ---------- seeing ----------
    def beside_tray(self, c, h):
        """What lies beside the tray: [(centre, half size)], each thing once."""
        out = []
        for t in sorted((t for t in self.table if t.mask is not None), key=lambda t: -t.mask.sum()):
            y, x = np.nonzero(t.mask)
            P = kin.unproject(np.c_[x, y].astype(float), TABLE + .01)[:, :2]
            a, b = P.min(0), P.max(0)
            m, s = (a + b) / 2, (b - a) / 2
            if (np.abs(m - c) < h + .01).all() or not .012 < s.max() < .16 or abs(m[0]) > .58 or not -.42 < m[1] < .24:
                continue
            if all((np.abs(m - o[0]) > o[1]).any() for o in out):
                out.append((m, s))
        return out

    def from_hand(self, arm):
        v = self.wrist_view(arm)
        rgb, free = self.picture(f"cam_{arm}_wrist"), ~(cv2.dilate((mind.FINGERS[..., ARMS.index(arm)] > 0).astype(np.uint8), np.ones((9, 9))) > 0)
        return rgb, free, v.cam, tinted(rgb, free, v.fg)

    def from_above(self, c, h, R, all_=True):
        """Pictures of the tray from many places and one of each thing beside it, both hands at once: (views, {number of the thing: view})."""
        d = lambda v: np.array([np.r_[v[0] + v[1] * np.array([i, j]), TABLE + .02] for i in (-1, 1) for j in (-1, 1)])
        tray = [d((c + h * np.array(o), h * k)) for o, k in (((0, 0), 1.), ((-.5, 0), .55), ((.5, 0), .55), ((0, .5), .55), ((0, -.5), .55), ((-.5, .5), .5), ((.5, .5), .5), ((-.5, -.5), .5), ((.5, -.5), .5))] if all_ else []
        jobs = {"left": [], "right": []}
        for i, (m, s) in enumerate(R):
            jobs["left" if m[0] < c[0] else "right"].append((i, d((m, np.maximum(s + .01, .12))), d((m, np.maximum(s + .01, .08))), d((m, s + .005))))          # it may be longer than it looked: a shiny shaft does not show on every table
        main = min(ARMS, key=lambda a: len(jobs[a]))
        other = "left" if main == "right" else "right"
        todo = {main: [(None, P) for P in tray] + jobs[main], other: jobs[other]}
        V, W = [], {}
        while any(todo.values()):
            go = {}
            for a in ARMS:
                if todo[a]:
                    w = next((w for w in (self.overlook(P, (a,), .03 if todo[a][0][0] is not None else .05) for P in todo[a][0][1:]) if w is not None), None)
                    if w is None:
                        self.log(event="cannot_see_from_above", arm=a, what=todo[a][0][0])
                        todo[a].pop(0)
                        continue
                    go[a] = w[2]
            if len(go) == 2 and np.linalg.norm(kin.fk("left", go["left"])[0][:2] - kin.fk("right", go["right"])[0][:2]) < .17:
                del go[other]
            if not go:
                continue
            f = {a: (lambda a=a: (self.joints(a, go[a], 1.), self.hold(a, 1., 4))) for a in go}
            for a in ARMS:
                if a not in go and not todo[a] and np.abs(self.last()[0][a] - ASIDE[a]).max() > .05:
                    f[a] = lambda a=a: self.joints(a, ASIDE[a], 1.)
            if len(f) == 2:
                together(self, f["left"], "left", f["right"], "right")
            else:
                next(iter(f.values()))()
            yield
            for a in go:
                i, v = todo[a].pop(0)[0], self.from_hand(a)
                if i is None:
                    V.append(v)
                else:
                    W[i] = v
        return V, W

    def outline_of(self, v, m, s):
        """(grid mask with its middle in the centre of it, that middle) of the thing that lies at m, from a picture from above."""
        n = int(.24 / STEP)
        a = np.arange(-n, n + 1) * STEP
        X, Y = np.meshgrid(m[0] + a, m[1] + a)
        f, ok = over(v[3].astype(np.float32), v[2], X, Y, np.full_like(X, .012))
        f = cv2.morphologyEx(((f > .5) & ok).astype(np.uint8), cv2.MORPH_OPEN, disc(2))
        k, lab, st, _ = cv2.connectedComponentsWithStats(f)
        at = (np.abs(X - m[0]) < s[0]) & (np.abs(Y - m[1]) < s[1])
        near = [i for i in range(1, k) if st[i, 4] > 80 and (at & (lab == i)).sum() > .2 * min(st[i, 4], at.sum() / 2) and max(st[i, 2:4]) * STEP < .3]
        if not near:
            return None
        i = max(near, key=lambda i: st[i, 4])
        q = cv2.morphologyEx(np.pad((lab == i).astype(np.uint8), 8), cv2.MORPH_CLOSE, disc(3))[8:-8, 8:-8].copy()
        cv2.drawContours(q, cv2.findContours(q, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, 1, -1)
        y, x = np.nonzero(q)
        c = np.array([x.min() + x.max(), y.min() + y.max()]) / 2
        q = cv2.warpAffine(q, np.float32([[1, 0, n - round(c[0])], [0, 1, n - round(c[1])]]), q.shape[::-1])
        k = n - int(.16 / STEP)
        return q[k:-k, k:-k], m + (np.round(c) - n) * STEP

    @staticmethod
    def overlaps(o, p):
        y, x = np.nonzero(o[0])
        n = o[0].shape[0] // 2
        q = np.round(np.c_[x, y] - n + (o[1] - p[1]) / STEP).astype(int) + n
        q = q[((q >= 0) & (q <= 2 * n)).all(1)]
        return p[0][q[:, 1], q[:, 0]].sum() > .3 * len(y)

    # ---------- acting ----------
    def nest_grasps(self, m, p, c, Z, X, Y):
        """Ways to hold the thing m (middle at p) and to put it to its place c: poses and costs."""
        n = m.shape[0] // 2
        y, x = np.nonzero(m)
        P = (np.c_[x, y] - n) * STEP
        mid = P.mean(0)                                                    # held far from the middle of its weight a thing turns over and slides out
        e = np.linalg.eigh(np.cov((P - mid).T))[1]
        t, a = np.array([X[0, c[3]], Y[c[2], 0]]), c[1]
        T = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        h = lambda q: Z[np.clip(np.round((q[..., 1] - Y[0, 0]) / STEP).astype(int), 0, Z.shape[0] - 1), np.clip(np.round((q[..., 0] - X[0, 0]) / STEP).astype(int), 0, Z.shape[1] - 1)]
        own = lambda q: m[np.clip(np.round(q[..., 1] / STEP).astype(int) + n, 0, 2 * n), np.clip(np.round(q[..., 0] / STEP).astype(int) + n, 0, 2 * n)] > 0
        out = []
        for w0 in np.deg2rad(np.arange(0, 180, 5)):
            base = np.arctan2(e[1, 0], e[0, 0]) + w0                            # the fingers open along this line
            o = np.array([np.cos(base), np.sin(base)])
            d = np.array([-o[1], o[0]])
            S, B = (P - mid) @ d, (P - mid) @ o
            for s in np.arange(S.min() + .008, S.max() - .007, .003):
                b = B[np.abs(S - s) < .007]
                if len(b) < 10:
                    continue
                wide, g = np.ptp(b), mid + d * s + o * (b.min() + b.max()) / 2
                u = np.linspace(b.min(), b.max(), 24) - (b.min() + b.max()) / 2
                if wide > .074 or wide < .006 or own(g + u[:, None] * o).mean() < .6:
                    continue
                op = min(wide / 2 + .010, .043)
                E = [B[np.abs(S - s - j) < .002] for j in (-.008, -.004, 0, .004, .008)]
                E = np.array([(q.min(), q.max()) for q in E if len(q)])
                slant = float(np.ptp(E, 0).sum()) + .01 * (5 - len(E))                # the fingers want two sides that run alongside each other
                F = np.array([(j, q.min(), q.max()) for j in np.arange(-.008, .0081, .002) for q in [B[np.abs(S - s - j) < .0012]] if len(q)])
                alone = sum(1 - np.ptp(F[v <= v.min() + .0015, 0]) / .016 for v in (F[:, 1], -F[:, 2])) / 2       # a finger that touches it at one point only lets it turn: at both ends of a waist or along a straight side it can not
                wedge = abs(np.polyfit(F[:, 0], F[:, 2] - F[:, 1], 1)[0]) if len(F) > 4 else 1.       # between sides that run together the fingers push it out
                twist = abs(np.polyfit(np.arange(len(E)) * .004, E.mean(1), 1)[0]) if len(E) > 2 else .5   # and square to them, otherwise they turn it
                f = np.array([g + k * (op + r) * o + j * d for k in (-1, 1) for r in (0, .006, .012) for j in (-.010, 0, .010)])
                hit = own(f[:, None] * 1.).mean()
                f = np.array([g + k * (wide / 2 + r) * o + j * d for k in (-1, 1) for r in (.002, .008, .016) for j in (-.010, 0, .010)])
                floor = float(np.sort(h((f - 0) @ T.T + t))[-3])
                far = np.linalg.norm(g - mid)
                for low in (.002, .0045, .007):                            # higher up the fingers ride over a rounded edge
                    lift = max(.003, floor + .002 - c[5] - low)
                    cost = 10 * far + 60 * max(0, far - .004) + 100 * max(0, far - .008) + 25 * max(0, lift + low - .010) + 3 * hit + 12 * slant + .7 * alone + 2 * wedge + 3 * twist + 30 * max(0, wide - .042) + 40 * (low - .002)
                    out.append(dict(g=g, o=o, d=d, op=op, wide=wide, low=low, lift=lift, cost=cost))
        out = sorted(out, key=lambda k: k["cost"])
        ax = e[:, -1]                                                      # where to press it down afterwards: towards both ends
        r = (P - mid) @ ax
        press = [P[np.abs(r - v).argsort()[:60]].mean(0) for v in (.7 * r.max(), .7 * r.min())]
        for v in (e[:, 0], -e[:, 0]):                                      # and on its sides, otherwise it may stay rolled over
            r = (P - mid) @ v
            if r.max() > .012:
                press.append(P[np.linalg.norm(P - mid - .8 * (P[r.argmax()] - mid), axis=1).argmin()])
        press = [np.r_[t + T @ q, TABLE + c[5]] for q in press]
        C = []
        for k in out[:60]:
            for sg, tilt in itertools.product((1, -1), np.deg2rad((0, -20, 20, -38, 38))):
                M0 = grasp_R(sg * np.r_[k["o"], 0], np.r_[k["d"], 0] * (1 if tilt >= 0 else -1), abs(tilt))
                if k["low"] < .010 * np.sin(abs(tilt)) - .002:                       # the corner of a leaning finger would be in the table
                    continue
                M1 = expm(np.array([0, 0, 1.]) * a) @ M0
                A, E = np.r_[p + k["g"], TABLE + k["low"]], np.r_[t + T @ k["g"], TABLE + c[5] + k["low"] + k["lift"]]
                again = 2. * sum(np.linalg.norm(A - q) < .012 and np.trace(M0.T @ M) > 2.6 for q, M in self.held_wrong)
                for up in (.20, .15, .11):                          # one end may hang down, and has to get over the rim
                    C.append(dict(k, press=press, cost=k["cost"] + .6 * abs(tilt) + 4 * max(0, abs(tilt) - .36) + again + 6 * (.20 - up), up=up, tilt=tilt,
                                  path=[(A + [0, 0, .09], M0), (A, M0), (A + [0, 0, up], M0), (E + [0, 0, up - .02], M1), (E, M1)]))
        return C

    def nest_plan(self, C):
        best = None
        for arm in ARMS:
            ok, q, cost = np.ones(len(C), bool), None, np.array([c["cost"] for c in C])
            for k in range(5):
                z, good = solve(arm, np.array([c["path"][k][0] for c in C]), np.array([c["path"][k][1] for c in C]), *([] if q is None else [[q]]))
                if q is None:
                    cost = cost + .15 * np.abs(z - self.last()[0][arm]).max(1)
                else:
                    j = np.abs(z - q).max(1)
                    good &= j < (2.6 if k == 3 else 1.2)
                    cost = cost + .1 * j
                ok &= good
                q = z
            if ok.any():
                i = int(np.where(ok, cost, 99).argmin())
                if best is None or cost[i] < best["cost"]:
                    best = dict(C[i], arm=arm, cost=float(cost[i]))
        return best

    def nest_go(self, b):
        """Take it, and say whether the fingers hold something; then put it down."""
        arm, P, op = b["arm"], b["path"], grip(b["op"])
        o = "right" if arm == "left" else "left"
        if np.abs(self.last()[0][o] - ASIDE[o]).max() > .05:
            self.joints(o, ASIDE[o], 1.)
        self.joints(arm, solve(arm, [P[0][0]], [P[0][1]])[0][0], op)
        self.line(arm, *P[1], op, .018)
        self.hold(arm, op, 2)
        for f in np.linspace(op, 0, 5)[1:]:
            self.hold(arm, float(f), 1)
        self.hold(arm, 0., 6)
        self.line(arm, P[1][0] + [0, 0, .03], P[1][1], 0., .006)
        self.hold(arm, 0., 2)
        yield
        b["held"] = .088 * float(np.ravel(self.obs["state"][f"{arm}_ee_joint_state"])[0])
        if b["held"] < .002:
            self.line(arm, *P[0], op, .02)
            return False
        self.line(arm, *P[2], 0., .016)
        yield
        if .088 * float(np.ravel(self.obs["state"][f"{arm}_ee_joint_state"])[0]) < .002:
            b["still"] = 0.
            return False
        self.line(arm, *P[3], 0., .022)
        self.line(arm, P[4][0] + [0, 0, .04], P[4][1], 0., .020)
        self.line(arm, *P[4], 0., .010)
        here = lambda: kin.fk(arm, np.asarray(self.obs["state"][f"{arm}_arm_joint_state"], float))[0][2]
        z = P[4][0][2]
        while z - .004 > TABLE + b["low"] + .003:                          # the floor may be lower than it looked: on until something resists
            z -= .004
            self.line(arm, np.r_[P[4][0][:2], z], P[4][1], 0., .010)
            self.hold(arm, 0., 1)
            yield
            if here() - z > .004:
                break
        b["down"] = round(float(P[4][0][2] - here()), 4)
        self.hold(arm, 0., 2)
        yield
        b["still"] = .088 * float(np.ravel(self.obs["state"][f"{arm}_ee_joint_state"])[0])
        out = grip(min(b["op"] + .003, .043))
        self.hold(arm, out, 5)
        self.line(arm, P[4][0] + [0, 0, .09], P[4][1], out, .025)
        if b["still"] > .002 and self.t < 800:
            b["tops"] = yield from self.press_in(arm, b["press"])
        return b["still"] > .002

    def press_in(self, arm, Q):
        """Press on a thing that was let go over its recess, at every point of Q in turn, until it does not give way any more; the heights reached."""
        W = [(kin.fk(arm, self.last()[0][arm])[1], 0.)] + [(grasp_R(np.array([np.cos(w), np.sin(w), 0]), np.array([-np.sin(w), np.cos(w), 0]), b), b) for w in np.deg2rad(np.arange(0, 360, 30)) for b in np.deg2rad((0, 20, 38, 52))]
        low = max(-.006, .015 - (Q[0][2] - TABLE))                         # below the floor as it looked, which is often too high: a thing may be rolled over by little
        z, good = solve(arm, np.array([q + [0, 0, u] for q in Q for _ in W for u in (low, .05)]), np.array([R for _ in Q for R, _ in W for _ in (0, 1)]))
        far = np.abs(z - self.last()[0][arm]).max(1).reshape(len(Q), len(W), 2).max(2) + np.array([b for _, b in W]) + 99 * ~good.reshape(len(Q), len(W), 2).all(2)
        ways, tops = [(q, W[k][0]) for q, k, v in zip(Q, far.argmin(1), far.min(1)) if v < 2.6], []
        here = lambda: kin.fk(arm, np.asarray(self.obs["state"][f"{arm}_arm_joint_state"], float))[0][2]
        for q, M in ways:
            self.line(arm, q + [0, 0, .05], M, 0., .035)
            self.line(arm, q + [0, 0, low], M, 0., .015)
            self.hold(arm, 0., 1)
            yield
            tops.append(round(float(here() - q[2]), 4))
            self.line(arm, q + [0, 0, .05], M, 0., .035)
        return tops

    @staticmethod
    def known_again(o, things):
        """Which of the things an outline is, and how it is turned now: the thing to be taken from there, or None."""
        n, best = o[0].shape[0] // 2, None
        for m, _, c, name in things:
            for r in np.deg2rad(np.arange(0, 360, 10)):
                q = turned(m, r)
                y, x = np.nonzero(q)
                s = np.array([x.min() + x.max(), y.min() + y.max()]) / 2 - n
                q2 = cv2.warpAffine(q, np.float32([[1, 0, -round(s[0])], [0, 1, -round(s[1])]]), q.shape[::-1])
                v = ((q2 > 0) & (o[0] > 0)).sum() / ((q2 > 0) | (o[0] > 0)).sum()
                if best is None or v > best[0]:
                    best = v, (q, o[1] - np.round(s) * STEP, (c[0], c[1] - r, *c[2:]), name)
        return best[1] if best[0] > .5 else None

    def nest_all(self, things, Z, X, Y):
        left, tries = list(range(len(things))), 0
        while left and tries < len(things) + 2 and self.t < 800:
            tries += 1
            P = {i: self.nest_plan(self.nest_grasps(things[i][0], things[i][1], things[i][2], Z, X, Y)) for i in left}
            i = min(left, key=lambda i: 99 if P[i] is None else P[i]["cost"])
            b = P[i]
            if b is None:
                self.log(event="no_way", left=left)
                break
            ok = yield from self.nest_go(b)
            self.log(event="nest", ok=ok, thing=things[i][1], **{k: b.get(k) for k in ("arm", "cost", "g", "wide", "low", "lift", "up", "tilt", "held", "still", "down", "tops")})
            if not ok:
                self.held_wrong = [*self.held_wrong, b["path"][1]]
            if ok or b["held"] >= .002 or tries > len(things):
                left.remove(i)

    def do_nest(self, a):
        """Returns False when the picture shows no such thing."""
        yield from self.clear_scene()
        big = [t for t in self.table if t.mask is not None and max(t.axes[:2]) > .15 and min(t.axes[:2]) > .1]
        if not big:
            return False
        t = max(big, key=lambda t: t.mask.sum())
        y, x = np.nonzero(t.mask)
        Q = kin.unproject(np.c_[x, y].astype(float), TABLE + .04)[:, :2]
        c, h = (Q.min(0) + Q.max(0)) / 2, (Q.max(0) - Q.min(0)) / 2
        R = self.beside_tray(c, h)
        self.log(event="tray", c=c, h=h, loose=R)
        if len(R) < 2:
            return False
        V, W = yield from self.from_above(c, h, R)
        X, Y = np.meshgrid(np.arange(c[0] - h[0], c[0] + h[0], STEP), np.arange(c[1] - h[1], c[1] + h[1], STEP))
        Z = relief(V, X, Y) if len(V) > 3 else None
        if Z is None:
            return False
        b = int(.006 / STEP)
        for z in Z:
            z[:b], z[-b:], z[:, :b], z[:, -b:] = TOP, TOP, TOP, TOP
        Z, low = Z
        O = {i: self.outline_of(v, *R[i]) for i, v in W.items()}
        O = sorted((o for o in O.values() if o is not None), key=lambda o: -o[0].sum())
        O = [o for i, o in enumerate(O) if all(np.linalg.norm(o[1] - p[1]) > .03 and not self.overlaps(o, p) for p in O[:i])]          # each thing once
        fat = [cv2.erode(cv2.dilate(o[0], disc(1)), disc(2)) for o in O]
        K = None
        for shared in (.02, .06, .15) if O else ():
            K = K or arrange(Z, low, fat, np.deg2rad((-8, -4, 0, 4, 8)), shared=shared, turn=20.)
        if self.dump:
            np.savez_compressed(f"{self.dump}_nests.npz", Z=Z, X=X, Y=Y, M=np.array([o[0] for o in O]), at=np.array([o[1] for o in O]), to=np.array([]) if K is None else np.array([[X[0, k[3]], Y[k[2], 0], k[1], k[5]] for k in K[1]]))
        self.log(event="nests", things=[dict(at=o[1], area=float(o[0].sum() * STEP * STEP)) for o in O], cost=K and K[0], to=K and [[X[0, k[3]], Y[k[2], 0], k[1], k[5], k[0]] for k in K[1]])
        if K is None:
            return False
        things = [(o[0], o[1], fine(low, o[0], K[1][i]), o[0]) for i, o in enumerate(O)]
        yield from self.nest_all(things, Z, X, Y)
        for _ in range(2):                                         # what fell beside the tray on the way: once more
            if self.t > 740:
                break
            yield from self.clear_scene()
            R = [r for r in self.beside_tray(c, h) if max(r[1]) > .02][:3]
            if not R:
                break
            W = (yield from self.from_above(c, h, R, False))[1]
            again = sorted((o for o in (self.outline_of(v, *R[i]) for i, v in W.items()) if o is not None), key=lambda o: -o[0].sum())
            again = [o for i, o in enumerate(again) if all(np.linalg.norm(o[1] - p[1]) > .03 and not self.overlaps(o, p) for p in again[:i])]
            todo = [t for t in (self.known_again(o, things) for o in again) if t is not None]
            self.log(event="nests_again", seen=[o[1] for o in again], known=[t[1] for t in todo])
            if not todo:
                break
            yield from self.nest_all(todo, Z, X, Y)
        self.home()
        yield
        return True
