"""Striking: a stick with a thick head is picked up by its thin end and brought down on each of a row of things in turn.

What follows from the words: which end strikes (the thick one), what is struck (a row of like parts, however many), and in which order.
"""
import itertools

import cv2
import numpy as np

from . import eyes, kin
from .base import ARMS, SEEDS, expm, solve
from .broom import cross, ground

TABLE = .765
Z = np.array([0, 0, 1.])


def row_of(rgb, mask, z=.022):
    """Like parts side by side in one outline, each of one colour: dict(at, along, step, score) with the middle of each part, or None."""
    big = cv2.resize(rgb, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    c = big.astype(np.float32)
    top = c.max(2)
    m = cv2.resize(mask.astype(np.uint8), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST) > 0
    m &= (top > 60) & ((top - c.min(2)) > .45 * top)
    L = cv2.cvtColor(big, cv2.COLOR_RGB2LAB).astype(np.float32) * np.float32([.6, 1, 1])
    k3 = np.ones((3, 3), np.uint8)
    slope = np.linalg.norm(np.stack([cv2.dilate(L[..., j], k3) - cv2.erode(L[..., j], k3) for j in range(3)], 2), axis=2)
    best = None
    for lim in (6, 9, 12, 16, 21, 27, 35, 45):
        n, lab, st, _ = cv2.connectedComponentsWithStats((m & (slope < lim)).astype(np.uint8), connectivity=4)
        parts = []
        for i in range(1, n):
            if st[i, 4] < 60:
                continue
            y, x = np.nonzero(lab == i)
            P = kin.unproject(np.c_[x / 2, y / 2].astype(float), TABLE + z)[:, :2]
            (cx, cy), (w, h), a = cv2.minAreaRect(np.float32(P * 1000))
            if min(w, h) < 5 or max(w, h) < 1.6 * min(w, h):
                continue
            a = np.deg2rad(a + (90 if h > w else 0))
            parts.append((cx / 1000, cy / 1000, max(w, h) / 1000, min(w, h) / 1000, np.cos(a), np.sin(a), *np.median(L[y, x][:, 1:], 0)))
        if len(parts) < 3:
            continue
        Q = np.array(parts)
        vivid = np.linalg.norm(Q[:, 6:] - 128, axis=1)              # what frames the row is not as brightly coloured as the parts themselves
        Q = Q[vivid > .55 * np.median(vivid)]
        if len(Q) < 3:
            continue
        long = np.sort(Q[:, 2])[-(len(Q) + 1) // 2 - 1 if len(Q) > 3 else 0:].mean()
        Q = Q[(Q[:, 2] > .55 * long) & (Q[:, 2] < 1.7 * long)]
        if len(Q) < 3:
            continue
        A = Q[:, 4:6] * np.sign(Q[:, 4:6] @ Q[Q[:, 2].argmax(), 4:6])[:, None]
        along = np.median(A, 0) / np.linalg.norm(np.median(A, 0))
        Q = Q[A @ along > .9]
        if len(Q) < 3:
            continue
        u = np.array([along[1], -along[0]]) * np.sign(along[1] or 1.)
        Q = Q[np.argsort(Q[:, :2] @ u)]
        for _ in range(len(Q)):                                    # halves of one part, split by a highlight: closer than the others and of one colour
            gap, hue = np.diff(Q[:, :2] @ u), np.linalg.norm(np.diff(Q[:, 6:], axis=0), axis=1)
            k = np.flatnonzero((hue < 9) & (gap < .75 * max(np.percentile(gap, 75), .5 * (Q[:-1, 3] + Q[1:, 3]).max())) | (hue < 5) & ((hue < 5).mean() > .35) & ((hue > 14).mean() > .25))
            if len(k) == 0 or len(Q) < 4:
                break
            i = int(k[hue[k].argmin()])
            w = Q[i:i + 2, 3] / Q[i:i + 2, 3].sum()
            q = (Q[i:i + 2] * w[:, None]).sum(0)
            q[2:4], q[4:6] = [Q[i:i + 2, 2].max(), Q[i:i + 2, 3].sum()], Q[i, 4:6]
            Q = np.r_[Q[:i], q[None], Q[i + 2:]]
        gap = np.diff(Q[:, :2] @ u)
        step = float(np.median(gap))
        if step < .008:
            continue
        off = np.abs(gap / step - np.maximum(np.round(gap / step), 1))
        full = (Q[:, 2] * np.minimum(Q[:, 3], step)).sum() / (long * step * (1 + np.maximum(np.round(gap / step), 1).sum()))         # a highlight can split each of them lengthwise: whole ones fill the row better
        s = float(full * (off < .25).mean() * (np.round(gap / step) <= 1).mean() + .02 * min(len(Q), 5)) * (1. if np.median(Q[:, 3]) > .5 * step else .5) * float(np.exp(-3 * np.std(gap / step - np.maximum(np.round(gap / step), 1))))
        if best is None or s > best[0]:
            at = [Q[0, :2]]
            for q, g in zip(Q[1:, :2], gap):                       # one that did not show is where the spacing says
                n_ = max(1, int(round(g / step)))
                at += [at[-1] + (q - at[-1]) * k / n_ for k in range(1, n_)] + [q]
            best = s, np.array(at), along, step, float(np.median(vivid))
    if best is None or best[0] < .4:
        return None
    s, at, along, step, vivid = best
    u = np.array([along[1], -along[0]]) * np.sign(along[1] or 1.)
    p = (at - at.mean(0)) @ np.c_[u, along]                             # their middles lie on a line
    k = np.polyfit(p[:, 0], p[:, 1], 1)
    k = np.polyfit(*p[np.abs(p[:, 1] - np.polyval(k, p[:, 0])) < .012].T, 1) if (np.abs(p[:, 1] - np.polyval(k, p[:, 0])) < .012).sum() > 2 else k
    y, x = np.nonzero(m & (np.linalg.norm(L[..., 1:] - 128, axis=2) > .55 * vivid))        # the bright colours go on past the first or last one found: there are more
    q = (kin.unproject(np.c_[x / 2, y / 2].astype(float), TABLE + z)[:, :2] - at.mean(0)) @ np.c_[u, along]
    q = q[np.abs(q[:, 1] - np.polyval(k, q[:, 0])) < .012, 0]
    r = p[:, 0]
    full = lambda c: (np.histogram(q, np.linspace(c - .4 * step, c + .4 * step, 5))[0] > 8).mean() > .7
    for _ in range(4):
        if full(r[0] - step):
            r = np.r_[r[0] - step, r]
        if full(r[-1] + step):
            r = np.r_[r, r[-1] + step]
    # highlights and shade pull the found middles to one side; the change of colour from part to part does not: shift the row until each place holds one colour
    Y, X = np.nonzero(m)
    W = (kin.unproject(np.c_[X / 2, Y / 2].astype(float), TABLE + z)[:, :2] - at.mean(0)) @ np.c_[u, along]
    i = np.abs(W[:, 1] - np.polyval(k, W[:, 0])) < .010
    C, w = L[Y[i], X[i], 1:], W[i, 0]
    mid, n = .5 * (r[0] + r[-1]), len(r)
    best = None
    for st in step * np.linspace(.96, 1.05, 10):
        for d in np.linspace(-.5, .5, 41) * step:
            c = mid + d + (np.arange(n) - .5 * (n - 1)) * st
            j = np.round((w - c[0]) / st).astype(int)
            ok = (j >= 0) & (j < n) & (np.abs(w - c[0] - j * st) < .46 * st)
            num = np.bincount(j[ok], minlength=n)
            if num.min() < 15:
                continue
            mean = np.stack([np.bincount(j[ok], C[ok, q], minlength=n) for q in (0, 1)], 1) / num[:, None]
            e = np.minimum(np.linalg.norm(C[ok] - mean[j[ok]], axis=1), 30.).mean() + 12. * (1 - ok.sum() / len(w)) + 8 * abs(st / step - 1)
            if best is None or e < best[0]:
                best = e, c, st
    if best is not None:
        r, step = best[1], float(best[2])
    at = at.mean(0) + r[:, None] * u + np.polyval(k, r)[:, None] * along
    return dict(at=at, along=along, step=step, score=s, count=len(at))


def stick_of(t):
    """A thin thing with one thick end: dict(head, tail, r) on the table, or None."""
    P = ground(t, .012)
    H = cv2.convexHull(np.float32(P * 1000))[:, 0].astype(float) / 1000
    D = np.linalg.norm(H[:, None] - H[None], axis=2)
    i, j = np.unravel_index(D.argmax(), D.shape)
    if D[i, j] < .08:
        return None

    def wide(e, o):
        d = (o - e) / np.linalg.norm(o - e)
        s, b = (P - e) @ d, (P - e) @ cross(d)
        w = [np.ptp(b[(s > k) & (s <= k + .004)]) if ((s > k) & (s <= k + .004)).sum() > 2 else 0. for k in np.arange(.002, .03, .004)]
        return float(np.max(w))
    a, b = H[i], H[j]
    wa, wb = wide(a, b), wide(b, a)
    if wb > wa:
        a, b, wa = b, a, wb
    r = float(np.clip(.5 * wa, .004, .03))
    d = (b - a) / np.linalg.norm(b - a)
    s, v = (P - a) @ d, (P - a) @ cross(d)
    k = (s < 2.2 * r)
    c = a + d * r + cross(d) * .5 * (v[k].min() + v[k].max())
    return dict(head=c, tail=b, r=r)


def rise(st, views):
    """The head lies on the table; how steeply does the stick go up from there, and exactly which way? (direction in space, length, how well it fits)."""
    r = st["r"]
    H = np.r_[st["head"], TABLE + r]
    best = None
    d0 = st["tail"] - st["head"]
    a0 = np.arctan2(d0[1], d0[0])
    end = kin.HEAD.project(np.r_[st["tail"], TABLE + .012])
    for ta, da in itertools.product(np.deg2rad(np.arange(-3, 9.1, 1.5)), np.deg2rad(np.arange(-8, 8.1, 1.))):
        d = np.r_[np.cos(ta) * np.cos(a0 + da), np.cos(ta) * np.sin(a0 + da), np.sin(ta)]
        S = np.linspace(.04, .30, 105)
        L = S[np.argmin(np.linalg.norm(kin.HEAD.project(H + S[:, None] * d) - end, axis=1))]            # its end is where the head camera sees it
        s = np.linspace(.2 * L, .95 * L, 40)[:, None]
        n = np.r_[cross(d[:2]) / np.linalg.norm(d[:2]), 0]
        sc = 0.
        for v in views:
            f = lambda X: (lambda q: np.where((q[:, 0] >= 0) & (q[:, 0] < v.fg.shape[1]) & (q[:, 1] >= 0) & (q[:, 1] < v.fg.shape[0]), v.fg[q[:, 1].clip(0, v.fg.shape[0] - 1), q[:, 0].clip(0, v.fg.shape[1] - 1)], False))(np.round(v.cam.project(X)).astype(int)).astype(float)
            sc += f(H + s * d).mean() - .5 * f(H + s * d + n * .009).mean() - .5 * f(H + s * d - n * .009).mean()
        sc -= .6 * abs(ta) + .3 * abs(da)                                   # what lies on a table lies nearly flat
        if best is None or sc > best[0]:
            best = sc, d, float(L)
    return best[1], best[2], best[0] / len(views)


class Striker:
    def do_strike(self, a, T, acts):
        T = yield from self.scene()
        S = [t for t in [*getattr(self, "pieces", []), *T] if t.mask is not None]
        R = [(row_of(self.first, t.mask), t) for t in S]
        R = [(r, t) for r, t in R if r is not None]
        if not R:
            self.log(event="cannot", do="strike")
            return
        r, body = max(R, key=lambda v: v[0]["score"] * min(1., v[1].area / .01))
        on_it = cv2.dilate(body.mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        rest = np.any([t.mask & ~on_it for t in S], 0).astype(np.uint8)              # a stick on its stand comes in pieces: whatever touches is one thing here
        n, lab, st_, _ = cv2.connectedComponentsWithStats(cv2.dilate(rest, np.ones((5, 5), np.uint8)))
        S = [eyes.thing_of((lab == i) & (rest > 0), self.see, self.head.v) for i in range(1, n) if st_[i, 4] > 200] + S
        W = [(st, t) for t in S if t is not body and (t.mask & on_it).sum() < .2 * t.mask.sum() for st in [stick_of(t)] if st is not None]
        if not W:
            self.log(event="cannot", do="strike", row=r["at"])
            return
        st, tool = max(W, key=lambda v: np.linalg.norm(v[0]["head"] - v[0]["tail"]) ** 1.5 / max(v[1].area, 1e-4) ** .25)
        self.log(event="row", at=r["at"], along=r["along"], step=r["step"], score=r["score"], head=st["head"], tail=st["tail"], r=st["r"])
        yield from self.closer([tool])
        V = [self.head] + ([tool.near_] if hasattr(tool, "near_") else [])
        d, L, fit = rise(st, V)
        self.log(event="stick", way=d, long=L, fit=fit)
        at = r["at"][np.argsort(r["at"][:, 0])]
        if a.order and isinstance(a.order, tuple) and a.order[0] == "x" and a.order[1] < 0:
            at = at[::-1]
        g = self.plan_strike(st, d, L, at, r["along"])
        if g is None:
            self.log(event="no_plan", do="strike")
            return
        arm, G, M0, M1, rel = g["arm"], g["G"], g["M0"], g["M1"], g["rel"]
        self.log(event="strike", arm=arm, grip=G, hand=M0[:, 0], turn=g["turn"], cost=g["cost"])
        o = "right" if arm == "left" else "left"
        if np.abs(self.last()[0][o]).max() > .05:
            self.home(o)
        self.above(arm, G, M0, .07, 1.)
        self.line(arm, G, M0, 1., .012)
        for f in np.linspace(1, 0, 6)[1:]:
            self.hold(arm, float(f), 1)
        self.hold(arm, 0., 5)
        self.line(arm, G + [0, 0, .09], M0, 0., .014, ease=2)
        yield
        if not self.holds(arm, .0015):
            self.log(event="nothing_held", at=G)
            self.tries_ = getattr(self, "tries_", 0) + 1
            if self.tries_ < 3:
                self.home(arm)
                yield
                yield from self.do_strike(a, T, acts)
                return
        tip = lambda k, z: np.r_[at[k], TABLE + z + st["r"]] - M1 @ rel                         # fingertips, with the bottom of the head at height z over part k
        self.joints(arm, g["qa"], 0., vmax=.12)
        self.line(arm, tip(0, .06), M1, 0., .015)
        yield
        for turn, deep in enumerate((.012, .004, .018)):               # feeling for the height by pressing would turn the stick in the fingers: such things lie flat, about a finger's breadth high; then lower, then higher
            for k in range(len(at)):
                self.line(arm, tip(k, deep + .055), M1, 0., .016)
                self.hold(arm, 0., 1)
                self.line(arm, tip(k, deep), M1, 0., .0185)
                self.line(arm, tip(k, deep + .055), M1, 0., .0185)
                yield
            self.log(event="struck_all", turn=turn)
        self.arm, self.stay = arm, True

    def plan_strike(self, st, d, L, at, along):
        return self.strike_ways(st, d, L, at, along, (0., .3, -.3), (0, 15, -15, 30, -30, 50, -50, 70, -70)) or self.strike_ways(st, d, L, at, along, (0., .3, -.3, .6, -.6), (0, 30, -30, 60, -60, 90, -90, 110, -110))

    def strike_ways(self, st, d, L, at, along, leans, offs):
        """Where to hold the stick and how to turn it so that its head gets to every part."""
        H = np.r_[st["head"], TABLE + st["r"]]
        flat = d[:2] / np.linalg.norm(d[:2])
        away = along * np.sign(along[1] or 1.)                                      # the stick reaches over the row from the robot's side
        best = None
        why = self.why_ = {}
        no = lambda w: why.__setitem__(w, why.get(w, 0) + 1)
        for arm in ARMS:
            base = kin.BASE[arm][:2]
            for f, lean, sg, off in itertools.product((.75, .85, .65, .55), leans, (1, -1), np.deg2rad(offs)):
                X = H + d * f * L
                G = np.r_[X[:2], max(TABLE + .006, X[2] - .022)]
                o = sg * np.r_[cross(flat), 0.]
                ap = -np.cos(lean) * Z + np.sin(lean) * np.r_[flat, 0.]
                M0 = np.stack([ap, o, np.cross(ap, o)], 1)
                want = kin.rot(2, off)[:2, :2] @ away                              # direction from the hand to the head
                turn = (np.arctan2(want[1], want[0]) - np.arctan2(-flat[1], -flat[0]) + np.pi) % (2 * np.pi) - np.pi
                to = -np.r_[want, 0.]
                M1 = expm(np.cross(to, Z) * (.2 - np.arcsin(d[2]))) @ kin.rot(2, turn) @ M0            # the head a little lower than the hand
                rel = M0.T @ (H - G)
                P = np.array([np.r_[p, TABLE + .02 + st["r"]] - M1 @ rel for p in at])
                if np.linalg.norm(P[:, :2] - base, axis=1).max() > .68 or P[:, 2].min() < TABLE + .02:
                    no(arm + ' far')
                    continue
                q, ok = solve(arm, [G, G + [0, 0, .09]], [M0, M0])
                if not ok.all():
                    no(arm + ' grip')
                    continue
                n = len(P)
                up, k1 = solve(arm, P + Z * .06, np.repeat(M1[None], n, 0), [q[1], *SEEDS])
                if not k1.all() or np.abs(np.diff(up, axis=0)).max() > .8:
                    no(arm + (' above' if not k1.all() else ' jump'))
                    continue
                dn, k2 = solve(arm, P - Z * .012, np.repeat(M1[None], n, 0), [up])
                if not k2.all() or np.abs(dn - up).max() > .9:
                    no(arm + ' down')
                    continue
                cost = .3 * np.abs(up[0] - q[1]).max() + abs(off) + .5 * abs(lean) + 2 * abs(f - .75) + .3 * max(0., np.abs(up).max() - 2.6)
                if best is None or cost < best["cost"]:
                    best = dict(arm=arm, G=G, M0=M0, M1=M1, rel=rel, qa=up[0], cost=float(cost), turn=float(np.rad2deg(turn)))
        return best
