"""Sweeping: small things are pushed with a brush through the open side of a pan that the other hand holds.

What is what follows from the words and the outlines: a pan is broad with a narrow handle, and its opening is the edge across from the handle; a brush is long,
its head is the broader end. How many things lie about, where, and which way the pan points does not matter.
"""
import copy
import itertools
import time

import cv2
import numpy as np

from . import eyes, kin
from .base import ARMS, HOME, chain, many_chains, solve, together
from .gather import Gatherer
from .parting import Parter, nearest

TABLE = .765
Z = np.array([0, 0, 1.])
PANS = {"dustpan", "scoop", "shovel", "pan", "tray"}
cross = lambda u: np.array([-u[1], u[0]])


def ground(t, z=.0):
    """The outline of a thing as points on the plane at height z."""
    y, x = np.nonzero(cv2.resize(t.mask.astype(np.uint8), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
    return kin.unproject(np.c_[x / 2, y / 2].astype(float), TABLE + z)[:, :2]


def lengthwise(P, step=.005):
    """A long thing cut across its length: middle, direction towards its broader end, and per slice (place along, middle across, width)."""
    c = P.mean(0)
    S, U = np.linalg.eigh(np.cov((P - c).T))
    u = U[:, 1]
    for _ in range(2):
        a, b = (P - c) @ u, (P - c) @ cross(u)
        E = np.arange(a.min(), a.max(), step)
        R = []
        for e in E:
            q = b[(a >= e) & (a < e + step)]
            if len(q) > 3:
                R.append((e + step / 2, .5 * (q.min() + q.max()), np.ptp(q)))
        R = np.array(R)
        w = np.convolve(np.pad(R[:, 2], 2, mode="edge"), np.ones(5) / 5, "valid")
        half = len(w) // 2
        if w[half:].sum() < w[:half].sum():
            u = -u
        else:
            break
    return c, u, R, w


def without_shade(t, see, v):
    """Two things joined only by the shade between them: the pieces of an outline that differ from the table around it in hue, not just in brightness."""
    m = t.mask.astype(np.uint8)
    ring = (cv2.dilate(m, np.ones((25, 25))) > 0) & (cv2.dilate(m, np.ones((7, 7))) == 0) & see
    if ring.sum() < 50:
        return [t]
    d = np.linalg.norm(v[..., 1:] - np.median(v[ring], 0)[1:], axis=2)
    lim = max(6., .4 * np.percentile(d[t.mask], 80))
    k, lab, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(((d > lim) & t.mask).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))
    big = [i for i in range(1, k) if st[i, 4] > .1 * m.sum()]
    return [eyes.thing_of(lab == i, see, v) for i in big] if len(big) > 1 else [t]


def handle_at(t, z):
    """The handle of a pan as points at height z above the table (its picture shows only the direction in which it lies), or None."""
    P = ground(t, .004)
    c, u, R, w = lengthwise(P)
    thin = w < .5 * np.percentile(w, 90)
    n = len(w) if thin.all() else int(np.argmin(thin))
    return ground(t, z)[(P - c) @ u < R[max(n - 2, 0), 0]] if n >= 5 else None


def pan_of(t, z=.004):
    """dict(mouth, out, wide, deep, grip, along): the middle of the opening, the direction out of it, its width, how far the pan reaches back, where to hold the handle and its direction."""
    c, u, R, w = lengthwise(ground(t, .004))
    top = np.percentile(w, 90)
    thin = w < .5 * top
    n = 0
    while n < len(w) and thin[n]:
        n += 1                                               # the handle: thin from its end on
    if n < 5 or top < .06:
        return None
    grips = [c + u * R[k, 0] + cross(u) * R[k, 1] for k in sorted({max(1, int(f * n)) for f in (.4, .55, .7, .25)}, key=lambda k: abs(k - .4 * n))]
    along = R[max(1, n - 2), :2] - R[1, :2]
    along = u * along[0] + cross(u) * along[1]
    # the longest straight edge across from the handle; it may stand askew
    q = copy.copy(t)                                         # (without slivers of shade along its edge)
    m = cv2.morphologyEx(t.mask.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    k, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if k > 1:
        q.mask = lab == 1 + int(st[1:, 4].argmax())
    P = ground(q, .004)
    H = cv2.convexHull(np.float32(P * 1000))[:, 0] / 1000
    H = np.concatenate([p + (q - p) * np.linspace(0, 1, 12, endpoint=False)[:, None] for p, q in zip(H, np.roll(H, -1, 0))])
    best = None
    for a_ in np.deg2rad(np.arange(-50, 51, 1.)):
        o = kin.rot(2, a_)[:2, :2] @ u
        h = H @ o
        e = H[h > h.max() - .007] @ cross(o)
        if best is None or np.ptp(e) > best[0]:
            best = float(np.ptp(e)), o * (h.max() - .003) + cross(o) * .5 * (e.min() + e.max()), o
    span, mouth, out = best
    if span < .06:
        return None
    along = along / np.linalg.norm(along)
    square = along @ out > .75                               # a handle runs square to the mouth, which is the longer of the two and measured better
    along = out if square else along
    if z > .01:                                              # the handle stands off the table
        P = handle_at(t, z)
        c1 = P.mean(0)
        b = np.linalg.eigh(np.cov((P - c1).T))[1][:, 1]
        b = b * np.sign(b @ u)
        b = out if square else b
        a = (P - c1) @ b
        grips = [c1 + b * (a.min() + f * np.ptp(a)) for f in (.4, .55, .7, .25)]
        grips = [g + cross(b) * np.median(((P - c1) @ cross(b))[np.abs(a - (g - c1) @ b) < .01]) for g in grips]
        along = b
    return dict(mouth=mouth, out=out, wide=float(span), deep=float(R[-1, 0] - R[n, 0]), grip=grips[0], grips=grips, z=max(.008, z - .022), along=along / np.linalg.norm(along), handle=float(np.median(w[1:max(n - 1, 2)])))


def brush_of(t):
    """dict(head, along, long, half, grip, width): the middle of the broad part, the direction from the handle to it, its length and half its depth, where to hold it."""
    c, u, R, w = lengthwise(ground(t, .012))
    broad = w > .5 * (np.percentile(w, 95) + np.percentile(w, 20))
    n = len(w)
    if not broad.any():
        return None
    j = k = int(np.flatnonzero(broad)[-1]) + 1                # the head: the broad part at the end, which may run out to a point
    while k > 1 and broad[k - 1]:
        k -= 1
    if n - j > .37 * n:                                       # (a shadow can make a thin tail)
        return None
    j = min(j + 2, n)
    head = R[k:j]
    if len(head) < 4 or k < 8:
        return None
    at = lambda e: c + u * np.interp(e, R[:, 0], R[:, 0]) + cross(u) * np.interp(e, R[:, 0], R[:, 1])
    a, b = R[k, 0], R[j - 1, 0]
    G = []
    for i in sorted({max(2, k - m) for m in (7, 11, 16)}, reverse=True):       # on the handle, close behind the head if possible
        d = at(R[max(0, i - 4), 0]) - at(R[min(n - 1, i + 3), 0])
        G.append((at(R[i, 0]), cross(d / np.linalg.norm(d)), float(w[i])))
    return dict(head=at(.5 * (a + b)), along=u, long=float(b - a), half=.5 * float(np.median(head[:, 2])), grip=G[0][0], grips=G, width=G[0][2], whole=float(R[-1, 0] - R[0, 0]))


def strays(pan, rgb):
    """What touches the pan runs together with it in the picture, but has another colour. Returns (the pan alone, the things that are not in it: not surrounded by it)."""
    V = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    m = pan.mask
    d = np.linalg.norm((V - np.median(V[m], 0)) * [.35, 1, 1], axis=2)
    F = cv2.morphologyEx((m & (d > 20)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, mid = cv2.connectedComponentsWithStats(F, connectivity=4)
    alone, out = m.copy(), []
    for i in range(1, n):
        if not 100 < st[i, 4] < 900:
            continue
        c = lab == i
        k = cv2.dilate(c.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool) & ~cv2.dilate(c.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        if m[k].mean() > .85:
            continue
        w = sorted(cv2.minAreaRect(np.float32(np.argwhere(c)))[1])
        if w[0] < 5 or w[1] > 2.2 * w[0] or st[i, 4] < .6 * (w[0] + 1) * (w[1] + 1):          # an edge in the light is no thing
            continue
        t = copy.copy(pan)
        t.mask, t.xy = c, kin.unproject(np.array([mid[i]]), TABLE + .01)[0, :2]
        t.axes = np.r_[.02, .02, 0., np.asarray(pan.axes, float)[3:]]
        alone &= ~cv2.dilate(c.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        out.append(t)
    if out:
        pan = copy.copy(pan)
        n, lab, st, _ = cv2.connectedComponentsWithStats(alone.astype(np.uint8), connectivity=4)
        pan.mask = lab == 1 + int(np.argmax(st[1:, 4]))
    return pan, out


class Sweeper(Parter):
    def do_sweep(self, a, T, acts):
        self.pan_z = self.pan_was = None
        swept = fetched = cleared = drawn = sought = 0
        self.kept_back = []
        side = 1.
        for look in range(10):
            T = yield from self.scene()
            if self.pan_was is None:
                pan, tool, rest = self.parts_of_sweeping(a, T)
                if pan is None:
                    self.log(event="cannot", do="sweep", pan=False, brush=tool is not None)
                    return
                if pan_of(pan) is not None:
                    yield from self.look_at_handle(pan)
                pan, _ = strays(pan, self.first)
                p = pan_of(pan, self.pan_z or .004)
                if p is None:
                    self.log(event="cannot", do="sweep", pan=False, brush=tool is not None, at=[pan.xy])
                    return
                self.know_pan(pan, p)
                hand = a.hand or ("right" if self.holder(p) == "left" else "left")          # the hand that sweeps: the one the sentence names, or else the one that does not hold the pan
                side = 1. if hand == "right" else -1.
                self.log(event="sweeping_hand", hand=hand, named=a.hand is not None)
            now = self.sort_out(a, T)
            if now is None:
                self.log(event="cannot", do="sweep", pan=False)
                break
            left, inside, tool, p = now
            b = brush_of(tool) if tool is not None else None
            self.log(event="sweep", pan={k: p[k] for k in ("mouth", "out", "wide", "deep", "grip")}, brush=b and {k: b[k] for k in ("head", "along", "long", "half", "grip", "width")}, left=[x for x, _ in left], inside=[x for x, _ in inside])
            left = self.no_ghosts(left, inside, tool, p)
            if not left:
                if sought < 2 and len(inside) < len(self.pan_was.get("known", ())) and self.t < 850 - 50 * sought:          # one is missing: under the brush, or under the front of the pan?
                    sought += 1
                    if sought == 1 and (yield from self.lay_aside(tool, p, side, look=True)):
                        continue
                    sought = 2
                    if self.draw_off(p, side, np.zeros((0, 2)), [], tool, back=True):
                        yield
                        continue
                if tool is not None and drawn < 3 and not self.brush_beside(tool, p, side) and nearest(self.outline(tool), p["where"]).min() < .015:
                    drawn += 1                                 # the brush would take the pan along
                    if self.draw_off(p, side, np.zeros((0, 2)), [], tool):
                        yield
                        continue
                if not (yield from self.lay_aside(tool, p, side)) and tool is not None and drawn < 3 and self.brush_off(tool, p, side) < .08:
                    drawn += 1                                 # the brush cannot go: then the pan
                    if self.draw_off(p, side, np.zeros((0, 2)), [], tool):
                        yield
                        continue
                break
            if tool is not None and not cleared and (nearest([tool.xy], p["where"])[0] < .012 or (tool.xy - p["mouth"]) @ -p["out"] > 0 and abs(cross(p["out"]) @ (tool.xy - p["mouth"])) < .4 * p["wide"]) and swept:
                cleared = 1                                    # it lies in the pan
                if (yield from self.lay_aside(tool, p, side, look=True)):
                    continue
            if self.kept_back and not cleared and self.by_brush(tool):          # the brush is in the way
                cleared = 1
                if (yield from self.lay_aside(tool, p, side, [self.seen(t, .02) for _, t in left])):
                    self.kept_back = []
                    continue
            way = None
            lean = [x for x, _ in left if nearest([x], p["where"])[0] < .032 and any(np.linalg.norm(x - o.xy) < .03 for o in self.kept_back)]
            if lean and drawn < 3:                            # no finger gets between them and the pan
                drawn += 1
                if self.draw_off(p, side, lean, [x for x, _ in left if not any(x is y for y in lean)], tool):
                    self.kept_back = []
                    yield
                    continue
                drawn = 3 if cleared else drawn                # the pan cannot go, not even with the brush out of its way: then the fingers have to, as well as they can
            if self.kept_back and not cleared:                 # the brush may lie in the way
                cleared = 1
                if (yield from self.lay_aside(tool, p, side, [self.seen(t, .02) for _, t in left])):
                    continue
            if b is not None and not swept:
                way = self.sweep_plan(p, b, [x for x, _ in left])
                if (way is None or way["left_out"] > len(left) // 2 and side * tool.xy[0] < .05) and not fetched:                # the brush lies where only the other hand gets at it: bring it over first
                    fetched, s, since = 1, self.seen(tool, .025), time.time()
                    near = [*self.pan_posts(p), *(self.seen(t, .02) for _, t in left)]
                    for direct, to in itertools.product((True, False), ((side * .20, -.20), (side * .12, -.24), (side * .28, -.16), (side * .05, -.26), (side * .20, -.05), (0., -.20))):
                        if time.time() - since > 150:
                            break
                        if self.move(s, np.array(to), 0., near=near, near1=near, free_turn=True, _relay=direct):
                            self.log(event="handed_over", to=to)
                            break
                    self.home()
                    yield
                    continue
            if way is not None:
                swept += 1
                yield from self.sweep_run(p, b, way)
                continue
            gentle = drawn < 2 and self.t < 760
            n = yield from self.by_hand(left, inside, tool, p, gentle=gentle)
            lean = [o.xy for o in self.kept_back if nearest([o.xy], p["where"])[0] < .032]
            if gentle and lean and (cleared or not self.by_brush(tool)) and self.draw_off(p, side, lean, [o.xy for o in self.kept_back if not any(o.xy is x for x in lean)], tool):
                drawn, self.kept_back = drawn + 1, []
                yield
                continue
            if not n and not (self.kept_back and (not cleared or drawn < 3)):          # what the brush did not bring in
                self.log(event="no_plan", do="sweep")
                break
        self.home()
        yield

    def by_brush(self, tool):
        """Does one of those that could not be taken lie against the brush?"""
        return tool is not None and any(nearest([o.xy], self.outline(tool))[0] < .045 for o in self.kept_back)

    def parts_of_sweeping(self, a, T):
        names = [n for n in (a.tool, a.on, a.source) if n is not None]
        into = next((n for n in names if n.noun in PANS), None)
        L = [t for t in self.loose(T) if max(t.axes[:2]) > .10]
        V = cv2.cvtColor(self.first.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
        L = [q for t in L for q in (without_shade(t, self.see, V) if min(t.axes[:2]) > .2 else [t])]
        P = [(self.fits_word(into, t) if into is not None else 0., t) for t in L if pan_of(t) is not None]
        big = max([t.area for _, t in P], default=1.)
        P = [(v + t.area / big, t) for v, t in P]
        pan = max(P, key=lambda v: v[0])[1] if P else None
        B = [(t.area, t) for t in L if t is not pan and brush_of(t) is not None]          # (the largest: a line in the wood is long too)
        tool = max(B, key=lambda v: v[0])[1] if B else None
        rest = []
        for t in self.loose(T):
            if t is pan or t is tool or max(t.axes[:2]) > .16:
                continue
            if max(t.axes[:2]) < .07:
                rest.append(t)
            else:
                P = ground(t)
                S, U = np.linalg.eigh(np.cov((P - P.mean(0)).T))
                e = (P - P.mean(0)) @ U[:, 1]
                for q in (P[e < e.min() + .022], P[e > e.max() - .022]):
                    c = copy.copy(t)
                    c.xy = q.mean(0)
                    rest.append(c)
        return pan, tool, rest

    pan_z = None

    def look_at_handle(self, pan):
        """How high does the handle stand off the table? Two cameras tell: at the right height its outline from the head camera lies on it in the wrist camera's picture too."""
        p = pan_of(pan)
        self.pan_z = .004
        w = self.watch(p["grip"], z=.03, arms=(self.holder(p),))
        if not w:
            return
        self.lower(w[1], w[2], 1.)
        self.hold(w[1], 1., 5)
        yield
        V, S = self.wrist_view(w[1]), []
        for z in np.arange(.0, .085, .005):
            P = np.c_[handle_at(pan, z), np.full(1, TABLE + z).repeat(len(handle_at(pan, z)))]
            uv = np.round(np.nan_to_num(V.cam.project(P), nan=-1e4)).clip(-1e4, 1e4).astype(int)
            ok = (uv[:, 0] >= 0) & (uv[:, 1] >= 0) & (uv[:, 0] < V.fg.shape[1]) & (uv[:, 1] < V.fg.shape[0])
            ok[ok] = V.see[uv[ok, 1], uv[ok, 0]]
            S.append((float(V.fg[uv[ok, 1], uv[ok, 0]].mean()) if ok.sum() > .25 * len(P) else 0., z))
        top = max(S)[0]
        if top > .6:
            self.pan_z = float(np.mean([z for v, z in S if v > top - .03]))
        self.log(event="handle_height", height=self.pan_z, scores=[v for v, _ in S])
        self.rise(w[1])

    @staticmethod
    def holder(p):
        return min(ARMS, key=lambda k: np.linalg.norm(p["grip"] - kin.BASE[k][:2]))

    def sweep_plan(self, p, b, X):
        """As things lie; or, where the brush would not reach into the pan, with the pan drawn nearer first by the hand that holds it."""
        self.can_take = True
        best = self._sweep_plan(p, b, X, np.zeros(2))
        if best is not None and best["left_out"] <= len(X) // 2 or not self.can_take:           # (the pan does not matter if the brush is out of reach)
            return best
        keep = self.holder(p)
        base, far = kin.BASE["right" if keep == "left" else "left"][:2], np.stack([p["mouth"], *(np.asarray(x) for x in X)])
        l = cross(p["out"])
        l = l * np.sign(l @ (base - p["mouth"]))
        hand = p["mouth"] + .09 * l                          # about where the hand is when the brush is in the opening
        C, about = [], [*X, b["head"], *(g[0] for g in b["grips"])]
        for w, d in itertools.product(np.deg2rad(np.arange(0, 360, 30)), (.05, .09, .13, .17)):
            D = d * np.array([np.cos(w), np.sin(w)])
            free = True
            for u in (.33, .66, 1.):                          # it must not push the things along on its way
                Y = np.array([[(x - p["mouth"] - D * u) @ p["out"], (x - p["mouth"] - D * u) @ l] for x in about])
                free = free and not ((Y[:, 0] < .02) & (Y[:, 0] > -p["deep"] - .02) & (np.abs(Y[:, 1]) < p["wide"] / 2 + .025)).any()
            if free and abs((p["mouth"] + D)[0]) < .45 and (p["mouth"] + D)[1] > -.26:
                C.append((max(0., np.linalg.norm(hand + D - base) - .44) * 4 + d + 2 * max(0., -.12 - (p["mouth"] + D)[1]), D))          # not too close to the body, where the arms are in each other's way
        t0 = time.time()
        for _, D in sorted(C, key=lambda c: c[0])[:3]:
            if time.time() - t0 > 60:
                break
            way = self._sweep_plan(p, b, X, D)
            if way is not None and (best is None or way["left_out"] < best["left_out"]):
                best = way
                self.log(event="pan_nearer", by=D, left_out=way["left_out"])
            if best is not None and best["left_out"] <= len(X) // 2:          # (the rest is brought in by hand)
                break
        return best

    def _sweep_plan(self, p, b, X, D):
        """The strokes: [[(fingertips, hand), ...]] for the hand with the brush, and how the other one holds the pan."""
        keep = self.holder(p)
        arm = "right" if keep == "left" else "left"
        out, l = p["out"], cross(p["out"])
        H = []
        for n, at_ in enumerate(p["grips"]):
            for tilt, f, back, turn in itertools.product(np.deg2rad((0, 15, 30, 45, 60)), (1, -1), (1, -1), np.deg2rad((0, 10, -10, 20, -20))):
                d = kin.rot(2, turn)[:2, :2] @ p["along"]
                o = f * np.r_[cross(d), 0]
                ap = -np.cos(tilt) * Z + np.sin(tilt) * back * np.r_[d, 0]
                M = np.stack([ap, o, np.cross(ap, o)], 1)
                g = np.r_[at_, TABLE + p["z"]]
                H.append((tilt + 4. * abs(turn) + .3 * n, g, M, [(g - ap * .08, M), (g, M)] + ([(g + [*D, 0], M)] if D.any() else [])))
        H = [(c[2] + v, g, M) for (v, g, M, _), c in zip(H, many_chains(keep, [h[3] for h in H])) if c[0]]
        hold = min(H, key=lambda h: h[0], default=None)
        if hold is None:
            self.log(event="no_hold", at=p["grip"])
            return None
        p = {**p, "mouth": p["mouth"] + D}
        Y = np.array([[(x - p["mouth"]) @ out, (x - p["mouth"]) @ l] for x in X])
        reach, side = b["long"] / 2 - .012, p["wide"] / 2 - .02
        front = np.array([b["half"] + .05, 0.])
        best, can = None, dict(go=0, take=0, apart=0)
        q_, _ = solve(keep, [hold[1] + [*D, 0]], [hold[2]])
        H_, wh, *_ = kin.chains(keep, q_)
        H_ = H_[0]
        deep, near = b["half"] - min(.072, .4 * p["deep"]), b["half"] + .03
        hand = np.arange(len(wh)) >= 7
        foot = np.stack([H_[0] * [1, 1, 0] + [0, 0, z] for z in np.arange(TABLE, H_[0][2], .03)])          # and the foot it stands on
        H_, wh, hand_ = np.concatenate([H_, foot]), np.r_[wh, np.full(len(foot), self.FOOT)], np.r_[hand, np.zeros(len(foot), bool)]
        room = np.where(hand[:, None] ^ hand_[None], self.ROOM, 0.)   # (a hand is thicker than it is drawn: it does not pass so close to an arm)
        C = self.strokes_for(Y, front, reach, side, b["half"])
        H = []                                                # where the middle of the head goes: (out of the opening, along it, height, turned by)
        for start, lat, turn, got in C:
            S = [(*start, .07, turn), (*start, .002, turn)]
            if lat is None:
                S += [(*front, .002, turn), (front[0] - .012, 0., .002, 0.)]
            v = lat or 0.
            H.append(S + [(b["half"] + .016, v, .004, 0.), (b["half"] - .006, .9 * v, .013, 0.), (deep, .7 * v, .013, 0.), (deep, .7 * v, .04, 0.), (near, .7 * v, .08, 0.)])
        H.append([(b["half"] + .07, 0., .07, 0.), (b["half"] + .07, 0., .002, 0.), *H[0][-5:]] if H else [])        # once more straight in, for what stayed on the edge
        C.append((np.array([b["half"] + .07, 0.]), 0., 0., set()))
        ends = [(far, v) for far in (.17, .13, .22) for v in (0., -.06, .06)]
        mid, sd = p["mouth"] - self.pan_was["round"] * out, 1. if arm == "right" else -1.
        ends.sort(key=lambda e: sd * (p["mouth"] + (b["half"] + e[0]) * out + e[1] * l - mid)[0] < .21)         # rather where it can stay
        ends = [[(b["half"] + far, v, .08, 0.), (b["half"] + far, v, .003, 0.)] for far, v in ends]
        flat = np.array([h for S in H + ends for h in S])
        cut = np.cumsum([0] + [len(S) for S in H + ends])
        for sg in (1, -1):                                    # which way the brush points along the opening
            w = np.arctan2(*(sg * l)[::-1]) - np.arctan2(*b["along"][::-1])
            for n, (grip, across, width) in enumerate(b["grips"]):
                T = np.array([kin.rot(2, w + h[3]) for h in flat])
                L = []
                for tilt, f, back in itertools.product(np.deg2rad((0, 15, 30, 45, 60)), (1, -1), (1, -1)):
                    o = f * np.r_[across, 0]
                    ap = -np.cos(tilt) * Z - np.sin(tilt) * back * np.r_[cross(across), 0]
                    M0 = np.stack([ap, o, np.cross(ap, o)], 1)
                    g = np.r_[grip, TABLE + self.HOLD]
                    if tilt or back > 0:
                        L.append((tilt, M0, [(g - ap * .08, M0), (g, M0), (g + [0, 0, .07], M0)]))
                X_ = np.c_[p["mouth"] + flat[:, :1] * out + flat[:, 1:2] * l + (T[:, :2, :2] @ (grip - b["head"])), TABLE + self.HOLD + flat[:, 2]]
                for (tilt, M0, take), (ok, q, cost) in zip(L, many_chains(arm, [v[2] for v in L])):
                    if ok:
                        A, wa, *_ = kin.chains(arm, solve(arm, [x for x, _ in take], [m_ for _, m_ in take], [q])[0])
                        ok = (np.linalg.norm(A[:, :, None] - H_[None, None], axis=3) - wa[None, :, None] - wh[None, None] - room).min() > .012
                        if ok:                                # nor is it in the way while the arm comes over
                            u = np.linspace(0, 1, 12)[:, None]
                            A, wa, *_ = kin.chains(arm, (1 - u) * HOME + u * solve(arm, [take[0][0]], [M0], [q])[0][0])
                            ok = (np.linalg.norm(A[:, :, None] - H_[None, None], axis=3) - wa[None, :, None] - wh[None, None] - room).min() > .012
                    can["take"] += ok
                    if not ok:
                        continue
                    M = T @ M0
                    Q, fine = solve(arm, X_, M)
                    A, wa, *_ = kin.chains(arm, Q)
                    gap = (np.linalg.norm(A[:, :, None] - H_[None, None], axis=3) - wa[None, :, None] - wh[None, None]).min((1, 2))
                    can["apart"] += int((fine & (gap > .012)).sum())
                    fine = fine & (gap > .012)                # the two arms stay clear of each other
                    whole = [i for i in range(len(H) - 1) if fine[cut[i]:cut[i + 1]].all()]
                    more = [len(H) - 1] if fine[cut[-2 - len(ends)]:cut[-1 - len(ends)]].all() else []
                    ends_ = [i for i in range(len(H), len(H) + len(ends)) if fine[cut[i]:cut[i + 1]].all()]
                    if not whole or not ends_:
                        continue
                    todo, take_, c2 = set(range(len(Y))), [], 0.
                    while todo and whole:                     # the fewest strokes that take the most along
                        v, i = max((len(C[i][3] & todo) - .3 * abs(C[i][2]), i) for i in whole)
                        whole.remove(i)
                        if v < .5 - .3 * abs(C[i][2]) or len(C[i][3] & todo) < (2 if take_ else 1):          # a stroke for a single one takes longer than the fingers
                            break
                        ok, _, c = chain(arm, [(X_[k], M[k]) for k in range(cut[i], cut[i + 1])], jump=2.4)
                        if ok:
                            take_.append(i)
                            todo -= C[i][3]
                            c2 = max(c2, c)
                    if not take_:
                        continue
                    can["go"] += 1
                    lies = [np.array([p["mouth"] + flat[cut[i], 0] * out + (flat[cut[i], 1] + u) * l for u in np.linspace(-reach, reach, 7)] +
                                     [X_[cut[i], :2] * u + (p["mouth"] + flat[cut[i], 0] * out + flat[cut[i], 1] * l) * (1 - u) for u in np.linspace(0, 1.5, 9)]) for i in ends_]
                    over = [sum(np.linalg.norm(np.asarray(X[j]) - P_, axis=1).min() < .04 for j in todo) for P_ in lies]
                    end = ends_[int(np.argmin(over))]                           # (not on top of one that is left)
                    take_.sort(key=lambda i: sg * C[i][0][1])                  # those on the side of the handle first
                    v = cost + c2 + .6 * tilt + .15 * len(take_) + .2 * n + 1. * len(todo)
                    if best is None or v < best[0]:
                        go = [[(X_[k], M[k]) for k in range(cut[i], cut[i + 1])] for i in (*take_, *more, end)]
                        best = v, dict(arm=arm, take=take, go=go, keep=keep, hold=hold[1:], drag=D, width=width, groups=[np.round(np.r_[C[i][0], np.rad2deg(C[i][2])], 2).tolist() for i in take_], sg=sg, left_out=len(todo))
        if best is None:
            self.can_take = can["take"] > 0
            self.log(event="no_strokes", arm=arm, **can)
            return None
        self.log(event="strokes", arm=best[1]["arm"], groups=best[1]["groups"], left_out=best[1]["left_out"], cost=best[0], hand=best[1]["take"][0][1][:, 0])
        return best[1]

    ROOM, FOOT = 0., 0.        # between the hand of one arm and the other arm; the foot of an arm
    HOLD = .008              # so high above the table the fingertips take the brush: below the middle of its round handle, or it slips out

    @staticmethod
    def strokes_for(Y, front, reach, side, half):
        """[(start, place across the opening or None, turned by, which things it takes along)]: straight strokes towards the point before the opening.

        The brush stands square to the way it goes, or the things would slide off along it."""
        out = []
        room = max(side - reach, 0.)
        for lat in (0., -room, room):                         # just before the opening: straight in
            got = {j for j in range(len(Y)) if abs(Y[j, 1] - lat) < reach and Y[j, 0] > -.026}
            if got:
                out.append((np.array([max(Y[j, 0] for j in got) + half + .022, lat]), lat, 0., got))
        for phi in np.deg2rad(np.arange(-110, 111, 10)):
            d = np.array([np.cos(phi), np.sin(phi)])
            for shift in (0., -.6 * reach, .6 * reach):
                at = lambda j: ((Y[j] - front) @ d, -(Y[j] - front)[0] * d[1] + (Y[j] - front)[1] * d[0] - shift)
                got = {j for j in range(len(Y)) if abs(at(j)[1]) < reach and at(j)[0] > .0}
                if got and not any(got <= g and abs(t) <= abs(phi) for *_, t, g in out):
                    far = max(at(j)[0] for j in got) + half + .022
                    out.append((front + d * far + cross(d) * shift, None, float(phi), got))
        return out

    def sweep_run(self, p, b, w):
        arm, keep = w["arm"], w["keep"]
        g, M = w["hold"]
        if any(np.abs(self.last()[0][x]).max() > .05 for x in ARMS):
            together(self, lambda: self.home("left"), "left", lambda: self.home("right"), "right")
        g0, g = g, g + [*w["drag"], 0]
        (p0, M0), (p1, _), (p2, _) = w["take"]

        def hold_pan():                                      # held by its handle, it stays where it is
            q, ok = solve(keep, [g0 - M[:, 0] * .08], [M])
            self.over(keep, q[0], 1.)
            self.line(keep, g0, M, 1., .015)
            self.hold(keep, 0., 6)
            if w["drag"].any():
                self.line(keep, g, M, 0., .010)
                self.hold(keep, 0., 3)

        def take_brush():
            self.hold(arm, 1., 30 + int(100 * np.hypot(*w["drag"])) if w["drag"].any() else 8)          # (not before the other one is where it stays)
            q, ok = solve(arm, [p0], [M0])
            self.over(arm, q[0], 1.)
            self.line(arm, p1, M0, 1., .015)
            self.hold(arm, 0., 7)
            self.line(arm, p2, M0, 0., .015)

        together(self, hold_pan, keep, take_brush, arm)
        yield
        if not self.holds(arm, .3 * w["width"]):
            self.log(event="nothing_held", at=p1[:2], width=w["width"])
            self.hold(arm, 1., 4)
            self.home(arm)
            self.hold(keep, 1., 6)
            self.line(keep, g - M[:, 0] * .08, M, 1., .012)
            self.home(keep)
            yield
            return
        for S in w["go"]:
            for k, (x, M1) in enumerate(S):
                self.line(arm, x, M1, 0., .028 if k in (0, len(S) - 1) else .014 if k <= 1 else .013 if k < len(S) - 5 else .010, ease=3 if k == 0 else 0)
                if k == len(S) - 3 and S is not w["go"][-1]:          # as far in as it goes: let the arm catch up before it lifts
                    self.hold(arm, 0., 5)
            if S is not w["go"][-1]:
                yield
        self.hold(arm, 1., 6)
        x, M1 = w["go"][-1][-1]
        self.line(arm, x - M1[:, 0] * .09, M1, 1., .02)

        def let_go():
            self.hold(keep, 1., 6)
            self.line(keep, g - M[:, 0] * .08, M, 1., .015)
            self.home(keep)

        together(self, lambda: self.home(arm), arm, let_go, keep)
        yield
