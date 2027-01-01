"""What a sweep leaves behind: where the pan lies now, which small things are not in it yet, and bringing those in by hand.

The pan is known by the outline it had in the first clean look. Whatever in its picture has neither its colour nor that of the table is a thing of its own,
whether it lies in the pan, on its edge or against its side.
"""
import copy
import time

import cv2
import numpy as np

from . import eyes, kin, shape
from .hands import Solid

TABLE = .765
CELL = .003


def raster(P, turn=0., about=(0., 0.)):
    """Points on the table as a filled picture (cells of 3 mm), turned about a place; and the place of its first cell."""
    c, s = np.cos(turn), np.sin(turn)
    Q = (np.asarray(P) - about) @ np.array([[c, s], [-s, c]])
    o = np.floor(Q.min(0) / CELL) * CELL - 2 * CELL
    k = np.round((Q - o) / CELL).astype(int)
    m = np.zeros(k.max(0)[::-1] + 3, np.uint8)
    m[k[:, 1], k[:, 0]] = 1
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)), o


def refound(P, Q):
    """How a thing with the outline P lies now that its outline is Q: (share both have in common, turn about the middle of P, shift)."""
    c = P.mean(0)
    B, b = raster(Q, 0., c)

    def fit(turn):
        A, a = raster(P, turn, c)
        pad = max(A.shape)
        S = cv2.matchTemplate(np.pad(B, pad).astype(np.float32), A.astype(np.float32), cv2.TM_CCORR)
        _, v, _, at = cv2.minMaxLoc(S)
        return v / (A.sum() + float(B.sum()) - v), turn, b + (np.array(at) - pad) * CELL - a
    best = max((fit(w) for w in np.deg2rad(np.arange(0, 360, 8))), key=lambda v: v[0])
    return max((fit(best[1] + w) for w in np.deg2rad((-5, -3.5, -2, -1, 0, 1, 2, 3.5, 5))), key=lambda v: v[0])


def tint(rgb):
    """The colour of every pixel regardless of how much light falls on it: shares of red, green and blue."""
    c = eyes.lin(rgb).astype(float)
    return c / np.maximum(c.sum(-1, keepdims=True), 1e-3)


class Gatherer:
    pan_was = None

    def know_pan(self, pan, p):
        """The first clean look at the pan."""
        from .broom import ground
        V = cv2.cvtColor(self.first.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
        self.pan_was = dict(P=ground(pan, .004), p=p, area=float(pan.area), color=np.median(V[pan.mask], 0), tint=np.median(tint(self.first)[pan.mask], 0))

    def pan_now(self, T):
        """(the pan as a thing, how it is to be used) in this picture, or None."""
        from .broom import ground
        w = self.pan_was
        L = [t for t in self.loose(T) if max(t.axes[:2]) > .10 and .6 < t.area / w["area"] < 1.9]
        if not L:
            return None
        (share, turn, d), t = max(((refound(w["P"], ground(t, .004)), t) for t in L), key=lambda v: v[0][0])
        self.log(event="pan_now", share=share, turn=float(np.rad2deg((turn + np.pi) % (2 * np.pi) - np.pi)), shift=d)
        if share < .45:                                       # (shade or a thing beside it in the same patch lowers it, the place is right all the same)
            return None
        c, R, p = w["P"].mean(0), kin.rot(2, turn)[:2, :2], w["p"]
        go = lambda x: c + d + R @ (np.asarray(x) - c)
        q = {**p, "mouth": go(p["mouth"]), "out": R @ p["out"], "along": R @ p["along"], "grips": [go(g) for g in p["grips"]]}
        q["there"] = go
        q["back"] = lambda x: c + R.T @ (np.asarray(x, float)[:2] - c - d)
        q["grip"], q["where"] = q["grips"][0], c + d + (w["P"] - c) @ R.T
        alone = copy.copy(t)
        uv = np.round(kin.HEAD.project(np.c_[q["where"], np.full(len(q["where"]), TABLE + .004)])).astype(int)
        m = np.zeros(t.mask.shape, np.uint8)
        ok = (uv[:, 0] >= 0) & (uv[:, 1] >= 0) & (uv[:, 0] < m.shape[1]) & (uv[:, 1] < m.shape[0])
        m[uv[ok, 1], uv[ok, 0]] = 1
        alone.mask = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
        return t, alone, q

    def about_pan(self, t, q, big):
        """The small things that run together with the pan in the picture, apart from something big: [(place, in the pan?, thing)]."""
        V = cv2.cvtColor(self.first.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
        k = t.mask.astype(np.uint8)
        ring = (cv2.dilate(k, np.ones((25, 25), np.uint8)) > 0) & (cv2.dilate(k, np.ones((9, 9), np.uint8)) == 0) & self.see
        table = np.median(V[ring], 0)
        C = tint(self.first)
        far = np.linalg.norm(C - self.pan_was["tint"], axis=2)
        own = (np.linalg.norm((V - self.pan_was["color"]) * [.35, 1, 1], axis=2) < 20) | (far < .06)          # (in the light or in the shade)
        known = self.like_known(C, far)
        self.panlike = own = own & ~known
        c, e = self.pan_was["color"], table - self.pan_was["color"]
        u = np.clip((V - c)[..., 1:] @ e[1:] / (e[1:] @ e[1:]), 0, 1)[..., None]
        mixed = (np.linalg.norm((V - c - u * e)[..., 1:], axis=2) < 12) & (V[..., 0] < (c + u * e)[..., 0] + 12)          # its sides in the shade, with the light from the table on them
        self.mixed = mixed = mixed & ~known
        F = (cv2.dilate(k, np.ones((3, 3), np.uint8)) > 0) & ~own & ~mixed & ~self.only_shade(V, table) & ~big
        n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(F.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), connectivity=4)
        out = []
        for i in range(1, n):
            if 40 <= st[i, 4] < 1500:
                out += [(s.xy, self.in_pan(q, s.xy), s) for s in self.by_colour(lab == i, V, table)]
        return out

    def like_known(self, C, far):
        """Where the picture has the colour of a thing that was seen while it lay free, rather than that of the pan (far: how far from it)."""
        m = np.zeros(far.shape, bool)
        for c in self.pan_was.get("known", ()):
            d = np.linalg.norm(C - c, axis=2)
            m |= (d < .03) & (d < .5 * far)
        return m

    @staticmethod
    def only_shade(c, table):
        """The colour of the table, or darker."""
        h = np.arctan2(c[..., 2], c[..., 1]) - np.arctan2(table[2], table[1])
        return (np.linalg.norm((c - table)[..., 1:], axis=-1) < 14) & (c[..., 0] < table[0] + 12) | (np.abs((h + np.pi) % (2 * np.pi) - np.pi) < .35) & (c[..., 0] < table[0] + 3)

    def in_pan(self, q, x, edge=.014):
        """Is this place well inside the pan: in the circle that fits between its sides and touches its front edge?"""
        w, d = self.pan_was, np.asarray(x, float)[:2] - q["mouth"]
        if "round" not in w:
            p = w["p"]
            a, b = -(w["P"] - p["mouth"]) @ p["out"], (w["P"] - p["mouth"]) @ np.array([-p["out"][1], p["out"][0]])
            w["round"] = .45 * float(np.median([np.ptp(b[(a > e) & (a < e + .01)]) for e in (.04, .05, .06, .07, .08)]))          # (its sides lean out)
        r = w["round"]
        return bool(np.linalg.norm(d + r * q["out"]) < r - edge)

    def sort_out(self, a, T):
        """(small things that are not in the pan yet, those that are, the brush or None, the pan as it lies now) or None: [(place, thing)] each."""
        r = self.pan_now(T)
        if r is None:
            return None
        t, alone, q = r
        long_ = [o for o in self.loose(T) if o is not t and .12 < max(o.axes[:2]) < .5 and min(o.axes[:2]) > .035]
        tool = max(long_, key=lambda o: o.area, default=None)
        n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx((t.mask & ~(cv2.dilate(alone.mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))
        big = np.isin(lab, [i for i in range(1, n) if st[i, 4] > 900 and max(st[i, 2:4]) > 45])
        if tool is None and big.any():                        # the brush touches the pan
            tool = eyes.thing_of(big, self.see, self.head.v)
        got, V = self.about_pan(t, q, cv2.dilate(big.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0), cv2.cvtColor(self.first.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
        k = t.mask.astype(np.uint8)
        table = np.median(V[(cv2.dilate(k, np.ones((45, 45), np.uint8)) > 0) & (cv2.dilate(k, np.ones((9, 9), np.uint8)) == 0) & self.see], 0)
        y, x = np.indices(k.shape)
        at = kin.unproject(np.stack([x, y], -1).astype(float), TABLE)
        on = self.see & (np.abs(at[..., 0]) < .48) & (at[..., 1] < .33) & (at[..., 1] > -.42) & (cv2.dilate(k, np.ones((3, 3), np.uint8)) == 0)
        free = on & ~self.panlike & ~self.only_shade(V, table) & ((np.linalg.norm((V - table)[..., 1:], axis=2) > 28) | (V[..., 0] > table[0] + 28))
        for o in self.loose(T):                               # (one that hardly differs from the table in colour)
            if o is not t and o is not tool and max(o.axes[:2]) < .16:
                free |= o.mask & on & ~self.panlike & ~self.only_shade(V, table)
        if tool is not None:
            if "brush" not in self.pan_was:                    # the colours it has when nothing touches it yet
                C = V[cv2.erode(tool.mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] * [.35, 1, 1]
                self.pan_was["brush"] = C[::max(1, len(C) // 300)]
            near = cv2.dilate(tool.mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            far = np.sort(np.linalg.norm((V[near] * [.35, 1, 1])[:, None] - self.pan_was["brush"][None], axis=2), 1)[:, :3].mean(1)
            own = near.copy()
            own[near] = far < 12
            free &= ~(near & (own | self.mixed))               # (what touches it has a colour of its own)
        n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(free.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))
        for i in range(1, n):
            if 40 <= st[i, 4] < 1500:
                got += [(s.xy, self.in_pan(q, s.xy), s) for s in self.by_colour(lab == i, V, table) if all(np.linalg.norm(s.xy - v[0]) > .013 for v in got)]
        C, close = tint(self.first), cv2.dilate((t.mask | (tool.mask if tool is not None else False)).astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
        wood = np.median(C[(cv2.dilate(k, np.ones((45, 45), np.uint8)) > 0) & (cv2.dilate(k, np.ones((9, 9), np.uint8)) == 0) & self.see], 0)
        known = self.pan_was.get("known", [])
        like = lambda a, b: np.linalg.norm(a - b) < .05
        for c in known:                                       # one that is missing, by the colour it had while it lay free: shade or a light edge beside it makes no difference then
            if sum(like(np.median(C[v[2].mask], 0), c) for v in got) >= sum(like(k_, c) for k_ in known):
                continue
            d = np.linalg.norm(C - c, axis=2)
            m = close & self.see & (d < .06) & (d < .5 * np.linalg.norm(C - self.pan_was["tint"], axis=2)) & (d < .5 * np.linalg.norm(C - wood, axis=2))
            n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), connectivity=4)
            new = [s for i in range(1, n) if 40 <= st[i, 4] < 1500 for s in self.by_colour(lab == i, V) if all(np.linalg.norm(s.xy - v[0]) > .016 for v in got)]
            if new:
                s = max(new, key=lambda s: s.mask.sum())
                got.append((s.xy, self.in_pan(q, s.xy), s))
        size = self.pan_was.setdefault("size", float(np.median([s.mask.sum() for _, i, s in got if not i] or [0])))          # they are all about as large as those that lay free at first
        got = [v for v in got if not size or .33 * size < v[2].mask.sum() < 2.2 * size]
        if "known" not in self.pan_was:
            self.pan_was["known"] = [np.median(C[s.mask], 0) for _, i, s in got if not i]
        for j, (x, i, s) in enumerate(got):                   # what has hardly any of the pan around it leans on its outside
            m = s.mask.astype(np.uint8)
            ring = (cv2.dilate(m, np.ones((9, 9), np.uint8)) > 0) & (cv2.dilate(m, np.ones((3, 3), np.uint8)) == 0)
            got[j] = x, i and self.panlike[ring].mean() > .18, s
        return [(x, s) for x, i, s in got if not i], [(x, s) for x, i, s in got if i], tool, q

    def by_colour(self, m, V, table=None):
        """The small things in this part of the picture: one for each compact patch of a colour, two for a patch twice as long as wide; not what is only shade on the table."""
        y, x = np.nonzero(m)
        C, left, out = V[y, x] * [.35, 1, 1], np.ones(len(y), bool), []
        while left.sum() > 40 and len(out) < 8:
            H = C[left]
            H = H[::max(1, len(H) // 60)]
            c = H[int(np.argmax([(np.linalg.norm(C[left] - h, axis=1) < 14).sum() for h in H]))]
            own = left & (np.linalg.norm(C - c, axis=1) < 20)
            left &= ~own
            if table is not None and self.only_shade(c / [.35, 1, 1], table):
                continue
            k = np.zeros(m.shape, np.uint8)
            k[y[own], x[own]] = 1
            n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(k, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), connectivity=4)
            for i in range(1, n):
                P = np.argwhere(lab == i).astype(float)
                w = sorted(cv2.minAreaRect(np.float32(P))[1])
                if len(P) < 40 or w[0] < 5 or w[1] > 2.6 * w[0] or len(P) < .55 * (w[0] + 1) * (w[1] + 1):          # an edge in the light is no thing
                    continue
                e = (P - P.mean(0)) @ np.linalg.eigh(np.cov((P - P.mean(0)).T))[1][:, 1]
                for half in ([e < 0, e >= 0] if w[1] > 1.55 * w[0] else [e == e]):
                    k[:] = 0
                    k[tuple(P[half].astype(int).T)] = 1
                    s = eyes.thing_of(k > 0, self.see, V)
                    s.xy = kin.unproject(P[half].mean(0)[None, ::-1], TABLE + .01)[0, :2]
                    if all(np.linalg.norm(s.xy - o.xy) > .013 for o in out):
                        out.append(s)
        return out

    def as_block(self, s, side=None):
        """A small thing as a Solid: the block whose outline covers its patch of colour best. side: if known."""
        y, x = np.nonzero(s.mask)
        x0, y0 = max(0, x.min() - 8), max(0, y.min() - 8)
        m = s.mask[y0:y.max() + 9, x0:x.max() + 9]
        m = cv2.morphologyEx(np.pad(m, 3).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))[3:-3, 3:-3] > 0

        def fit(v):
            k = np.zeros(m.shape, np.uint8)
            cv2.fillConvexPoly(k, cv2.convexHull(np.float32((kin.project(shape.cube_corners(v)) - [x0, y0]) * 8)).round().astype(np.int32), 1, shift=3)
            k = k > 0
            return (k & m).sum() / max((k | m).sum(), 1)
        c, W = np.asarray(s.xy, float)[:2], np.deg2rad(np.arange(0, 90, 7.5))
        best = max((fit((*c, a, w)), *c, a, w) for a in ([side] if side else np.arange(.012, .042, .003)) for w in W)
        for step in (.003, .0015):
            for _ in range(3):
                near = max((fit((best[1] + i * step, best[2] + j * step, a, best[4] + w)), best[1] + i * step, best[2] + j * step, a, best[4] + w)
                           for i in (-1, 0, 1) for j in (-1, 0, 1) for a in ([side] if side else (best[3] - step / 2, best[3], best[3] + step / 2)) for w in np.deg2rad((-step * 2500, 0, step * 2500)))
                if near[0] <= best[0]:
                    break
                best = near
        q, a, yaw = best[0], best[3], best[4]
        if q < .6:
            o = self.seen(s, .02)
            o.fit = float(q)
            return o
        g = (np.arange(max(int(round(a / .0015)), 4)) + .5) * .0015 - a / 2
        P = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2) @ np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
        o = Solid(np.array(best[1:3]), P, a)
        o.size, o.yaw, o.fit, o.thing = (a, a), yaw, float(q), s
        return o

    # ---------- by hand ----------
    def pan_posts(self, q):
        """The sides of the pan and its handle as small posts that the fingers keep clear of; its front edge is flat."""
        w = self.pan_was
        if "posts" not in w:
            A, a = raster(w["P"])
            A = np.pad(A, 14)
            B = cv2.morphologyEx(A, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23)))
            at = lambda k: a + (np.asarray(k, float) - 14) * CELL
            c = at(max(cv2.findContours(B, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0][::4])
            c = c[(c - w["p"]["mouth"]) @ w["p"]["out"] < -.014]
            y, x = np.nonzero(cv2.morphologyEx(A & ~cv2.dilate(B, np.ones((3, 3), np.uint8)), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))
            h = at(np.c_[x, y])
            w["posts"] = c, h[::max(1, len(h) // 40)]
        disc = np.array([[i, j] for i in (-.004, 0, .004) for j in (-.004, 0, .004)])
        back = lambda x: q["there"](x)
        c, h = w["posts"]
        W = [Solid(back(x), disc, .035) for x in c] + [Solid(back(x), disc, max(.02, (self.pan_z or .03) + .008)) for x in h]
        for o in W:
            o.size = .008, .008
        return W

    def by_hand(self, out, inside, tool, q, gentle=False):
        """Bring each of them into the pan between the fingers, the ones in the open first. How many could be planned.

        gentle: one that touches the pan is left alone rather than gripped so that the fingers may push the pan."""
        side = self.pan_was.get("side")
        S = [self.as_block(s, side) for _, s in out]
        if not side:
            good = [s.height for s in S if s.fit > .8]
            self.pan_was["side"] = float(np.median(good)) if good else None
        W, I = self.pan_posts(q), [self.as_block(s, side) for _, s in inside]
        for o in I:
            o.z0 = .004
        r, l = self.pan_was["round"], np.array([-q["out"][1], q["out"][0]])
        far = [q["mouth"] - a * q["out"] + b * l for a, b in ((r, 0.), (r - .015, .034), (r - .015, -.034), (r + .03, .018), (r + .03, -.018), (r - .045, 0.), (r - .03, .05), (r - .03, -.05))]
        brush = [self.seen(tool, .025)] if tool is not None else []
        gap = lambda s: min(np.linalg.norm(s.xy - o.xy) for o in [*W, *(o for o in S if o is not s)])
        S.sort(key=lambda s: -min(gap(s), .05))
        self.log(event="by_hand", at=[s.xy for s in S], fit=[s.fit for s in S], inside=[s.xy for s in I])
        n, self.brisk, self.afresh, since = 0, True, True, time.time()
        self.kept_back = []                                                # those that no way was found for
        for i, s in enumerate(S):
            rest, ok = S[i + 1:], False
            spots = sorted(far, key=lambda x: (min([np.linalg.norm(x - o.xy) for o in I] or [1.]) < .030))[:5]
            began = time.time()
            # if it cannot be taken at all, no other spot helps: two spots for each way to take it, and only then the others
            ways = (W, dict(_relay=True, easy=True)), (W, dict(_relay=True, easy=.015)), ([], dict(_relay=True, easy=.03)), (W, dict())
            tries = [(w, x) for k in (0, 2) for w in range(3) for x in spots[k:k + 2 + k]] + [(3, spots[0])]
            if gentle and np.linalg.norm(q["where"] - s.xy, axis=1).min() < .03:
                tries = [v for v in tries if v[0] in (0, 3)][:3]
            for w, to in tries:
                if time.time() - began > 110 or time.time() - since > 260:          # no longer than that between two pictures
                    break
                posts, kw = ways[w]
                if w == 3 and gentle and len(tries) <= 3:
                    kw = dict(_relay=True, easy=True)
                if self.move(s, to, 0., .004, near=[*rest, *posts, *brush], near1=[*I, *W], free_turn=True, **kw):
                    ok = True
                    self.log(event="brought", at=s.xy, way=w)
                    break
            if not ok:
                self.log(event="left_out", at=s.xy, spent=time.time() - began)
                self.kept_back.append(s)
                continue
            n += 1
            put = copy.copy(s)
            put.xy, put.z0 = np.asarray(to, float), .004
            I.append(put)
            yield
            since = time.time()
        self.brisk = self.afresh = False
        self.home()
        yield
        return n

    def brush_beside(self, tool, q, side):
        """Does the brush lie well beside the pan, on the side of the hand that used it?"""
        return self.brush_off(tool, q, side) > .20

    def brush_off(self, tool, q, side):
        """How far the middle of the brush lies from the middle of the pan, towards the side of the hand that used it."""
        return side * (tool.xy[0] - (q["mouth"] - self.pan_was["round"] * q["out"])[0])

    def no_ghosts(self, left, inside, tool, q):
        """Without what is none of them: as many as there were at first are in the pan, and this lies against the brush or the pan and has none of their colours; or the fingers closed on nothing there twice."""
        from .broom import ground
        P = np.concatenate([q["where"][::7], *([ground(tool, .004)[::7]] if tool is not None else [])])
        full, out = len(inside) >= max(1, len(self.pan_was.get("known", ()))), []
        C, known = tint(self.first), self.pan_was.get("known", ())
        for x, s in left:
            alike = min((np.linalg.norm(np.median(C[s.mask], 0) - c) for c in known), default=1.) < .05
            void = sum(np.linalg.norm(x - v) < .012 for v, _ in getattr(self, "void_", ()))
            if void > 1 or full and (void or not alike and np.linalg.norm(P - x, axis=1).min() < .02):
                self.log(event="ghost", at=x, void=void, alike=alike)
            else:
                out.append((x, s))
        return out

    def lay_aside(self, tool, q, side, others=(), look=False):
        """The brush ends up clear of the pan, on the side of the hand that used it; or clear of others that it keeps the fingers from; or elsewhere, to see what is under it."""
        mid = q["mouth"] - self.pan_was["round"] * q["out"]
        if tool is None or not others and not look and self.brush_beside(tool, q, side):
            return
        s, near, since, best = self.seen(tool, .025), [*self.pan_posts(q), *others], time.time(), (.08, None)
        for x, y in ((x, y) for Y in ((-.12, -.20), (-.04, .04)) for x in (.24, .30, .18) for y in Y):
            to = np.array([side * x, y])
            if time.time() - since > 90 or best[0] < .03 and time.time() - since > 25:
                break
            if min([np.linalg.norm(o.xy - to) for o in others] or [1.]) < .15 or look and np.linalg.norm(tool.xy - to) < .12 or side * (to[0] - mid[0]) < .20:
                continue
            if self.move(s, to, 0., near=near, near1=near, free_turn=True, _relay=True, easy=.006):
                break
            best = min(best, (self.depth, tuple(to)), key=lambda v: v[0])
        else:
            to = None
        if not self.queue:                                    # nowhere without touching anything: where it touches least
            to = best[1]
            if to is None or not self.move(s, np.array(to), 0., near=near, near1=near, free_turn=True, _relay=True, easy=.08):
                for to in ((side * .24, -.12), (side * .18, -.20), (side * .30, -.04)):          # it lies on the pan: then only what stands at the other place counts
                    if side * (to[0] - mid[0]) > .20 and self.move(s, np.array(to), 0., near=(), near1=near, free_turn=True, _relay=True, easy=.03):
                        break
                else:
                    return
        self.log(event="brush_aside", to=to, depth=self.depth)
        self.home()
        yield
        return True
