"""Out of one container, into the openings of another: which container is which shows in what lies in them, and where to put things in the round edges on its top.

The pieces are found as closed even patches about as big as the word says; two cameras tell how high they lie. Each is taken across, set upright in the air
and let down into an opening of its own. A lid is what reaches beyond the openings on one side only; it is closed along the circle about its hinge.
"""
import itertools

import cv2
import numpy as np

from . import eyes, kin, rings, whole
from .base import ARMS, QMAX, QMIN, chain, expm, solve, together
from .hands import grip
from .lexicon import SIZES

TABLE = .765
LIFT = .122            # a piece is taken this far up before it goes across the rim
HAND = [(0, 0, 0, 10), (-30, 0, 0, 20), (-60, 0, 0, 35), (-100, 0, 0, 50), (-158, 0, 0, 45), (-73, 0, 51, 30), (-86, 0, 25, 30), (-85, -45, 0, 28), (-85, 45, 0, 28), (-73, -32, 51, 20), (-73, 32, 51, 20)]
# the hand: points before (behind) its tip, along the opening, along its side, and how thick it is there (mm)
Z = np.array([0, 0, 1.])


def patches(rgb, near, cam, size, z):
    """[(fit, xy, long, across, direction, pixel)]: closed even patches of about this size (long, across) if they lie at height z."""
    k = 3 if cam is kin.HEAD else 1
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    g = cv2.GaussianBlur(cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC), (0, 0), 1.5)
    nb = cv2.resize(near.astype(np.uint8), None, fx=k, fy=k) > 0
    G = np.sqrt(sum(cv2.Sobel(g[..., i], cv2.CV_32F, 1, 0, scale=1 / 8) ** 2 + cv2.Sobel(g[..., i], cv2.CV_32F, 0, 1, scale=1 / 8) ** 2 for i in range(3)))
    out = []
    for lim in (2., 3., 4.5, 6.5):
        m = cv2.morphologyEx(((G < lim) & nb).astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
        for i in range(1, n):
            if st[i, 4] < 100:
                continue
            x0, y0, w, h = st[i, :4]
            c = max(cv2.findContours((lab[y0:y0 + h, x0:x0 + w] == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE, offset=(int(x0), int(y0)))[0], key=len)
            if len(c) < 10:
                continue
            P = cam.unproject((c[:, 0] + .5) / k - .5, TABLE + z)[:, :2]
            (x, y), (a, b), t = cv2.fitEllipse(np.float32(P * 1000))
            t = np.deg2rad(t + (90 if b >= a else 0))
            s, l = min(a, b) / 1000 + .004, max(a, b) / 1000 + .004           # (an edge has some width: what is even is a little smaller than the thing)
            full = cv2.contourArea(c) / max(cv2.contourArea(cv2.convexHull(c)), 1)
            v = min(s / size[1], size[1] / s) * min(l / size[0], size[0] / l) * full ** 2
            out.append((float(v), np.array([x, y]) / 1000, l, s, np.array([np.cos(t), np.sin(t)]), cam.project(np.r_[x / 1000, y / 1000, TABLE + z])))
    K = []
    for o in sorted(out, key=lambda o: -o[0]):
        if all(np.linalg.norm(o[1] - q[1]) > .6 * size[1] for q in K):
            K.append(o)
    return K


def filled(m):
    """All that lies within an outline: what is in a container may have been taken for something else."""
    c = np.concatenate(cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0])
    out = np.zeros(m.shape, np.uint8)
    cv2.fillConvexPoly(out, cv2.convexHull(c), 1)
    return out > 0


def _about(axis, a):
    n = np.linalg.norm(axis)
    return expm(axis / n * a) if n > 1e-6 else np.eye(3)


def round_outline(P):
    """(middle, radius) of the circle most of an outline lies on; the rest is wall seen below the rim, or cut off by an arm."""
    def circle(p):
        s = np.linalg.lstsq(np.c_[2 * p, np.ones(len(p))], (p ** 2).sum(1), rcond=None)[0]
        return s[:2], float(np.sqrt(max(1e-9, s[2] + s[:2] @ s[:2])))
    rng, best = np.random.default_rng(0), None
    for _ in range(400):
        c, r = circle(P[rng.choice(len(P), 3, False)])
        e = np.abs(np.linalg.norm(P - c, axis=1) - r)
        n = int((e < .0025).sum())
        if .03 < r < .25 and (best is None or n > best[0]):
            best = n, e < .004
    if best is None or best[0] < .2 * len(P):
        (cx, cy), (w0, w1), _ = cv2.fitEllipse(np.float32(P * 1000))
        return np.array([cx, cy]) / 1000, (w0 + w1) / 4000
    for _ in range(2):
        c, r = circle(P[best[1]])
        best = 0, np.abs(np.linalg.norm(P - c, axis=1) - r) < .004
    return c, r


class Unpacker:
    replans = 0            # new plans in a row after a look from the hand
    lid, closer_by, span, wider = None, 0., .036, .0095            # wider: so far the open fingers stand off on each side

    def between_containers(self, a, T):
        """(where the pieces lie, the pieces as the head camera sees them, the other container), or None."""
        noun, n = a.things[0].noun, a.things[0].count
        if noun not in SIZES:
            return None
        s = sorted(SIZES[noun], reverse=True)
        for L in self.holders(T):                               # the two may touch in one picture of the table and stand apart in another
            V = []
            for t in L:
                K = [k for k in patches(self.first, filled(t.mask), kin.HEAD, (s[0], s[1]), .035) if k[0] > .4]
                K = K[:n] if n else [k for k in K if k[0] > .6]
                V.append((sum(k[0] for k in K), t, K))
            V.sort(key=lambda v: -v[0])
            best = V[0]
            if best[0] >= .6 * (n or 1) or n and sum(k[0] > .6 for k in best[2]) >= max(2, .5 * n) and best[0] > 2.5 * V[1][0]:         # pieces that touch look like one: half of them will do, if nothing else shows any
                break
        else:
            return None
        _, src, K = best
        rest = [t for t in L if t is not src]
        goal = max(rest, key=lambda t: self.fits_word(a.on, t) + min(t.area / .02, 1.))
        return src, K, goal, (s[0], s[1])

    def holders(self, T):
        """The things on the table that are large enough to hold others, by each way to tell them apart that leaves two or more."""
        big = lambda T: [t for t in self.loose(T) if max(t.axes[:2]) > .12]
        for U in (T, getattr(self, "pieces", None) or ()):
            if len(big(U)) > 1:
                yield big(U)
        for t in sorted(big(T), key=lambda t: -t.area)[:2]:
            for P in whole.by_neck(t.mask):
                U = [u for u in T if u is not t] + [eyes.thing_of(p, self.see, self.head.v) for p in P]
                if len(big(U)) > 1:
                    yield big(U)

    def close_look(self, xy, z):
        w = self.watch(xy, z=z)
        if not w:
            return None
        _, arm, q = w
        self.lower(arm, q, 1.)
        self.hold(arm, 1., 5)
        yield
        rgb = self.picture(f"cam_{arm}_wrist")
        q = np.asarray(self.obs["state"][f"{arm}_arm_joint_state"], float)
        if self.dump:
            np.savez_compressed(f"{self.dump}_t{self.t}_{arm}.npz", rgb=rgb, q=q)
        self.rise(arm)
        self.home(arm)
        return rgb, kin.wrist(arm, q)

    def both_look(self, A, B):
        """Two places (xy, z) looked at at once, a hand over each: [(picture, camera)] * 2, or None if the hands would be in each other's way."""
        side = sorted((0, 1), key=lambda i: (A, B)[i][0][0])
        W = [self.watch(np.asarray((A, B)[i][0], float), z=(A, B)[i][1], arms=(arm,)) for i, arm in zip(side, ("left", "right"))]
        if not all(W) or abs(A[0][0] - B[0][0]) < .14:
            return None
        if float(np.linalg.norm(kin.fk("left", W[0][2])[0] - kin.fk("right", W[1][2])[0])) < .16:
            return None
        f = {w[1]: (lambda w=w: (self.lower(w[1], w[2], 1.), self.hold(w[1], 1., 5))) for w in W}
        together(self, f["left"], "left", f["right"], "right")
        yield
        out = [None, None]
        for i, arm in zip(side, ("left", "right")):
            rgb, q = self.picture(f"cam_{arm}_wrist"), np.asarray(self.obs["state"][f"{arm}_arm_joint_state"], float)
            if self.dump:
                np.savez_compressed(f"{self.dump}_t{self.t}_{arm}.npz", rgb=rgb, q=q)
            out[i] = rgb, kin.wrist(arm, q)
        together(self, lambda: (self.rise("left"), self.home("left")), "left", lambda: (self.rise("right"), self.home("right")), "right")
        return out

    def unpack(self, a):
        """Returns False if this is not such a case."""
        T = yield from self.scene()
        f = self.between_containers(a, T) if a.on is not None else None
        if f is None:
            return False
        src, K, goal, size = f
        n = a.things[0].count or len(K)
        # the rim of the container they lie in: its outline, at the height such a thing has
        H = SIZES[a.source.noun][2] if a.source.noun in SIZES else .4 * min(src.axes[:2])
        y, x = np.nonzero(src.mask ^ cv2.erode(src.mask.astype(np.uint8), np.ones((3, 3))).astype(bool))
        self.rim = (*round_outline(kin.unproject(np.c_[x, y].astype(float), TABLE + H)[:, :2]), H)
        self.log(event="from_container", at=src.xy, rim=self.rim, pieces=[[*k[1], *k[2:4], k[0]] for k in K], into=goal.xy)
        keep = list(self.tall)
        # the openings
        y, x = np.nonzero(goal.mask)
        P = kin.unproject(np.c_[x, y].astype(float), TABLE + .03)[:, :2]
        c = P.mean(0)
        half = float(np.percentile(np.abs(P - c).max(1), 99)) + .02
        self.tall.append((self.rim[0], self.rim[1], H))
        V, V2 = (yield from self.both_look((c - [0, .03], .05), (np.mean([k[1] for k in K], 0), .04))) or (None, None)
        if V is None:
            V = yield from self.close_look(c - [0, .03], .05)
        O = rings.find([V, (self.first, kin.HEAD)], c, half, max(n, 1)) if V else None
        self.log(event="rings", found=O and [O[0], O[1]], at=O and O[2], score=O and O[3])
        if not O or np.mean(O[3]) < .5:
            self.tall = keep
            return False
        self.box = self.box_of(goal, O)
        # how high the pieces lie
        items = [list(v) for v in (yield from self.insides(K, size, V2, n))]
        self.tall = keep
        hue = cv2.cvtColor(self.first, cv2.COLOR_RGB2LAB).astype(float)
        at = lambda k: hue[int(np.clip(k[5][1], 0, 479)), int(np.clip(k[5][0], 0, 639))]
        self.piece_hue = np.median([at(k) for k in K], 0)
        used, tries, looked, stuck, blind, old, arm = [], 0, False, 0, 0, None, None
        while len(used) < n and tries < 40 and self.t < self.LAST_TRY:          # shut with one of them outside it is all in vain: as long as there is time, go on
            tries += 1
            free = [q for q in O[2] if all(np.linalg.norm(q - u) > .01 for u in used)]
            if not free:
                break
            if not items:                                     # some are missing, and the head camera does not see them
                blind += 1
                if blind > 3:
                    break
                items = (yield from self.look_down(arm, [], size, n - len(used))) if blind % 2 else (yield from self.unserved(src, goal, size, n, O, used))
                continue
            W = self.ways(items, free, O, used, size)
            if not W:
                self.log(event="no_way", left=[s[0] for s in items])
                stuck += 1
                if old is not None and any(old["item"] is s for s in items):          # as it was planned before the hand had a closer look, only moved
                    old["g"] = old["g"] + np.r_[old["item"][0] - old["at"], 0.]
                    old["at"] = np.array(old["item"][0], float)
                    self.replans, W = 9, [old]
                elif stuck > 4:
                    break
                else:
                    items = (yield from self.look_down(arm, items, size, len(items))) if stuck % 2 else (yield from self.unserved(src, goal, size, n, O, used))          # look again, from elsewhere
                    continue
            old = None
            for w in W:
                w["had_look"] = looked
            looked = True
            w = min(W, key=lambda w: w["cost"] + sum(.6 for v in self.vain if np.linalg.norm(v[0] - w["at"]) < .03))
            missed, arm, self.filled_ones = len(self.vain), w["arm"], list(used)
            self.seek_again = False
            ok = yield from self.bring(w, items, size)
            if items and (self.seek_again or ok is False and len(self.vain) > missed and self.inside(w["at"])):          # the grip has pushed them about
                items = yield from self.look_down(arm, items, size, len(items))
                self.seen_from_above = any(self.inside(v[0]) for v in items)
                continue
            self.seen_from_above = self.seen_from_above and ok is None and len(self.vain) == missed
            if ok is None and items:                          # it lies differently from what was thought: plan anew
                old = w
                continue
            if ok:
                used.append(w["to"])
                items = [s for s in items if s is not w["item"]]
                stuck = blind = 0
            missed = len(self.vain) > missed                  # it stayed there: the hand looks again on its next way down
            if missed and sum(np.linalg.norm(v[0] - w["at"]) < .03 for v in self.vain) > 2:
                items = [s for s in items if s is not w["item"]]
            if len(used) < n and (ok or missed) and items:    # the others lie where they lay
                continue
            items = yield from self.unserved(src, goal, size, n, O, used)
        if len(used) < n or not (self.box and self.box["lid"]):
            self.home()
        yield
        return True

    LAST_TRY, IN_TIME = 600, 590          # steps: one more piece takes some 85, to shut the lid 65, a look before that 35; and 700 is what there is
    filled_ones = ()
    OFF_SIDE, OFF_SHORT = .007, .012
    seek_again = seen_from_above = False

    def inside(self, xy):
        return np.linalg.norm(np.asarray(xy, float)[:2] - self.rim[0]) < self.rim[1]

    def look_down(self, arm, items, size, n):
        """The pieces as they lie in the container now, n at most, seen from the hand over its middle; and those of `items` that lie elsewhere."""
        out = [s for s in items if not self.inside(s[0])]
        v = self.watch(self.rim[0], z=.04, arms=(arm,) if arm else ARMS)
        if not v:
            return out
        arm = v[1]
        self.over(arm, v[2], 1.)
        self.hold(arm, 1., 3)
        yield
        rgb, q = self.picture(f"cam_{arm}_wrist"), np.asarray(self.obs["state"][f"{arm}_arm_joint_state"], float)
        if self.dump:
            np.savez_compressed(f"{self.dump}_t{self.t}_{arm}.npz", rgb=rgb, q=q)
        cam = kin.wrist(arm, q)
        ys, xs = np.indices(rgb.shape[:2])
        G = cam.unproject(np.stack([xs, ys], -1).astype(float), TABLE + self.lie)
        K = [k for k in patches(rgb, np.hypot(G[..., 0] - self.rim[0][0], G[..., 1] - self.rim[0][1]) < .95 * self.rim[1], cam, size, self.lie) if k[0] > .55]
        self.log(event="look_down", arm=arm, seen=[[*k[1], k[0]] for k in K], of=n)
        self.replans = 0
        return out + [[k[1], self.lie, k[4], k[2], k[3]] for k in K[:max(0, n - len(out))]]

    def look_in(self, rgb, O, size):
        """(openings that hold a piece upright, the pieces that lie across one) as the head camera sees them."""
        hue = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(float)
        at = lambda x: np.median(hue[int(x[1]) - 2:int(x[1]) + 3, int(x[0]) - 2:int(x[0]) + 3].reshape(-1, 3), 0)
        ys, xs = np.indices(rgb.shape[:2])
        good, across, to = [], [], (self.piece_hue - self.box["hue"])[1:]
        if np.linalg.norm(to) < 6:                           # of one colour: nothing to tell them apart by
            return list(self.trusted), []
        for q in O[2]:
            c = at(kin.HEAD.project(np.r_[q, TABLE + O[0] + .008]))
            if (c - self.box["hue"])[1:] @ to < .4 * to @ to:
                continue
            z = O[0] + .004                                  # so high is the middle of one that lies on the edge of its opening
            G = kin.unproject(np.stack([xs, ys], -1).reshape(-1, 2).astype(float), TABLE + z)[:, :2].reshape(*xs.shape, 2)
            own = (hue - self.box["hue"])[..., 1:] @ to > .3 * to @ to
            K = [k for k in patches(rgb, (np.linalg.norm(G - q, axis=2) < .042) & own, kin.HEAD, size, z) if k[0] > .6 and np.linalg.norm(k[1] - q) < .02]
            self.log(event="look_in", at=q, long=K and K[0][2], wide=K and K[0][3], fit=K and K[0][0])
            if K and K[0][2] > max(1.12 * K[0][3], .94 * size[0]):
                across.append([K[0][1], z, K[0][4], K[0][2], K[0][3]])
            else:
                good.append(q)
        return good, across

    def unserved(self, src, goal, size, n, O, used):
        """The pieces still to be taken: those in the container, those that lie across an opening or on the table by now. Sets which openings are used."""
        self.trusted = list(used)
        if len(used) >= n and self.t > self.IN_TIME:         # no time left for a look
            self.log(event="all_in", n=n, seen=False)
            return []
        self.home()
        if len(used) >= n:                                   # all of them are thought to be in: one look from above tells
            yield
            if len(self.look_in(self.picture(), O, size)[0]) >= n:
                self.log(event="all_in", n=n)
                return []
        yield from self.scene()
        good, across = self.look_in(self.first, O, size)
        used[:] = good
        n -= len(good)
        hull = lambda t, k: cv2.dilate(filled(t.mask).astype(np.uint8), np.ones((k, k))) > 0
        K = [k for k in patches(self.first, hull(src, 5), kin.HEAD, size, self.lie) if k[0] > .4][:n]
        items = [[k[1], self.lie, k[4], k[2], k[3]] for k in K]
        ys, xs = np.indices(self.first.shape[:2])
        flat = .5 * size[1]
        G = kin.unproject(np.stack([xs, ys], -1).reshape(-1, 2).astype(float), TABLE + flat)[:, :2].reshape(*xs.shape, 2)
        bare = ~hull(src, 9) & ~hull(goal, 9) & (np.abs(G[..., 0]) < .48) & (G[..., 1] > -.34) & (G[..., 1] < .14)
        hue = cv2.cvtColor(self.first, cv2.COLOR_RGB2LAB).astype(float)
        S = [k for k in patches(self.first, bare, kin.HEAD, size, flat) if k[0] > .65 and np.linalg.norm(hue[int(np.clip(k[5][1], 0, 479)), int(np.clip(k[5][0], 0, 639))] - self.piece_hue) < 30]
        S = S[:max(0, n - len(items) - len(across))]
        self.log(event="left_in", at=[s[0] for s in items], beside=[k[1] for k in S], fit=[k[0] for k in S], across=[k[0] for k in across], done=len(good))
        return across + items + [[k[1], flat, k[4], k[2], k[3]] for k in S]

    def insides(self, K, size, V=None, n=0):
        """[(xy, height of the middle, direction, long, across)] from the head picture and one from close by."""
        c, self.lie = np.mean([k[1] for k in K], 0), .5 * size[1] + .012
        V = V or (yield from self.close_look(c, .04))
        if V:
            rgb, cam = V
            ys, xs = np.indices(rgb.shape[:2])
            G = cam.unproject(np.stack([xs, ys], -1).astype(float), TABLE + .035)
            N = [k for k in patches(rgb, np.hypot(G[..., 0] - c[0], G[..., 1] - c[1]) < self.rim[1] + .02, cam, size, .035) if k[0] > .4][:len(K) + 3]
            best = None
            for z in np.arange(.4 * size[1], .10, .002):
                A = [kin.unproject(k[5][None], TABLE + z)[0, :2] for k in K]
                B = [cam.unproject(k[5][None], TABLE + z)[0, :2] for k in N]
                if not B:
                    break
                D = np.array([[np.linalg.norm(p - q) for q in B] for p in A])
                e = float(np.minimum(D.min(1), .02).mean())
                if best is None or e < best[0]:
                    best = e, float(z), A, B, D
            self.log(event="lie_at", height=best and best[1], off=best and best[0], seen=len(N))
            if best and best[0] < .010:
                _, z, A, B, D = best
                self.lie = max(z - .16 * size[1], .4 * size[1])           # the even part of a round thing is its lit upper side: the middle lies a little lower
                A, B = ([c.unproject(k[5][None], TABLE + self.lie)[0, :2] for k in q] for c, q in ((kin.HEAD, K), (cam, N)))
                out = []
                for i, k in enumerate(K):
                    j = int(D[i].argmin())
                    out.append((B[j], self.lie, N[j][4], N[j][2], N[j][3]) if D[i, j] < .012 else (A[i], self.lie, k[4], k[2], k[3]))
                for b, k in zip(B, N):                        # those the head camera could not tell from their neighbours
                    if len(out) < n and k[0] > .6 and np.linalg.norm(b - self.rim[0]) < .9 * self.rim[1] and all(np.linalg.norm(b - o[0]) > .6 * size[1] for o in out):
                        out.append((b, self.lie, k[4], k[2], k[3]))
                return out
        return [(kin.unproject(k[5][None], TABLE + self.lie)[0, :2], self.lie, k[4], k[2], k[3]) for k in K]

    def box_of(self, t, O):
        """The frame of the thing with the openings: middle, direction towards its lid (or None), half its depth and breadth, height of its top."""
        zt, r, C, _ = O
        C = np.array(C)
        m = C.mean(0)
        if len(C) > 1:
            D = C[:, None] - C[None]
            L = np.linalg.norm(D, axis=2) + 9 * np.eye(len(C))
            d = D[np.unravel_index(L.argmin(), L.shape)]
        else:
            d = np.array([np.cos(t.axes[2]), np.sin(t.axes[2])])
        d = d / np.linalg.norm(d)
        y, x = np.nonzero(t.mask)
        P = kin.unproject(np.c_[x, y].astype(float), TABLE + zt)[:, :2] - m
        E = {tuple(u): float(np.percentile(P @ u, 99.5)) for u in (d, -d, np.array([-d[1], d[0]]), np.array([d[1], -d[0]]))}
        u = np.array(max(E, key=E.get))
        l = np.array([-u[1], u[0]])
        P0 = kin.unproject(np.c_[x, y].astype(float), TABLE)[:, :2] - m            # the wall on this side is seen down to the table: there its edge lies at height 0
        front = min(float(np.percentile(-Q @ u, 99.5)) for Q in (P, P0))
        side = min(float(np.percentile(sg * Q[Q @ u < 0] @ l, 99)) for Q in (P, P0) for sg in (1, -1))
        lid = E[tuple(u)] > 1.35 * front
        k = t.mask.astype(np.uint8)
        ring = (cv2.dilate(k, np.ones((25, 25))) > 0) & (cv2.dilate(filled(t.mask).astype(np.uint8), np.ones((9, 9))) == 0)
        self.ground_hue = np.median(cv2.cvtColor(self.first, cv2.COLOR_RGB2LAB)[ring].astype(float), 0) if ring.any() else None          # what it stands on
        mid = kin.HEAD.project(np.r_[m, TABLE + zt]).round().astype(int)
        lab = cv2.cvtColor(self.first, cv2.COLOR_RGB2LAB).astype(float)
        box = dict(seen=self.first, hue=np.median(lab[mid[1] - 2:mid[1] + 3, mid[0] - 2:mid[0] + 3].reshape(-1, 3), 0), middle=m, up=u, front=front, side=side, top=zt, lid=lid, far=E[tuple(u)])
        self.log(event="box", **{k: v for k, v in box.items() if k != "seen"})
        return box

    def gap(self, arm, Q, eggs, r, inside):
        """The least room between the arm and the rim, the box with its lid, and what already stands in it, for each pose."""
        P, w, tip, R = kin.chains(arm, Q)
        P = np.concatenate([P] + [(tip - R[:, :, 0] * b + R[:, :, 1] * e * self.span)[:, None] for b in (.004, .04) for e in (1, -1)], 1)
        w = np.r_[w, np.full(4, .006)]
        w[7] = .004                                           # the very tips are where they have to be
        h = P[..., 2] - TABLE - w
        c, r0, H = self.rim
        d = np.linalg.norm(P[..., :2] - c, axis=2)
        wall = r0 * (.62 + .38 * np.clip((h + w) / H, 0, 1))                    # it narrows towards its bottom
        g = [np.maximum(np.where(d < r0, wall - d, d - r0) - w - np.where(h > .6 * H, .006, 0.), h - H)]
        b = self.box
        q = P[..., :2] - b["middle"]
        u, l = q @ b["up"], np.abs(q @ np.array([-b["up"][1], b["up"][0]]))
        g.append(np.maximum(np.maximum(np.abs(u) - b["front"], l - b["side"]) - w, h - b["top"]))
        if b["lid"]:
            g.append(np.maximum(np.maximum(b["front"] - u - w, l - b["side"] - w), h - b["top"] - 2 * b["front"]))
        for e in eggs:
            g.append(np.linalg.norm(P - np.r_[e, TABLE + b["top"] - .004], axis=2) - r - w)
        return np.min(g, 0).min(1)

    vain = ()              # grips that came up empty: (place, way the hand pointed)
    by_lid, lean_by_ = 16., 0.    # the openings next to the standing lid first: with the others full no hand fits in there; how far askew (degrees) a piece may go in when there is no other way
    odd_ways = False           # whether to look through many more ways to take a piece

    def ways(self, items, free, O, used, size):
        """The ways to take one of the pieces: the usual ones if they are free, else many more; the hand never goes where the rim would stop it."""
        for self.odd_ways, self.wider, self.closer_by, self.lean_by_ in ((False, .0095, 0., 0), (True, .0065, 0., 0), (True, .0065, 0., 24), (True, .0065, .004, 24), (True, .0065, .008, 36)):
            W = [w for w in (self.way_over(s, items, free, O, used, size) for s in items) if w is not None]
            if any(w["clear"] > -.003 for w in W) or W and self.odd_ways:
                break
        self.odd_ways = False
        return W

    def hand_gap(self, P, M, items, s):
        """The least room of the hand alone (tips P, directions M) from the rim and from the other pieces; no joints are needed for that."""
        B, Y, S, w = np.array(HAND + [(b, e * self.span / .001, 0, 6) for b in (-4, -22, -40) for e in (1, -1)], float).T / 1000
        X = P[:, None] + B[None, :, None] * M[:, None, :, 0] + Y[None, :, None] * M[:, None, :, 1] + S[None, :, None] * M[:, None, :, 2]
        h = X[..., 2] - TABLE - w
        c, r0, H = self.rim
        d = np.linalg.norm(X[..., :2] - c, axis=2)
        wall = r0 * (.62 + .38 * np.clip((h + w) / H, 0, 1))
        g = np.maximum(np.where(d < r0, wall - d, d - r0) - w - np.where(h > .6 * H, .006, 0.), h - H).min(1)
        g = np.minimum(g, h.min(1) - .003)
        for n in items:
            if n is not s:
                v = X - np.r_[n[0], TABLE + n[1]]
                e = np.r_[n[2], 0.]
                v = v - np.clip(v @ e, -(n[3] - n[4]) / 2, (n[3] - n[4]) / 2)[..., None] * e
                g = np.minimum(g, (np.linalg.norm(v, axis=2) - w - n[4] / 2 + .003).min(1))
        return g

    def standing_by(self, s, used, zt, size):
        """What already stands in the openings, for a piece that is taken from beside it."""
        return [] if self.inside(s[0]) else [[np.asarray(u, float), zt - .010, np.array([1., 0.]), size[1], size[1]] for u in used]

    def hard_way(self, s, items, free, O, used, size):
        """way_over() for a piece that lies badly: thousands of grips, those first that keep the hand clear."""
        xy, z, d, L, w = s
        V = list(itertools.product(np.deg2rad((45, 32, 20, 8)), (1, -1), (1, -1), (.003, -.002, .008), np.deg2rad((0, 14, -14, 28, -28)), np.deg2rad((0, 20, -20, 40, -40)), (.010, .004)))
        U, M, P, C = [], [], [], []
        for beta, sa, sg, off, turn, roll, deep in V:
            up = sa * np.r_[kin.rot(2, turn)[:2, :2] @ d, 0.]
            p = -np.cos(beta) * Z - np.sin(beta) * up
            o = sg * np.cross(Z, up)
            p, o = (v * np.cos(roll) + np.cross(up, v) * np.sin(roll) + up * (up @ v) * (1 - np.cos(roll)) for v in (p, o))
            U.append(up), M.append(np.stack([p, o, np.cross(p, o)], 1)), P.append(np.r_[xy, TABLE + z] + up * off + p * deep)
            C.append(.3 * abs(beta - np.pi / 4) + abs(turn) + .3 * abs(roll) + 15 * (.010 - deep))
        M, P, C = np.array(M), np.array(P), np.array(C)
        room = self.hand_gap(P, M, items + self.standing_by(s, used, O[0], size), s)
        C = C + 60 * np.maximum(0., .006 - room) + np.array([sum(.9 for x, m in self.vain if np.linalg.norm(x - xy) < .03 and m @ v > .93) for v in M[:, :, 0]])
        K = [i for i in np.argsort(C) if room[i] > -.003 - self.closer_by][:240]
        res = []
        for arm in ARMS if K else ():
            q, ok = solve(arm, P[K], M[K])
            q2, ok2 = self.lifted(arm, P[K], M[K], q)
            q1, ok1 = solve(arm, P[K] - M[K][:, :, 0] * .05, M[K], [q])
            g = np.minimum(np.minimum(self.gap(arm, q, (), 0, True), self.gap(arm, q1, (), 0, True)), room[K])
            far = np.abs(q1 - self.last()[0][arm]).max(1)
            for j in np.flatnonzero(ok & ok1 & ok2 & (g > -.004 - self.closer_by)):
                i = K[j]
                res.append((C[i] + 60 * max(0., room[i] - g[j]) + .15 * far[j] + 3 * max(0, -xy[0] * np.sign(kin.BASE[arm][0]) - .06), i, (arm, V[i][0], U[i], M[i], P[i], V[i][3], C[i]), q2[j], float(g[j])))
        return self.stand_in(res, s, free, used, size, O[0], O[1])

    def way_over(self, s, items, free, O, used, size):
        """How to take a lying piece and let it down upright in one of the free openings."""
        xy, z, d, L, w = s
        self.span = w / 2 + self.wider + .006
        zt, r = O[0], O[1]
        G = []
        if self.odd_ways:
            return self.hard_way(s, items, free, O, used, size)
        for arm, beta, sa, sg, off, turn, roll in itertools.product(ARMS, np.deg2rad((45, 35, 55, 25, 65)), (1, -1), (1, -1), (.004, 0.), np.deg2rad((0, 15, -15)), np.deg2rad((0, 14, -14, 28, -28))):
            up = sa * np.r_[kin.rot(2, turn)[:2, :2] @ d, 0.]                 # this end will be up
            p = -np.cos(beta) * Z - np.sin(beta) * up
            o = sg * np.cross(Z, up)
            p, o = (v * np.cos(roll) + np.cross(up, v) * np.sin(roll) + up * (up @ v) * (1 - np.cos(roll)) for v in (p, o))         # it is round: the hand may lean about its length
            g = np.r_[xy, TABLE + z] + up * off + p * .010
            near = [abs((q[0] - g[:2]) @ o[:2]) for q in items if q is not s and abs((q[0] - g[:2]) @ up[:2]) < .5 * L]
            tight = max(0., w / 2 + .5 * size[1] + .016 - min(near)) if near else 0.
            G.append((arm, beta, up, np.stack([p, o, np.cross(p, o)], 1), g, off, .3 * abs(beta - np.pi / 4) + abs(turn) + .3 * abs(roll) + 20 * tight))
        res = []
        for arm in ARMS:
            K = [g for g in G if g[0] == arm]
            M, P = np.array([g[3] for g in K]), np.array([g[4] for g in K])
            q, ok = solve(arm, P, M)
            q2, ok2 = self.lifted(arm, P, M, q)
            q1, ok1 = solve(arm, P - M[:, :, 0] * .05, M, [q])
            room = np.minimum(self.gap(arm, q, (), 0, True), self.gap(arm, q1, (), 0, True))
            beside = np.full(len(K), 9.)                                          # the open fingers on their way in must not land on the others
            for n in items + self.standing_by(s, used, zt, size):
                if n is s:
                    continue
                e = np.r_[n[2], 0.]
                c = np.r_[n[0], TABLE + n[1]]
                for f, b in itertools.product((1, -1), (0., .012, .025, .04, .055)):
                    v = P + M[:, :, 1] * (f * (w / 2 + self.wider + .004)) - M[:, :, 0] * b - c
                    v = v - np.clip(v @ e, -(n[3] - n[4]) / 2, (n[3] - n[4]) / 2)[:, None] * e           # it is longer than wide
                    beside = np.minimum(beside, np.linalg.norm(v, axis=1) - n[4] / 2 - .006)
            good = ok & ok1 & ok2 & (room > -.004 - self.closer_by) & (beside > -.008 - .5 * self.closer_by)
            room = np.minimum(room, beside)
            far = np.abs(q1 - self.last()[0][arm]).max(1)                         # turning the wrist most of the way round takes long, and turned by half the fingers hold it as well
            for i in np.flatnonzero(good):
                res.append((K[i][6] + .15 * far[i] + 45 * max(0., .008 - room[i]) + sum(.7 for x, m in self.vain if np.linalg.norm(x - xy) < .03 and m @ K[i][3][:, 0] > .93) + 3 * max(0, -xy[0] * np.sign(kin.BASE[arm][0]) - .06), i, K[i], q2[i], float(room[i])))
        return self.stand_in(res, s, free, used, size, zt, r)

    @staticmethod
    def lifted(arm, P, M, q):
        """The arm with the piece held clear of the rim; near its base the hand has to point outwards more and more on its way up."""
        out, ok = q.copy(), np.zeros(len(P), bool)
        r = P[:, :2] - kin.BASE[arm][:2]
        a = np.stack([r[:, 1], -r[:, 0], 0 * r[:, 0]], 1) / np.maximum(np.linalg.norm(r, axis=1), 1e-6)[:, None]       # turns "down" to "outwards"
        for t in np.deg2rad((0, 20, 40, 60)):
            i = np.flatnonzero(~ok)
            if not len(i):
                break
            M2 = np.stack([expm(a[j] * t) @ M[j] for j in i]) if t else M[i]
            v, good = solve(arm, P[i] + Z * LIFT, M2, [q[i]])
            out[i[good]], ok[i[good]] = v[good], True
        return out, ok

    def stand_in(self, res, s, free, used, size, zt, r):
        """The best grip of these with a way to let the piece down upright in one of the free openings."""
        xy, z, d, L, w = s
        res.sort(key=lambda v: v[0])
        if not res:
            self.log(event="no_grip", at=xy, height=z)
            return None
        best = None
        for fine, (c0, _, (arm, beta, up, M0, g, off, _), q2, clear) in [(f, v) for f in (False, True) for v in self.unlike(res, 60 if f else 24)]:
            if fine and best is not None:
                break
            C = []
            askew = [t for t in np.deg2rad((0, 12, 24, -12, -24, 36, -36) if fine else (0, 12, 24)) if np.hypot(w / 2 * np.cos(t), L / 2 * np.sin(t)) < r - .0006 or abs(t) < np.deg2rad(self.lean_by_) + .01]          # so far it may stand askew and still go in
            for to, th, ask in itertools.product(free, np.deg2rad(np.arange(0, 360, 10 if fine else 20)), askew):
                h = np.array([np.cos(th), np.sin(th), 0.])
                M1 = np.stack([Z, np.cross(h, Z), h], 1) @ np.stack([up, np.cross(Z, up), Z], 1).T @ M0
                M1 = _about(np.cross(M1[:, 0], -Z), ask) @ M1                           # the hand the steeper
                p1 = M1[:, 0]
                tip = np.r_[to, TABLE + zt + .010]
                tip[:2] += (p1 * .007)[:2]
                C.append((to, M1, tip, ask))
            P, M = np.array([v[2] for v in C]), np.array([v[1] for v in C])
            q, ok = solve(arm, P, M, [q2] + [q2 * 0 + [0, 1.4, 1.4, .5, 0, 0]])
            qa, oka = solve(arm, P + Z * .06, M, [q])
            room = np.minimum(self.gap(arm, q, used, size[1] / 2, False), self.gap(arm, qa, used, size[1] / 2, False))
            for i in np.flatnonzero(ok & oka & (room > (-.004 if fine else -.002))):
                to = C[i][0]
                v = c0 + (2. * max(0., M[i][:2, 0] @ self.box["up"] - .5) if self.box["lid"] else 0.) + .25 * abs(C[i][3]) + 1.5 * max(0., abs(C[i][3]) - .22) + .1 * np.abs(q[i] - q2).max() + 10 * max(0., .012 - room[i]) - (self.by_lid if self.box["lid"] else 2.) * (to - self.box["middle"]) @ self.box["up"]
                if best is None or v < best[0]:
                    go, q0, _ = chain(arm, [(g - M0[:, 0] * .05, M0), (g, M0), (g + Z * LIFT, kin.fk(arm, q2)[1]), (P[i] + Z * .06, M[i]), (P[i], M[i])], jump=2.9)
                    if go:
                        best = v, dict(item=s, arm=arm, g=g, M0=M0, M2=kin.fk(arm, q2)[1], wider=self.wider, p=P[i], M1=M[i], to=to, cost=v, room=float(room[i]), clear=clear, width=w, at=xy, beta=float(np.rad2deg(beta)), start=q0)
        if best is None:
            self.log(event="no_place", at=xy, grips=len(res))
        return best and best[1]

    @staticmethod
    def unlike(res, n):
        """The best few of each hand, lean and end, not many of one sort."""
        out, had = [], {}
        for v in res:
            k = v[2][0], *np.round(v[2][3][:, 0] / .5).astype(int), *np.round(v[2][2][:2]).astype(int)
            had[k] = had.get(k, 0) + 1
            if had[k] <= 2:
                out.append(v)
        return out[:n]

    def aim(self, w, items, size):
        """The hand is over the piece: where that and the others lie now, seen from here. False: another way has to be found."""
        arm = w["arm"]
        rgb, q = self.picture(f"cam_{arm}_wrist"), np.asarray(self.obs["state"][f"{arm}_arm_joint_state"], float)
        if self.dump:
            np.savez_compressed(f"{self.dump}_t{self.t}_{arm}.npz", rgb=rgb, q=q)
        cam = kin.wrist(arm, q)
        ys, xs = np.indices(rgb.shape[:2])
        lie = w["item"][1]
        G = cam.unproject(np.stack([xs, ys], -1).astype(float), TABLE + lie)
        inside = self.inside(w["at"])
        c, r = (self.rim[0], .9 * self.rim[1]) if inside else (w["at"], .06)          # in the container, or beside it on the table, or across an opening
        near = np.hypot(G[..., 0] - c[0], G[..., 1] - c[1]) < r
        across = not inside and lie > .6 * size[1]
        if across:                                             # the openings and what stands in them look like pieces from above
            to_ = (self.piece_hue - self.box["hue"])[1:]
            near &= (np.hypot(G[..., 0] - c[0], G[..., 1] - c[1]) < .040) & ((cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(float) - self.box["hue"])[..., 1:] @ to_ > .3 * to_ @ to_)
        K = patches(rgb, near, cam, size, lie)
        faint = [k[1] for k in K if k[0] > .3]                 # cut off by the edge of the picture, or pale before something pale
        K = [k for k in K if k[0] > .6]
        to, had = {}, set()
        for d, i, j in sorted((float(np.linalg.norm(s[0] - k[1])), i, j) for i, s in enumerate(items) for j, k in enumerate(K)):
            if i not in to and j not in had and d < (.015 if across else .035):
                to[i] = j
                had.add(j)
        i = next(i for i, s in enumerate(items) if s is w["item"])
        was, d0 = np.array(w["at"], float), items[i][2]
        least = min(-.005, self.hand_gap(w["g"][None], w["M0"][None], items, items[i])[0] - .004)
        if i not in to:                                       # it may have rolled further, when nothing else is where it is now
            J = [j for j in range(len(K)) if j not in had and np.linalg.norm(K[j][1] - was) < (.015 if across else .09)]
            u = cam.project(np.r_[was, TABLE + lie])
            if J:
                to[i] = min(J, key=lambda j: np.linalg.norm(K[j][1] - was))
            elif inside and (self.seen_from_above or any(np.linalg.norm(x - was) < .022 for x in faint) or not (40 < u[0] < 600 and 60 < u[1] < 440)):
                pass                                          # a moment ago it was there, or something is, or it cannot be seen from here
            elif inside and w["had_look"] and (not K or any(np.linalg.norm(v[0] - was) < .03 for v in self.vain)):
                self.log(event="aim_gone", at=was, again=True)
                self.seek_again = True
                return False
            elif not across and w["had_look"] and 60 < u[0] < 580 and 60 < u[1] < 300 and len(to) == len(items) - 1:
                self.log(event="aim_gone", at=was)
                del items[i]
                return False
        for n, j in to.items():
            k = K[j]
            if k[0] < .72 and abs(k[4] @ items[n][2]) < .7:       # half hidden, it seems to lie quite another way: only its place is believed
                items[n][0] = k[1]
                continue
            items[n][0], items[n][3], items[n][4] = k[1], k[2], k[3]
            if k[2] > 1.12 * k[3]:
                items[n][2] = k[4] * (np.sign(k[4] @ items[n][2]) or 1.)
        v, d1 = items[i][0] - was, items[i][2]
        a = float(np.arctan2(d0[0] * d1[1] - d0[1] * d1[0], d0 @ d1))
        self.log(event="aim", arm=arm, seen=len(K), of=len(items), found=i in to, fit=K[to[i]][0] if i in to else 0., moved=v, turned=np.rad2deg(a))
        if i not in to or np.linalg.norm(v) < .0015 and abs(a) < .07:
            return True
        for t in (a, .5 * a, 0.):
            if abs(t - a) > .35:
                break
            T = kin.rot(2, t)
            g, M = np.r_[items[i][0], TABLE + items[i][1]] + T @ (w["g"] - np.r_[was, TABLE + items[i][1]]), T @ w["M0"]
            q0, ok = solve(arm, [g, g - M[:, 0] * .05], [M, M], [q])
            if not ok.all() or self.hand_gap(g[None], M[None], items, items[i])[0] < least or self.gap(arm, q0, (), 0, True).min() < min(-.005, w["clear"] - .004):
                continue
            q2, ok2 = self.lifted(arm, g[None], M[None], q0[:1])
            if ok2[0]:
                w.update(g=g, M0=M, M2=kin.fk(arm, q2[0])[1], at=items[i][0])
                return True
        self.replans += 1
        self.log(event="aim_new_plan", n=self.replans)
        return self.replans > 3                               # the views do not agree: as planned, then

    def bring(self, w, items, size):
        arm, g, M0, p, M1 = w["arm"], w["g"], w["M0"], w["p"], w["M1"]
        self.log(event="unpack", arm=arm, at=w["at"], into=w["to"], cost=w["cost"], room=w["room"], clear=w["clear"], hand=M0[:, 0], then=M1[:, 0], tip=g)
        og = grip(w["width"] / 2 + w["wider"])
        back = g - M0[:, 0] * .05
        other = "right" if arm == "left" else "left"
        for u in (.07, .045, .02, 0.):                                 # as high above it as this hand can be
            q, e, _ = kin.ik(arm, back + Z * u, M0, w["start"])        # on from there the wrist does not run into the end of its range
            if e < .004:
                break
        go = (lambda: self.over(arm, q, og)) if e < .004 else lambda: self.hold(arm, og, 1)
        if np.abs(self.last()[0][other]).max() > .05:                  # the other one leaves meanwhile
            together(self, lambda: self.home(other), other, lambda: (self.hold(arm, self.last()[1][arm], 8), go()), arm)
        else:
            go()
        self.hold(arm, og, 2)
        yield
        self.span = w["width"] / 2 + w["wider"] + .006
        if not self.aim(w, items, size):
            return None
        self.replans = 0
        g, M0 = w["g"], w["M0"]
        back = g - M0[:, 0] * .05
        self.line(arm, back, M0, og, .026)
        self.line(arm, g, M0, og, .015)
        self.hold(arm, og, 2)
        yield
        off = M0.T @ (kin.fk(arm, np.asarray(self.obs["state"][f"{arm}_arm_joint_state"], float))[0] - g)
        if (abs(off[1]) > self.OFF_SIDE or off[0] < -self.OFF_SHORT) and len(self.vain) < 6:          # something in the way has stopped the hand or pushed it aside: the fingers would close beside the piece
            self.log(event="in_the_way", at=w["at"], off=off)
            self.vain = [*self.vain, (np.asarray(w["at"], float), M0[:, 0])]
            self.line(arm, back + Z * .02, M0, og, .03)
            return None
        for f in np.linspace(og, 0., 4)[1:]:
            self.hold(arm, float(f), 1)
        self.hold(arm, 0., 4)
        self.line(arm, g + Z * LIFT, w["M2"], 0., .026, ease=2)
        yield
        if not self.holds(arm, .5 * w["width"]):
            self.log(event="nothing_held", at=w["at"])
            self.vain = [*self.vain, (np.asarray(w["at"], float), M0[:, 0])]
            self.hold(arm, 1., 3)
            return False
        n, v = len(self.queue), self.round_lid(g[:2], p[:2])
        q, e, _ = kin.ik(arm, p + Z * .085, M1, self.last()[0][arm])          # it hangs below the fingers: across at full height, down only over the opening
        if e < .004 and (q > QMIN).all() and (q < QMAX).all():
            if v is not None:                                  # not straight through the standing lid
                x = np.r_[v, p[2] + .085]
                q, e, _ = kin.ik(arm, x, M1, self.last()[0][arm])
                if e < .004 and (q > QMIN).all() and (q < QMAX).all() and abs(q[5]) < 3.05:
                    self.line(arm, x, M1, 0., .036, ease=2)
                    self.log(event="round_lid", by=v)
                else:
                    self.go_round(arm, v, p, w["M2"], M1)
            self.line(arm, p + Z * .085, M1, 0., .036, ease=3)
            self.line(arm, p + Z * .045, M1, 0., .02)
        else:
            if v is not None:
                self.go_round(arm, v, p, w["M2"], M1)
            self.line(arm, p + Z * .06, M1, 0., .036, ease=3)
        if abs(self.last()[0][arm][5]) > 3.05:                 # that way round the wrist comes to its end
            self.queue = self.queue[:n]
            if v is not None:
                self.go_round(arm, v, p, w["M2"], M1)
            q, ok = solve(arm, [p + Z * .06], [M1], [self.last()[0][arm]])
            self.joints(arm, q[0], 0., .12)
        self.hold(arm, 0., 2)
        yield
        if not self.holds(arm, .5 * w["width"]):
            self.log(event="lost", at=p[:2])
            return False
        self.line(arm, p + Z * .02, M1, 0., .016)
        self.line(arm, p, M1, 0., .010, ease=1)
        self.hold(arm, og, 3)
        self.line(arm, p - M1[:, 0] * .035 + Z * .03, M1, og, .018)
        aside = np.r_[self.box["up"], 0.] * .04 if self.box["lid"] else 0.          # with narrow fingers and away from the lid: a touch and it falls shut
        self.line(arm, p - M1[:, 0] * .035 + Z * .09 - aside, M1, .35 * og, .030)
        yield
        return True

    def go_round(self, arm, v, p, M0, M1):
        """To a point beside the lid by the joints, the hand turned as far from M0 to M1 as the wrist allows there."""
        now = self.last()[0][arm]
        M = [M0 @ cv2.Rodrigues(cv2.Rodrigues(M0.T @ M1)[0] * k)[0] for k in (1., .75, .5, .25, 0.)]
        P = [np.r_[v, p[2] + .085 + up] for up in (0., .03) for _ in M]
        q, ok = solve(arm, P, M * 2, [now, now * 0 + [0, 1.4, 1.4, .5, 0, 0]])
        i = min(np.flatnonzero(ok), key=lambda i: np.abs(q[i] - now).max() + .3 * (i > 4), default=None)
        self.log(event="round_lid", by=v, joints=True, way=i)
        if i is not None:
            self.joints(arm, q[i], 0., .12)

    def round_lid(self, a, b):
        """Where to pass so that the way from a to b does not lead through the lid that stands open behind the openings; None if it does not anyway."""
        B = self.box
        if not (B and B["lid"]):
            return None
        u = B["up"]
        l = np.array([-u[1], u[0]])
        f = lambda x: np.array([(x - B["middle"]) @ u, (x - B["middle"]) @ l])
        A, E = f(np.asarray(a, float)), f(np.asarray(b, float))
        w = B["side"] + .045
        if not any(x[0] > B["front"] - .03 and abs(x[1]) < w for x in A + (E - A) * np.linspace(0, 1, 40)[:, None]):
            return None
        return B["middle"] + u * (min(E[0], .03) - .015) + l * np.sign(A[1] or 1.) * (B["side"] + .06)

    def lid_at(self, b, edge, out_):
        """How far the lid stands open, and how deep it is: the far outline is the edge of its back, the first step in brightness before that its rim."""
        g = cv2.GaussianBlur(cv2.cvtColor(self.first, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), .8)
        l = np.array([-b["up"][1], b["up"][0]])
        S = np.arange(b["far"] + .01, b["front"], -.001)
        V = [v for v in np.linspace(-.7, .7, 15) if abs(v) > .33]
        X = np.array([[np.r_[b["middle"] + b["up"] * s + l * v * b["side"], TABLE + b["top"]] for s in S] for v in V])
        uv = kin.HEAD.project(X.reshape(-1, 3)).astype(np.float32).reshape(len(V), len(S), 2)
        G = np.median(np.gradient(cv2.remap(g, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR), axis=1), 0)
        G = np.abs(cv2.GaussianBlur(G[None].astype(np.float32), (0, 0), 2.)[0])
        i0 = int(np.argmax(G[:30]))                                              # table -> lid
        inner = G[i0 + 12:]
        P = [j for j in range(1, len(inner) - 1) if inner[j] >= inner[j - 1] and inner[j] >= inner[j + 1] and inner[j] > .3 * inner.max()]
        mid = kin.HEAD.project(np.array([np.r_[b["middle"] + b["up"] * s, TABLE + b["top"]] for s in S]))
        A = np.deg2rad(np.arange(70, 136, 1))
        rim = mid[i0 + 12 + P[0]] if P else mid[i0]
        al = float(A[np.argmin([np.linalg.norm(kin.HEAD.project(edge(t)[None])[0] - rim) for t in A])])
        W = np.arange(0, .08, .002)
        thick = float(W[np.argmin([np.linalg.norm(kin.HEAD.project((edge(al) + out_(al) * w)[None])[0] - mid[i0]) for w in W])]) if P else 0.
        return al, thick

    def do_close(self, a, T, acts):
        """A lid that stands open: push it over from behind, along the circle about its hinge, and press it down."""
        b = getattr(self, "box", None)
        if not b or not b["lid"]:
            if a.things and (yield from self.fold_up(a, acts)):
                return
            self.log(event="cannot", do="close")
            self.ajar = {t.noun for t in a.things} if a.things else set()
            return
        u, D = np.r_[b["up"], 0.], 2 * b["front"]
        hinge = np.r_[b["middle"] + b["up"] * b["front"], TABLE + b["top"]]
        edge = lambda t, k=1.: hinge + k * D * (np.sin(t) * Z - np.cos(t) * u)
        out_ = lambda t: np.sin(t) * u + np.cos(t) * Z                       # out of its back
        al, thick = self.lid_at(b, edge, out_)
        if al < np.deg2rad(75):                                # not to be made out now: as it stood when nothing had been put in yet
            now, self.first = self.first, b["seen"]
            al, thick = self.lid_at(b, edge, out_)
            self.first = now
            if al < np.deg2rad(75):
                al = np.deg2rad(97)                            # a lid that stays open by itself stands a little past upright
        l, best = np.cross(Z, u), None
        for arm, k, side, e0, e1, sg in itertools.product(ARMS, (.92, .97, .85), (0., .02, -.02), np.deg2rad((15, 22, 30, 38)), np.deg2rad((15, 0, 30)), (1, -1)):
            th = np.r_[np.linspace(al, .12, 12), .0]
            o, way, bad = sg * l, [], 0.
            for t in th:                                      # the finger hangs over its edge and pulls from behind
                n = out_(t)
                e = e1 + (e0 - e1) * np.clip((t - .3) / (al - .3), 0, 1)
                p = -np.cos(e) * Z + np.sin(e) * u
                x = edge(t, k) + side * l + n * (thick + .013)
                way.append((x, np.stack([p, o, np.cross(p, o)], 1)))
                if t > .7:                                    # the edge has to stay on this side of the finger
                    bad = max(bad, .008 - (edge(t) + n * thick + side * l - x) @ -(np.cos(e) * u + np.sin(e) * Z))
            M = way[0][1]
            way = [(edge(al) + out_(al) * thick + side * l + u * .04 + Z * .045, M), (way[0][0] + u * .014, M)] + way
            q, ok = solve(arm, [x for x, _ in way], [m for _, m in way])
            good, c = False, 0.
            if ok.all():
                good, _, c = chain(arm, way, jump=1.8)
            v = (0 if good else 3 + (~ok).sum()) + c + 60 * max(0., bad) + 3 * abs(side) + .5 * (.92 - k)
            if best is None or v < best[0]:
                best = v, arm, way, good, bad, np.rad2deg([e0, e1]), k
        self.log(event="close", open=np.rad2deg(al), thick=thick, hinge=hinge, long=D, found=best is not None and best[3], arm=best and best[1], cost=best and best[0], through=best and best[4], slant=best and best[5], at_part=best and best[6])
        if best is None or not best[3]:
            return
        _, arm, way = best[:3]
        lab = lambda rgb: cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(float)
        seen = np.array([kin.project(edge(al, k) + l * v * b["side"])[:2] for k in (.35, .55, .75, .9) for v in (-.6, -.3, 0., .3, .6)]).round().astype(int)
        at = lambda g: np.array([g[y - 2:y + 3, x - 2:x + 3].mean((0, 1)) for x, y in seen])
        before = at(lab(self.first))
        for part, deep in ((None, 0.), (.60, .05), (None, 0.), (.45, .07)):
            q, ok = solve(arm, [way[0][0]], [way[0][1]])
            other = "right" if arm == "left" else "left"
            if np.abs(self.last()[0][other]).max() > .05:
                together(self, lambda: self.home(other), other, lambda: (self.hold(arm, 0., 14), self.over(arm, q[0], 0.)), arm)          # the other hand clears the place first
            else:
                self.over(arm, q[0], 0.)
            if part is None:                                  # past the top it falls shut by itself; pressed hard it may spring open again
                n = 2 + int((np.linspace(al, .12, 12) > .5).sum())
                for x, M in way[1:n]:
                    self.line(arm, x, M, 0., .014)
                self.line(arm, x + Z * .07, M, 0., .022)
                self.home(arm)
                yield
                if not self.is_shut(at(lab(self.picture())), before, part):
                    continue
                on = way[-1][0] + u * .35 * D                  # it may lie on a piece that stands askew: once more, lightly, on its middle
                M = way[-1][1]
                q, ok = solve(arm, [on + Z * .08], [M])
                if not ok[0]:
                    return
                self.over(arm, q[0], 0.)
                self.line(arm, on + Z * .004, M, 0., .016)
                self.line(arm, on - Z * .025, M, 0., .006)
                self.hold(arm, 0., 4)
                self.line(arm, on + Z * .08, M, 0., .012)
                self.home(arm)
                yield
                if self.is_shut(at(lab(self.picture())), before, 0.):
                    return
                continue
            for i, (x, M) in enumerate(way[1:]):
                self.line(arm, x, M, 0., .016)
            self.hold(arm, 0., 1)
            x, M = way[-1]
            on = x + u * (.95 - part) * D                           # down it is; pressed at its edge the finger slips off, so hop to the flat middle before it springs up again, and press until the catch snaps
            self.line(arm, .6 * x + .4 * on + Z * .012, M, 0., .016)
            self.line(arm, on + Z * .004, M, 0., .016)
            self.line(arm, on - Z * deep, M, 0., .009)
            self.hold(arm, 0., 6)
            self.line(arm, on + Z * .09, M, 0., .022)
            self.home(arm)
            yield
            if self.is_shut(at(lab(self.picture())), before, part):
                return

    def is_shut(self, now, before, part):
        """Where the open lid was seen there is now what the box stands on."""
        off = float(np.median(np.linalg.norm(now - before, axis=1)))
        bare = float(np.median(np.linalg.norm(now - self.ground_hue, axis=1))) if self.ground_hue is not None else 20.
        self.log(event="shut", ok=bare < off, change=off, from_bare=bare, part=part)
        return bare < off
