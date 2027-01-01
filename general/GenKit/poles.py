"""Things with a hole that belong on upright rods: which rod for which kind, and putting them on."""
import cv2
import numpy as np

from . import kin
from .base import ARMS, TABLE
from .hands import Solid

RODS = {"peg", "pole", "rod", "post", "spindle", "dowel", "stick", "pin"}


def _lab(rgb):
    return cv2.cvtColor(cv2.GaussianBlur(rgb, (3, 3), 0).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)


def on_board(rgb, cam, foot, own=None):
    """Marks inside the picture of a plain board whose outline on the table is `foot` (N x 2): (marks, the board's outline filled in)."""
    lab = _lab(rgb)
    uv = cam.project(np.c_[foot, np.full(len(foot), TABLE + .01)])
    uv = uv[cam.depth(np.c_[foot, np.full(len(foot), TABLE + .01)]) > .05]
    m = np.zeros(rgb.shape[:2], np.uint8)
    if len(uv) < 3:
        return m > 0, m > 0
    cv2.fillConvexPoly(m, cv2.convexHull(np.int32(np.clip(uv, -4000, 4000))), 1)
    if own is not None:
        m[own] = 0
    if m.sum() < 800:
        return m > 0, m > 0
    # the board shades slowly from place to place: its own colour is what most of the points around have
    c = np.median(lab[m > 0], 0)
    like = (np.linalg.norm((lab - c) * [.6, 1, 1], axis=2) < 14)
    if own is not None:
        like &= ~own
    n, l, st, _ = cv2.connectedComponentsWithStats(like.astype(np.uint8), connectivity=4)
    if n < 2:
        return m > 0, m > 0
    i = 1 + int(np.argmax([(m[l == k] > 0).sum() for k in range(1, n)])) if n < 40 else 1 + int(st[1:, 4].argmax())
    body = l == i
    y, x = np.nonzero(body)
    full = np.zeros_like(m)
    cv2.fillConvexPoly(full, cv2.convexHull(np.int32(np.c_[x, y])), 1)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61))
    base = lab.copy()
    w = body.astype(np.float32)
    for _ in range(2):                                             # smooth colour of the bare board, without what stands on it
        s = cv2.GaussianBlur(w, (0, 0), 25) + 1e-4
        for ch in range(3):
            base[..., ch] = cv2.GaussianBlur(lab[..., ch] * w, (0, 0), 25) / s
        d = np.linalg.norm(lab - base, axis=2)
        w = (body & (d < 5)).astype(np.float32)
    marks, faint = (d > 5) & (full > 0), (d > 2.2) & (full > 0)          # the lit top of a rod hardly differs from the board: faint marks count next to clear ones
    for _ in range(4):
        marks |= faint & (cv2.dilate(marks.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    if own is not None:
        marks &= cv2.dilate(own.astype(np.uint8), k[::8, ::8]) == 0
    marks = cv2.morphologyEx(marks.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    return marks, full > 0


W = np.linspace(0, 2 * np.pi, 16, endpoint=False)


def shadow(cam, p, h, r, z0):
    """Outline of an upright rod in a picture."""
    ring = np.c_[p[0] + r * np.cos(W), p[1] + r * np.sin(W)]
    P = np.r_[np.c_[ring, np.full(16, TABLE + z0)], np.c_[ring, np.full(16, TABLE + z0 + h)]]
    return cv2.convexHull(np.float32(cam.project(P)))[:, 0]


def agree(cam, B, p, h, r, z0):
    """Overlap (0..1) of the rod's outline with a blob: B = (mask, window corner)."""
    m, (u0, v0) = B
    q = np.zeros((m.shape[0] * 2, m.shape[1] * 2), np.uint8)
    cv2.fillConvexPoly(q, np.int32(np.round((shadow(cam, p, h, r, z0) - [u0 - .25, v0 - .25]) * 2 * 16)), 1, shift=4)
    q = q.reshape(m.shape[0], 2, m.shape[1], 2).mean((1, 3))
    a = np.minimum(q, m).sum()
    return float(a / max(np.maximum(q, m).sum(), 1e-6))


def find_rods(views, foot, z0=None):
    """views: [(picture, camera, mask of the robot's own fingers or None)]. Returns [(x, y, height above the board, radius, agreement, number of views)], z0."""
    F = []
    for i, (rgb, cam, own) in enumerate(views):
        marks, full = on_board(rgb, cam, foot, own)
        n, l, st, _ = cv2.connectedComponentsWithStats(marks.astype(np.uint8), connectivity=8)
        edge = full & (cv2.erode(full.astype(np.uint8), np.ones((5, 5), np.uint8)) == 0) | (cv2.dilate((~full).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        for k in range(1, n):
            x, y, w, h, a = st[k]
            b = l == k
            if a < 50 or a > .12 * full.sum() or (b & edge).any() or x < 3 or y < 3 or x + w > 637 or y + h > 477:
                continue
            u0, v0 = max(x - 12, 0), max(y - 12, 0)
            F.append((i, cam, (b[v0:y + h + 12, u0:x + w + 12].astype(np.float32), (u0, v0)), np.argwhere(b)[:, ::-1].astype(float)))
    if not F:
        return [], 0.

    def guess(f, z):
        _, cam, _, uv = f
        down = cam.project(np.r_[cam.pos[:2] + 1e-5, TABLE - 1.])            # the pictures of all upright lines meet here
        d = uv.mean(0) - down
        d = d / max(np.linalg.norm(d), 1e-6)
        s, t = (uv - down) @ d, (uv - down) @ [-d[1], d[0]]
        near, far, side = np.percentile(s, 2), np.percentile(s, 98), np.percentile(t, 95) - np.percentile(t, 5)
        dist = cam.depth(np.r_[cam.unproject(uv.mean(0), TABLE + z)[:2], TABLE + z])
        r = float(np.clip(.5 * side * dist / cam.f, .002, .02))
        mid = np.median(t)
        foot_ = cam.unproject(down + d * (near + r * cam.f / dist) + mid * np.array([-d[1], d[0]]), TABLE + z)[:2]
        tip = down + d * (far - r * cam.f / dist) + mid * np.array([-d[1], d[0]])
        H = np.arange(0, .15, .002)
        err = [np.linalg.norm(cam.unproject(tip, TABLE + z + h)[:2] - foot_) for h in H]
        return foot_, float(H[int(np.argmin(err))]), r

    def solve(z):
        G = [guess(f, z) for f in F]
        left, out = list(range(len(F))), []
        while left:
            near = [[j for j in left if np.linalg.norm(G[j][0] - G[i][0]) < .014] for i in left]
            g = max(near, key=len)
            one = {}
            for j in g:
                one.setdefault(F[j][0], j)
            g_ = list(one.values())
            left = [j for j in left if j not in g]
            p = np.array([*np.median([G[j][0] for j in g_], 0), np.median([G[j][1] for j in g_]), np.median([G[j][2] for j in g_])])
            q = lambda v: np.mean([agree(F[j][1], F[j][2], v[:2], v[2], v[3], z) for j in g_]) if v[2] > .002 and v[3] > .0015 else 0.
            best, step = q(p), np.array([.003, .003, .006, .0015])
            for _ in range(5):
                for _ in range(3):
                    was = best
                    for k in range(4):
                        for s in (1, -1):
                            v = p.copy()
                            v[k] += s * step[k]
                            e = q(v)
                            if e > best + 1e-4:
                                p, best = v, e
                    if best <= was + 1e-4:
                        break
                step = step / 2
            out.append((*p, best, len(g_)))
        return out
    best = None
    for z in ([z0] if z0 is not None else np.arange(0, .0301, .005)):
        R = solve(z)
        v = sum(r[4] * r[5] for r in R)
        best = max(best, (v, float(z), R), key=lambda b: b[0]) if best else (v, float(z), R)
    if z0 is None:
        for z in (best[1] - .0025, best[1] + .0025):
            if z >= 0:
                R = solve(z)
                best = max(best, (sum(r[4] * r[5] for r in R), float(z), R), key=lambda b: b[0])
    return best[2], best[1]


def tip_of(views, foot, rod, z0, show=None):
    """How high a rod reaches. Its lit round top hardly differs from the board behind it; what gives it away is a faint edge shaped like the end of the rod: the highest one counts."""
    x, y, h0, r = rod[:4]
    H, best = np.arange(max(.004, h0 - .004), h0 + .035, .001), []
    for rgb, cam, own in views:
        if cam is kin.HEAD:
            continue
        g = cv2.GaussianBlur(rgb, (0, 0), 1.).astype(np.float32).mean(2)
        e = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)) / 8
        _, full = on_board(rgb, cam, foot, own)
        full = cv2.erode(full.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        flat = np.median(e[full]) + .15 if full.any() else 9.
        down = cam.project(np.r_[cam.pos[:2] + 1e-5, TABLE - 1.])
        v = []
        for h in H:
            top = cam.project(np.c_[x + r * np.cos(W), y + r * np.sin(W), np.full(16, TABLE + z0 + h)])
            d = top.mean(0) - down
            arc = top[(top - top.mean(0)) @ d > .3 * np.linalg.norm(d) * np.linalg.norm(top - top.mean(0), axis=1)]
            i = np.round(arc).astype(int)
            if (i < 3).any() or (i[:, 0] > 636).any() or (i[:, 1] > 476).any() or not full[i[:, 1], i[:, 0]].all():
                v.append(np.nan)
                continue
            near = np.max([e[i[:, 1] + a, i[:, 0] + b] for a in (-1, 0, 1) for b in (-1, 0, 1)], 0)
            v.append(float(np.percentile(near, 30) / flat))
        if np.isfinite(v).sum() > 8:
            best.append(v)
    if not best:
        return h0 + .012
    m = np.nanmedian(np.array(best), 0)
    if show is not None:
        show.append(m)
    ok = np.flatnonzero(np.nan_to_num(m) > 3.)
    return float(H[ok[-1]]) if len(ok) else h0 + .012


def prism(mask, h, cell=.0015):
    """Footprint of a flat thing of height h from its outline in the head picture: where the outline laid on the table and laid at height h agree."""
    y, x = np.nonzero(mask)
    P = kin.unproject(np.c_[x, y].astype(float), TABLE + h)[:, :2]
    a, b = P.min(0) - .02, P.max(0) + .02
    gx, gy = np.meshgrid(np.arange(a[0], b[0], cell), np.arange(a[1], b[1], cell))
    k, m = np.ones(gx.shape, np.float32), cv2.GaussianBlur(mask.astype(np.float32), (3, 3), 0)
    for z in (0, h / 2, h):
        uv = kin.HEAD.project(np.stack([gx, gy, np.full(gx.shape, TABLE + z)], -1)).astype(np.float32)
        k = np.minimum(k, cv2.remap(m, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR))
    k = k > .5
    return np.c_[gx[k], gy[k]]


def filled_out(rgb, m, like, others):
    """The outline of a piece of which only a part was seen (its top has nearly the colour of the table): everything about it that differs from the table around it."""
    y, x = np.nonzero(m)
    r = int(np.sqrt(like))
    y0, x0 = max(0, y.min() - 2 * r), max(0, x.min() - 2 * r)
    w = np.s_[y0:y.max() + 2 * r, x0:x.max() + 2 * r]
    lab, own, no = _lab(rgb[w]).astype(float), m[w], others[w]
    d = cv2.distanceTransform((~own).astype(np.uint8), cv2.DIST_L2, 3)
    ring = lab[(d > r) & (d < 1.8 * r) & ~no]
    if len(ring) < 60:
        return m
    c = np.median(ring, 0)
    far = np.linalg.norm(lab - c, axis=2) > max(12, 1.2 * np.percentile(np.linalg.norm(ring - c, axis=1), 97))
    n, q = cv2.connectedComponents(cv2.morphologyEx(((far | own) & ~no).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))
    i = np.bincount(q[own], minlength=n)
    i[0] = 0
    if not i.any():
        return m
    out = np.zeros(m.shape, bool)
    v = (q == int(i.argmax())).astype(np.uint8)
    h, _ = cv2.findContours(v, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out[w] = cv2.drawContours(np.zeros_like(v), h, -1, 1, -1) > 0
    return out if m.sum() < out.sum() < 1.6 * like else m


def parted(m, like):
    """Two pieces that touch in the outline, each by itself: cut where it is narrow."""
    for r in range(3, 27, 2):
        n, q, st, _ = cv2.connectedComponentsWithStats(cv2.erode(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r))), connectivity=4)
        big = [i for i in range(1, n) if st[i, 4] > (.08 if r < 15 else .02) * like]
        if len(big) > 1:
            d = np.stack([cv2.distanceTransform((q != i).astype(np.uint8), cv2.DIST_L2, 3) for i in big])
            out = [m & (d.argmin(0) == i) for i in range(len(big))]
            if min(o.sum() for o in out) > .4 * like:
                return out
    return [m]


def shares(F, long):
    """The pieces by kind, the kind with the most pieces first. Rods of different length want piles of different length: that says how many there may be of each."""
    from . import kinds
    n, k = len(F), min(len(long), len(F))
    if n <= 11 and k > 1:
        D = np.array([[kinds.apart(a, b) for b in F] for a in F])
        differ = [long[i] > 1.12 * long[i + 1] for i in range(k - 1)]
        best = None
        for g in kinds.split(n, k):
            g.sort(key=len, reverse=True)
            if all(len(g[i]) > len(g[i + 1]) or not differ[i] for i in range(k - 1)):
                c = sum(D[np.ix_(q, q)].sum() / (len(q) - 1) for q in g if len(q) > 1)
                if best is None or c < best[0]:
                    best = c, g
        if best is not None:
            return best[1]
    return sorted(kinds.groups(F, k)[0], key=lambda q: -len(q))


def held_hole(rgb, at, own, flat=.8):
    """The hole of a plain piece between the fingers, near the point `at` in the hand's picture: ((u, v) of the middle of its upper rim, half its height), or None. own: where the hand sees itself; flat: height over width of a level circle there."""
    lab = _lab(cv2.GaussianBlur(rgb, (5, 5), 0))
    v, u = np.mgrid[:rgb.shape[0], :rgb.shape[1]]
    far = np.hypot(u - at[0], v - at[1])
    ring = (far > 38) & (far < 62) & ~own
    if ring.sum() < 800:
        return None
    ab = np.round(lab[ring][:, 1:] / 8).astype(int)                      # its colour: the most common one around there
    k, n = np.unique(ab, axis=0, return_counts=True)
    d = np.linalg.norm(lab - np.median(lab[ring][(np.abs(ab - k[n.argmax()]) <= 1).all(1)], 0), axis=2)
    best = part = None
    for most in (12, 16, 22):                                            # the wall of the hole has the same colour, only darker
        n, l, st, _ = cv2.connectedComponentsWithStats(((d < most) & (far < 180) & ~own).astype(np.uint8), connectivity=4)
        if n < 2:
            continue
        C, tree = cv2.findContours((l == 1 + st[1:, 4].argmax()).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)[-2:]
        for c, t in zip(C, tree[0]):
            h = cv2.convexHull(c)[:, 0].astype(np.float32)
            if t[3] < 0 or len(c) < 40 or len(h) < 6:                    # only what is closed in by the piece
                continue
            e = cv2.fitEllipse(h)
            off, full = float(np.hypot(e[0][0] - at[0], e[0][1] - at[1])), cv2.contourArea(c) / max(np.pi * e[1][0] * e[1][1] / 4, 1)
            wide = float(np.ptp(h[:, 0]))
            if off < 110 and 40 < wide < 80 and np.ptp(h[:, 1]) < flat * wide and cv2.contourArea(c) > .8 * cv2.contourArea(h) and (part is None or wide > part[0]):
                part = wide, np.array([h[:, 0].min() + wide / 2, h[:, 1].max() - flat * wide / 2]), flat * wide / 2         # something of the same colour shows behind its far side: near side and width are enough
            if off < 110 and .5 * max(e[1]) < min(e[1]) and max(e[1]) < 90 and .8 < full < 1.15 and (best is None or abs(1 - full) + .005 * off < best[0]):
                best = abs(1 - full) + .005 * off, np.array(e[0]), min(e[1]) / 2
    best = best or part
    return best and best[1:]


def hole_depth(rgb, cam, mid, half, z):
    """How thick a held piece is, from its hole: as much of the near wall as shows between the upper and the lower rim. mid, half: from held_hole; z: height of the underside. Returns (thickness, whether it is clear), or None."""
    y0, x, near = int(mid[1] - half), int(round(mid[0])), mid[1] + half
    c = _lab(cv2.GaussianBlur(rgb, (5, 5), 0))[max(y0, 0):int(near) + 1, max(x - 6, 0):x + 7].mean(1)
    d = np.array([np.linalg.norm(c[i + 2] - c[i - 2]) if 2 <= i < len(c) - 6 else 0. for i in range(len(c))])
    step = [i for i in range(3, len(c) - 7) if d[i] > 16 and d[i] == d[i - 3:i + 4].max()]                # the wall ends where something else comes into sight below
    if not step:
        return None
    i = step[-1]
    v = y0 + i + (d[i + 1] - d[i - 1]) / max(2 * (2 * d[i] - d[i - 1] - d[i + 1]), 1e-6)
    P, t = cam.unproject(np.array([[mid[0], v]]), z)[0], np.linspace(.002, .05, 481)
    return float(t[np.abs(cam.project(np.c_[np.tile(P[:2], (481, 1)), z + t])[:, 1] - near).argmin()]), bool(d[i] == d.max())


class Poles:
    RIDE = .006                     # how far above a rod's tip a piece is carried over it

    def see_rods(self, board):
        """Looks at a board from close by; the rods that stand on it, highest first."""
        P = kin.unproject(np.argwhere(board.mask)[:, ::-1].astype(float), TABLE + .008)[:, :2]
        foot = cv2.convexHull(np.float32(P))[:, 0].astype(float)
        c, (l, w), ang = cv2.minAreaRect(np.float32(P * 1000))
        yaw = np.deg2rad(ang + (90 if w > l else 0))
        e, L, c = np.array([np.cos(yaw), np.sin(yaw)]), max(l, w) / 1000, np.array(c) / 1000
        e = e * np.sign(e[0] if abs(e[0]) > .1 else e[1])
        V = [(self.first, kin.HEAD, None)]
        for k in (-.36, 0., .36) if L > .12 else (0.,):
            v = self.watch(c + e * k * L, z=.03, need=.18)
            if v is None:
                continue
            arm = v[1]
            self.lower(arm, v[2], 1.)
            self.hold(arm, 1., 4)
            yield
            q = np.asarray(self.obs["state"][f"{arm}_arm_joint_state"], float)
            from .mind import FINGERS
            own = cv2.dilate((FINGERS[..., ARMS.index(arm)] > 0).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
            V.append((self.picture(f"cam_{arm}_wrist"), kin.wrist(arm, q), own))
        R, z0 = find_rods(V, foot)
        R = [(*r[:2], tip_of(V, foot, r, z0), *r[3:]) for r in R if r[4] > .55 and (r[5] > 1 or len(V) < 3)]
        self.log(event="rods", at=[r[:2] for r in R], high=[r[2] for r in R], radius=[r[3] for r in R], fit=[r[4] for r in R], views=[r[5] for r in R], board=z0, middle=c, yaw=yaw)
        return sorted(R, key=lambda r: -r[2]), z0, e, foot

    def onto_poles(self, a, T):
        """Things with a hole belong on the rods of a board: the kind with the most pieces on the longest rod, and so on down."""
        from . import eyes, kinds
        board = max(self.loose(T), key=lambda t: t.area, default=None)
        if board is None:
            return False
        rods, z0, e, foot = yield from self.see_rods(board)
        if not rods:
            return False
        done, size = {}, 0.
        for look in range(6):
            if look:
                T = yield from self.scene()
            L = []
            for t in self.loose(T):
                if self.on_foot(t, foot) and (not look or self.on_rod(t, rods, z0)):
                    continue
                M = kinds.unjoin([t.mask])
                L += [t] if len(M) < 2 else [eyes.thing_of(m, self.see, self.head.v) for m in M]
            if L:
                like = np.median([t.mask.sum() for t in L if t.mask.sum() > 100] or [0])
                was, L = L, []
                for t in was:
                    M = parted(t.mask, like) if 1.4 * like < t.mask.sum() < 4 * like else []
                    L += [t] if len(M) < 2 else [eyes.thing_of(m, self.see, self.head.v) for m in M]
                for i, t in enumerate(L):
                    if t.mask.sum() < .7 * like:
                        m = filled_out(self.first, t.mask, like, np.any([o.mask for o in L if o is not t] + [board.mask], 0))
                        if m.sum() > 1.2 * t.mask.sum():
                            self.log(event="more_of_it", at=t.xy, seen=t.mask.sum(), now=m.sum(), like=like)
                            L[i] = eyes.thing_of(m, self.see, self.head.v)
            if look == 0:
                got = [v.height for v in (yield from self.closer(list(sorted(L, key=lambda t: np.linalg.norm(t.xy - [0, -.2]))[:2]))) if v is not None and v.fit > .7]
                thick = float(np.clip(np.median(got), .006, .04)) if got else .012
            things, F = [], []
            for g, f in kinds.table_things(self.first, [t.mask for t in L]) if L else []:
                things.append(L[g[0]] if len(g) == 1 else eyes.thing_of(np.any([L[i].mask for i in g], 0), self.see, self.head.v)), F.append(f)
            size = np.median([t.area for t in things]) if look == 0 and things else size          # the pieces are of about one size: anything else is no piece
            F = [f for t, f in zip(things, F) if .4 * size < t.area < 2.2 * size]
            things = [t for t in things if .4 * size < t.area < 2.2 * size]
            if not things:
                break
            if look == 0:
                K = shares(F, [r[2] for r in rods])
                known = [[F[i] for i in k] for k in K]
                to = {i: n for n, k in enumerate(K) for i in k}
                need = [len(k) for k in K]
                h = float(np.median([r[2] / n for r, n in zip(rods, need)]))                 # a rod is about as long as the pile that belongs on it
                thick = float(np.clip(thick, .75 * h, h))
            else:
                to = {i: min(range(len(known)), key=lambda n: min(kinds.apart(f, o) for o in known[n])) for i, f in enumerate(F)}
                for n in range(len(known)):
                    done[n] = max(0, need[n] - sum(v == n for v in to.values()))
            S = []
            for i, t in enumerate(things):
                P = prism(t.mask, thick)
                if len(P) < 30:
                    continue
                s = Solid(P.mean(0), P - P.mean(0), thick)
                _, sz, w = cv2.minAreaRect(np.float32(P * 1000))
                s.size, s.yaw, s.fit, s.rod = (max(sz) / 1000, min(sz) / 1000), np.deg2rad(w), .9, to[i]
                S.append(s)
            self.log(event="ringed", at=[s.xy for s in S], rod=[s.rod for s in S], thick=thick, look=look, need=need)
            while S:
                W_ = [w for w in (self.way_onto(s, rods[s.rod], z0, e, [o for o in S if o is not s], thick, rods[0][2]) for s in S) if w is not None]
                if not W_:
                    self.log(event="no_plan", left=[s.xy for s in S])
                    break
                g = min(W_, key=lambda g: g["cost"])
                s = g["thing"]
                S = [o for o in S if o is not s]
                if (yield from self.thread(g, rods[s.rod], z0, thick, done.get(s.rod, 0), e)):
                    done[s.rod] = done.get(s.rod, 0) + 1
                    if done[s.rod] == need[s.rod] > 1:
                        yield from self.straighten(g, rods[s.rod], z0, e)
        self.home()
        yield
        return True

    def on_foot(self, t, foot):
        """Whether an outline lies on the board."""
        c = np.float32(kin.unproject(np.argwhere(t.mask)[:, ::-1].astype(float), TABLE + .01)[:, :2].mean(0))
        return cv2.pointPolygonTest(np.float32(foot), (float(c[0]), float(c[1])), True) > -.004

    def on_rod(self, t, rods, z0):
        """Whether an outline on the board covers a rod from its foot to its tip, as a pile does; what fell beside the rods does not."""
        m = cv2.dilate(t.mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        for x, y, h, *_ in rods:
            u = np.round(kin.HEAD.project(np.array([[x, y, TABLE + z0 + k * h] for k in (.15, .5)]))).astype(int)
            if m[u[:, 1].clip(0, 479), u[:, 0].clip(0, 639)].all():
                return True
        return False

    def way_onto(self, s, rod, z0, e, others, thick, top):
        """The best way to bring a piece over its rod, the fingers opening across the row of rods."""
        best, across = None, np.arctan2(e[0], -e[1])
        from .hands import grips
        for c in grips(s.pts)[:10]:
            n = Solid(s.xy, s.pts, s.height)
            n.size, n.yaw, n.fit, n.ridge = s.size, s.yaw, s.fit, np.array([np.cos(c[2]), np.sin(c[2])])
            for turn in (0, np.pi):
                d = (across - c[2] + turn + np.pi) % (2 * np.pi) - np.pi
                if abs(d) > 2.9:
                    continue
                g = self.plan(n, np.array(rod[:2]), d, z0 + rod[2] + self.RIDE, near=others, lift=.012)
                if g is not None and g["width"] > .02:                   # not by a corner
                    g["cost"] += .25 * abs(d) + .5 * c[0]
                    if best is None or g["cost"] < best["cost"]:
                        best = g
            if best is not None and c[0] > .3:
                break
        if best is not None:
            best["thing"] = s
            for spare in (.014, .008):                               # over the finished piles, which reach a little above their rods
                up = TABLE + z0 + top + thick + spare + best["tip"]
                if up > best["up"] and all(kin.ik(best["arm"], np.r_[p, up], M, q)[1] < .004 for p, M, q in ((best["src"], best["M0"], best["qa"]), (best["dst"], best["M1"], best.get("qm", best["qa"])))):
                    best["up"] = up
                    break
        return best

    def off_by(self, arm):
        """Where the fingertips really are, against where they were sent."""
        return kin.fk(arm, np.asarray(self.obs["state"][f"{arm}_arm_joint_state"], float))[0] - kin.fk(arm, self.last()[0][arm])[0]

    def hole_off(self, arm, M, rod, under, thick):
        """How far the hole of the piece in the hand is from the line of its rod, as the hand's camera sees it: (forward, sideways) in the hand's own directions, or None. under: how far the fingertips are above its underside."""
        from .mind import FINGERS
        q = np.asarray(self.obs["state"][f"{arm}_arm_joint_state"], float)
        cam, rgb, z = kin.wrist(arm, q), self.picture(f"cam_{arm}_wrist"), kin.fk(arm, q)[0][2] - under
        own = cv2.dilate((FINGERS[..., ARMS.index(arm)] > 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        w, v = np.ptp(cam.project(np.c_[rod[0] + .006 * np.cos(a), rod[1] + .006 * np.sin(a), np.full(24, z + thick)]), axis=0)
        h = held_hole(rgb, cam.project(np.r_[rod[:2], z + thick][None])[0], own, v / w)
        if h is None:
            return None
        t = hole_depth(rgb, cam, *h, z)
        if t is not None and .006 < t[0] < .04:
            self.depths = getattr(self, "depths", []) + [t]                # the pieces are all equally thick
        known = getattr(self, "depths", [])
        deep = float(np.median([x for x, clear in known if clear] or [x for x, _ in known])) if known else None
        off = None if deep is None else self.across_hand(M).T @ (cam.unproject(h[0][None], z + deep)[0][:2] - rod[:2]) - [.0004, 0]
        self.log(event="hole", off=off, deep=t, used=deep)
        return off

    @staticmethod
    def across_hand(M):
        """Level directions of a hand: forward and sideways, as columns."""
        y = M[:2, 1] / np.linalg.norm(M[:2, 1])
        return np.stack([[y[1], -y[0]], y], 1)

    def thread(self, g, rod, z0, thick, below, e):
        """Take a piece over its rod, let it down, feel whether it goes on, search around the spot if not."""
        from .base import grip, together
        arm, M0, M1, up = g["arm"], g["M0"], g["M1"], g["up"]
        og = grip(g["width"] / 2 + .010)
        src = np.r_[g["src"], TABLE + g["tip"]]
        tip = TABLE + z0 + rod[2] + g["tip"]                             # fingertip height with the piece's underside at the rod's end
        self.log(event="thread", arm=arm, src=g["src"], dst=g["dst"], rod=rod[:2], below=below, width=g["width"], cost=g["cost"])

        def go():
            self.over(arm, kin.ik(arm, src - M0[:, 0] * .06, M0, g["qa"])[0], og)
            self.line(arm, src, M0, og, .012)
            self.hold(arm, og, 1)
            self.hold(arm, 0., 6)
            self.line(arm, np.r_[g["src"], up], M0, 0., .02, ease=1)
            n = len(self.queue)
            self.line(arm, np.r_[g["dst"], up], M1, 0., .022, ease=3)
            if "qm" in g and np.abs(self.last()[0][arm] - g["qm"]).max() > .6:
                self.queue = self.queue[:n]
                self.joints(arm, g["qm"], 0., .09)
            self.line(arm, np.r_[g["dst"], tip + .004], M1, 0., .008)
            self.hold(arm, 0., 3)
        old = self.out(arm)
        if old:
            together(self, lambda: self.home(old), old, lambda: (self.hold(arm, self.last()[1][arm], 8), go()), arm)
        else:
            go()
        self.arm = arm
        yield
        if float(np.ravel(self.obs["state"][f"{arm}_ee_joint_state"])[0]) < .002:
            self.log(event="nothing_held", at=g["src"])
            self.line(arm, np.r_[g["dst"], up + .02], M1, og, .02)
            return False
        rest = self.off_by(arm)
        off = self.hole_off(arm, M1, np.array(rod), g["tip"], thick)
        if off is not None and .0005 < np.linalg.norm(off) < .02:              # where the piece really hangs in the hand
            g["dst"] = np.asarray(g["dst"]) - self.across_hand(M1) @ off
            self.line(arm, np.r_[g["dst"], tip + .004], M1, 0., .004)
        spots = [np.zeros(2)] + [r * np.array([np.cos(w), np.sin(w)]) for r, n in ((.0014, 6), (.0028, 10), (.0042, 14)) for w in np.arange(n) * 2 * np.pi / n]
        k, on, tries = 0, False, 0
        self.line(arm, np.r_[g["dst"], tip - .006], M1, 0., .003)
        self.hold(arm, 0., 1)
        while True:
            yield
            lag = self.off_by(arm) - rest
            tries += 1
            if lag[2] < .0024:
                on = True
                break
            if k >= len(spots) - 1:
                break
            for _ in range(2):                                        # slide on, pressed lightly, to the next places around
                k = min(k + 1, len(spots) - 1)
                self.line(arm, np.r_[g["dst"] + spots[k], tip - .0045], M1, 0., .002)
            self.hold(arm, 0., 1)
        self.log(event="feel", on=on, lag=lag, rest=rest, at=spots[k], tries=tries)
        d = spots[k]
        if on:
            low = max(TABLE + z0 + thick * below + g["tip"] + .003, tip - .016)
            self.line(arm, np.r_[g["dst"] + d, low], M1, 0., .005)
            self.hold(arm, 0., 1)
        self.hold(arm, og, 5)
        g["at"], g["og"] = g["dst"] + d, og
        self.line(arm, np.r_[g["dst"] + d, tip + .03], M1, og, .016)
        return on

    def straighten(self, g, rod, z0, e):
        """Squeeze a pile and move it as far as its rod lets it, there and back: its pieces lie exactly above one another then."""
        from .base import grip
        arm, M = g["arm"], g["M1"]
        og = grip(.040)
        p = np.r_[np.asarray(g["dst"]), TABLE + z0 + .004 + g["tip"] * .5]
        self.hold(arm, og, 2)
        self.line(arm, p, M, og, .014)
        self.hold(arm, 0., 5)
        yield
        free, at = self.off_by(arm)[:2] @ e, []

        def go(x):
            self.line(arm, p + np.r_[e * x, 0], M, 0., .0008)
            self.hold(arm, 0., 2)
            yield
            at.append(x + self.off_by(arm)[:2] @ e - free)               # where the hand really is
        yield from go(-.003)                                             # all pieces against the rod on one side: the fingers slide on over them
        for more in (.0016, .0022, .0028):                               # back without sliding, until the rod holds them on the other side
            yield from go(at[0] + more)
            if at[0] + more - at[-1] > .0003:
                break
        mid = (at[0] + at[-1]) / 2
        yield from go(mid)                                               # half way between: there the holes are centred on the rod
        self.log(event="straight", ends=at, middle=mid)
        self.hold(arm, og, 4)
        self.line(arm, p + [0, 0, .075], M, og, .016)
        yield
