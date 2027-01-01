"""Known things drawn with their colours: each kind has surface points with a colour (tones.npz); a pose is judged by drawing it and comparing with the picture.
Needs numba; without it ON is False and the callers keep to outlines and mean colours."""
import os

import cv2
import numpy as np

from . import kin
from . import shapes as S

_f = os.path.join(os.path.dirname(__file__), "tones.npz")
TONES = dict(np.load(_f)) if os.path.exists(_f) else {}
F, CX, CY, CAM, RC = float(kin.F), float(kin.CX), float(kin.CY), np.array(kin.CAM, float), np.array(kin._RC, float)


def _compiled():
    import numba

    @numba.njit(cache=False)
    def project(P, R, t, U, V, D):
        M, o = np.zeros((3, 3)), np.zeros(3)
        for i in range(3):
            for j in range(3):
                o[i] += (t[j] - CAM[j]) * RC[j, i]
                for k in range(3):
                    M[i, k] += RC[j, i] * R[j, k]
        for i in range(len(P)):
            x, y, z = P[i, 0], P[i, 1], P[i, 2]
            w = -(M[2, 0] * x + M[2, 1] * y + M[2, 2] * z + o[2])
            U[i], V[i], D[i] = CX + F * (M[0, 0] * x + M[0, 1] * y + M[0, 2] * z + o[0]) / w, CY - F * (M[1, 0] * x + M[1, 1] * y + M[1, 2] * z + o[1]) / w, w

    @numba.njit(cache=False)
    def seen(P, R, t):
        """Picture places and which points are not hidden behind others."""
        n = len(P)
        U, V, D = np.empty(n), np.empty(n), np.empty(n)
        project(P, R, t, U, V, D)
        c0, r0 = int(np.floor(U.min())) - 7, int(np.floor(V.min())) - 7
        w, h = int(U.max()) - c0 + 9, int(V.max()) - r0 + 9
        Z = np.full((h, w), 1e9)
        for i in range(n):
            x, y = int(U[i] - c0 + .5), int(V[i] - r0 + .5)
            for a in range(y - 1, y + 2):
                for b in range(x - 1, x + 2):
                    if D[i] < Z[a, b]:
                        Z[a, b] = D[i]
        ok = np.zeros(n, np.bool_)
        for i in range(n):
            ok[i] = D[i] < Z[int(V[i] - r0 + .5), int(U[i] - c0 + .5)] + .007
        return U, V, ok, c0, r0, w, h

    @numba.njit(cache=False)
    def draw(P, C, R, t):
        """Colours (h, w, 3), cover (h, w): 0 outside, 1 drawn; and the corner."""
        U, V, ok, c0, r0, w, h = seen(P, R, t)
        A, N = np.zeros((h, w, 3), np.float32), np.zeros((h, w), np.float32)
        for i in range(len(P)):
            if ok[i]:
                x, y = int(U[i] - c0 + .5), int(V[i] - r0 + .5)
                N[y, x] += 1
                for k in range(3):
                    A[y, x, k] += C[i, k]
        B, M = np.zeros((h, w, 3), np.float32), np.zeros((h, w), np.uint8)
        for y in range(1, h - 1):
            for x in range(1, w - 1):
                n, s0, s1, s2, near = 0., 0., 0., 0., 0
                for a in range(-1, 2):
                    for b in range(-1, 2):
                        if N[y + a, x + b] > 0:
                            near += 1
                            g = 4. if a == 0 and b == 0 else 1.
                            n += g * N[y + a, x + b]
                            s0 += g * A[y + a, x + b, 0]
                            s1 += g * A[y + a, x + b, 1]
                            s2 += g * A[y + a, x + b, 2]
                if N[y, x] > 0 or near >= 4:
                    M[y, x] = 1
                    B[y, x, 0], B[y, x, 1], B[y, x, 2] = s0 / n, s1 / n, s2 / n
        return B, M, c0, r0

    @numba.njit(cache=False)
    def judge(I, E, see, P, C, R, t, cap):
        """(gain, agreement, share in view). Differences are capped at 1. gain: how many pixels' worth of the picture the drawn thing explains better than the empty belt E; agreement: 1 less the mean difference."""
        B, M, c0, r0 = draw(P, C, R, t)
        h, w = M.shape
        d, n, all_, e = 0., 0, 0, 0.
        for y in range(h):
            for x in range(w):
                if M[y, x]:
                    all_ += 1
                    v, u = y + r0, x + c0
                    if 0 <= v < 480 and 0 <= u < 640 and see[v, u]:
                        n += 1
                        d += min(1., (abs(I[v, u, 0] - B[y, x, 0]) + abs(I[v, u, 1] - B[y, x, 1]) + abs(I[v, u, 2] - B[y, x, 2])) / cap)
                        e += min(1., (abs(I[v, u, 0] - E[v, u, 0]) + abs(I[v, u, 1] - E[v, u, 1]) + abs(I[v, u, 2] - E[v, u, 2])) / cap)
        if n < 30:
            return 0., 0., 0.
        return e - d, 1. - d / n, n / all_
    P, C = np.random.rand(50, 3) * .05, np.random.rand(50, 3).astype(np.float32)
    I = np.zeros((480, 640, 3), np.float32)
    judge(I, I, np.ones((480, 640), np.bool_), P, C, np.eye(3), np.array([0., 0, .8]), 100.)
    return seen, draw, judge


try:
    _FAST = _compiled()
except Exception:
    _FAST = None
ON = bool(_FAST and TONES)
CAP = 150.
_P = {}


def ident(k):
    return f"{k.name}/{k.pose}"


def surface(k):
    """Points and colours of a kind; colours belong to a resting pose, or to the name where there is one pose only."""
    n = ident(k)
    if n not in _P:
        c = n if n in TONES else k.name
        P = S.points(k.name)
        i = TONES[c + "_i"] if c in TONES else np.arange(0, len(P), 2)
        C = TONES[c] if c in TONES else np.tile(k.colour, (len(P), 1))         # never met: one colour all over
        _P[n] = np.ascontiguousarray(P[i]), np.ascontiguousarray(C[i], np.float32)
    return _P[n]


def soft(rgb):
    return cv2.GaussianBlur(np.asarray(rgb, np.float32), (3, 3), 0)


def judge(I, E, k, v, see=S.SEEN):
    """(gain, agreement, share in view) of kind k at v = (x, y, yaw). I: soft(picture), E: soft(empty belt)."""
    P, C = surface(k)
    return _FAST[2](I, E, see, P, C, kin.rot(2, v[2]) @ k.R0, np.array([v[0], v[1], k.z]), CAP)


def climb(I, E, k, v, see=S.SEEN, step=.008, turn=np.deg2rad(8), stop=.0009):
    """Best pose near v: (gain, x, y, yaw)."""
    best = (judge(I, E, k, v, see)[0], *v[:3])
    while step > stop:
        _, x, y, w = best
        new = max((judge(I, E, k, n, see)[0], *n) for n in ((x + step, y, w), (x - step, y, w), (x, y + step, w), (x, y - step, w), (x, y, w + turn), (x, y, w - turn)))
        if new[0] > best[0] + 1e-9:
            best = new
        else:
            step, turn = step / 2, turn / 2
    return best


def _many():
    import numba
    one = _FAST[2]

    @numba.njit(cache=False)
    def many(I, E, see, P, C, R0, z, V, cap):
        out = np.empty((len(V), 3))
        for i in range(len(V)):
            c, s = np.cos(V[i, 2]), np.sin(V[i, 2])
            R = np.empty((3, 3))
            for j in range(3):
                R[0, j], R[1, j], R[2, j] = c * R0[0, j] - s * R0[1, j], s * R0[0, j] + c * R0[1, j], R0[2, j]
            out[i, 0], out[i, 1], out[i, 2] = one(I, E, see, P, C, R, np.array([V[i, 0], V[i, 1], z]), cap)
        return out
    return many


if ON:
    _MANY = _many()
YAWS = np.deg2rad((-40, 0, 40))
FINE = np.deg2rad((-40, -20, 0, 20, 40))


def gains(I, E, k, V, see=S.SEEN):
    P, C = surface(k)
    return _MANY(I, E, see, P, C, np.array(k.R0, float), float(k.z), np.array(V, float).reshape(-1, 3), CAP)


def cover(k, v):
    """Pixels of the drawn kind k at v, as a full-size mask."""
    P, C = surface(k)
    _, M, c0, r0 = _FAST[1](P, C, kin.rot(2, v[2]) @ k.R0, np.array([v[0], v[1], k.z]))
    out = np.zeros((480, 640), bool)
    y0, x0 = max(0, -r0), max(0, -c0)
    M = M[y0:, x0:]
    r0, c0 = max(r0, 0), max(c0, 0)
    M = M[:480 - r0, :640 - c0]
    out[r0:r0 + M.shape[0], c0:c0 + M.shape[1]] = M > 0
    return out


class Belt:
    """All things on the moving belt, followed from look to look. kinds: list of Kind; every kind stands on the belt once at most."""
    X, LEAST = (-.68, -.12), 60.

    def __init__(self, kinds, empty, speed, Y):             # Y: across the belt, where things can stand
        self.Y = Y
        self.tracks = []
        self.kinds, self.E, self.speed, self.C, self.t = kinds, soft(empty), speed, {ident(k): [] for k in kinds}, None

    def look(self, rgb, m, t, end=None):
        """Update the candidate places (gain, agreement, share, x, y, yaw) of every kind. m: foreground; end: nothing is looked for beyond this x."""
        self.X = (Belt.X[0], (Belt.X[1] if end is None else end))
        self.I = I = soft(rgb)
        n = cv2.dilate(np.uint8(m), np.ones((9, 9))) > 0
        d = 0. if self.t is None else self.speed * (t - self.t)
        self.t = t
        for k in self.kinds:
            old = [self.settle(k, (c[3] + d, c[4], c[5]), .004, np.deg2rad(4)) for c in self.C[ident(k)] if c[3] + d < self.X[1]]
            self.C[ident(k)] = self.best(old + self.seek(k, n, .025, YAWS, S.SEEN))
        # once more in what is left when the best explanation is taken away: small things hide behind better scores on bigger ones
        see, named = S.SEEN.copy(), set()
        for k, c, _ in self.cast(S.SEEN, need=.5)[1]:
            see &= ~cover(k, c[3:])
            named.add(k.name)
        for k in self.kinds:
            if k.name not in named:
                more = self.seek(k, n & see, .02, FINE, see)
                if more:
                    self.C[ident(k)] = self.best(self.C[ident(k)] + more, 6)

    def best(self, C, most=4):
        keep = []
        for c in sorted(C, key=lambda c: -c[0] * max(c[1], .05)):
            if c[0] > self.LEAST and all(np.hypot(c[3] - o[3], c[4] - o[4]) > .02 for o in keep):
                keep.append(c)
        return keep[:most]

    def seek(self, k, n, grid, yaws, see):
        """New candidates of kind k on the foreground n, scored on the pixels in see and then settled on all of the picture."""
        gx, gy = [v.ravel() for v in np.meshgrid(np.arange(self.X[0], self.X[1], grid), np.arange(self.Y[0], self.Y[1], grid), indexing="ij")]
        uv = np.round(kin.project(np.stack([gx, gy, np.full(len(gx), k.z)], 1))).astype(int)
        on = (uv[:, 0] >= 0) & (uv[:, 0] < 640) & (uv[:, 1] >= 0) & (uv[:, 1] < 480)
        on[on] = n[uv[on, 1], uv[on, 0]]
        if not on.any():
            return []
        V = np.array([(x, y, w) for x, y in zip(gx[on], gy[on]) for w in yaws])
        g = gains(self.I, self.E, k, V, see)[:, 0]
        near = []
        for i in np.argsort(-g):
            if g[i] < 20 or len(near) >= 4:
                break
            if all(np.hypot(*(V[i, :2] - V[j, :2])) > .03 or abs(V[i, 2] - V[j, 2]) > .1 and np.hypot(*(V[i, :2] - V[j, :2])) > .015 for j in near):
                near.append(i)
        return [self.settle(k, V[i], .010, np.deg2rad(12)) for i in near]

    def settle(self, k, v, step, turn):
        """Climb to the best pose near v."""
        best, v = -1e9, np.array(v, float)
        D = np.vstack([np.eye(3), -np.eye(3)])
        while step > .0009:
            V = np.vstack([v, v + D * [step, step, turn]]) if best < -1e8 else v + D * [step, step, turn]
            g = gains(self.I, self.E, k, V)[:, 0]
            i = int(g.argmax())
            if g[i] > best + 1e-9:
                first = best < -1e8 and i == 0
                best, v = float(g[i]), V[i]
                if not first:
                    continue
            step, turn = step / 2, turn / 2
        r = gains(self.I, self.E, k, v)[0]
        return (float(r[0]), float(r[1]), float(r[2]), *[float(a) for a in v])

    def cast(self, see, skip=(), x=None, need=.45):
        """Which things together explain the picture best, one by one the one that explains most of what is left: (total gain, [(kind, candidate, gain)])."""
        left = {ident(k): (k, [c for c in self.C[ident(k)] if x is None or abs(c[3] - x) < .22]) for k in self.kinds if k.name not in skip}
        see, total, out = see.copy(), 0., []
        while True:
            best = None
            for k, C in left.values():
                if not C:
                    continue
                g = gains(self.I, self.E, k, [c[3:] for c in C], see)
                for c, q in zip(C, g):
                    if q[0] > self.LEAST and q[1] > need and (best is None or q[0] > best[0]):
                        best = float(q[0]), k, c
            if best is None:
                return total, out
            total += best[0]
            out.append((best[1], best[2], best[0]))
            see &= ~cover(best[1], best[2][3:])
            left = {n: v for n, v in left.items() if v[0].name != best[1].name}      # one thing of a kind, in one pose

    def test(self, k):
        """For every candidate of kind k: (how much better the picture is explained with it than without, as a share of its own gain; candidate; the other things then)."""
        out = []
        for c in self.C[ident(k)]:
            a, others = self.cast(S.SEEN & ~cover(k, c[3:]), (k.name,), c[3])
            b, _ = self.cast(S.SEEN, (k.name,), c[3])
            out.append(((c[0] + a - b) / max(c[0], 1.), c, others))
        return sorted(out, key=lambda v: -v[0] * v[1][0])

    def __getstate__(self):                        # the picture need not travel between processes
        return {**self.__dict__, "I": None}

    def follow(self, ks, share=.15, agree=.5):
        """Tests the candidates of a kind (all its resting poses) and keeps their history. Returns [(number of good looks, number of looks, this one is good, share, candidate, others, kind)], best first."""
        out, now = [], []
        for k, s, c, others in [(k, *v) for k in ks for v in self.test(k)]:
            x0 = c[3] - self.speed * self.t
            h = next((h for h in self.tracks if h[4] == ident(k) and abs(h[0] - x0) < .010 and abs(h[1] - c[4]) < .010), None) or [x0, c[4], 0, 0, ident(k)]
            good = s > share and c[1] > agree
            h = [x0, c[4], h[2] + good, h[3] + 1, h[4]]
            now.append(h)
            out.append((h[2], h[3], good, s, c, others, k))
        self.tracks = now + [h for h in self.tracks if all(h[4] != n[4] or abs(h[0] - n[0]) > .010 or abs(h[1] - n[1]) > .010 for n in now)]
        return sorted(out, key=lambda v: (-v[2], -v[0], -v[3] * v[4][0]))

    def obstacles(self, k, c, m, floor, lit):
        """Surface points of everything on the belt besides kind k at candidate c: known things in their places, and columns over patches that nothing explains."""
        out = []
        see = S.SEEN & ~cover(k, c[3:])
        rest = m & ~(cv2.dilate(np.uint8(cover(k, c[3:])), np.ones((13, 13))) > 0)
        for q, v, _ in self.cast(see, (k.name,), need=.4)[1]:
            P = S.points(q.name)
            out.append(P[::max(1, len(P) // 700)] @ (kin.rot(2, v[5]) @ q.R0).T + [v[3], v[4], q.z])
            rest &= ~(cv2.dilate(np.uint8(cover(q, v[3:])), np.ones((11, 11))) > 0)
        rest = cv2.morphologyEx(np.uint8(lit & rest), cv2.MORPH_OPEN, np.ones((5, 5))) > 0
        for a, uv, b in S.blobs(rest, 120):
            v, u = np.nonzero(b)
            n = (v % 4 == 0) & (u % 4 == 0)
            if n.any():
                out.append(np.vstack([kin.unproject(np.stack([u[n], v[n]], 1).astype(float), floor + h) for h in ((.015, .045, .08, .11) if a > 900 else (.015, .045))]))
        if not out:
            return None
        P = np.vstack(out)
        P = P[(abs(P[:, 0] - c[3]) < .7) & (P[:, 2] > floor + .003)]
        return P if len(P) else None
