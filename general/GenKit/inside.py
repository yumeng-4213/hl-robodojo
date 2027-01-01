"""How long thin things stand in a container they were put into: read from the head picture, so that the next one goes where there is room."""
import numpy as np

from . import kin
from .base import TABLE

WALL = .0065          # a container's wall is about this thick


def like(f, kinds):
    F = f * np.float32([1, 1, .5])
    return np.max([np.exp(-.5 * ((F - c) ** 2).sum(-1) / (1.4 * w) ** 2) for c, w in kinds], 0)


class Standing:
    """One thing that stands in it: where its middle line passes the rim (from the middle of the container), its lean (sideways per height), length, half thickness, half width."""

    def __init__(self, p, g, length, t, w, fit=0.):
        self.p, self.g, self.length, self.t, self.w, self.fit = np.asarray(p, float), np.asarray(g, float), length, t, w, fit

    def at(self, z):
        """Its middle line at these heights over the rim."""
        return self.p + self.g * np.asarray(z, float)[..., None]

    def top(self, h):
        return self.length / np.sqrt(1 + self.g @ self.g) - h


def states(r, h, t):
    """All ways a thing can stand in there: (where it passes the rim, lean)."""
    a = np.arange(-r, r + .001, .005)
    P = np.array([[x, y] for x in a for y in a if np.hypot(x, y) < r - WALL - .7 * t])
    G = np.array([[x, y] for x in np.arange(-.6, .61, .1) for y in np.arange(-.6, .61, .1) if np.hypot(x, y) < .65])
    P, G = np.repeat(P, len(G), 0), np.tile(G, (len(P), 1))
    ok = np.hypot(*(P - G * (h - .004)).T) < r - WALL - .5 * t
    return P[ok], G[ok]


def marks(P, G, c, r, h, length, t, w):
    """Pixels on the thing and just beside it, for every way of standing; and which of them the container does not hide."""
    n = len(P)
    top = length / np.sqrt(1 + (G ** 2).sum(1)) - h
    s = np.linspace(0, 1, 7)
    z = -.045 + (top + .045 - .004)[:, None] * s
    z = np.c_[z, top]                                                       # the last one is past its end
    X = c + P[:, None] + G[:, None] * z[..., None]
    half = .5 * (t + w)
    X[:, -2, 1] += .6 * half                                                # its end is seen from above: that face reaches behind the middle line
    X[:, -1, 1] += half + .007
    side = np.array([0, -.6, .6, -1., 1.]) * half + np.array([0, 0, 0, -.006, .006])
    Q = np.concatenate([np.concatenate([X + [k, 0], z[..., None] + TABLE + h], -1)[:, :, None] for k in side], 2)          # (n, 8, 5, 3)
    uv = kin.HEAD.project(Q.reshape(-1, 3)).reshape(n, 8, 5, 2)
    over = kin.HEAD.unproject(uv.reshape(-1, 2), TABLE + h)[:, :2].reshape(n, 8, 5, 2) - c             # where the ray passes the height of the rim
    seen = (Q[..., 2] > TABLE + h) | (np.hypot(over[..., 0], over[..., 1]) < r - WALL)
    on = np.zeros((8, 5), bool)
    on[:7, :3] = True
    return uv, seen, on


def look(f, see, c, r, h, mine, things):
    """[Standing or None] for things put into the container at c (radius, height): dicts with length, t, w, kinds; `mine` are the colours of the container."""
    H, W = see.shape
    cup = like(f, mine)
    c = np.asarray(c, float)[:2]
    out, S = [None] * len(things), []
    for k in things:
        P, G = states(r, h, k["t"])
        uv, seen, on = marks(P, G, c, r, h, k["length"], k["t"], k["w"])
        u, v = np.round(uv[..., 0]).astype(int), np.round(uv[..., 1]).astype(int)
        good = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        u, v = np.clip(u, 0, W - 1), np.clip(v, 0, H - 1)
        good &= seen & see[v, u]
        pen = like(f, k["kinds"])
        a, b = (pen - cup)[v, u], pen[v, u]
        i, e = good & on, good & ~on
        s = (a * i).sum((1, 2)) / np.maximum(i.sum((1, 2)), 1) * np.minimum(1, i.sum((1, 2)) / 9) - .6 * (b * e).sum((1, 2)) / np.maximum(e.sum((1, 2)), 1)
        S.append((P, G, s + .5 * np.minimum(np.hypot(*P.T), r - WALL - k["t"])))          # it leans against the rim rather than standing free
    for _ in range(2):
        for i in np.argsort([-s[2].max() for s in S]):
            P, G, s = S[i]
            bad = np.zeros(len(P))
            for j, o in enumerate(out):
                if o is not None and j != i:
                    for z in (-.10, -.05, 0., .03):
                        bad += np.maximum(0, .8 * (things[i]["t"] + o.t) - np.hypot(*(P + G * z - o.at(z)).T))
            k = int(np.argmax(s - 12 * bad))
            out[i] = Standing(P[k], G[k], things[i]["length"], things[i]["t"], things[i]["w"], float(s[k]))
            out[i].kinds = things[i]["kinds"]
    return out


def places(f, see, c, r, h, mine, there, t, w, way, leans=(.10, .20)):
    """Where the next one can go in, seen from the hand that brings it (its direction `way`): [(cost, place at the rim from the middle, lean)], best first, not all of them side by side."""
    c = np.asarray(c, float)[:2]
    e, n = np.array([np.cos(way), np.sin(way)]), np.array([-np.sin(way), np.cos(way)])
    a = np.arange(-r, r + .001, .004)
    P = np.array([[x, y] for x in a for y in a if np.hypot(x, y) < r - WALL - .8 * min(t, w)])
    uv = np.round(kin.HEAD.project(np.c_[c + P, np.full(len(P), TABLE + h)])).astype(int)
    u, v = np.clip(uv[:, 0], 0, see.shape[1] - 1), np.clip(uv[:, 1], 0, see.shape[0] - 1)
    F = [like(f, o.kinds) for o in there]
    full = np.max(F, 0)[v, u] * see[v, u] if F else np.zeros(len(P))                                     # one of them is seen there
    out = []
    for lean in leans:
        cost = .5 * full + 1.5 * abs(lean - .1)
        for z, k in ((-h + .01, 20.), (-.05, 10.), (0., 50.), (.02, 50.)):                               # low down they still move aside
            X = P + lean * z * e
            if z <= 0:
                q = np.hypot(np.abs(X @ e) + .8 * t, np.abs(X @ n) + .8 * w) - (r - WALL)
                cost = cost + (50 if z == 0 else 20) * np.maximum(0, q) + 8 * np.maximum(0, q + .008) * (z > -.06)              # with room to spare if there is any
            for o in there:
                d = X - o.at(z)
                m = np.linalg.norm(d, axis=1) + 1e-9
                size = (np.abs(d @ e) * t + np.abs(d @ n) * w) / m + .5 * (o.t + o.w)
                cost = cost + (k * np.maximum(0, size - m) + 8 * np.maximum(0, size + .005 - m) * (z >= 0)) * (1 if o.fit > .25 else .5)
        for o in there:                                                                              # the hand would come over it
            d = o.at(.03) - P
            cost = cost + .5 * ((d @ e < -.004) & (np.abs(d @ n) < .016 + .5 * (o.t + o.w)) & (o.top(h) > .02))
        out += [(float(k), p, lean) for k, p in zip(cost, P)]
    out.sort(key=lambda q: q[0])
    best = []
    for q in out:
        if all(np.linalg.norm(q[1] - b[1]) > .009 or q[2] != b[2] and np.linalg.norm(q[1] - b[1]) > .005 for b in best):
            best.append(q)
        if len(best) == 3:
            break
    return best
