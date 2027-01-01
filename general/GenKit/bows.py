"""A lying thing with a bow, found in the picture itself and not in its outline: a rounded shape whose edges are alike on both sides of an axis, closed at one end,
with two ends at the other that do not look like the table while the table shows between them. For a bow in the table's colour, or one that touches its neighbours."""
import itertools

import cv2
import numpy as np

from . import kin
from .base import TABLE

CELL, X0, Y0, NX, NY, BINS = .004, -.56, -.44, 280, 160, 8
LEVEL = np.array([0., .05, .2, .35, .5, .65, .8, .9, .96, 1.])
WIDE = np.array([.40, .63, .84, .95, 1., .96, .83, .64, .45, 0.])             # how the half width of such a thing goes, from the ends to the crown


def above(rgb, z=.015):
    """The table from straight above, in cells."""
    gx, gy = np.meshgrid(X0 + np.arange(NX) * CELL, Y0 + np.arange(NY) * CELL)
    uv = kin.HEAD.project(np.stack([gx, gy, np.full(gx.shape, TABLE + z)], -1)).astype(np.float32)
    return cv2.remap(cv2.GaussianBlur(rgb, (0, 0), 1.), uv[..., 0], uv[..., 1], cv2.INTER_LINEAR)


def strange(top, see=None):
    """How little each cell looks like the table, whatever the light: 0..1."""
    g = np.log(top.astype(float) + 6)
    c, light = g[..., :2] - g[..., 1:], g.mean(2)
    k = (light > np.percentile(light, 5)) & (light < np.percentile(light, 90))
    for _ in range(6):
        w = np.linalg.lstsq(np.c_[light[k], np.ones(k.sum())], c[k], rcond=None)[0]
        e = np.abs(c - (light[..., None] * w[0] + w[1])).max(2)
        s = max(1.5 * np.median(e[k]), .03)
        k = e < 2.5 * s
    bright = np.percentile(light[k], 95)
    return np.clip(np.maximum(e / (5 * s), (light - bright) / .5), 0, 1)


def borders(top):
    """Strength of the edges by the direction they face (without sign): BINS pictures."""
    v = cv2.GaussianBlur(np.log(top.astype(np.float32) + 12), (0, 0), .8)
    x, y = (cv2.Sobel(v, cv2.CV_32F, a, 1 - a, ksize=3) for a in (1, 0))
    i = (x ** 2 + y ** 2).argmax(2)[..., None]
    x, y = np.take_along_axis(x, i, 2)[..., 0], np.take_along_axis(y, i, 2)[..., 0]
    m = np.minimum(np.hypot(x, y) / .9, 1.)
    a = (np.arctan2(y, x) / np.pi * BINS) % BINS
    lo, t = np.floor(a).astype(int) % BINS, a - np.floor(a)
    out = np.zeros((BINS, *m.shape), np.float32)
    for b in range(BINS):
        out[b] = m * ((lo == b) * (1 - t) + ((lo + 1) % BINS == b) * t)
    return np.array([cv2.dilate(o, np.ones((3, 3), np.uint8)) for o in out])


def rim(high, wide, ends):
    """Points along the outer edge (across, along the axis from the ends to the crown), and where the edge faces."""
    s = np.linspace(.04, 1., 40)
    w = np.interp(s, LEVEL, WIDE * np.interp(LEVEL, (0, .5), (ends, 1.))) * wide
    w[s > .9] = wide * .64 * np.sqrt(np.maximum(1 - ((s[s > .9] - .9) / .1) ** 2, 0))
    p = np.c_[np.r_[w, -w[::-1]], np.r_[s, s[::-1]] * high]
    d = np.gradient(p, axis=0)
    n = np.c_[d[:, 1], -d[:, 0]]
    return p, n / np.maximum(np.linalg.norm(n, axis=1), 1e-9)[:, None], np.linalg.norm(d, axis=1)


def seek(rgb, away=(), keep=8):
    """[(score, bow)], best first; `away`: places (x, y, distance) that are something else."""
    top = above(rgb)
    odd, E, C = strange(top), borders(top), []
    for (high, wide), a in itertools.product(((.185, .082), (.20, .09), (.215, .097)), np.arange(0, 360, 10)):
        p, n, w = rim(high, wide, 1.)
        r = np.deg2rad(a)
        u, x = np.array([np.cos(r), np.sin(r)]), np.array([np.sin(r), -np.cos(r)])
        q = ((p - [0, high / 2]) @ np.stack([x, u])) / CELL
        f = n @ np.stack([x, u])
        b = np.round(np.arctan2(f[:, 1], f[:, 0]) / np.pi * BINS).astype(int) % BINS
        K = np.zeros((BINS, 61, 61), np.float32)
        i = np.round(q).astype(int) + 30
        np.add.at(K, (b, i[:, 1], i[:, 0]), w / w.sum())
        v = sum(cv2.filter2D(E[k], cv2.CV_32F, K[k], borderType=cv2.BORDER_CONSTANT) for k in range(BINS) if K[k].any())
        G = np.zeros((61, 61), np.float32)                                    # the two ends strange, between them the table
        for across, s, g in [(e * c, s, .5 / 12) for e in (1, -1) for c in (.45, .7) for s in (.12, .22, .32)] + [(c, s, -.5 / 6) for c in (0, .06, -.06) for s in (.3, .45)] + [(0, s, -.5 / 3) for s in (.55, .65, .75)]:
            y = (across * wide * x + (s - .5) * high * u) / CELL
            G[int(round(y[1])) + 30, int(round(y[0])) + 30] += g
        v = v + .8 * cv2.filter2D(odd.astype(np.float32), cv2.CV_32F, G, borderType=cv2.BORDER_CONSTANT)
        for _ in range(2):
            j = np.unravel_index(int(v.argmax()), v.shape)
            C.append((float(v[j]), np.array([X0 + j[1] * CELL, Y0 + j[0] * CELL]), r, high, wide))
            v[max(j[0] - 8, 0):j[0] + 9, max(j[1] - 8, 0):j[1] + 9] = -1
    fine = cv2.GaussianBlur(odd.astype(np.float32), (0, 0), .7)
    at, out, rng = [], [], np.random.default_rng(0)
    for c in sorted(C, key=lambda c: -c[0]):
        if not any(np.hypot(*(c[1] - a[:2])) < a[2] for a in away) and not any(np.hypot(*(c[1] - o)) < .05 for o in at):
            at.append(c[1])
        if len(at) >= 4:
            break
    for o in at:                                                             # there, every direction
        Z = np.array([[*(o + d), np.deg2rad(a), h, w, 1.] for d in ((0, 0), (.015, 0), (-.015, 0), (0, .015), (0, -.015)) for a in range(0, 360, 12) for h, w in ((.185, .082), (.20, .09))])
        v = worth(Z, E, fine)
        T = []
        for i in np.argsort(-v):
            if all(abs((Z[i][2] - t[2] + np.pi) % (2 * np.pi) - np.pi) > .35 for t in T):
                T.append(Z[i])
            if len(T) >= 4:
                break
        for z in T:
            t = worth(z[None], E, fine)[0]
            for g in (1., .6, .35, .2):
                k = z + rng.normal(size=(500, 6)) * [.008, .008, .14, .007, .005, .12] * g
                v = worth(k, E, fine)
                if v.max() > t:
                    z, t = k[v.argmax()], float(v.max())
            out.append((float(t), z))
    return [(t, as_bow(z)) for t, z in sorted(out, key=lambda o: -o[0])[:keep]]


def worth(Z, E, odd):
    """Edges along the rim, alike on both sides; outside it the table, inside it at the ends something else, and the table again between the ends."""
    Z = np.asarray(Z, float)
    x0, y0, r, high, wide, ends = Z.T
    u, x = np.stack([np.cos(r), np.sin(r)], 1), np.stack([np.sin(r), -np.cos(r)], 1)
    t = np.linspace(.04, 1., 40)
    w = np.interp(t, LEVEL, WIDE) * (1 + (ends[:, None] - 1) * np.clip(1 - t / .5, 0, 1)) * wide[:, None]
    k = t > .9
    w[:, k] = wide[:, None] * .64 * np.sqrt(np.maximum(1 - ((t[k] - .9) / .1) ** 2, 0))
    p = np.stack([np.c_[w, -w[:, ::-1]], np.r_[t, t[::-1]] * high[:, None]], 2)                 # (poses, points, 2)
    d = np.gradient(p, axis=1)
    n, L = np.stack([d[..., 1], -d[..., 0]], 2), np.linalg.norm(d, axis=2)
    n /= np.maximum(L, 1e-9)[..., None]
    A = np.stack([x, u], 1)                                                  # rows: across, along
    put = lambda q: (np.stack([x0, y0], 1)[:, None] + np.einsum("ijk,ikl->ijl", q - np.stack([0 * high, high / 2], 1)[:, None], A) - [X0, Y0]) / CELL
    take = lambda I, q: I[np.clip(np.round(q[..., 1]).astype(int), 0, NY - 1), np.clip(np.round(q[..., 0]).astype(int), 0, NX - 1)]
    f = np.einsum("ijk,ikl->ijl", n, A)
    a = (np.arctan2(f[..., 1], f[..., 0]) / np.pi * BINS) % BINS
    lo, c = np.floor(a).astype(int) % BINS, np.clip(np.round(put(p)).astype(int), 0, (NX - 1, NY - 1))
    e = np.maximum(E[lo, c[..., 1], c[..., 0]], E[(lo + 1) % BINS, c[..., 1], c[..., 0]])
    W, m = L / L.sum(1, keepdims=True), len(t)
    l, g = (e * W)[:, :m].sum(1) * 2, (e * W)[:, m:].sum(1) * 2
    rim_ = .5 * (l + g) - .25 * abs(l - g)
    out = .5 * ((take(odd, put(p + n * .012)) + take(odd, put(p + n * .022))) * W).sum(1)
    low = np.r_[t < .5, t[::-1] < .5]
    ins = .5 * (take(odd, put(p - n * .012)) + take(odd, put(p - n * .024)))
    pads, band = ins[:, low].mean(1), take(odd, put(p - n * .007))[:, ~low].mean(1)
    mid = lambda c, s: take(odd, put(np.stack([c * wide, s * high], 1)[:, None]))[:, 0]
    air = .4 * np.mean([mid(c, s) for c in (0, .06, -.06) for s in (.2, .3, .4)], 0) + .6 * np.mean([mid(c, s) for c in (0, .25, -.25) for s in (.55, .65, .75)], 0)
    v = rim_ - .8 * out + .5 * pads + .2 * band - .5 * air
    v[(high < .165) | (high > .235) | (wide < .070) | (wide > .108) | (ends < .7) | (ends > 1.35)] = -1
    return v


def as_bow(z):
    """The same description as from an outline."""
    x0, y0, r, high, wide, ends = z
    u, x = np.array([np.cos(r), np.sin(r)]), np.array([np.sin(r), -np.cos(r)])
    foot = np.array([x0, y0]) - u * high / 2
    p = rim(high, wide, ends)[0]
    side = lambda share, e: float(np.interp(share, LEVEL, WIDE * np.interp(LEVEL, (0, .5), (ends, 1.))) * wide)
    return dict(foot=foot, way=u, across=x, high=float(high), side=side, score=0., outline=foot + p @ np.stack([x, u]))
