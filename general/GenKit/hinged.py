"""An open flat case on its hinge (a laptop): two equal rectangles that share an edge, found from the straight edges in one or more pictures.

p = (x, y, yaw, z, w, d, open): middle of the front edge of the lower part, its direction, height of its upper face over the table, width, depth, angle of the lid (0 = shut)."""
import itertools

import cv2
import numpy as np

TABLE = .765
SPAN = np.linspace(.04, .96, 20)


def edges(rgb, blur):
    """Gradients of the picture per colour channel, light evened out: (along x, along y)."""
    v = cv2.GaussianBlur(np.log(rgb.astype(np.float32) + 12.), (0, 0), blur)
    return cv2.Sobel(v, cv2.CV_32F, 1, 0, ksize=3) / 8, cv2.Sobel(v, cv2.CV_32F, 0, 1, ksize=3) / 8


def corners(p):
    """N x 6 x 3: front left, front right, hinge left, hinge right, lid left, lid right."""
    p = np.atleast_2d(p)
    x, y, w, z, W, D, o = p.T
    u = np.stack([np.cos(w), np.sin(w), 0 * w], 1)
    f = np.stack([-np.sin(w), np.cos(w), 0 * w], 1)                      # from the front edge to the hinge
    up = np.array([0, 0, 1.])
    c = np.stack([x, y, TABLE + z], 1)
    lid = -np.cos(o)[:, None] * f + np.sin(o)[:, None] * up              # shut it lies over the lower part
    h = c + D[:, None] * f
    out = []
    for b in (c, h, h + D[:, None] * lid):
        for s in (-.5, .5):
            out.append(b + s * W[:, None] * u)
    return np.stack(out, 1)


OPEN = ((0, 1), (0, 2), (1, 3), (2, 3), (2, 4), (3, 5), (4, 5))
SHUT = ((0, 1), (0, 2), (1, 3), (2, 3))


def rims(p):
    """Two upright plates side by side, seen by the rims of their tops: N x 8 x 3. p = (x, y, direction, height, length, gap between them, breadth of a rim)."""
    p = np.atleast_2d(p)
    x, y, w, z, l, g, b = p.T
    u, v = np.stack([np.cos(w), np.sin(w), 0 * w], 1), np.stack([-np.sin(w), np.cos(w), 0 * w], 1)
    c = np.stack([x, y, TABLE + z], 1)
    return np.stack([c + (s * l / 2)[:, None] * u + (k * (g / 2 + o * b))[:, None] * v for k in (1, -1) for o in (0, 1) for s in (-1, 1)], 1)


RIMS = ((0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7))


def slab(p):
    """An upright thin box: N x 8 x 3, the top's four corners, then those below. p = (x, y, direction, height of its top, length, thickness, how far down)."""
    p = np.atleast_2d(p)
    x, y, w, z, l, g, d = p.T
    u, v = np.stack([np.cos(w), np.sin(w), 0 * w], 1), np.stack([-np.sin(w), np.cos(w), 0 * w], 1)
    c = np.stack([x, y, TABLE + z], 1)
    return np.stack([c + (s * l / 2)[:, None] * u + (k * g / 2)[:, None] * v - np.array([0, 0, 1.]) * (o * d)[:, None] for o in (0, 1) for k in (1, -1) for s in (-1, 1)], 1)


SLAB = ((0, 1), (2, 3), (0, 4), (1, 5), (2, 6), (3, 7))


def score(p, views, lines=OPEN, sat=.10):
    """Mean strength of the picture's edges along the lines of these models, each line counted up to a limit. views: (gradients, see, cam)."""
    if len(p) > 30000:                                                   # more rows than remap takes
        return np.concatenate([score(k, views, lines, sat) for k in np.array_split(p, len(p) // 30000 + 1)])
    C = rims(p) if lines is RIMS else slab(p) if lines is SLAB else corners(p)
    total = np.zeros(len(C))
    for (g1, g2), see, cam in views:
        U = cam.project(C)                                               # N x 6 x 2
        S = np.zeros((len(C), len(lines)))
        for k, (i, j) in enumerate(lines):
            a, b = U[:, i], U[:, j]
            t = b - a
            t = t / (np.linalg.norm(t, axis=1, keepdims=True) + 1e-6)
            q = (a[:, None] + (b - a)[:, None] * SPAN[None, :, None]).astype(np.float32)
            G = np.concatenate([cv2.remap(g, q[..., 0], q[..., 1], cv2.INTER_LINEAR, borderValue=0) for g in (g1, g2)], 2)        # x-gradients of 3 channels, then y
            n = np.abs(G[..., :3] * -t[:, None, 1:2] + G[..., 3:] * t[:, None, :1]).max(2)
            o = cv2.remap(see.astype(np.uint8), q[..., 0], q[..., 1], cv2.INTER_NEAREST, borderValue=0) > 0
            m = np.minimum(n / sat, 1.) * o
            c = o.mean(1)
            S[:, k] = np.where(c > .3, m.sum(1) / np.maximum(o.sum(1), 1), 0. if lines in (RIMS, SLAB) else .5)           # hidden ones say nothing
        if lines is SLAB:                                                # one or two of its four upright edges are behind it
            total += .5 * S[:, :2].mean(1) + .5 * np.sort(S[:, 2:], 1)[:, 1:].mean(1)
            continue
        total += S.mean(1) + .5 * S.min(1) if lines is not RIMS else .8 * S[:, :4].mean(1) + .4 * S[:, :4].min(1) + .3 * S[:, 4:].mean(1)
    if len(lines) == len(OPEN):                                          # what an open case can look like
        k = np.atleast_2d(p)
        total -= len(views) * 5 * (np.maximum(0, 1.31 - k[:, 6]) + np.maximum(0, k[:, 6] - 2.45) + np.maximum(0, .56 - k[:, 5] / k[:, 4]) + np.maximum(0, k[:, 5] / k[:, 4] - .84))
    return total / len(views)


def narrow(p, spread, stages, lines=OPEN, n=500, rounds=6, rng=None, outer=.25, near=None):
    """Sampling search around a start that draws together on the best ones. stages: (views, limit) from blurred to sharp."""
    rng = rng or np.random.default_rng(1)
    p, s0 = np.array(p, float), np.array(spread, float)
    p0 = p[:2] if near is None else np.asarray(near, float)
    best = None
    for k, (views, sat) in enumerate(stages):
        val = lambda Q: score(Q, views, lines, sat) + outer * (np.log(Q[:, 4]) + .5 * np.log(Q[:, 5]))          # of a frame in a frame the outer one
        m, c = p.copy(), np.diag((s0 / (1.6 ** k)) ** 2)
        best = val(p[None])[0], p
        for _ in range(rounds):
            Q = rng.multivariate_normal(m, c + 1e-14 * np.eye(7), n, method="cholesky") if s0.min() > 0 else m + rng.standard_normal((n, 7)) @ np.linalg.cholesky(c + 1e-14 * np.eye(7)).T
            Q[0] = best[1]
            if lines is RIMS:
                Q[:, 3:] = np.clip(Q[:, 3:], (.015, .05, .005, .003), (.10, .25, .04, .010))
                Q[:, :2] = np.clip(Q[:, :2], p0 - .05, p0 + .05)
            else:
                Q[:, 4:6] = np.clip(Q[:, 4:6], .04, .6)
            v = val(Q)
            e = np.argsort(-v)[:n // 12]
            if v[e[0]] > best[0]:
                best = float(v[e[0]]), Q[e[0]]
            m = Q[e].mean(0)
            c = np.cov((Q[e] - m).T) * 1.3
        p = best[1]
    return p, float(score(p[None], stages[-1][0], lines, stages[-1][1])[0]), float(best[0])


def find(rgb, see, cam, area, z=.08, rng=None, n=150000):
    """Open case somewhere over the pixels `area`, its front towards the camera's lower edge. Size and height go together: only one of them shows in one picture."""
    if rng is None:
        out = []
        for k in range(4):                                               # now and then a search gets stuck
            out = sorted(out + find(rgb, see, cam, area, z, np.random.default_rng(k), n), key=lambda k: -k[0])
            if out[0][1] > 1.42:
                break
        return out
    yy, xx = np.nonzero(area)
    P = cam.unproject(np.c_[xx, yy].astype(float), TABLE + z)[:, :2]
    lo, hi = np.percentile(P, 2, 0), np.percentile(P, 98, 0)
    span = max(hi - lo)
    q = np.stack([rng.uniform(lo[0], hi[0], n), rng.uniform(lo[1], hi[1], n), np.deg2rad(rng.uniform(-35, 35, n)), np.full(n, z),
                  rng.uniform(.3, 1.05, n) * span, rng.uniform(.6, .8, n), np.deg2rad(rng.uniform(80, 135, n))], 1)
    q[:, 5] *= q[:, 4]
    q = q[(q[:, 4] > .08) & (q[:, 4] < .45)]
    V = [[(edges(rgb, b), see, cam)] for b in (3.5, 2., 1.1)]
    v = score(q, V[0], sat=.05)
    top, keep = q[np.argsort(-v)[:2000]], []
    for p in top:                                                        # the best ones that differ
        if all(np.abs(p - k)[[0, 1, 4]].max() > .02 for k in keep):
            keep.append(p)
        if len(keep) == 24:
            break
    out = []
    for p in keep:
        p, s, b = narrow(p, [.012, .012, .08, 0, .012, .012, .12], [(V[0], .05), (V[1], .12), (V[2], .30)], rng=rng)
        out.append((b, s, p))
    return sorted(out, key=lambda k: -k[0])


def spot(rgb, see, cam, masks):
    """Which of these outlines holds an open case: (outer score, score, p) or None."""
    best = None
    for m in sorted(masks, key=lambda m: -m.sum()):
        y, x = np.nonzero(m)
        h, w = np.ptp(y), np.ptp(x)
        if m.sum() < 2500 or not 60 < w < 330 or not 60 < h < 300:
            continue
        area = np.zeros(m.shape, bool)
        area[max(y.min() - 5, 0):y.max() + 5, max(x.min() - 5, 0):x.max() + 5] = True
        for k in range(3):                                               # now and then a search gets stuck
            F = find(rgb, see, cam, area, rng=np.random.default_rng(k))
            if best is None or F[0][1] > best[1]:
                best = F[0]
            if best[1] > 1.40:
                return best
            if F[0][1] < 1.1:
                break
    return best if best is not None and best[1] > 1.30 else None


def rim_starts(view, at, heights, reach=.06, cell=.001, long=.07, keep=12):
    """Places where four long parallel edges lie as the rims of two plates do, in the picture laid flat at some heights over the table."""
    rgb, see, cam = view
    n = int(2 * reach / cell)
    k = (np.arange(n) + .5) * cell - reach
    G = edges(rgb, 1.8)
    L = int(long / cell)
    out = []
    for z in heights:
        for w in np.deg2rad(np.arange(0, 180, 2.5)):
            u, v = np.array([np.cos(w), np.sin(w)]), np.array([-np.sin(w), np.cos(w)])
            P = np.asarray(at)[:2] + k[None, :, None] * u + k[:, None, None] * v                     # rows: across, columns: along
            q = cam.project(np.concatenate([P, np.full((n, n, 1), TABLE + z)], 2))
            t = q[:, -1] - q[:, 0]
            t = t / np.linalg.norm(t, axis=1, keepdims=True)
            q = q.astype(np.float32)
            g = [cv2.remap(x, q[..., 0], q[..., 1], cv2.INTER_LINEAR, borderValue=0) for x in G]
            e = np.minimum(np.abs(g[0] * -t[:, None, 1:2] + g[1] * t[:, None, :1]).max(2) / .15, 1.)
            e *= cv2.remap(see.astype(np.uint8), q[..., 0], q[..., 1], cv2.INTER_NEAREST, borderValue=0)
            e = cv2.dilate(e, np.ones((3, 1)))                                                      # a millimetre to either side is near enough
            r = cv2.blur(e, (L, 1), borderType=cv2.BORDER_CONSTANT)
            for gap in range(8, 27, 2):
                for b in (4, 6, 8):
                    a, c = gap // 2, gap // 2 + b
                    m = np.arange(c, n - c)
                    f = np.stack([r[m - a], r[m + a], r[m - c], r[m + c]])
                    f = f.mean(0) + f.min(0) - .5 * r[m]                                            # nothing runs along the middle
                    i, j = np.unravel_index(f.argmax(), f.shape)
                    o = np.asarray(at)[:2] + k[j] * u + k[m[i]] * v
                    out.append((float(f[i, j]), np.array([*o, w, z, long + .015, gap * cell, b * cell])))
    out.sort(key=lambda o: -o[0])
    best = []
    for s, p in out:
        if all(np.linalg.norm(p[:2] - o[:2]) > .006 or abs(np.sin(p[2] - o[2])) > .1 or abs(p[3] - o[3]) > .005 for o in best):
            best.append(p)
        if len(best) == keep:
            break
    return best


def slot(views, at):
    """The gap between two upright plates near the place `at`, from close-ups: [(rgb, see, cam)]. Returns (score, p)."""
    V = [[(edges(rgb, b), see, cam) for rgb, see, cam in views] for b in (2.5, 1.2)]
    rng, best = np.random.default_rng(0), None
    starts = [p for v in views[-2:] for p in rim_starts(v, at, (.03, .045, .06), keep=16)]
    k = score(np.array([p + d for p in starts for d in ((0, 0, 0, 0, 0, 0, 0), (0, 0, 0, .008, .01, 0, 0), (0, 0, 0, -.008, 0, 0, 0))]), V[0], RIMS, .10).reshape(-1, 3).max(1)
    for i in np.argsort(-k)[:16]:
        p, s, _ = narrow(starts[i], [.005, .005, .04, .008, .010, .002, .001], [(V[0], .10), (V[1], .15)], lines=RIMS, n=500, rounds=8, rng=rng, outer=0., near=at)
        s += score(p[None], V[0], RIMS, .10)[0]
        if best is None or s > best[0]:
            best = s, p
    return best


def outline(p, stages):
    """The open case near p, by several starts: panes and keys have edges parallel to the rim, which catch a single search."""
    F = []
    for i, (d, k) in enumerate(itertools.product((1., .945, 1.055), (.04, .12, .20, .30))):
        s0 = np.r_[p[:5], p[5] * d, p[6] + k]
        F.append(narrow(s0, [.007, .007, .03, .006, .004, .002, .05], stages, n=1000, rounds=9, rng=np.random.default_rng(i))[:2])
    top = max(s for _, s in F)
    return max((v for v in F if v[1] > top - .03), key=lambda v: v[0][4] * v[0][5])


def held_upright(rgb, see, cam, p, reach=(.014, .014, .10, .010)):
    """The thin upright box expected at p, where it really is: (score, p, how clear). Its size is known, only place and direction are looked for."""
    rng, q = np.random.default_rng(0), np.asarray(p, float)
    r = np.r_[reach, 0, 0, 0]
    for k, (b, sat) in enumerate(((2.5, .08), (1.5, .15), (1., .25), (1., .25))):
        V = [(edges(rgb, b), see, cam)]
        Q = q + rng.uniform(-1, 1, (24000 if not k else 6000, 7)) * r / 2.5 ** k
        v = score(Q, V, SLAB, sat)
        e = np.argsort(-v)[:12]
        q = Q[e].mean(0)
        if not k:
            q = Q[e[0]]
    return float(score(q[None], V, SLAB, sat)[0]), q, float(score(np.asarray(p, float)[None], V, SLAB, sat)[0])
