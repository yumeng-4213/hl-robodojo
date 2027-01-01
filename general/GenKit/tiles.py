"""Seeing sets of equal flat pieces (tiles, dominoes, cards on edge): a row of them standing side by side, one lying by itself, a stack of them.

Their size is not known beforehand: a standing row shows it (its foot, its upper front edge, its upper back edge, the joints between the pieces)."""
import itertools

import cv2
import numpy as np

from . import kin

TABLE = .765
DEBUG = None
EYE = kin.HEAD.pos


def sample(rgb, P):
    """Colours of the head picture at points in space (any shape x 3), sRGB 0..255."""
    uv = kin.HEAD.project(P).astype(np.float32)
    return cv2.remap(rgb.astype(np.float32), uv[..., 0], uv[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def sharpest(s, f, lo, hi, w=3):
    """Place of the strongest change of the profile f (n x channels) over s between lo and hi, to a part of a sample: (place, size of the change)."""
    d = np.linalg.norm(np.atleast_2d(f[w:].T - f[:-w].T).T, axis=1)
    m = .5 * (s[w:] + s[:-w])
    ok = (m > lo) & (m < hi)
    if not ok.any():
        return None, 0.
    i = int(np.where(ok, d, -1).argmax())
    k = slice(max(i - w, 0), i + w + 1)
    return float((m[k] * d[k]).sum() / max(d[k].sum(), 1e-9)), float(d[i])


def row_of_tiles(rgb, mask):
    """Equal pieces standing side by side with their faces to the camera: dict(foot, u, n, count, step, tall, thick, at, score) or None. at: middle of each foot, in the middle of its thickness."""
    y, x = np.nonzero(mask)
    if len(x) < 400:
        return None
    P = kin.unproject(np.c_[x, y].astype(float), TABLE)[:, :2]
    (cx, cy), (w, h), a = cv2.minAreaRect(np.float32(P * 1000))
    if max(w, h) < 2.2 * min(w, h) or max(w, h) < 90:
        return None
    cols = np.unique(x)
    low = np.array([y[x == c].max() for c in cols], float) + .5              # its foot: where the outline ends below
    F = kin.unproject(np.c_[cols, low], TABLE)[:, :2]
    k = np.polyfit(F[:, 0], F[:, 1], 1)
    for lim in (.02, .008, .004):
        e = F[:, 1] - np.polyval(k, F[:, 0])
        ok = np.abs(e - np.median(e)) < lim
        if ok.sum() < .3 * len(F):
            return None
        k = np.polyfit(F[ok, 0], F[ok, 1], 1)
    if abs(k[0]) > .5:
        return None
    u = np.array([1., k[0]]) / np.hypot(1., k[0])
    n = np.array([-u[1], u[0]])                                           # away from the robot
    o = np.array([cx / 1000, cy / 1000])
    foot = np.array([o[0], np.polyval(k, o[0])])
    r = (F[ok] - foot) @ u
    r0, r1 = np.percentile(r, (2, 98))
    w = (F - foot) @ u                                                    # the outline may have holes where the print has the colour of the table: go on as long as the foot line parts two colours
    v = np.arange(w.min(), w.max(), .002)
    on, off = [sample(rgb, np.c_[foot + t * n + v[:, None] * u, np.full(len(v), TABLE)]) for t in (.005, -.006)]
    d = np.linalg.norm((on - off).reshape(len(v), 3), axis=1)
    known = (v > r0) & (v < r1)
    if known.sum() > 5:
        far = v[d > .5 * np.median(d[known])]
        for step in (1, -1):
            end = r1 if step > 0 else r0
            for t in far[far > r1] if step > 0 else far[far < r0][::-1]:
                if abs(t - end) > .02:
                    break
                end = t
            r0, r1 = (r0, end) if step > 0 else (end, r1)
    e = np.arange(-.016, .016, .0005)                                     # that line once more, from the picture itself: the first sharp step on the way up from the table
    v = np.linspace(r0, r1, 200)
    d = sample(rgb, np.concatenate([foot + e[:, None, None] * n + v[None, :, None] * u, np.full((len(e), len(v), 1), TABLE)], 2))
    d = np.linalg.norm(cv2.GaussianBlur(d, (3, 1), 0)[6:] - cv2.GaussianBlur(d, (3, 1), 0)[:-6], axis=2)
    high = d > .5 * np.percentile(d.max(0), 60)
    i = high.argmax(0)
    i = np.array([a + d[a:a + 6, j].argmax() for j, a in enumerate(i)])
    ok, t = high.any(0), e[i] + .0015
    if ok.sum() > 60:
        l = np.array([0., np.median(t[ok])])
        for lim in (.008, .003, .002):
            w = ok & (np.abs(t - np.polyval(l, v)) < lim)
            if w.sum() < 40:
                break
            l = np.polyfit(v[w], t[w], 1)
        else:
            foot, u = foot + l[1] * n, (u + l[0] * n) / np.hypot(1, l[0])
            n = np.array([-u[1], u[0]])
    long = r1 - r0
    s, q = np.arange(-.03, .16, .0005), np.linspace(r0 + .06 * long, r1 - .06 * long, 260)
    G = foot + s[:, None, None] * n + q[None, :, None] * u
    C = sample(rgb, np.concatenate([G, np.full((*G.shape[:2], 1), TABLE)], 2))
    f = np.median(C, 1)
    s0, d0 = sharpest(s, f, -.008, .008)
    tab = np.median(f[s < s0 - .008], 0)
    away = np.linalg.norm(f - tab, axis=1)
    top = s[(away > .25 * np.median(away[(s > s0 + .005) & (s < s0 + .02)]))]
    run = s0
    for v in np.sort(top):                                                    # up to where the table shows again
        if v > run + .004:
            break
        run = max(run, v)
    if run - s0 < .02:
        return None
    s2, d2 = sharpest(s, f, run - .005, run + .005)
    bright = np.sort(C.max(2), 1)[:, 130:].mean(1)                          # what is printed on the faces makes them darker: count the lighter half
    s1, d1 = sharpest(s, bright[:, None], s0 + .3 * (s2 - s0), s0 + .9 * (s2 - s0), 4)
    foot = foot + s0 * n
    H = EYE[2] - TABLE
    along = lambda t: (foot + t * n - EYE[:2]) @ n                          # distance from the camera, along the way the row faces
    if s1 is None or s2 is None:
        return None
    tall = H * (1 - along(0.) / along(s1 - s0))
    back = along(s2 - s0) * (H - tall) / H
    thick = back - along(0.)
    if not (.01 < tall < .2 and .003 < thick < tall):
        return None
    # the joints between them: dark lines across the upper side and the blank upper part of the faces
    q = np.arange(r0 - .03, r1 + .03, .0005)
    band = [np.r_[foot + n * thick * t, TABLE + tall] for t in (.15, .3, .45, .6, .75)]
    g = np.median([sample(rgb, (b + q[:, None] * np.r_[u, 0.])[None])[0].max(1) for b in band], 0)
    full = np.median(g)
    on = q[g > full - .3 * max(full - tab.max(), .3 * full)]
    e0, _ = sharpest(q, g[:, None], on[0] - .006, on[0] + .006)
    e1, _ = sharpest(q, g[:, None], on[-1] - .006, on[-1] + .006)
    wide = cv2.GaussianBlur(g[None].astype(np.float32), (0, 0), 12)[0]
    dip = np.clip((wide - g) / full, -.05, .3)

    def divide(e0, e1):
        best = None
        for N in range(2, 41):
            step = (e1 - e0) / N
            if step < .012 or step < .5 * thick:
                break
            v = lambda j: np.interp(e0 + j * step, q, dip)
            on_, off = np.max([v(np.arange(1, N) + d / step) for d in (-.0015, 0, .0015)], 0), v(np.arange(N) + .5)
            sc = float(np.percentile(on_, 12)) if N > 3 else float(on_.min())
            if sc > max(.02, 1.5 * off.mean()):                                # every joint shows: then the finest such division is the right one
                best = sc, N, step, e0
        return best
    best = divide(e0, e1)
    if best is None or best[2] > 1.4 * tall:                                   # hardly that wide: an end was not where it seemed
        D = [d for a in (e0, r0, r0 - .003, r0 + .003) for b in (e1, r1, r1 - .003, r1 + .003) for d in [divide(a, b)] if d]
        best = max(D, key=lambda d: (d[1], d[0]), default=None)
    if best is None:
        return None
    sc, N, step, e0 = best
    q2 = np.arange(e0 - 12 * step, e0 + (N + 12) * step, .0005)                # and on, as long as another joint and another light piece follow
    g2 = np.median([sample(rgb, (np.r_[foot + n * thick * t, TABLE + tall] + q2[:, None] * np.r_[u, 0.])[None])[0].max(1) for t in (.15, .3, .45, .6, .75)], 0)
    at = lambda v: g2[np.abs(q2 - v) < .0025].min()
    mid = lambda v: float(np.median(g2[np.abs(q2 - v) < .3 * step]))
    usual = float(np.median([1 - at(e0 + j * step) / full for j in range(1, N)]))
    for side in (-1, 1):
        for _ in range(11):
            e = e0 if side < 0 else e0 + N * step
            if abs(mid(e + side * step / 2) / mid(e - side * step / 2) - 1) > .15 or not .4 * usual < 1 - at(e) / full < 2 * usual:
                break
            N, e0 = N + 1, e0 - step * (side < 0)
    c = e0 + (np.arange(N) + .5) * step
    return dict(foot=foot, u=u, n=n, count=N, step=float(step), tall=float(tall), thick=float(thick), at=foot + c[:, None] * u + n * thick / 2, score=sc, edges=(d0, d1, d2))


def nearest_row(rgb, masks):
    """(row, its outline): the row that stands nearest to the robot. An outline may be in pieces, so what nearly touches is tried as one too."""
    m = cv2.morphologyEx(np.any(masks, 0).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, l = cv2.connectedComponents(m)
    masks = list(masks) + [l == i for i in range(1, n)]
    R = [(r, m) for m in masks for r in [row_of_tiles(rgb, m)] if r is not None and r["count"] > 2 and .4 < r["step"] / r["tall"] < 1.5]
    return min(R, key=lambda v: (round(v[0]["foot"][1], 1), -v[0]["count"], -v[1].sum())) if R else None


def face(rgb, P, w=30, h=42):
    """The picture between four corners in space (upper left, upper right, lower right, lower left), straightened."""
    M = cv2.getPerspectiveTransform(kin.HEAD.project(np.asarray(P)).astype(np.float32), np.float32([[0, 0], [w, 0], [w, h], [0, h]]) - .5)
    return cv2.warpPerspective(rgb, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)


def print_on(f, cut=3):
    """What is printed on a face: darkness and tints relative to the blank parts."""
    blank = np.percentile(f.reshape(-1, 3), 88, axis=0)
    g = np.clip(f / np.maximum(blank, 1), 0, 1.1)
    o = np.stack([1 - g.mean(2), 1.6 * (g[..., 0] - g[..., 1]), 1.6 * (g[..., 1] - g[..., 2])], 2)
    o[:cut] = o[-cut:] = 0
    o[:, :cut] = o[:, -cut:] = 0
    return cv2.GaussianBlur(o, (0, 0), .8)


def alike(a, b, turns=(0,), sizes=(.92, 1., 1.08)):
    """How well two prints agree at the best small shift, 0..1."""
    h, w = a.shape[:2]
    best = 0.
    pad = 4
    B = cv2.copyMakeBorder(b, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0).astype(np.float32)
    for t, sx, sy in itertools.product(turns, sizes, sizes):
        M = cv2.getRotationMatrix2D((w / 2 - .5, h / 2 - .5), t, 1.) @ np.diag([sx, sy, 1.])
        M[:, 2] += M[:, :2] @ [0, 0]
        M = np.array([[sx * np.cos(np.deg2rad(t)), np.sin(np.deg2rad(t)) * sy, 0], [-np.sin(np.deg2rad(t)) * sx, sy * np.cos(np.deg2rad(t)), 0]])
        c = np.array([w / 2 - .5, h / 2 - .5])
        M[:, 2] = c - M[:, :2] @ c
        A = cv2.warpAffine(a, M.astype(np.float32), (w, h)).astype(np.float32)
        r = cv2.matchTemplate(B, A, cv2.TM_CCORR)
        # energy of what of b lies under it at each shift
        e = cv2.matchTemplate((B ** 2).sum(2), np.ones((h, w), np.float32), cv2.TM_CCORR)
        best = max(best, float((r / np.sqrt(np.maximum(e, 1e-6) * (A ** 2).sum() + 1e-6)).max()))
    return best


def box_corners(c, yaw, size, z=TABLE):
    """Eight corners of a box standing on height z; size: along, across, up."""
    R = kin.rot(2, yaw)
    return np.array([np.r_[c, z] + R @ [sx * size[0] / 2, sy * size[1] / 2, sz * size[2]] for sz in (0, 1) for sx, sy in ((-1, 1), (1, 1), (1, -1), (-1, -1))])


def cover(P, shape=(480, 640)):
    m = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull(np.round(kin.HEAD.project(P) * 16).astype(np.int32)), 1, cv2.LINE_8, 4)
    return m > 0


def lying(m, size, yaws=np.deg2rad(np.arange(-90, 90, 15))):
    """Where a box of this size (along, across, up) lies that shows this outline: (score, middle, yaw)."""
    y, x = np.nonzero(m)
    c0 = kin.unproject(np.array([[x.mean(), y.mean()]]), TABLE + size[2] / 2)[0][:2]
    y0, y1, x0, x1 = max(y.min() - 25, 0), y.max() + 26, max(x.min() - 25, 0), x.max() + 26

    def score(p):
        c = cover(box_corners(p[:2], p[2], size))
        s = c[y0:y1, x0:x1]
        i = (s & m[y0:y1, x0:x1]).sum()
        return i / max(s.sum() + m.sum() - i, 1)
    best = max((score([*c0, w]), [*c0, w]) for w in yaws)
    p, v = np.array(best[1]), best[0]
    for d in (.006, .003, .0015, .0007):
        for _ in range(12):
            C = [p + np.array(q) for q in itertools.product((-d, 0, d), (-d, 0, d), (-12 * d, 0, 12 * d))]
            S = [score(q) for q in C]
            i = int(np.argmax(S))
            if S[i] <= v + 1e-6:
                break
            p, v = C[i], S[i]
    return v, p[:2], float(p[2])


def newcomer(before, after, see, size, but=None):
    """The piece that lies on the table now and did not before: (score, middle, yaw) or None. but: outline of what is not meant."""
    d = np.abs(cv2.GaussianBlur(before, (3, 3), 0).astype(int) - cv2.GaussianBlur(after, (3, 3), 0)).max(2)
    lab = cv2.cvtColor(after, cv2.COLOR_RGB2LAB).astype(int)
    m = (d > 45) & see
    if but is not None:
        m &= ~(cv2.dilate(but.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    # what was uncovered shows the table now: no news
    y, x = np.indices(m.shape)
    P = kin.unproject(np.stack([x, y], -1).astype(float), TABLE)
    area = (np.abs(P[..., 0]) < .52) & (np.abs(P[..., 1]) < .36)
    m &= area
    ring = area & see & ~(cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
    tab = lab[ring]
    mid, wide = np.median(tab, 0), np.clip(np.median(np.abs(tab - np.median(tab, 0)), 0) * 4, (30, 12, 12), (45, 18, 18))
    m &= (np.abs(lab - mid) > wide).any(2)
    best = None
    n, l, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)))
    for i in range(1, n):
        if st[i, 4] < 60:
            continue
        o = l == i
        v, c, w = lying(o, size)
        if best is None or v * np.sqrt(st[i, 4]) > best[0] * np.sqrt(best[3]):
            best = v, c, w, st[i, 4], o
    if best is None:
        return None
    r = stack_of(best[4], size, after, (1, 1, 1))                           # what changed is not quite its outline: its edges say where it is
    if np.linalg.norm(r["c"] - best[1]) < .03:
        w = (r["yaw"] - np.pi / 2 + np.pi / 2) % np.pi - np.pi / 2
        return best[0], r["c"], w, best[3]
    return best[:4]


def same_as(rgb, row, c, yaw, k):
    """Which k pieces of a row show the same as the one lying at c: (their numbers, score, how far ahead of the next best)."""
    W, L, D, N = row["step"], row["tall"], row["thick"], row["count"]
    u, n = np.r_[row["u"], 0.], np.r_[row["n"], 0.]
    F = []
    for a in row["at"]:
        b = np.r_[a, TABLE] - n * D / 2
        F.append(print_on(face(rgb, [b - u * W / 2 + [0, 0, L], b + u * W / 2 + [0, 0, L], b + u * W / 2, b - u * W / 2])))
    S = np.eye(N)
    for i, j in itertools.combinations(range(N), 2):
        S[i, j] = S[j, i] = alike(F[i], F[j], sizes=(1.,))
    own = []
    for turn in (0, np.pi):
        R = kin.rot(2, yaw + turn)
        P = [np.r_[c, TABLE + D] + R @ [sx * W / 2, sy * L / 2, 0] for sx, sy in ((-1, 1), (1, 1), (1, -1), (-1, -1))]
        own.append(print_on(face(rgb, P)))
    M = np.array([[alike(o, f, turns=(-6, 0, 6)) for f in F] for o in own])
    best = []
    for g in itertools.combinations(range(N), k):
        i = np.array(g)
        among = S[np.ix_(i, i)][np.triu_indices(k, 1)].min()
        best.append((float(M[:, i].mean(1).max() + .5 * among), g))
    best.sort(reverse=True)
    other = next((s for s, g in best if not set(g) & set(best[0][1])), 0.)
    return list(best[0][1]), best[0][0], best[0][0] - other, S, M


def stack_of(m, size, rgb=None, only=None):
    """A stack of such pieces lying flat, seen as one outline: dict(n=(along their length, across, up), c, yaw, score); yaw: the way their length points."""
    W, L, D = size
    y, x = np.nonzero(m)
    y0, y1, x0, x1 = max(y.min() - 25, 0), y.max() + 26, max(x.min() - 25, 0), x.max() + 26
    small = m[y0:y1, x0:x1]
    shift = np.array([x0, y0])
    edge = None
    if rgb is not None:                                    # a shadow belongs to the outline too, but has no sharp edge
        g = cv2.GaussianBlur(rgb[y0:y1, x0:x1].astype(np.float32), (0, 0), .8)
        edge = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)).max(2)
        edge = cv2.GaussianBlur(np.minimum(edge / max(np.percentile(edge[small], 90), 1), 1), (0, 0), .8)

    def score(c, w, s):
        o = np.zeros(small.shape, np.uint8)
        h = cv2.convexHull(np.round((kin.HEAD.project(box_corners(c, w, s)) - shift) * 16).astype(np.int32))
        cv2.fillConvexPoly(o, h, 1, cv2.LINE_8, 4)
        i = ((o > 0) & small).sum()
        sharp = 0.
        if edge is not None:
            r = np.zeros(small.shape, np.uint8)
            cv2.polylines(r, [h], True, 1, 1, cv2.LINE_8, 4)
            sharp = .5 * (float(edge[r > 0].mean()) if r.any() else 0.) - .25
        return i / max(o.sum() + small.sum() - i, 1) + sharp - .3 * abs((w + np.pi / 4) % (np.pi / 2) - np.pi / 4)          # stacks are mostly built square to the table
    first = []
    area = np.ptp(kin.unproject(np.c_[x, y].astype(float), TABLE)[:, :2], axis=0).max() * 1.5
    for a, b, k in [only] if only else itertools.product(range(1, 9), range(1, 9), range(1, 5)):
        s = (a * L, b * W, k * D)
        if max(s) > area and not only:
            continue
        c = kin.unproject(np.array([[x.mean(), y.mean()]]), TABLE + s[2] / 2)[0][:2]
        for w in np.deg2rad(np.arange(-90, 90, 15)):
            first.append((score(c, w, s), (a, b, k), s, c, w))
    first.sort(key=lambda v: -v[0])
    best = None
    for v, n, s, c, w in first[:40]:
        p = np.r_[c, w]
        for d in (.008, .004, .002, .001):
            for _ in range(10):
                C = [p + np.array(q) for q in itertools.product((-d, 0, d), (-d, 0, d), (-8 * d, 0, 8 * d))]
                S = [score(q[:2], q[2], s) for q in C]
                i = int(np.argmax(S))
                if S[i] <= v + 1e-6:
                    break
                p, v = C[i], S[i]
        if DEBUG is not None:
            DEBUG.append((round(float(v), 3), n, np.round(p, 3)))
        if best is None or v > best["score"]:
            best = dict(n=n, c=p[:2], yaw=float(p[2]), score=float(v))
    return best


def standing_stack(m, row):
    """How well the same outline would be a row of them standing on edge instead."""
    y, x = np.nonzero(m)
    wide = np.ptp(kin.unproject(np.c_[x, y].astype(float), TABLE + row["tall"])[:, 0])
    k = max(1, round(wide / row["step"]))
    return max(lying(m, (j * row["step"], row["thick"], row["tall"]))[0] for j in {max(1, k - 1), k, k + 1})
