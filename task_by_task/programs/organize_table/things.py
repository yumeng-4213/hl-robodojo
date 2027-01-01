"""Find known things of any shape on the table: foreground, then silhouette + colour fits of the meshes in their rest poses."""
import functools
import json
import os
import threading

import cv2
import numpy as np

from . import kin, scene

TABLE = .765
cv2.setNumThreads(0)      # helper processes are forked: no OpenCV threads


@functools.lru_cache(None)
def background(name):
    """Picture of the scene without the loose things, made from practice pictures (median)."""
    return cv2.imread(os.path.join(scene.HERE, f"bg_{name}.png"))[..., ::-1].astype(np.float32)


def foreground(rgb, ref=None, open_=3):
    """Pixels that are not bare table (shadows count as table): colour mix or brightness differs from the empty picture."""
    ref = scene.ASIDE if ref is None else ref
    a, b = (cv2.GaussianBlur(v.astype(np.float32), (3, 3), 0) + 4 for v in (rgb, ref))
    r = np.log(a / b)
    m = r.mean(2)
    # shadows get darker along one line: less red than green, less green than blue
    d = np.maximum(np.abs(r[..., 0] - r[..., 1] + .40 * m), np.abs(r[..., 1] - r[..., 2] + .26 * np.minimum(m, 0)))
    f = (d > .13 + .05 * np.abs(np.minimum(m, 0))) | (m > .24) | (m < -1.25)
    f = f.astype(np.uint8)
    if open_:
        f = cv2.morphologyEx(f, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_, open_)))
    return f > 0


def tint(rgb, ref, table, rough=60.):
    """The empty picture with the smooth stain of the scene before, which a picture taken early can still carry. table: where the stain may be read off."""
    r = cv2.GaussianBlur(rgb.astype(np.float32), (3, 3), 0) - cv2.GaussianBlur(ref.astype(np.float32), (3, 3), 0)
    s = 0.
    for wide, near in ((14, rough), (8, 18.)):          # first roughly, then only what comes close to that
        q = r - s
        k = (table & (np.ptp(q, axis=2) < near) & (np.abs(q.mean(2)) < .8 * near)).astype(np.float32)
        w = cv2.GaussianBlur(k, (0, 0), wide)
        s = np.dstack([cv2.GaussianBlur(r[..., i] * k, (0, 0), wide) for i in range(3)]) / np.maximum(w, .02)[..., None]
    new = np.clip(ref.astype(np.float32) + s, 0, 255)
    return np.where(((w > .05) & table)[..., None], new, ref).astype(ref.dtype)


@functools.lru_cache(None)
def rests(name):
    """[(R, origin height above the table)] in which the thing lies on a table. A name ending in ~ : it may have tumbled as well."""
    d = json.load(open(os.path.join(scene.HERE, "objs", "rest.json")))[name.rstrip("~")]
    if name.endswith("~"):
        d = d + json.load(open(os.path.join(scene.HERE, "objs", "tumble.json"))).get(name.rstrip("~"), [])
    return [(np.array(r).reshape(3, 3), h) for r, h in d]


def lab(im):
    return cv2.cvtColor(im.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)


@functools.lru_cache(None)
def look_size(name, k):
    R, h = rests(name)[k]
    P = scene.obj(name).p @ R.T
    return np.ptp(P, axis=0), P.mean(0)


def parts(mask, small=45, join=5):
    """Connected pieces of the mask; pieces closer than about `join` pixels count as one."""
    j = cv2.dilate(mask.astype(np.uint8), np.ones((join, join), np.uint8))
    n, l = cv2.connectedComponents(j)
    return [m for m in ((l == i) & mask for i in range(1, n)) if m.sum() >= small]


def hidden(im, ref):
    """Pixels whose paint is so close to the table there that the foreground test would miss them."""
    r = np.log((im.astype(np.float32) + 4) / (ref + 4))
    m = r.mean(2)
    d = np.maximum(np.abs(r[..., 0] - r[..., 1] + .40 * m), np.abs(r[..., 1] - r[..., 2] + .26 * np.minimum(m, 0)))
    return (d < .24) & (m < .32) & (m > -1.1)


def score(m, L, ob, R, t, up=1, wc=.5, soft=None, fast=False, ref=None, see=None):
    """How well the drawn thing explains the piece m of the foreground: outline overlap and paint. L: picture in Lab."""
    w = scene.splat(ob, R, t) if fast else scene.draw(ob, R, t, up, pad=1)
    if w is None:
        return 0.
    r, c, s, im = w
    if up > 1:
        s, im = s[::up, ::up], im[::up, ::up]
    if s.sum() < 8:
        return 0.
    M = m[r, c]
    d = np.abs(L[r, c] - lab(im))
    sim = 1 - np.clip(d[..., 0] * .5 + (d[..., 1] + d[..., 2]) * .8, 0, 60) / 60
    S = s if ref is None else s & (M | ~hidden(im, ref[r, c]))
    if S.sum() < .25 * s.sum():
        S = s
    if see is not None:            # parts hidden by something else do not count
        S = S & see[r, c]
        if S.sum() < .3 * s.sum():
            return 0.
    inter = (M & S).sum()
    if soft is not None:           # the piece may hold several things: only ask that the outline is filled
        o = inter / S.sum() * min(1., inter / soft)
    else:
        o = inter / (m.sum() + S.sum() - inter)
    return float((1 - wc) * o + wc * sim[s if see is None else S].mean() - max(0, .65 - o))


def fit(m, L, name, k=0, turns=24, keep=2, soft=None, centre=None, wc=.5, ref=None, see=None):
    """Best pose of one known thing for the piece m. Returns (score, x, y, yaw)."""
    ob, (R0, h) = scene.obj(name), rests(name)[k]
    v, u = np.nonzero(m)
    size, mid = look_size(name, k)
    z = TABLE + size[2] / 2
    c = kin.unproject(np.array([u.mean(), v.mean()]) if centre is None else centre, z)[:2]
    f = lambda x, y, w: score(m, L, ob, scene.yawR(w) @ R0, np.array([x, y, TABLE + h]), soft=soft, wc=wc, fast=True, ref=ref, see=see)
    S = []
    for w in np.arange(turns) * 2 * np.pi / turns:
        x, y = c - (scene.yawR(w) @ mid)[:2]
        S.append((f(x, y, w), x, y, w))
    S.sort(key=lambda q: -q[0])
    best = max((scene.refine(f, *q[1:], step=.008, dw=np.deg2rad(8), end=.0012) for q in S[:keep]), key=lambda q: q[0])
    q = score(m, L, ob, scene.yawR(best[3]) @ R0, np.array([*best[1:3], TABLE + h]), soft=soft, wc=wc, ref=ref, see=see)
    return (q, *best[1:])


def rough(m, name, k):
    """Quick size test: could the piece m be this thing?"""
    v, u = np.nonzero(m)
    size, _ = look_size(name, k)
    p = kin.unproject(np.array([u.mean(), v.mean()]), TABLE)[:2]
    e = np.linalg.norm(kin.project(np.array([[p[0] - .05, p[1], TABLE], [p[0] + .05, p[1], TABLE]])) @ [[1], [0]], axis=0)
    a = kin.project(np.array([[p[0] - .05, p[1], TABLE], [p[0] + .05, p[1], TABLE]]))
    px = np.linalg.norm(a[1] - a[0]) / .1
    q = np.c_[u, v] - [u.mean(), v.mean()]
    ext = 2 * np.sqrt(np.linalg.eigvalsh(q.T @ q / len(q))[1] * 3) / px       # length of a filled bar with this spread
    big = np.hypot(size[0], size[1])
    return .35 * big < ext < 1.7 * big + .02


def _best(a):
    m, L, names, soft, centre, wc, ref, see = a
    cv2.setNumThreads(1)
    C = [(*fit(m, L, n, k, 12, 1, soft, centre, wc, ref, see), n, k) for n in names for k in range(len(rests(n))) if soft or rough(m, n, k)]
    C.sort(key=lambda q: -q[0])
    return sorted([(*fit(m, L, n, k, 36, 3, soft, centre, wc, ref, see), n, k) for *_, n, k in C[:4]] + C[4:], key=lambda q: -q[0])


def _pair(a):
    """Do two things explain the piece better than one? Returns (score, [first, second]) or None. Same input as _best."""
    m, L, names, wc, ref, see = a
    cv2.setNumThreads(1)
    v, u = np.nonzero(m)
    P = np.c_[u, v].astype(float)
    q = P - P.mean(0)
    e = q @ np.linalg.eigh(q.T @ q)[1][:, 1]

    def drawn(b):
        R0, h = rests(b[4])[b[5]]
        r, c, s, im = scene.draw(scene.obj(b[4]), scene.yawR(b[3]) @ R0, np.array([b[1], b[2], TABLE + h]), pad=1)
        g = np.zeros(m.shape, bool)
        g[r, c] = s
        d = np.abs(L[r, c] - lab(im))
        return g, float((1 - np.clip(d[..., 0] * .5 + (d[..., 1] + d[..., 2]) * .8, 0, 60) / 60)[s].mean())
    best = None
    for c in (P[e < np.quantile(e, .4)].mean(0), P[e > np.quantile(e, .6)].mean(0)):
        A = _best((m, L, names, max(60, .3 * m.sum()), c, wc, ref, see))
        for b1 in A[:2]:
            g1, s1 = drawn(b1)
            rest = m & ~(cv2.dilate(g1.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
            if rest.sum() < 45:
                continue
            B = _best((rest, L, names, None, None, wc, ref, see))
            if not B:
                continue
            g2, s2 = drawn(B[0])
            both = g1 | g2
            o = (m & both).sum() / (m | both).sum() - (g1 & g2).sum() / min(g1.sum(), g2.sum())
            t = (1 - wc) * o + wc * (s1 * g1.sum() + s2 * g2.sum()) / (g1.sum() + g2.sum()) - max(0, .65 - o)
            if best is None or t > best[0]:
                best = float(t), [b1, B[0]]
    return best


def _judge(a):
    """Near ties: compare the poses again by the outline's edge and the bare table around it. Returns the list in the new order."""
    C, L, F, ref = a
    cv2.setNumThreads(1)
    out = []
    for q in C[:5]:
        s = _seek((F, L, q[4], q[5], (q[1],), (q[2],), (q[3] - .1, q[3], q[3] + .1), ref, None))
        out.append((q[0] + .6 * s[0], q))
    return [q for _, q in sorted(out, key=lambda v: -v[0])]


_pool = None


def _child(parent):
    """A helper process leaves when the program that started it is gone."""
    import threading
    import time

    def watch():
        while os.getppid() == parent:
            time.sleep(2)
        os._exit(0)
    cv2.setNumThreads(0)
    os.nice(10)          # planning must not slow the simulators down
    threading.Thread(target=watch, daemon=True).start()


SLOTS = "/hl_local/hlA/slots"          # a folder with a file "n": how many helper processes of all runs on this machine may work at the same time


def _run(a):
    """One job, as soon as one of the machine's slots is free."""
    f, j = a
    try:
        n = int(open(os.path.join(SLOTS, "n")).read())
    except (OSError, ValueError):
        return f(j)
    import fcntl
    import random
    import time
    I = list(range(n))
    while True:
        random.shuffle(I)
        for i in I:
            h = os.open(os.path.join(SLOTS, str(i)), os.O_CREAT | os.O_RDWR)
            try:
                fcntl.flock(h, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                os.close(h)
                continue
            try:
                return f(j)
            finally:
                os.close(h)
        time.sleep(.05 + .1 * random.random())


def _timed(a):
    import time
    t = [0.]

    def go(j):
        s = time.process_time()
        r = a[0](j)
        t[0] = time.process_time() - s
        return r
    return _run((go, a[1])), t[0]


_spent = threading.local()          # computing done by helpers for this thread


def clock():
    """Seconds of computing so far for this thread, as if ten helpers were free: search limits do not depend on how busy the machine is."""
    import time
    return time.thread_time() + getattr(_spent, "s", 0.)


def spread(f, jobs):
    """map over a few processes"""
    global _pool
    if len(jobs) < 2 or os.environ.get("HL_SERIAL"):
        return [f(j) for j in jobs]
    if _pool is None:
        import multiprocessing
        _pool = multiprocessing.get_context("fork").Pool(int(os.environ.get("HL_PROCS", 10)), _child, (os.getpid(),))
    R = _pool.map(_timed, [(f, j) for j in jobs], chunksize=1)
    _spent.s = getattr(_spent, "s", 0.) + max(sum(t for _, t in R) / 10, max(t for _, t in R))
    return [r for r, _ in R]


def find(rgb, names, ref, region, group=lambda n: n, small=45, good=.5, wc=.4, big=20000, see=None):
    """All known things in the picture. names: what may be there. Returns a list of dicts
    (name, k, R, t, x, y, yaw, score, other: best score of a different group)."""
    G = foreground(rgb, ref).astype(np.uint8)
    F = (G > 0) & region
    if see is not None:
        F &= see
    L = lab(cv2.GaussianBlur(rgb, (3, 3), 0))
    out = []

    def add(C, m):
        s, x, y, w, n, k = C[0]
        R0, h = rests(n)[k]
        o = [q[0] for q in C if group(q[4]) != group(n)]
        out.append(dict(name=n, k=k, R=scene.yawR(w) @ R0, t=np.array([x, y, TABLE + h]), x=x, y=y, yaw=w, score=s, other=max(o, default=0.), px=int(m.sum())))
        g = scene.draw(scene.obj(n), out[-1]["R"], out[-1]["t"], flat=True)
        q = np.zeros(F.shape, np.uint8)
        q[g[0], g[1]] = g[2]
        return m & ~(cv2.dilate(q, np.ones((5, 5), np.uint8)) > 0)

    def singles(P):
        """Take the pieces that are one thing; returns the others."""
        left = []
        D = spread(_best, [(m, L, names, None, None, wc, ref, see) for m in P])
        I = [i for i, C in enumerate(D) if C and C[0][0] > good and any(q[0] > C[0][0] - .13 and group(q[4]) != group(C[0][4]) for q in C[1:])]
        for i, C in zip(I, spread(_judge, [(D[i], L, G, ref) for i in I])):
            if group(C[0][4]) != group(D[i][0][4]):          # the first one says how sure we are
                D[i] = [(D[i][0][0], *C[0][1:]), *[q for q in D[i] if q[4:6] != C[0][4:6]]]
        I = [i for i, C in enumerate(D) if C and good < C[0][0] < .70 and P[i].sum() > 250]          # two things side by side may look like one
        two = dict(zip(I, spread(_pair, [(P[i], L, names, wc, ref, see) for i in I])))
        for i, (m, C) in enumerate(zip(P, D)):
            t = two.get(i)
            if t and t[0] > C[0][0] + .05:
                for b in t[1]:
                    add([b, *[q for q in C if group(q[4]) != group(b[4])]], m)
                continue
            if C and C[0][0] > good:
                add(C, m)
            else:
                left.append(m)
        return left

    left = singles([m for m in parts(F, small) if m.sum() < big])
    if left:                                # pieces of one thing may lie apart in the mask
        u = np.any(left, axis=0)
        P = parts(u, small, 21)
        if len(P) < len(left):
            left = singles(P)
    weak = []
    for m in left:
        rest, tries, n0 = m.copy(), 0, len(out)           # probably more than one thing: take them away one by one
        while rest.sum() > small and tries < 4:
            tries += 1
            v, u = np.nonzero(rest)
            P = np.c_[u, v].astype(float)
            cs = [P.mean(0)]
            q = P - P.mean(0)
            ax = np.linalg.eigh(q.T @ q)[1][:, 1]
            e = q @ ax
            cs += [P[e < np.quantile(e, .4)].mean(0), P[e > np.quantile(e, .6)].mean(0)]
            D = spread(_best, [(rest, L, names, max(60, .3 * rest.sum()), c, wc, ref, see) for c in cs])
            D = [d for d in D if d]
            if not D:
                break
            C = max(D, key=lambda d: d[0][0])
            if C[0][0] < .5:
                break
            if NEAR and any(q[0] > C[0][0] - .05 and group(q[4]) != group(C[0][4]) for q in C[1:]):          # a near tie here too: look at outline and edges
                J = _judge((C, L, G, ref))[0]
                if group(J[4]) != group(C[0][4]):
                    C = [(C[0][0], *J[1:]), *[q for q in C if q[4:6] != J[4:6]]]
            rest = add(C, rest)
        if len(out) == n0:
            weak.append(m)
    if weak:                                # hard to see against the wood: accept a poorer fit if nothing else comes close
        P = parts(np.any(weak, axis=0), small, 21)
        for m, C in zip(P, spread(_best, [(m, L, names, None, None, wc, ref, see) for m in P])):
            if C and C[0][0] > .27 and C[0][0] > max([q[0] for q in C if group(q[4]) != group(C[0][4])], default=0.) + .06:
                add(C, m)
    return out


EDGE, CLEAR, LAST = .5, .4, []
NEAR = not os.environ.get("HL_NONEAR")          # (for comparisons only)


HALF = os.environ.get("HL_NOHALF") is None


def _seek(a):
    """Best place of one known thing: outline filled by foreground (F: 0 bare table, 1 something, 2 not judged) and the right paint."""
    F, L, name, k, xs, ys, yaws, ref, H = a
    if EDGE:
        GX, GY = cv2.Sobel(L, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(L, cv2.CV_32F, 0, 1) / 8
    ob, (R0, h) = scene.obj(name), rests(name)[k]
    round_ = max(yaws) - min(yaws) > (5. if HALF else 99.)          # any direction at all
    lo, hi = (-99., 99.) if round_ else (min(yaws) - .07, max(yaws) + .07)

    def f(x, y, w, ring=False):
        if not lo < w < hi:
            return 0.
        r = scene.splat(ob, scene.yawR(w) @ R0, np.array([x, y, TABLE + h]), pad=4 if ring else 1)
        if r is None or r[2].sum() < 12:
            return 0.
        rr, c, s, im = r
        G = F[rr, c]
        M, a = (G == 1) | ((G == 3) & (im.max(2) < 70)), s
        s = s & (G != 2) & (M | ~hidden(im, ref[rr, c]))
        n = s.sum()
        if n < .45 * a.sum():
            return 0.
        d = np.abs(L[rr, c] - lab(im))
        e = L[rr, c][..., 0] - lab(im)[..., 0]
        o = np.median(e[s])                                       # the paint in the mesh files is often darker or lighter all over
        sim = 1 - np.clip(np.abs(e - o) * .5 + (.12 if o > 0 else .18) * abs(o) + (d[..., 1] + d[..., 2]) * .7, 0, 60) / 60
        fill, bad = (M & s).sum() / n, 0.
        if ring:
            q = cv2.dilate(s.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            q &= ~a
            A = a.astype(np.float32)
            w0 = cv2.boxFilter(A, -1, (9, 9), normalize=False)
            C = cv2.boxFilter(L[rr, c] * A[..., None], -1, (9, 9), normalize=False) / np.maximum(w0, 1)[..., None]
            u = np.abs(L[rr, c] - C)
            same = (u[..., 0] < 30) & (u[..., 1] + u[..., 2] < 22) & ((G == 1) | (G == 3))
            bad = (same & q).sum() / max(1, q.sum())        # it must end there: what is around it looks different
            bad -= CLEAR * 2 * (q & ((G == 0) | (G == 3))).sum() / max(1, (q & (G != 2)).sum())       # bare table around it
            if EDGE:
                nx, ny = cv2.Sobel(A, cv2.CV_32F, 1, 0), cv2.Sobel(A, cv2.CV_32F, 0, 1)
                m = np.hypot(nx, ny)
                e = np.abs(GX[rr, c] * nx[..., None] + GY[rr, c] * ny[..., None]).max(2)          # brightness or colour steps across the outline
                e = np.minimum(1., e / (m + 1e-6) / 6.) * m
                z = G != 2
                bad -= EDGE * 2 * e[z].sum() / max(1e-6, m[z].sum())
        if ring:
            LAST[:] = [round(float(q), 2) for q in (bad, fill, sim[s].mean(), n / a.sum(), 0 if H is None else H[rr, c][s].mean(), o)]
        return float(-.5 * bad + .8 * fill + .6 * sim[s].mean() - max(0, .7 - fill) - (.7 if ys is not None else 1.6) * (1 - n / a.sum()) + (0. if H is None else .3 * min(1., H[rr, c][s].mean() / .3)))
    C = [(x, y) for x in xs for y in ys] if ys is not None else xs
    S = sorted((max((f(x, y, w), x, y, w) for w in yaws) for x, y in C), key=lambda q: -q[0])      # one start per place
    g = lambda x, y, w: f(x, y, w, True)
    b = max((scene.refine(g, *q[1:], step=.010, dw=.12, end=.002) for q in S[:12 if ys is not None else 4]), key=lambda q: q[0])
    C = [b[1:]] + ([(b[1], b[2], w) for w in np.linspace(min(yaws), max(yaws), 9)] if len(yaws) > 1 else [])
    C = sorted(C, key=lambda q: -g(*q))[:3]
    if round_ and HALF:          # the same turned by half: often much alike
        p = scene.yawR(b[3]) @ R0 @ ob.p.mean(0)
        C.append((b[1] + 2 * p[0], b[2] + 2 * p[1], b[3] + np.pi))
    return (*max((scene.refine(g, *q, step=.004, dw=.08, end=.0005) for q in C), key=lambda q: q[0]), name, k)


HUES = dict(red=((0, 9), (170, 180)), orange=((7, 19),), yellow=((20, 35),), golden=((14, 33),), green=((36, 88),), mint=((55, 95),), teal=((78, 102),), blue=((95, 130),), lavender=((118, 160),), purple=((120, 160),), pink=((150, 180), (0, 6)))


def tinted(rgb, words):
    """Pixels of the colour named in the words (None if no clear colour is named)."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    w = words.lower().replace("-", " ").split()
    for k in ("mint", "teal", "lavender", "orange", "yellow", "golden", "green", "blue", "red", "pink", "purple"):
        if k in w:
            m = np.any([(h >= a) & (h <= b) for a, b in HUES[k]], axis=0)
            return m & (s > (30 if k in ("mint", "lavender", "pink") else 80)) & (v > 50)
    if "white" in w or "cream" in w or "creamy" in w:
        return (s < 75) & (v > 130)
    if "black" in w and not {"gray", "handled", "handle", "white"} & set(w):
        return v < 75
    return None


def seek(rgb, name, ref, xs=(-.42, .42), ys=(-.22, .07), yaws=(-.3, 0., .3), step=None, words=""):
    """Look for one thing known to be there. Returns a dict like find() and the foreground."""
    F = foreground(rgb, ref).astype(np.uint8)
    m = np.log((cv2.GaussianBlur(rgb.astype(np.float32), (3, 3), 0) + 4) / (ref.astype(np.float32) + 4)).mean(2)
    F[(F == 0) & (m < -.55)] = 3          # dark: a shadow or something black
    F[~scene.area(-.56, .56, -.36, .17)] = 2
    F[:62] = 2
    L = lab(cv2.GaussianBlur(rgb, (3, 3), 0))
    H = tinted(rgb, words)
    if step is None:
        e = np.sort(look_size(name, 0)[0][:2])
        step = float(np.clip(.4 * (e[0] * e[1]) ** .5, .010, .022))
    X = np.linspace(*xs, int(np.ptp(xs) / step) + 1)
    Y = np.linspace(*ys, int(np.ptp(ys) / step) + 1)
    D = spread(_seek, [(F, L, name, k, x, Y, yaws if k == 0 else tuple(np.arange(-3.2, 3.2, .4)), ref, H) for k in range(len(rests(name))) for x in np.array_split(X, 10)])
    D.sort(key=lambda q: -q[0])
    s, x, y, w, n, k = D[0]
    R0, h = rests(n)[k]
    return dict(name=n, k=k, R=scene.yawR(w) @ R0, t=np.array([x, y, TABLE + h]), x=x, y=y, yaw=w, score=s, other=max((q[0] for q in D if np.hypot(q[1] - x, q[2] - y) > .03), default=0.)), F


def spots(rgb, names, ref, region, blind=None, dark=-.55, yaws=tuple(np.arange(0, 6.2, .57)), step=.018, at=None):
    """Where could each of the names be? Tries every name at every place covered by something. blind: pixels not to be judged.
    Returns [(score, x, y, yaw, name, k)], several places for each name, best first."""
    F = foreground(rgb, ref).astype(np.uint8)
    m = np.log((cv2.GaussianBlur(rgb.astype(np.float32), (3, 3), 0) + 4) / (ref.astype(np.float32) + 4)).mean(2)
    F[(F == 0) & (m < dark)] = 3
    if blind is not None:
        F[blind] = 2
    L = lab(cv2.GaussianBlur(rgb, (3, 3), 0))
    G = np.array([(x, y) for x in np.arange(-.5, .5, step) for y in np.arange(-.34, .36, step)])
    u, v = np.round(kin.project(np.c_[G, np.full(len(G), TABLE + .015)])).astype(int).T
    ok = (u >= 0) & (u < 640) & (v >= 0) & (v < 480)
    G, u, v = G[ok], u[ok], v[ok]
    some = cv2.boxFilter((F == 1).astype(np.float32), -1, (9, 9))
    G = G[region[v, u] & (some[v, u] > .25)]
    if at is not None:          # look at these places only, covered or not
        G = at
    if len(G) == 0:
        return [], F
    # groups of neighbouring places
    key = np.round(G / .055).astype(int)
    C = {}
    for g, k in zip(G, map(tuple, key)):
        C.setdefault(k, []).append((float(g[0]), float(g[1])))
    D = spread(_seek, [(F, L, n, k, c, None, yaws, ref, None) for n in names for k in range(len(rests(n))) for c in C.values()])
    return sorted(D, key=lambda q: -q[0]), F


def one_each(D, kinds, group, apart=.03, share=.3, differ=None):
    """One place for each kind, all places different, best total. Returns {kind: (score, x, y, yaw, name, k)}."""
    best = {}
    P = {k: [] for k in kinds}
    M = {}

    C = {}

    def far(p, q):
        for v in (p, q):
            if v not in C:
                R0, h = rests(v[4])[v[5]]
                C[v] = scene.yawR(v[3])[:2, :2] @ (scene.obj(v[4]).p @ R0.T).mean(0)[:2] + v[1:3]
        return np.hypot(*(C[p] - C[q]))

    for q in D:
        k = group(q[4])
        q = tuple(q)
        if k in P and len(P[k]) < 10 and all(far(q, p) > .025 for p in P[k]):          # by their middles: the same turned by half is no other place
            P[k].append(q)

    def mask(q):
        if q not in M:
            R0, h = rests(q[4])[q[5]]
            r = scene.draw(scene.obj(q[4]), scene.yawR(q[3]) @ R0, np.array([q[1], q[2], TABLE + h]), flat=True, pad=1)
            m = np.zeros((480, 640), bool)
            m[r[0], r[1]] = r[2]
            M[q] = m[::2, ::2]
        return M[q]

    def clash(p, q):
        if differ is not None and differ(p, q):
            return True
        if far(p, q) <= apart:
            return True
        if far(p, q) > .16:
            return False
        a, b = mask(p), mask(q)
        return (a & b).sum() > share * min(a.sum(), b.sum())

    def go(i, taken, tot):
        if i == len(kinds):
            if tot > best.get("tot", -9):
                best.update(tot=tot, take=list(taken))
            return
        for q in P[kinds[i]]:
            if not any(clash(p, q) for p in taken if p):
                go(i + 1, taken + [q], tot + q[0])
        go(i + 1, taken + [None], tot)
    go(0, [], 0.)
    return {k: q for k, q in zip(kinds, best["take"]) if q}


def known(rgb, names, kinds, ref, region, group, blind=None, least=1.5):
    """At most one thing of each kind: everything tried everywhere, best total. Same dicts as find()."""
    D, _ = spots(rgb, names, ref, region, blind)
    out, E = [], []
    A = np.array([(d[0], d[1], d[2]) for d in D]).reshape(-1, 3)
    B = np.array([kinds.index(group(d[4])) if group(d[4]) in kinds else -1 for d in D])
    for d, b in zip(D, B):          # where something else fits better this is not what lies there
        k = (B != b) & (np.hypot(A[:, 1] - d[1], A[:, 2] - d[2]) < .04)
        s = d[0] - 2 * max(0., (A[k, 0].max() if k.any() else 0.) - d[0])
        if s > least:
            E.append((s, *d[1:]))
    E.sort(key=lambda d: -d[0])
    for s, x, y, w, n, k in one_each(E, kinds, group).values():
        R0, h = rests(n)[k]
        o = max([d[0] for d in D if group(d[4]) != group(n) and np.hypot(d[1] - x, d[2] - y) < .04], default=0.)
        out.append(dict(name=n, k=k, R=scene.yawR(w) @ R0, t=np.array([x, y, TABLE + h]), x=x, y=y, yaw=w, score=s, other=o))
    return out
