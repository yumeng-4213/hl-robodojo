"""Numbers and signs lying about as things: read them by their shape, do the sum, put them where they belong."""
import itertools

import cv2
import numpy as np

from . import eyes, kin, reader, whole

TABLE, MM, HALF = .765, .001, .048
_T = {}
ALSO = {}               # what else the last figure could be


def _strokes(kind):
    m = np.zeros((90, 90), np.uint8)
    if kind in "+x":
        cv2.rectangle(m, (10, 36), (80, 54), 255, -1)
        cv2.rectangle(m, (36, 10), (54, 80), 255, -1)
    if kind == "x":
        m = cv2.warpAffine(m, cv2.getRotationMatrix2D((45, 45), 45, 1), (90, 90))
    if kind in "-/":
        cv2.rectangle(m, (8, 39), (82, 51), 255, -1)
    if kind == "/":
        cv2.circle(m, (45, 18), 8, 255, -1)
        cv2.circle(m, (45, 72), 8, 255, -1)
    if kind == "=":
        cv2.rectangle(m, (12, 24), (78, 38), 255, -1)
        cv2.rectangle(m, (12, 52), (78, 66), 255, -1)
    return m > 127


def patch(rgb, xy, half=HALF, z=.008):
    """The table around a place as seen from straight above, 1 mm per pixel, far side up."""
    n = int(round(2 * half / MM))
    x, y = np.meshgrid(xy[0] - half + (np.arange(n) + .5) * MM, xy[1] + half - (np.arange(n) + .5) * MM)
    u = kin.project(np.stack([x, y, np.full_like(x, TABLE + z)], -1).reshape(-1, 3)).reshape(n, n, 2).astype(np.float32)
    return cv2.remap(rgb, u[..., 0], u[..., 1], cv2.INTER_CUBIC)


def _fit(g):
    """A picture of ink (0..1) brought to 28 x 28, its true width kept, and its width : height."""
    y, x = np.nonzero(g > .5)
    c = g[y.min():y.max() + 1, x.min():x.max() + 1].astype(np.float32)
    H = reader.H
    asp = c.shape[1] / c.shape[0]
    o = np.zeros((H + 6, H + 6), np.float32)
    w, h = (int(np.clip(round(H * asp), 3, H)), H) if asp <= 1 else (H, int(np.clip(round(H / asp), 3, H)))
    a, b = (H + 6 - w) // 2, (H + 6 - h) // 2
    o[b:b + h, a:a + w] = cv2.resize(c, (w, h), interpolation=cv2.INTER_AREA)
    o = cv2.GaussianBlur(o, (5, 5), 0)
    o -= .9 * cv2.GaussianBlur(o, (0, 0), 4)                  # where the holes and gaps are says more than where the bulk is
    return (o - o.mean()) / (o.std() + 1e-6), asp


def _templates():
    from . import digits
    _T["d"] = [(k, *_fit(m)) for k, m in digits.drawn()]
    _T["s"] = [(k, *_fit(_strokes(k).astype(np.float32))) for k in "+-x/="]


def _shape(m, kinds, most=60):
    """(sign, score, angle) of a figure of ink (0..1): which sign, turned by how much, looks like it."""
    if not _T:
        _templates()
    names = [t[0] for t in _T[kinds]]
    t, a = np.array([t[1] for t in _T[kinds]]), np.array([t[2] for t in _T[kinds]])
    m = np.float32(m)
    y, x = np.nonzero(m > .5)
    if len(x) < 20:
        return None, 0., 0.
    c, best = ((x.min() + x.max()) / 2, (y.min() + y.max()) / 2), (None, 0., 0.)
    n = m.shape[0]
    for w in np.arange(-most, most + 1, 5):
        M = cv2.getRotationMatrix2D(c, float(w), 1)
        M[:, 2] += n / 2 - np.array(c)
        r = cv2.warpAffine(m, M, (n, n), flags=cv2.INTER_LINEAR)
        if (r > .5).sum() < 20:
            continue
        g, asp = _fit(r)
        s = (t * g).mean((1, 2)) - .25 * np.abs(np.log(a / asp)) - .08 * abs(w) / 60
        j = int(s.argmax())
        for k, v in zip(names, s):
            ALSO[k] = max(ALSO.get(k, 0.), float(v))
        if s[j] > best[1]:
            best = names[j], float(s[j]), float(w)
    return best


def _dot(m):
    y, x = np.nonzero(m)
    p = np.int32(np.c_[x, y])
    (_, (a, b), _) = cv2.minAreaRect(p)
    return max(a, b) < 1.6 * min(a, b) and len(x) > .82 * (cv2.contourArea(cv2.convexHull(p)) + 1)


def _lab(p):
    return cv2.cvtColor(np.float32(p) / 255, cv2.COLOR_RGB2LAB) * np.float32([.7, 1, 1])


def _rim(rgb, xy, W):
    """Colour and evenness of the rim of a round pad of width W at a place, and the colour just outside it."""
    f = _lab(patch(rgb, xy, .75 * W))
    Y, X = np.indices(f.shape[:2])
    r = np.hypot(X - f.shape[1] / 2, Y - f.shape[0] / 2) * MM / W
    a, b = f[(r > .38) & (r < .45)], f[(r > .58) & (r < .68)]
    c = np.median(a, 0)
    return c, float(np.median(np.linalg.norm(a - c, axis=1))), np.median(b, 0)


def sign_at(rgb, xy, ground=None, half=HALF, need=.70, ink=None):
    """What sign lies at a place: (sign or None, score, angle, middle). ground: colour (LAB) of what it lies on."""
    ALSO.clear()
    p = patch(rgb, xy, half)
    f, n = _lab(p), p.shape[0]
    if ground is None:
        rim = np.concatenate([f[:4].reshape(-1, 3), f[-4:].reshape(-1, 3), f[:, :4].reshape(-1, 3), f[:, -4:].reshape(-1, 3)])
        ground = np.median(rim, 0)
    d = np.linalg.norm(f - ground, axis=2)
    Y, X = np.indices((n, n))
    mid = np.hypot(X - n / 2, Y - n / 2) < .75 * n / 2
    best = (None, 0., 0., np.asarray(xy, float))
    if ink is not None:                                        # the colour it is written in is known
        d = np.where(np.linalg.norm(f - ink, axis=2) < 30, d, 0)
    m = cv2.morphologyEx(((d > 24) & mid).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    k, lab, st, cen = cv2.connectedComponentsWithStats(m)
    if k < 2:
        return best
    i = 1 + int(np.argmax(st[1:, 4]))
    if st[i, 4] < 120:
        return best
    q = lab == i
    c = np.median(f[cv2.erode(q.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0], 0) if st[i, 4] > 200 else np.median(f[q], 0)
    sign_at.colour = c
    ink = np.clip(((f - ground) @ (c - ground)) / max(float((c - ground) @ (c - ground)), 1e-3), 0, 1)              # how much of its own colour each pixel has: holes and shadows go
    ink = ink * (cv2.dilate(q.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) * (np.linalg.norm(f - c, axis=2) < np.maximum(1.1 * d, 14))
    place = lambda z: np.asarray(xy, float) + [(z[0] - n / 2) * MM, (n / 2 - z[1]) * MM]
    s, v, w = _shape(ink, "d")
    if v > best[1]:
        y, x = np.nonzero(ink > .5)
        best = s, v, w, place(((x.min() + x.max()) / 2, (y.min() + y.max()) / 2))
    edge = np.concatenate([d[:4].ravel(), d[-4:].ravel(), d[:, :4].ravel(), d[:, -4:].ravel()])
    m = np.maximum(m, cv2.morphologyEx(((d > np.clip(2 * np.percentile(edge, 80), 11, 24)) & mid).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))
    h = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))   # a plate with a sign on it: all pieces of it together, also where it is hardly darker than the table
    _, l2 = cv2.connectedComponents(h)
    h = (l2 == np.bincount(l2[q]).argmax()).astype(np.uint8)
    q = (m > 0) & (h > 0)
    c2, _ = cv2.findContours(h, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    full = np.zeros_like(h)
    cv2.drawContours(full, [max(c2, key=cv2.contourArea)], -1, 1, -1)
    (_, r) = cv2.minEnclosingCircle(max(c2, key=cv2.contourArea))
    if full.sum() > .7 * np.pi * r * r and r > 12 and q.sum() > .45 * full.sum():                       # (a ring is no plate)
        inner = cv2.erode(full, np.ones((7, 7), np.uint8)) > 0
        L = f[..., 0]
        base = np.median(L[inner])
        for on in (L > base + 22, L < base - 22):
            on = cv2.morphologyEx((on & inner).astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0
            if on.sum() < .03 * inner.sum() or on.sum() > .6 * inner.sum() or _dot(on):         # nothing there, or just the hole of a ring
                continue
            for kinds in "sd":
                s, v, w = _shape(on, kinds, 40)
                if v > best[1] - .15:                       # a round plate also looks like a nought
                    y, x = np.nonzero(full)
                    best = s, v + .15, w, place(((x.min() + x.max()) / 2, (y.min() + y.max()) / 2))
    return best if best[1] > need else (None, best[1], 0., best[3])


def value(T):
    """Is this row of signs a true equation?"""
    try:
        i = T.index("=")
        a, b = T[:i], T[i + 1:]
        if not a or not b or "=" in b:
            return False
        def one(E):
            N, O, cur = [], [], ""
            for t in E:
                if t.isdigit():
                    cur += t
                else:
                    if not cur:
                        return None
                    N.append(float(cur)), O.append(t)
                    cur = ""
            if not cur:
                return None
            N.append(float(cur))
            for ops in ("x/", "+-"):
                k = 0
                while k < len(O):
                    if O[k] in ops:
                        p, q = N[k], N[k + 1]
                        if O[k] == "/" and q == 0:
                            return None
                        N[k:k + 2] = [p * q if O[k] == "x" else p / q if O[k] == "/" else p + q if O[k] == "+" else p - q]
                        O.pop(k)
                    else:
                        k += 1
            return N[0]
        x, y = one(a), one(b)
        return x is not None and y is not None and abs(x - y) < 1e-9
    except ValueError:
        return False


def missing(T, have):
    """Which of the signs at hand make the row true, for every empty place (None)."""
    gaps = [i for i, t in enumerate(T) if t is None]
    for pick in itertools.permutations(range(len(have)), len(gaps)):
        R = list(T)
        for g, k in zip(gaps, pick):
            R[g] = have[k]
        if value(R):
            return dict(zip(gaps, pick))
    return None


class Sums:
    def slots(self, T, shift=0):
        """The places of a row of like pads: the longest outline that is a whole number of its own widths long."""
        out = []
        for t in self.loose(T):
            l, w = t.axes[:2]
            n = int(round(l / max(w, .02)))
            if l < .06 or l > .9 or w < .03 or w > .25:
                continue
            y, x = np.nonzero(t.mask)
            P = kin.unproject(np.c_[x, y].astype(float), TABLE + .003)[:, :2]
            c, (bl, bw), _ = cv2.minAreaRect(np.float32(P * 1000))
            u = np.linalg.eigh(np.cov((P - P.mean(0)).T))[1][:, 1]
            u = u if u[0] > 0 else -u
            e, v = (P - P.mean(0)) @ u, (P - P.mean(0)) @ np.array([-u[1], u[0]])                       # a tail of the outline (a shadow, a speck) is thinner than a pad
            k = np.floor(e / .004).astype(int)
            thick = {i: np.ptp(v[k == i]) for i in np.unique(k)}
            W = float(np.percentile(list(thick.values()), 85))
            if shift:                                                # the same row with one pad more or less in it
                full = [i for i, q in thick.items() if q > .4 * W]
                span = (max(full) + 1 - min(full)) * .004
                W = span / max(round(span / W + .08) + shift - .08, .5)
            if not .03 < W < .13:
                continue
            full = [i for i, q in thick.items() if q > .4 * W]
            if not any(thick[i] < 1.15 * W for i in full):
                continue
            a, b = min(full) * .004, (max(full) + 1) * .004
            mid = float(np.median([(v[k == i].min() + v[k == i].max()) / 2 for i in full if thick[i] < 1.15 * W]))
            c = P.mean(0) + u * (a + b) / 2 + np.array([-u[1], u[0]]) * mid
            L = b - a + .08 * W                                      # (the round ends are cut short by that much)
            n = int(round(L / W))
            if n < 2 or n > 9:
                continue
            Q = [c + u * (L - W) * (k / (n - 1) - .5) for k in range(n)]
            out.append((n, t, Q, W, np.c_[x, y][np.abs(v - mid) > W / 2 + .006]))
        if not out:
            return None
        best = max(out, key=lambda o: o[0])
        m = np.zeros(best[1].mask.shape, np.uint8)                       # a loose piece that touches the row counts for itself
        m[best[4][:, 1], best[4][:, 0]] = 1
        q, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        self.touching = [eyes.thing_of(lab == i, self.see, eyes.looks(self.first, np.ones(3) * .6)) for i in range(1, q) if st[i, 4] > 60]
        n, t, Q, W = best[:4]
        if shift == 0 and shift is not False:
            c = self.comb(Q, W)
            if c:                                                # the line may be askew: straight through the pads' middles, and once more
                n_ = np.array([-(c[0][-1] - c[0][0])[1], (c[0][-1] - c[0][0])[0]])
                n_ = n_ / np.linalg.norm(n_)
                off = []
                for q in c[0]:
                    R = [(_rim(self.first, q + n_ * v, c[1]), v) for v in np.arange(-.014, .0141, .002)]
                    off.append(max(R, key=lambda r: np.linalg.norm(r[0][0] - r[0][2]) - 2 * r[0][1] - np.linalg.norm(r[0][0] - c[2]) - 100 * abs(r[1]))[1])
                a = np.polyfit(np.arange(len(off)), off, 1)
                L = [q + n_ * v for q, v in zip(c[0], np.polyval(a, np.arange(len(off))))]
                c = max((c, self.comb(L, c[1])), key=lambda c: c[3] if c else -1)
                Q, W = c[:2]
            n = len(Q)
        e = (Q[-1] - Q[0]) / (n - 1)                                     # a pad of the row that stands a hair apart from the others
        rims = [_rim(self.first, q, W) for q in Q]
        pad = np.median([r[0] for r in rims], 0)
        like = lambda q: (lambda r: np.linalg.norm(r[0] - pad) < 12 and r[1] < 12 and np.linalg.norm(r[2] - pad) > 20)(_rim(self.first, q, W))
        more = True
        while more and n < 9:
            more = False
            for end, way in ((Q[0], -e), (Q[-1], e)):
                if any(o is not t and np.hypot(*(o.xy - end - way)) < .3 * W and max(abs(np.log(np.asarray(o.axes[:2]) / W))) < .3 for o in self.loose(T)) or like(end + way):
                    Q, n, more = [end + way, *Q] if end is Q[0] else [*Q, end + way], n + 1, True
        return n, t, Q, W

    def comb(self, Q, W):
        """The same row found by its pads' rims: evenly spaced round places of one colour that stand out from the table. A loose piece that touches the row does not shift it."""
        u = (Q[-1] - Q[0]) / np.linalg.norm(Q[-1] - Q[0])
        k = np.arange(-1.2 * W, np.linalg.norm(Q[-1] - Q[0]) + 1.2 * W, .002)
        best = None
        for w in W * np.array([.7, .77, .85, .92, 1., 1.08]):
            R = [_rim(self.first, Q[0] + u * x, w) for x in k]
            col, dull, out = np.array([r[0] for r in R]), np.array([r[1] for r in R]), np.array([r[2] for r in R])
            stands = np.linalg.norm(col - out, axis=1)
            sure = (stands > 20) & (dull < 8)
            if sure.sum() < 2:
                continue
            pad = np.median(col[sure], 0)
            good = np.maximum(np.minimum(stands, 30) - 2 * dull - np.linalg.norm(col - pad, axis=1) - 8, -14)
            for step in np.arange(.98, 1.121, .01) * w:
                for a in range(int(step / .002)):
                    i = np.round((np.arange(k[a], k[-1], step) - k[0]) / .002).astype(int)
                    i = i[i < len(k)]
                    run, start = 0., 0
                    for j, g in enumerate(good[i]):
                        if run <= 0:
                            run, start = 0., j
                        run += g
                        if best is None or run > best[0]:
                            best = run, i[start:j + 1], w, pad
        if best is None or len(best[1]) < 2 or best[0] < 6 * len(best[1]) or len(best[1]) > 9:
            return None
        return [Q[0] + u * x for x in k[best[1]]], best[2], best[3], best[0]

    def signs(self, T, skip=None, need=.70, ink=None):
        """Every loose thing that reads as a sign."""
        out, self.sure_of = [], {}
        for t in list(self.loose(T)) + (list(getattr(self, "touching", [])) if skip is not None else []):
            if t is skip or max(t.axes[:2]) > .15 or max(t.axes[:2]) < .015:
                continue
            s, q, w, m = sign_at(self.first, t.xy, need=need, ink=ink) if max(t.axes[:2]) < .10 or ink is not None else (None, 0., 0., t.xy)
            if (s is None or q < .8) and ink is None and max(t.axes[:2]) > .06 and t.mask is not None:         # two signs that touch?
                best = [], .0
                for P in whole.by_colour(self.first, t.mask) + whole.by_neck(t.mask):
                    R = []
                    for p in P:
                        o = eyes.thing_of(p, self.see, eyes.looks(self.first, np.ones(3) * .6))
                        c = _lab(self.first[cv2.erode(p.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0][None])
                        if c.size:
                            R.append((o, *sign_at(self.first, o.xy, need=need, ink=np.median(c[0], 0))))
                    R = [r for r in R if r[1] is not None]
                    if len(R) > 1 and (len(R), np.mean([r[2] for r in R])) > (len(best[0]), best[1]):
                        best = R, float(np.mean([r[2] for r in R]))
                if best[0]:
                    out += best[0]
                    continue
            if s is not None:
                out.append((t, s, q, w, m))
                self.inks = [*getattr(self, "inks", ()), sign_at.colour][-9:]
                self.sure_of[id(t)] = q - max([v for k, v in ALSO.items() if k != s], default=0.)          # how far ahead of the next best reading
        self.log(event="signs", seen=[(s, round(q, 2), w, m) for _, s, q, w, m in out])
        return out

    def number_row(self, a, T, acts):
        """The digits at hand put onto a row of pads so that they make the largest (or smallest) number."""
        T = yield from self.scene()
        row = self.slots(T)
        D = [d for d in self.signs(T, row and row[1]) if d[1].isdigit()]
        if row:                                              # a bare pad is no nought and no eight
            bare = lambda d: min(np.hypot(*(np.asarray(d[4]) - q)) for q in row[2]) > .5 * row[3]
            D = [d for d in D if bare(d)]
            if len(D) < len(row[2]):                          # a place would stay empty: which of the other things looks most like a digit?
                more = [d for d in self.signs(T, row[1], .5, np.median(self.inks, 0) if getattr(self, "inks", ()) else None) if d[1].isdigit() and bare(d) and all(np.hypot(*(np.asarray(d[4]) - o[4])) > .02 for o in D)]
                D += sorted(more, key=lambda d: -d[2])[:len(row[2]) - len(D)]
        if not row or not D:
            self.log(event="cannot", do="number")
            return
        D = sorted(D, key=lambda d: d[1], reverse=a.extreme != "smallest")
        if a.extreme == "smallest" and D[0][1] == "0":                        # no number starts with a nought
            k = next((i for i, d in enumerate(D) if d[1] != "0"), 0)
            D.insert(0, D.pop(k))
        yield from self.put_signs(list(zip(D, row[2])), T)

    def do_solve(self, a, T, acts):
        """A row of pads with signs on them and a gap: find the sign that makes it true."""
        T = yield from self.scene()
        best = None
        for look in range(4):
            if look:                                                 # no row to be seen: another picture may show it better
                self.hold("left", 1., 3)
                yield
                T = yield from self.scene()
            for shift in (0, False, -1, 1, -2, 2):                          # something that lies against the row makes the pads look wider: the number of them that gives a true line counts
                got = self.read_line(T, shift)
                if got and (best is None or got[0] < best[0]):
                    best = got
                if best and best[0] < .15:
                    break
            if best and best[0] < 5:
                break
        if not best:
            self.log(event="cannot", do="solve")
            return
        _, E, was, scores, Q, S, way = best
        if was:
            self.log(event="misread", was=was)
        self.log(event="equation", row=E, scores=scores, at=Q, answer=None if way is None else {k: S[i][1] for k, i in way.items()})
        if way is None:
            return
        yield from self.put_signs([(S[i], Q[g]) for g, i in way.items()], T)

    def read_line(self, T, shift):
        """(how doubtful, signs, first reading if another one was needed, scores, places, loose signs, what goes where) with so many pads more than it looks."""
        row = self.slots(T, shift)
        if not row:
            return None
        _, t, Q, W = row
        F = [_lab(patch(self.first, q, .4 * W)) for q in Q]
        spread = [float(np.std(f.reshape(-1, 3), 0).max()) for f in F]
        pad = np.median(F[int(np.argmin(spread))].reshape(-1, 3), 0)
        R, also = [], []
        for q in Q:
            seen, r = {}, None
            for half in (.62, .54, .47, .41):                     # cut out more or less narrowly: one of them shows the sign and nothing else
                o = sign_at(self.first, q, pad, half * W)
                if r is None and o[0] is None and half == .62 and o[1] < .3:
                    r = o                                          # an empty place
                    break
                for k, v in ALSO.items():
                    seen[k] = max(seen.get(k, 0.), v)
                if o[0] is not None:
                    seen[o[0]] = max(seen.get(o[0], 0.), o[1])
                if r is None or o[1] > r[1] + .01 and o[0] is not None:
                    r = o
            R.append(r)
            s = r[0]
            also.append([(r[1] - v, k) for k, v in seen.items() if s is not None and k != s and v > r[1] - (.25 if k.isdigit() == s.isdigit() else .4)])
        k = int(np.argmin([r[1] if r[0] is not None else 9 for r in R]))
        if all(r[0] is not None for r in R) and R[k][1] < .80:             # there has to be a gap: the faintest one is only the grain of the wood
            R[k], also[k] = (None, *R[k][1:]), []
        E = [r[0] for r in R]
        S = sorted(self.signs(T, t), key=lambda s: -s[2] - 4 * min(self.sure_of.get(id(s[0]), .05), .05))          # of two that read alike, the one that could hardly be anything else
        have = [s[1] for s in S]
        way, was, cost = missing(E, have), None, 0.
        if way is None:                                     # it cannot be true as read: which second-best reading helps?
            one = [(c, ((i, k),)) for i, A in enumerate(also) for c, k in A]
            two = [(c + d + .05, (*p, *q)) for (c, p), (d, q) in itertools.combinations(one, 2) if p[0][0] != q[0][0]]
            for c, change in sorted(one + two)[:400]:
                F_ = list(E)
                for i, k in change:
                    F_[i] = k
                way = missing(F_, have)
                if way is not None:
                    was, E, cost = E, F_, c + .02
                    break
        doubt = cost + float(np.mean([max(0, 1 - r[1]) for r in R if r[0] is not None])) + 9. * (way is None)
        full = [S[way[i]][1] if way and i in way else e or "" for i, e in enumerate(E)]
        zero = sum(a == "0" and b.isdigit() and not (i and full[i - 1].isdigit()) for i, (a, b) in enumerate(zip(full, full[1:])))              # nobody writes a number with a nought in front
        doubt += .5 * zero + sum(.5 * r[1] for r in R if r[0] is None and r[1] > .3)
        return doubt, E, was, [r[1] for r in R], Q, S, way

    def put_signs(self, jobs, T, again=False):
        G = self.sure([d[0] for d, _ in jobs], (yield from self.closer([d[0] for d, _ in jobs])))
        for i, (d, _) in enumerate(jobs):                # a close-up that ended up on the piece next to it
            if np.hypot(*(G[i].xy - d[4])) > .02:
                self.log(event="wrong_piece", was=G[i].xy, now=d[4])
                G[i] = self.seen(d[0])
        for s in G:                                      # flat pieces: hold them right down at the table
            s.height, s.top, s.hold = min(s.height, .011), .012, 0
        for k, ((d, q), s) in enumerate(zip(jobs, G)):
            rest = G[k + 1:]
            off = s.xy - d[4]
            for turn in (np.deg2rad(d[3]), 0.):
                if self.move(s, q + (off if np.hypot(*off) < .012 else 0), turn, .006, near=rest, near1=rest):
                    yield
                    break
            else:
                self.log(event="left_out", at=s.xy)
        self.home()
        yield
        if again or not jobs:
            return
        was, W = self.first, .03                                 # look whether each of them has arrived
        T = yield from self.scene()
        change = [float(np.median(np.linalg.norm(_lab(patch(was, q, W)) - _lab(patch(self.first, q, W)), axis=2)[15:-15, 15:-15] > 14)) + float(np.mean(np.linalg.norm(_lab(patch(was, q, W)) - _lab(patch(self.first, q, W)), axis=2) > 14)) for _, q in jobs]
        left = [(d, q) for (d, q), c in zip(jobs, change) if c < .12]
        if not left:
            return
        S = [o for o in self.signs(T) if min(np.hypot(*(np.asarray(o[4]) - q)) for _, q in jobs) > .03]
        redo = []
        for d, q in left:
            o = min((o for o in S if o[1] == d[1] and all(o is not r[0] for r in redo)), key=lambda o: np.hypot(*(np.asarray(o[4]) - d[4])), default=None)
            if o is not None:
                self.refused = [*self.refused, *[(np.asarray(g["src"], float)[:2], g["M0"]) for g in getattr(self, "used", []) if np.hypot(*(np.asarray(g["src"])[:2] - o[4])) < .03]]
                redo.append((o, q))
        self.log(event="not_there", signs=[d[1] for d, _ in left], change=change, again=[r[0][1] for r in redo])
        yield from self.put_signs(redo, T, True)
