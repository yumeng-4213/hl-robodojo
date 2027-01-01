"""What rides past on something that moves: a conveyor belt seen by a camera that stands still.

Nothing is known beforehand about the belt, its speed or what lies on it:
1. The picture without the riding things is what each pixel shows most of the time.
2. Two pictures taken some steps apart are a stereo pair, for the things have moved sideways as a whole. How far each pixel moved gives its
   depth; what lies on the belt itself moves slowest of all: that gives the speed.
3. All points together, taken back to where they were at step 0, make a map of the belt with the height of everything on it.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import kin

TABLE = .765
CELL, ZBIN = .0025, .004
X0, X1, Y0, Y1 = -3.6, .8, -.30, .36                # the piece of belt that is looked at, as it lay at step 0
NX, NY, NZ = int(round((X1 - X0) / CELL)), int(round((Y1 - Y0) / CELL)), 80
F = kin.HEAD.f
_v, _u = np.indices((480, 640))
GROUND = kin.HEAD.unproject(np.stack([_u, _v], -1).astype(float), TABLE)
DEPTH0 = kin.HEAD.depth(GROUND)
ZONE = (np.abs(GROUND[..., 0]) < .80) & (GROUND[..., 1] > -.27) & (GROUND[..., 1] < .42)
ROWS = np.flatnonzero(ZONE.any(1))
INNER = cv2.erode(ZONE.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
RAY = np.stack([(_u - 320) / F, (240 - _v) / F, -np.ones((480, 640))], -1) @ kin.HEAD.R.T           # point = camera + depth * RAY


@dataclass(eq=False)
class Rider:
    """One thing on the belt; its place as it was at step 0."""
    cells: np.ndarray                   # (row, column) of its cells in the map
    xy: np.ndarray
    height: np.ndarray                  # of every cell, above the belt
    top: float
    looks: list = field(default_factory=list)
    views: int = 0


class Ride:
    def __init__(self):
        self.frames, self.bg, self.v, self.sg = [], None, None, {}
        self.count = np.zeros((NY, NX, NZ), np.uint16)
        self.guess = []
        self.speeds, self.measured, self.done = [], set(), set()
        self.fores, self.rel = {}, {}

    # ---------- the picture without the things ----------
    @staticmethod
    def odd(rgb, see):
        """Rough first idea of what is not belt: another colour than the rest of its row, or much brighter or darker."""
        a = (cv2.GaussianBlur(rgb, (3, 3), 0).astype(np.float32) / 255) ** 2.2 + .002
        s = a.sum(2)
        c, b = a[..., :2] / s[..., None], np.log(s)
        out = np.zeros(see.shape, bool)
        for r in ROWS:
            w = see[r]
            if w.sum() < 60:
                continue
            m = np.median(c[r][w], 0)
            lo, hi = np.percentile(b[r][w], (10, 75))
            out[r] = (np.abs(c[r] - m).max(1) > .045) | (b[r] > hi + .9) | (b[r] < lo - .7)
        return out & see

    def look(self, t, rgb, see=None):
        """see: where the view is not blocked by the arms."""
        see = ZONE if see is None else see & ZONE
        o = cv2.dilate(cv2.morphologyEx(self.odd(rgb, see).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), np.ones((15, 15), np.uint8)) > 0
        self.frames.append((t, rgb, see, o))
        if len(self.frames) < 12 or len(self.frames) % 5 == 0:
            self.bg, self.fores, self.rel = None, {}, {}

    def background(self):
        """Per pixel the median over the pictures in which nothing seems to be there."""
        if self.bg is None:
            fr = self.frames
            if len(fr) > 28:
                fr = [fr[i] for i in np.linspace(0, len(fr) - 1, 28).astype(int)]
            r0, r1 = ROWS[0], ROWS[-1] + 1
            I = np.stack([f[1][r0:r1] for f in fr]).astype(np.float32)
            see = np.stack([f[2][r0:r1] for f in fr])
            free = see & ~np.stack([f[3][r0:r1] for f in fr])
            n = free.sum(0)
            few = n < 3
            use = np.where(few[None], see, free)
            I[~use] = np.nan
            with np.errstate(all="ignore"):
                import warnings
                warnings.simplefilter("ignore")
                b = np.nanmedian(I, 0)
            known = ~few & np.isfinite(b).all(2)
            b = np.nan_to_num(b)
            # where something has stood all the time: go on along the row from the nearest known pixels
            for r in np.flatnonzero((~known).any(1)):
                k = np.flatnonzero(known[r])
                if len(k) > 20:
                    q = np.flatnonzero(~known[r])
                    for c in range(3):
                        b[r, q, c] = np.interp(q, k, b[r, k, c])
            self.bg = np.zeros((480, 640, 3), np.float32)
            self.bg[r0:r1] = b
            self.known = np.zeros((480, 640), bool)
            self.known[r0:r1] = known
        return self.bg

    def fore_of(self, k):
        """(things, things and their shadows, only darker) of picture k."""
        if k not in self.fores:
            m, every = self.fore(*self.frames[k][1:3])
            self.fores[k] = m, every, self.dim, self.plain
        return self.fores[k]

    def fore(self, rgb, see):
        """(things, things and their shadows): what differs from the empty belt."""
        b = self.background()
        a, e = cv2.GaussianBlur(rgb.astype(np.float32), (3, 3), 0), cv2.GaussianBlur(b, (3, 3), 0)
        d = np.abs(a - e).max(2)
        r = (a + 2) / (e + 2)
        even = r.max(2) - r.min(2) < .14
        shade = even & (r.mean(2) < 1.02) & (r.mean(2) > .40)
        soft = even & (r.mean(2) >= 1.02) & (r.mean(2) < 1.14)               # light thrown on the belt beside a bright thing
        every = (d > 9) & see & ZONE
        m = ((d > 16) & ~shade & ~soft) & see & ZONE
        g = cv2.GaussianBlur(np.log2((rgb.astype(np.float32) + 4) / (b + 4)), (3, 3), 0)             # a shadow has soft edges, a dark thing sharp ones
        g = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)).max(2) if g.ndim == 2 else np.max([np.hypot(cv2.Sobel(g[..., c], cv2.CV_32F, 1, 0), cv2.Sobel(g[..., c], cv2.CV_32F, 0, 1)) for c in range(3)], 0)
        e = ((g > 1.1) & (d > 6) & see & ZONE).astype(np.uint8)
        e = cv2.morphologyEx(cv2.morphologyEx(e, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
        m = m & ~self.umbra(m, even & (r.mean(2) <= .40) & every, g)
        m = cv2.morphologyEx((m | e & every).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        self.dim = even & (r.mean(2) < 1.02)
        body, veil = self.bodies(m, every, (r.max(2) - r.min(2) < .16) & (r.mean(2) < 1.2), g)
        self.dim, self.plain = self.dim & ~body, body
        return (m > 0) & ~veil | body, every | body

    @staticmethod
    def bodies(m, every, grey, g, sharp=1.5):
        """Things hardly brighter or darker than the belt: (them, the shadows taken for them). Their edges and what is printed on them are sharp, a shadow has none of that."""
        body, veil = np.zeros(m.shape, bool), np.zeros(m.shape, bool)
        far = cv2.dilate(cv2.morphologyEx((every & ~grey).astype(np.uint8), cv2.MORPH_OPEN, np.ones((8, 8), np.uint8)), np.ones((13, 13), np.uint8))         # what has a colour of its own, or is bright, is seen anyway
        near = cv2.dilate((every & grey).astype(np.uint8), np.ones((25, 25), np.uint8))
        q = ((g > sharp) & (near > 0) & (far == 0) & INNER).astype(np.uint8)
        q = cv2.morphologyEx(cv2.morphologyEx(q, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(q, np.ones((13, 13), np.uint8)))
        for i in range(1, n):
            x, y = st[i, :2]
            s = np.s_[y:y + st[i, 3], x:x + st[i, 2]]
            p = np.argwhere((lab[s] == i) & (q[s] > 0))[:, ::-1]
            if len(p) < 60:
                continue
            h = cv2.convexHull(p.astype(np.int32))
            a = cv2.contourArea(h)
            if a < 300 or a > 12000 or len(p) < .10 * a:
                continue
            e = np.pad(((lab[s] == i) & (q[s] > 0)).astype(np.uint8), 8)
            e = cv2.morphologyEx(e, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
            c = np.zeros_like(e)
            cv2.drawContours(c, cv2.findContours(e, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, 1, -1)
            c = cv2.morphologyEx(c, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))[8:-8, 8:-8]
            body[s] |= c > 0
            veil[s] |= (cv2.dilate(c, np.ones((41, 41), np.uint8)) > 0) & (c == 0) & grey[s] & (far[s] == 0)
        return body, veil & ~body

    @staticmethod
    def umbra(m, deep, g, soft=2.45):
        """Very dark places that fade out where they do not touch a thing: the core of its shadow. g: how fast the brightness changes."""
        out = np.zeros(m.shape, bool)
        deep = cv2.morphologyEx(deep.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        rest = cv2.dilate(cv2.morphologyEx((m & (deep == 0)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), np.ones((7, 7), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(deep, connectivity=4)
        for i in range(1, n):
            if st[i, 4] < 40:
                continue
            x, y, w, h = st[i, :4] + np.array([-4, -4, 8, 8])
            s = np.s_[max(y, 0):y + h, max(x, 0):x + w]
            c = (lab[s] == i).astype(np.uint8)
            edge = (cv2.dilate(c, np.ones((3, 3), np.uint8)) > 0) & ~(cv2.erode(c, np.ones((3, 3), np.uint8)) > 0)
            free = edge & (rest[s] == 0)
            inside = cv2.erode(c, np.ones((3, 3), np.uint8)) > 0
            if free.sum() > max(.25 * edge.sum(), 12) and np.percentile(g[s][free], 60) < soft and (not inside.any() or np.median(g[s][inside]) < 1.4):
                out[s] |= c > 0
        return cv2.dilate(out.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        
    # ---------- depth from the motion ----------
    since = -1

    def forget(self, t):
        """What lay on the belt before step t may lie elsewhere now."""
        self.since = t
        self.count[:] = 0
        self.dark[:] = self.grey[:] = 0
        self.done = set()

    def pairs(self, base=(.09, .12), v=.004, used=None):
        """Pictures far enough apart, not used yet."""
        used = self.done if used is None else used
        T = [f[0] for f in self.frames]
        for j in range(len(T)):
            if T[j] <= self.since:
                continue
            for b in base:
                k = b / v
                i = min(range(j + 1), key=lambda i: abs(T[j] - T[i] - k))
                if abs(T[j] - T[i] - k) < 4 and T[i] > self.since and (i, j) not in used:
                    yield i, j

    def relative(self, k):
        """Picture k measured against the empty belt: what stands still (its texture, the lamps) is gone from it."""
        if k not in self.rel:
            self.rel[k] = np.uint8(np.clip(100 + 38 * np.log2((self.frames[k][1].astype(np.float32) + 3) / (self.background() + 3)), 0, 255))
        return self.rel[k]

    def disparity(self, i, j, most):
        """How far each pixel of picture j has moved to the right since picture i (0: unknown)."""
        n = int(np.ceil(most / 16)) * 16
        if n not in self.sg:
            self.sg[n] = cv2.StereoSGBM_create(0, n, 5, P1=8 * 3 * 25, P2=32 * 3 * 25, disp12MaxDiff=2, uniquenessRatio=5, speckleWindowSize=60, speckleRange=2, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
        r0, r1 = ROWS[0], ROWS[-1] + 1
        a, b = (cv2.copyMakeBorder(self.relative(k)[r0:r1], 0, 0, n, 0, cv2.BORDER_REPLICATE) for k in (j, i))
        d = np.zeros((480, 640), np.float32)
        d[r0:r1] = self.sg[n].compute(a, b)[:, n:].astype(np.float32) / 16
        return np.maximum(d, 0)

    def measure_speed(self, start=.004, most=6):
        """Metres per step: that of what moves slowest in the picture for its distance, the belt under the things."""
        for i, j in list(self.pairs(v=start, used=self.measured))[-most:]:
            self.measured.add((i, j))
            k = self.frames[j][0] - self.frames[i][0]
            m, every = self.fore_of(j)[:2]
            d = self.disparity(i, j, 128)
            ok = every & (d > 3)
            ok = cv2.erode(ok.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            if ok.sum() > 300:
                s = d[ok] * DEPTH0[ok] / (F * k)
                h = np.histogram(s, bins=np.arange(.0005, .0141, .00004))
                self.speeds.append(h[0])
        if self.speeds:
            h = np.sum(self.speeds[-60:], 0).astype(float)
            g = np.convolve(h, np.ones(5) / 5, "same")
            peak = lambda i: g[i] >= g[max(0, i - 5):i + 6].max()
            low = int((.0005 + .00004 * np.searchsorted(np.cumsum(h) / h.sum(), .7)) / 1.9 / .00004 - 12.5)         # nothing reaches half way up to the camera
            i = next((i for i in range(max(low, 0), len(g)) if g[i] >= .3 * g.max() and peak(i)), int(g.argmax()))            # the slowest that is common; what is slower still are slips
            sure = len(self.guess) >= 24 and np.mean(np.abs(np.array(self.guess) / np.median(self.guess) - 1) < .06) > .8
            share = .25 if sure else .09                       # known for long: a few slips do not change it any more
            for k in range(max(int((i + 12.5) / 1.6 - 12.5), 18), int((i + 12.5) * .92 - 12.5)):          # unless only the upper parts of something are well in view
                if g[k] >= share * g.max() and peak(k) and h[k - 3:k + 4].sum() > 2.5 * h[k - 18:k - 11].sum():
                    i = k
                    break
            a = int((i + 12.5) * .93 - 12.5), int((i + 12.5) * 1.07 - 12.5) + 1
            c = np.cumsum(h[a[0]:a[1]]) / max(h[a[0]:a[1]].sum(), 1)
            self.guess.append(float(.0005 + .00004 * (a[0] + np.searchsorted(c, .15) + .5)))
            g = self.guess[-3:]
            return float(np.median(self.guess) if len(self.guess) > 7 else np.mean(g)) if len(self.speeds) >= 4 and len(g) == 3 and max(g) < 1.05 * min(g) else None                  # when it has settled
        return None

    # ---------- the map ----------
    def chart(self, v=None):
        """Bring the map up to date; a clearly better speed means drawing all of it again."""
        v = v or self.v
        if self.v is None or abs(v / self.v - 1) > .004:
            self.v = v
            self.count[:] = 0
            self.dark, self.grey = np.zeros((NY, NX), np.uint16), np.zeros((NY, NX), np.uint16)
            self.done = set()
            if not hasattr(self, "disp"):
                self.disp = {}
        for i, j in list(self.pairs(v=self.v)):
            self.done.add((i, j))
            tj, rgb, see, _ = self.frames[j]
            k = tj - self.frames[i][0]
            m, _, dim, plain = self.fore_of(j)
            if m.sum() < 60:
                continue
            if (i, j) not in self.disp:
                self.disp[i, j] = self.disparity(i, j, 144).astype(np.float16)
            d = self.disp[i, j].astype(np.float32)
            y, x = np.nonzero(m & (d > 4))
            z = F * self.v * k / d[y, x]
            P = kin.HEAD.pos + z[:, None] * RAY[y, x]
            c = ((P[:, 0] - self.v * tj - X0) / CELL).astype(int), ((P[:, 1] - Y0) / CELL).astype(int), ((P[:, 2] - TABLE) / ZBIN + 3).astype(int)
            ok = (c[0] >= 0) & (c[0] < NX) & (c[1] >= 0) & (c[1] < NY) & (c[2] >= 0) & (c[2] < NZ)
            np.add.at(self.count, (c[1][ok], c[0][ok], c[2][ok]), 1)
            np.add.at(self.dark, (c[1][ok], c[0][ok]), dim[y, x][ok])
            np.add.at(self.grey, (c[1][ok], c[0][ok]), plain[y, x][ok])

    def heights(self):
        """Height of every cell of the map, NaN where nothing was seen."""
        out = np.full((NY, NX), np.nan, np.float32)
        used = np.flatnonzero(self.count.any((0, 2)))
        if not len(used):
            return out
        x0, x1 = used[0], used[-1] + 1
        count = self.count[:, x0:x1]
        n = count.astype(np.float32)
        n[..., 1:-1] = n[..., 1:-1] + .5 * (count[..., :-2] + count[..., 2:])
        most = n.max(2)
        good = n >= np.maximum(.4 * most, 1.5)[..., None]
        top = NZ - 1 - good[..., ::-1].argmax(2)
        c = np.cumsum(np.pad(count, ((0, 0), (0, 0), (4, 3))), 2, dtype=np.int32)
        near = np.take_along_axis(c, (top + 6)[..., None], 2)[..., 0] - np.take_along_axis(c, np.maximum(top, 0)[..., None], 2)[..., 0]           # within 12 mm of it
        x = X0 + (np.arange(x0, x1) + .5) * CELL
        looks = np.zeros(x1 - x0)                                   # in how many pairs this place was in view
        for i, j in self.done:
            a, b = (x + self.v * self.frames[k][0] for k in (i, j))
            looks += (np.abs(a) < .60) & (np.abs(b) < .60)
        whole_ = count.sum(2)
        sure = (near >= .32 * whole_) & (whole_ >= .25 * looks[None])           # shadows and slips show now here, now there
        out[:, x0:x1] = np.where(good.any(2) & sure, (top + .5 - 3) * ZBIN, np.nan)
        return out

    def portraits(self, L, most=6):
        """What each rider looks like: r.looks = [(pixels, step, mask, whole outline in view)], the largest first."""
        ids = np.zeros((NY, NX), np.int32)
        for n, r in enumerate(L):
            ids[r.cells[:, 0], r.cells[:, 1]] = n + 1
            r.looks = []
        pair = {j: i for i, j in sorted(self.done, reverse=True) if (i, j) in self.disp}               # one of the two pairs of each picture will do
        want = set()
        for r in L:                                              # those where it was nearest to the middle
            want |= set(sorted(pair, key=lambda j: abs(r.xy[0] + self.v * self.frames[j][0]))[:most - 1])
        for j in sorted(want):
            i, tj = pair[j], self.frames[j][0]
            d = self.disp[i, j]
            m = self.fore_of(j)[0]
            d = d.astype(np.float32)
            y, x = np.nonzero(m & (d > 4))
            P = kin.HEAD.pos + (F * self.v * (tj - self.frames[i][0]) / d[y, x])[:, None] * RAY[y, x]
            c, r = ((P[:, 0] - self.v * tj - X0) / CELL).astype(int), ((P[:, 1] - Y0) / CELL).astype(int)
            ok = (c >= 0) & (c < NX) & (r >= 0) & (r < NY)
            lab = np.zeros(m.shape, np.int32)
            lab[y[ok], x[ok]] = ids[r[ok], c[ok]]
            if not lab.any():
                continue
            dist, near = cv2.distanceTransformWithLabels((lab == 0).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
            key = np.zeros(near.max() + 1, np.int32)
            key[near[lab > 0]] = lab[lab > 0]
            full = np.where(m & (dist < 7), key[near], 0)
            for n in np.unique(full):
                if n:
                    w = full == n
                    xs = np.flatnonzero(w.any(0))
                    L[n - 1].looks.append((int(w.sum()), tj, w, xs[0] > 2 and xs[-1] < 637))
        for r in L:
            r.looks = sorted(r.looks, key=lambda q: (not q[3], -q[0]))[:most]

    @staticmethod
    def size(r):
        """Length, breadth and height of a rider."""
        (_, (a, b), _) = cv2.minAreaRect(np.float32(r.cells))
        return max(a, b) * CELL, min(a, b) * CELL, r.top

    @staticmethod
    def framed(part):
        """Is it a large rectangle of which mainly the edges are seen: something open at the top, looked into from above?"""
        y, x = np.nonzero(part)
        rect = cv2.minAreaRect(np.float32(np.c_[x, y]))
        if min(rect[1]) * CELL < .12 or max(rect[1]) * CELL < .18:
            return False
        c, near = cv2.boxPoints(rect), cv2.dilate(part, np.ones((9, 9), np.uint8))
        P = np.concatenate([c[i] + np.linspace(0, 1, 40)[:, None] * (c[(i + 1) % 4] - c[i]) for i in range(4)])
        P = np.int32(np.clip(P, 0, [part.shape[1] - 1, part.shape[0] - 1]))
        return near[P[:, 1], P[:, 0]].mean() > .5

    def there(self, r):
        """Whether a rider is to be seen in the pictures wherever it should be: a slip in the depth is not."""
        n = hit = 0
        for k in range(len(self.frames) - 1, -1, -1):
            t, _, see, _ = self.frames[k]
            x = r.xy[0] + self.v * t
            if t <= self.since or not -.50 < x < .40:
                continue
            u, v = np.round(kin.HEAD.project(np.array([x, r.xy[1], TABLE + .5 * r.top]))).astype(int)
            if 0 <= u < 640 and 0 <= v < 480 and see[v, u]:
                n += 1
                hit += bool(self.fore_of(k)[0][max(v - 5, 0):v + 6, max(u - 5, 0):u + 6].any())
        return n < 4 or hit > .6 * n

    def riders(self, least=.007):
        """Everything on the belt that stands higher than it."""
        h = self.heights()
        m = np.nan_to_num(h, nan=-1) > least
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        g = (m > 0) & (self.grey > .5 * self.count.sum(2)) & (np.nan_to_num(h, nan=0.) < .035)             # a flat thing of the colour of the belt that touches another one
        g = cv2.morphologyEx(g.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(g, connectivity=8)
        g = np.isin(lab, 1 + np.flatnonzero(st[1:, 4] * CELL ** 2 > 2e-3))
        n, lab, st, cen = cv2.connectedComponentsWithStats(m & ~g, connectivity=8)
        k, l2, s2, _ = cv2.connectedComponentsWithStats(g.astype(np.uint8), connectivity=8)
        lab, st, n = np.where(l2 > 0, l2 + n - 1, lab), np.r_[st, s2[1:]], n + k - 1
        out, whole = [], set()
        for i in range(1, n):                                   # two things that touch hang together by a neck only
            if st[i, 4] * CELL ** 2 < 1.5e-3:
                continue
            x0, y0, w, k = st[i, :4]
            part = np.pad((lab[y0:y0 + k, x0:x0 + w] == i).astype(np.uint8), 6)
            if self.framed(part):
                whole.add(i)
                continue
            full = np.zeros_like(part)
            cv2.drawContours(full, cv2.findContours(part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, 1, -1)
            tall = np.pad(np.nan_to_num(h[y0:y0 + k, x0:x0 + w], nan=0.), 6) * part
            for r, low in [(1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (1, .015), (1, .025), (1, .04), (1, .06)]:              # or by something lower than both
                e = cv2.erode(np.uint8(full & (tall > low)) if low else full, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
                q, l2, s2, _ = cv2.connectedComponentsWithStats(e, connectivity=4)
                big = [c for c in range(1, q) if s2[c, 4] * CELL ** 2 > 2e-4 and (not low or np.percentile(tall[l2 == c], 90) > low + .015)]
                if len(big) > 1:
                    d = np.stack([cv2.distanceTransform((l2 != c).astype(np.uint8), cv2.DIST_L2, 5) for c in big])
                    own = d.argmin(0)[6:-6, 6:-6]
                    for c in range(1, len(big)):
                        lab[y0:y0 + k, x0:x0 + w][(own == c) & (part[6:-6, 6:-6] > 0)] = lab.max() + 1
                    break
        seen = np.isfinite(h).astype(np.float32)                # in a shadow there is nothing to measure by: few heights, and wild ones
        box = lambda q: cv2.blur(q.astype(np.float32), (7, 7))
        n_, z_ = np.maximum(box(seen), .02), np.nan_to_num(h, nan=0.)
        firm = (n_ > .8) & (box(z_ ** 2) / n_ - (box(z_) / n_) ** 2 < .011 ** 2)
        for i in range(1, lab.max() + 1):
            y, x = np.nonzero(lab == i)
            if len(y) * CELL ** 2 < 2.5e-4:
                continue
            grey = self.dark[y, x] > .5 * self.count[y, x].sum(1)            # what only darkens the belt beside something that has a colour is its shadow
            tall = (lab == i) & firm & (z_ > max(.35 * np.nanpercentile(h[y, x], 97), .025))                       # too high for a shadow
            if i not in whole and (~grey | tall[y, x]).mean() > .35:
                keep = np.zeros(m.shape, np.uint8)
                keep[y[~grey], x[~grey]] = 1
                keep = cv2.morphologyEx(keep, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) & (lab == i)
                if (~grey).mean() > .4:                               # beside something bright only what lies between its bright parts can be a dark part of it
                    e = cv2.morphologyEx(np.uint8(keep & (z_ > .5 * np.median(h[y[~grey], x[~grey]]))), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
                    if e.any():
                        tall &= cv2.dilate(cv2.fillConvexPoly(np.zeros(m.shape, np.uint8), cv2.convexHull(np.argwhere(e)[:, ::-1].astype(np.int32)), 1), np.ones((3, 3), np.uint8)) > 0
                keep |= tall
                keep = cv2.morphologyEx(keep, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
                k, l2, s2, _ = cv2.connectedComponentsWithStats(keep.astype(np.uint8), connectivity=8)
                parts = [np.nonzero(l2 == c) for c in range(1, k) if s2[c, 4] * CELL ** 2 > 2.5e-4]
            else:
                parts = [(y, x)]
            for y, x in parts:
                z = h[y, x]
                if np.isfinite(z).mean() < .3:
                    continue
                z = np.where(np.isnan(z), np.nanmedian(z), z)
                out.append(Rider(np.c_[y, x], np.array([X0 + (x.mean() + .5) * CELL, Y0 + (y.mean() + .5) * CELL]), z, float(np.percentile(z, 97))))
        self.map, self.labels = h, lab
        return out
