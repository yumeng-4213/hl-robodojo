"""More things hands can do: lift something, put things into or onto something, lay a thing onto its outline, pour. Nothing here knows a task by name."""
import copy
import cv2
import time

import numpy as np

from . import eyes, kin, kinds, shape, whole
from .base import ARMS, ASIDE, chain, grasp_R, together, solve
from .hands import HALF, PAD, WIDEST, Solid, grip, high
from .decant import Decanter
from .desk import BOWED, STANDS, Desk
from .folded import Folder
from .game import Player
from .lexicon import SIZES, HUES, VAGUE, RINGS, GROWN
from .poles import RODS, Poles
from .fit import Fitter
from .turnon import Turner
from .words import COLORS

MATERIAL = set("paper glass tin card stone plastic metal steel wood wooden ceramic leather rubber cotton".split())      # as describing words they name what it is made of
from .pegs import Pegs
from .cloth import Cloth
from .build import Builder
from .hang import Hanger
from .inhand import InHand
from .watch import Watcher
from .broom import Sweeper
from .strike import Striker
from .tidy import Tidy
from .upend import Upender
from .named import Namer
from .nests import Nester
from .stow import Stower
from .claim import Claimer
from .slotted import Slotter
from .unpack import Unpacker

TABLE = .765


BEASTS = {"elephant", "animal", "dog", "cat", "horse", "cow", "pig", "sheep", "rabbit", "lion", "tiger", "bird", "penguin", "frog", "turtle"}
HOOPS = {"bracelet", "ring", "bangle", "necklace", "hoop", "washer"}
OPEN_ABOVE = set("bowl cup mug pan saucepan skillet wok pot bucket pail basket bin box crate planter flowerpot vase jar tray glass tumbler beaker can jug pitcher".split())
PANS = set("pan saucepan skillet fryingpan wok".split())


class Skills(Player, Poles, Desk, Folder, Pegs, Hanger, InHand, Cloth, Builder, Watcher, Sweeper, Unpacker, Striker, Fitter, Turner, Tidy, Upender, Stower, Claimer, Slotter, Decanter, Nester, Namer):
    sliding = False          # things stay on the table while they are moved

    # ---------- which thing is meant ----------
    def scene(self):
        """One clean look with the arms out of the way, and everything on the table as whole things."""
        gone = max(np.abs(np.asarray(self.last()[0][o]) - ASIDE[o]).max() for o in ARMS)            # back at rest they lie in the picture again
        if self.clear is not None and (self.see is not self.clear or gone > .05) and not getattr(self, "quick", False):
            self.aside()
            yield
            self.see = self.clear
        T = self.survey()
        self.pieces = list(T)
        rgb, v = self.first, self.head.v
        M, B = whole.masks(rgb, self.see, thin=getattr(self, "thin", False)), whole.beside(rgb, self.see)
        edge = cv2.dilate(np.any(B, 0).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0 if B else None
        M = [m for m in M if edge is None or m.sum() < 5000 or (m & edge).sum() < .1 * m.sum()]             # part of something next to the table
        W = [t for t in (eyes.thing_of(m, self.see, v) for m in M) if t.area > 6e-5]
        if W:
            slope = self.head.slope
            self.head = shape.View(kin.HEAD, np.any([t.mask for t in W], 0), self.see)
            self.head.v, self.head.slope = v, slope
            self.head.alt = shape.View(kin.HEAD, np.any([t.mask for t in W], 0), self.see)
            T = W
        self.outside = [eyes.thing_of(m, self.see, v) for m in B]
        for t in T:
            if t.mask is not None and not hasattr(t, "lies"):
                self.lay(t)
        self.table, self.varied = T, True
        self.tall = []                                       # what stands high enough to be knocked over: the arms pass above it
        for t in T:
            if t.base is None and t.mask is not None and not hasattr(t, "lies") and not self.large(t):
                xy, wide, tall = self.erect(t)
                if tall > .07 and wide < .12:
                    self.tall.append((xy, wide / 2 + .008, min(tall, .27)))
        self.log(event="scene", things=[dict(xy=t.xy, size=t.axes[:2], color=t.color) for t in T], outside=[dict(xy=t.xy, size=t.axes[:2]) for t in self.outside])
        return T

    def cup_like(self, t, xy, r, h, need=.6):
        """Would an open round thing here show the outline that the head camera sees?"""
        w = np.linspace(0, 2 * np.pi, 32, endpoint=False)
        c = np.c_[np.cos(w), np.sin(w)] * r + np.asarray(xy)
        Q = np.r_[np.c_[c, np.full(32, TABLE)], np.c_[c, np.full(32, TABLE + h)]]
        uv = np.nan_to_num(kin.HEAD.project(Q), nan=-1e3).clip(-1e3, 2e3)
        m = np.zeros(t.mask.shape, np.uint8)
        cv2.fillConvexPoly(m, cv2.convexHull(np.float32(uv)).round().astype(np.int32), 1)
        k = t.mask.astype(np.uint8)
        if getattr(t, "area", 0) and k.sum() > 300:                                                    # without a handle
            k = cv2.morphologyEx(k, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
        q = float((m & k).sum() / max((m | k).sum(), 1))
        if q < need:
            self.log(event="no_cup", at=xy, radius=r, height=h, overlap=q)
        return q >= need

    def lay(self, t, sure=False):
        """A long outline that does not point away from the camera belongs to something lying down, not standing: note its middle and height."""
        y, x = np.nonzero(t.mask)
        P = kin.unproject(np.c_[x, y].astype(float), TABLE)[:, :2]
        c, d = P.mean(0), P.mean(0) - [0, -.41]
        S, U = np.linalg.eigh(np.cov((P - c).T))
        if not sure and (S[1] < 1.8 * S[0] or abs(U[:, 1] @ d) / np.linalg.norm(d) > np.cos(np.deg2rad(18))):
            return
        (_, (l, w), _) = cv2.minAreaRect(np.float32(P * 1000))
        h = float(np.clip(.8 * min(l, w) / 1000, .012, .06))
        t.lies = kin.unproject(np.c_[x, y].astype(float), TABLE + .4 * h)[:, :2].mean(0), h

    def seen(self, t, h=None):
        """A thing as a Solid from the head picture alone: its outline at half its height."""
        h = h or (t.lies[1] if hasattr(t, "lies") else float(np.clip(.6 * t.axes[1], .012, .04)))
        y, x = np.nonzero(cv2.resize(t.mask.astype(np.uint8), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
        P = kin.unproject(np.c_[x / 2, y / 2].astype(float), TABLE + .5 * h)[:, :2]
        P = np.unique(np.round(P / .0015).astype(int), axis=0) * .0015
        m = P.mean(0)
        s = Solid(m, P - m, h)
        (_, (l, w), a) = cv2.minAreaRect(np.float32((P - m) * 1000))
        s.size, s.yaw, s.fit, s.thing = (max(l, w) / 1000, min(l, w) / 1000), np.deg2rad(a), .5, t
        return s

    def post(self, t):
        """Something that stands, from the head picture alone: a round post."""
        r, h = self.stature(t)
        r = float(np.clip(r, .008, .06))
        a = np.arange(-r, r + 1e-4, .0015)
        X, Y = np.meshgrid(a, a)
        P = np.c_[X.ravel(), Y.ravel()]
        s = Solid(np.asarray(self.stand(t), float), P[np.hypot(*P.T) <= r], float(h))
        s.size, s.yaw, s.fit, s.thing = (2 * r, 2 * r), 0., .5, t
        return s

    def sure(self, what, S):
        """Where the close-up failed or contradicts the head picture, go by the head picture."""
        out = []
        for t, s in zip(what, S):
            if t.mask is not None and not hasattr(t, "lies") and self.empty_there(self.stand(t)):
                self.lay(t, True)
                self.log(event="low_after_all", at=t.lies[0])
            if not hasattr(t, "lies") and t.mask is not None:       # it points away from the camera: tall, or long and lying?
                _, wide, tall = self.erect(t)
                low = s is not None and s.fit > .6 and s.size[0] > 1.6 * s.size[1] and s.height < .09
                if tall > 2.2 * wide and (low or tall > .27 and wide < .1):
                    self.lay(t, True)
                    self.log(event="lies", at=t.lies[0], tall=tall, wide=wide, close=None if s is None else (s.size, s.height))
            flat = hasattr(t, "lies") or self.stature(t)[1] <= .03
            if s is None or s.fit < (.6 if flat else .45) or np.linalg.norm(s.xy - self.stand(t)) > (.5 * t.axes[0] + .01 if flat else .06 if s.fit < .8 else .12):
                f = self.seen(t) if flat else self.post(t)
                self.log(event="by_outline", at=f.xy, size=f.size, height=f.height, close=None if s is None else (s.xy, s.size, s.fit))
                f.guess, f.near = s is None, s
                s = f
            elif hasattr(t, "lies") and not hasattr(s, "lathe") and s.size[0] > 1.6 * s.size[1] and s.height > 1.15 * s.size[1]:      # what has rolled onto its side is not higher than it is wide
                was, xy = s.height, s.xy
                for q, F, h, win in getattr(s, "other", ()):                                          # the next best shape that could be so
                    _, l, w, yaw = shape.box(F, win)
                    if q > s.fit - .15 and l > 1.6 * w and h <= 1.15 * w:
                        j, i = np.nonzero(F)
                        P = np.c_[i, j] * win.cell + win.cell / 2 - win.half + win.xy
                        s.xy, s.pts, s.size, s.yaw, s.fit = P.mean(0), P - P.mean(0), (l, w), yaw, q
                        break
                s.height = float(min(was, max(.012, s.size[1])))
                self.log(event="not_so_high", at=xy, was=was, now=s.height, to=s.xy, size=s.size, fit=s.fit)
            if not flat and t.mask is not None and (hasattr(s, "lathe") or s.height > .07) and max(s.size) < .10:
                h = self.erect(t, s.xy)[2]                       # from close by the top is out of the picture: how high it reaches shows from the head
                if high(s) + .012 < h < 1.7 * high(s):
                    self.log(event="taller_than", at=s.xy, was=high(s), now=h)
                    s.top = float(min(h, .30))
            out.append(s)
        return out

    @staticmethod
    def shows_table(m, was, now):
        """How much of an outline in an earlier picture shows nothing but the table now."""
        m = cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0 if m.sum() > 150 else m
        d = cv2.dilate(m.astype(np.uint8), np.ones((25, 25), np.uint8)) - cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        lab = lambda p: cv2.cvtColor(cv2.GaussianBlur(p, (3, 3), 0).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
        a, b = lab(was), lab(now)
        table = np.median(a[d], 0)
        other = np.linalg.norm(a[m] - table, axis=1) > 14                    # (only where it looked different from the table can it be told)
        if other.sum() < 40:
            return 0.
        return float((np.linalg.norm(b[m][other] - table, axis=1) < 9).mean())

    def has_gone(self, s):
        """It was knocked over or away meanwhile: where it stood the table shows."""
        t = getattr(s, "thing", None)
        if t is None or t.mask is None or self.obs is None or getattr(self, "first", None) is None:
            return False
        v = self.shows_table(t.mask, self.first, self.picture())
        if v > .5:
            self.log(event="gone", at=s.xy, bare=v)
        return v > .5

    def loose(self, T):
        """Things that stand by themselves on the table."""
        return [t for t in T if t.base is None and t.mask is not None]

    @staticmethod
    def looks_like(t, size):
        """Whether something of this size (length, width, height) would show an outline like this in the head picture: standing as usual, or lying on its side."""
        y, x = np.nonzero(t.mask)
        P = kin.unproject(np.c_[x, y].astype(float), TABLE)[:, :2] - [0, -.41]
        d = P.mean(0) / np.linalg.norm(P.mean(0))
        r, c = P @ d, P @ np.array([-d[1], d[0]])
        a, long, wide = np.percentile(r, 1), max(np.ptp(np.percentile(r, (1, 99))), .004), max(np.ptp(np.percentile(c, (1, 99))), .004)
        (_, box, _) = cv2.minAreaRect(np.float32(P * 1000))
        L, W = max(max(box) / 1000, .004), max(min(box) / 1000, .004)
        full = cv2.contourArea(cv2.convexHull(np.float32(np.c_[r, c]))) / (long * wide)
        slant = max(0., .62 - full) / .12                      # a thin thing lying askew has a wide box too, but leaves most of it empty
        H, best = 1.308 - TABLE, 0.
        l, w, h = size
        for p, q, u in {(l, w, h), (w, l, h), (h, l, w), (h, w, l), (l, h, w), (w, h, l)}:            # along the line of sight, across it, up
            k = H / (H - min(u, .4))
            e = [np.log(long / ((a + p) * k - a)) / .4, np.log(wide / (q * (1 + k) / 2)) / .4, slant]
            if u <= max(p, q):                             # low enough for its outline to keep its shape, whichever way it points
                f = [np.log(L / (max(p, q) + .5 * u)) / .4, np.log(W / (min(p, q) + .5 * u)) / .4]
                e = min(e, f, key=lambda v: np.square(v).sum())
            best = max(best, float(np.exp(-.5 * np.square(e).sum())) * (1 if u == h else .85))
        return best

    @staticmethod
    def usual(np_):
        """The usual size of what a noun phrase names, None if no word of it is known."""
        noun, words = str(np_.noun), [w.replace("-", "") for w in np_.words if w not in MATERIAL]
        one = lambda w: next((SIZES[q] for q in (w, w + "s", w[:-1] if w.endswith("s") else w) if q in SIZES), None)
        order = ["".join([*words[-1:], noun]), *([*words[::-1], noun] if noun in VAGUE else [noun, *words[::-1]])]
        return next((one(w) for w in order if one(w) is not None), None)

    def share(self, t, name):
        """How much of the outline shows this colour."""
        from .mind import colour_map
        if t.mask is None or self.head is None:
            return 1.
        v = self.head.v[t.mask]
        if name in ("white", "gray", "black"):
            r, g = v[:, 0], v[:, 1]
            a = np.stack([r, g, 1 - r - g], -1)
            plain = (a.max(1) - a.min(1)) / np.maximum(a.max(1), 1e-6) < .35
            return float((plain & ((v[:, 2] > .5) if name == "white" else (v[:, 2] < -1.) if name == "black" else (v[:, 2] > -1.2) & (v[:, 2] < .8))).mean())
        return float((colour_map(v, name) > .45).mean())

    def mint(self, t):
        """How little yellow there is in the green, .2..1."""
        v = self.head.v[t.mask]
        g = v[(v[:, 1] > v[:, 0] + .01) & (v[:, 1] > .345)]
        return float(np.clip((np.median(1 - 2 * g[:, 0] - g[:, 1]) + .10) / .07, .2, 1)) if len(g) > 10 else .2

    def hollow(self, t):
        """Whether the table shows through the middle of a round outline, 0..1."""
        if not hasattr(t, "hollow_"):
            t.hollow_ = 0.
            c, _ = cv2.findContours(t.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            h = np.zeros(t.mask.shape, np.uint8)
            hull = cv2.convexHull(np.concatenate(c))
            cv2.fillConvexPoly(h, hull, 1)
            n = h.sum()
            (_, (l, w), _) = cv2.minAreaRect(hull)
            if n > 60 and min(l, w) > .55 * max(l, w):
                y, x = np.nonzero(h)
                k = max(int(round(.16 * min(l, w))), 1)
                near = lambda dy: (slice(max(int(y.mean() + dy) - k, 0), int(y.mean() + dy) + k + 1), slice(max(int(x.mean()) - k, 0), int(x.mean()) + k + 1))
                v = self.head.v
                out = (cv2.dilate(h, np.ones((13, 13), np.uint8)) > 0) & ~(cv2.dilate(self.head.fg.astype(np.uint8) | h, np.ones((3, 3), np.uint8)) > 0) & self.head.see
                if out.sum() > 40:
                    m = np.median(v[out][:, :2], 0)
                    like = max(float((np.abs(v[near(dy)][..., :2] - m).max(-1) < .09).mean()) for dy in (0, .12 * w))
                    ring = h.astype(bool) & (cv2.erode(h, np.ones((3, 3), np.uint8)) > 0)
                    body = float((np.abs(v[ring][:, :2] - m).max(-1) > .09).mean())
                    t.hollow_ = like * float(body > .35)
        return t.hollow_

    def hue(self, t, name):
        """How well a thing suits a colour word: by the colour of the whole, or by how much of it has that colour."""
        from .mind import color_score, colour_map
        c = color_score(t.color, name)
        if name in ("white", "gray", "black") or t.mask is None or self.head is None:
            return c
        if not hasattr(t, "hues_"):
            t.hues_ = {}
        if name not in t.hues_:
            t.hues_[name] = float(colour_map(self.head.v[t.mask], name).mean())
        return max(c, min(1., t.hues_[name] / .45))

    @staticmethod
    def known_hues(n):
        """The colours a phrase is known by, from its noun or the words before it; the word next to the noun tells most."""
        for w in (*[w for w in n.words if w in MATERIAL], n.noun, *n.words[::-1]):         # what it is made of tells more than what it shows
            w = str(w).replace("-", "")
            for q in (w, w + "s", w[:-1] if w.endswith("s") else w):
                if q in HUES:
                    return HUES[q]
        return None

    def fits_word(self, np_, t, moved=False):
        """How well a thing on the table suits a noun phrase, 0..1: its size against what the word usually means, its colour, its kind."""
        from .mind import color_score, kind_score
        size = self.usual(np_)
        if any("shape" in w for w in np_.words):                      # "T-shaped block": the usual size of a block says nothing about it
            size = None
        if size is not None:
            s = self.looks_like(t, size)
            if any(str(w) in PANS for w in (np_.noun, *np_.words)):          # its handle often has another colour, and does not always belong to the outline
                s = max(s, .9 * self.looks_like(t, (size[1] * 1.1, size[1] * 1.1, size[2])))
            s = .02 + .98 * s
        else:
            s = kind_score(t, np_.kind, not np_.words) if np_.kind else .25
        hues = None if np_.color else self.known_hues(np_)
        if hues and "+" in hues[0]:                              # known by two colours together
            s *= .3 + .7 * float(np.prod([min(1., max(self.share(t, c), self.share(t, "cyan") if c == "blue" else 0.) / .08) for c in hues[0].split("+")]))
        elif hues:
            s *= .3 + .7 * max(max(self.hue(t, c), min(1., self.share(t, c) / .6) if c == "gray" else 0.) for c in hues)          # (bare metal mirrors what is around it)
        for w in np_.words:                                      # "wood-handled", "black-and-gray"
            for c in ([w[:-7]] if w.endswith("handled") else w.split("twotone") if "twotone" in w else ()):
                c = COLORS.get(c, (HUES.get(c) or [None])[0])
                if c:
                    s *= .35 + .65 * min(1., self.share(t, c) / .12)
        tint = np_.color if np_.color not in (None, "white", "gray", "black") else hues[0] if hues and len(hues) == 1 and "+" not in hues[0] and hues[0] not in ("white", "gray", "black", "brown") else None
        if tint:                                                 # rather the one that has this colour all over
            s *= .7 + .3 * min(1., self.share(t, tint) / .8)
        if t.mask is not None and size is not None:
            ring = self.looped(np_)
            if ring or self.hollow(t) > .5 and "brown" not in (np_.color, *(hues or ())):             # (what is as brown as the table looks hollow too)
                s *= .5 + .5 * min(1., self.hollow(t) / .3) if ring else .5
        s *= self.bearing(np_, t)
        if np_.color:
            c = max(self.hue(t, np_.color), min(1., self.share(t, np_.color) / .5) if np_.color == "white" else 0.)            # a white pan with a wooden handle
            if "mint" in np_.words and t.mask is not None:       # a pale green with some blue in it, not a yellowish one
                c = max(c, color_score(t.color, "mint")) * self.mint(t)
            s *= .05 + .95 * c
            if np_.color in ("white", "gray", "black"):              # these differ in brightness alone: be strict about it
                v = float(np.percentile(self.head.v[t.mask][:, 2], 70)) if np_.color == "white" and t.mask is not None and self.head is not None else t.color[2]
                s *= .3 + .7 * float(np.exp(-((v - {"white": 1.1, "gray": 0., "black": -1.9}[np_.color]) / .8) ** 2))
        if moved and (size is None or min(size[:2]) < WIDEST):                    # it has to go into a hand
            least = .1 if size is None else .5                       # of a known sort of thing the outline is too wide rather because of a shadow or a neighbour
            s *= least + (1 - least) * float(np.exp(-(max(0., min(t.axes[1], 9 if np_.kind != "vessel" else .05) - WIDEST) / .03) ** 2))
            if min(np.linalg.norm(t.xy - kin.BASE[k][:2]) for k in ARMS) > .72:
                s *= .3
        return s

    def bearing(self, np_, t):
        """What else tells sorts of things apart: fruit has its colour all over; a doll or a figure is compact, not long and thin."""
        if t.mask is None or self.head is None:
            return 1.
        s, words = 1., [str(w).replace("-", "") for w in (np_.noun, *np_.words)]
        if any(w in GROWN or w.rstrip("s") in GROWN for w in words):
            own = [np_.color] if np_.color else self.known_hues(np_) or []
            own = [c for c in own if c not in ("white", "gray", "black", "brown") and "+" not in c]
            if own:
                s *= (.25 + .75 * min(1., max(self.share(t, c) for c in own) / .7) ** 2) * (1 - .6 * min(1., max(0., self.share(t, "white") - .04) / .15))
        if self.looped(np_) and np_.noun not in ("watch", "wristwatch"):          # round, as far as one can see
            s *= float(np.exp(-(max(0., t.axes[0] / max(t.axes[1], 1e-3) - 1.3) / .35) ** 2)) * .8 + .2
        size = self.usual(np_)
        doll = np_.kind == "figure" and np_.noun in ("doll", "figure", "figurine", "statue", "bear", "teddy")
        if doll or size is not None and (np_.noun in BEASTS or np_.noun in ("cup", "mug", "bowl")):          # nor do these look long and thin, whichever way they stand or lie
            most = 2.1 if doll else max(2.1, 1.1 * max(size) / min(size))
            if not doll:                                                    # standing far away it looks longer, by what its height hides of the table
                l, w, u = size
                H, r = 1.308 - TABLE, np.linalg.norm(t.xy - [0, -.41])
                most = max(most, 1.1 * ((r + l / 2) * H / (H - min(u, .4)) - (r - l / 2)) / min(l, w))
            s *= float(np.exp(-(max(0., t.axes[0] / max(t.axes[1], 1e-3) - most) / .6) ** 2)) * .8 + .2
        return s

    @staticmethod
    def looped(n):
        """Is it a ring? A roll of tape is one, a correction tape or a measuring tape sits in a case."""
        return any(w in RINGS for w in (n.noun, *n.words)) and not ("tape" in (n.noun, *n.words) and {"correction", "measuring", "measure"} & {n.noun, *n.words})

    def fits_beside(self, np_, t):
        """A thing next to the table is seen only in part, and it is no place unless the word means something large to put things into."""
        size = SIZES.get(np_.noun)
        if size is None or size[2] < .15 or min(size[:2]) < .12:
            return 0.
        from .mind import color_score
        return .75 * float(np.clip(t.area / .008, 0, 1)) * ((.3 + .7 * color_score(t.color, np_.color)) if np_.color else 1.)

    def cut(self, T, N):
        """Things that touch show as one outline: where the parts suit the words much better than the whole, they are several things."""
        N, out = [n for n in N if n is not None and any(w in SIZES for w in (n.noun, *n.words))], []
        suits = lambda t: max(self.fits_word(n, t, alone) for n in N)
        alone = all(not n.many and (n.count or 1) == 1 for n in N)              # one thing is meant: what it touches is something else
        tints = [c for n in N for c in ([n.color] if n.color else [q for h in self.known_hues(n) or [] for q in h.split("+")]) if c not in ("white", "gray", "black")]
        for t in T:
            if not N or t.base is not None or t.mask is None or hasattr(t, "whole"):
                out.append(t)
                continue
            t.whole, best = True, (max(suits(t) + (.3 if alone else .4), .35 if alone else .5), None)
            from .mind import colour_map
            tinted = [P for c in tints for P in whole.of_tint(colour_map(self.head.v, c) > .35, t.mask)] if alone else []
            for P, odd in [(P, 0.) for P in whole.by_neck(t.mask) + whole.by_colour(self.first, t.mask) + tinted] + [(P, .25) for P in whole.by_notch(t.mask)]:
                Q = [eyes.thing_of(p, self.see, self.head.v) for p in P]
                f = float((max(self.fits_word(n, q, True) for n in N for q in Q) + .15) if alone else np.mean([suits(q) for q in Q])) + odd           # inward corners speak for two things
                if f > best[0]:
                    best = f, Q
            if best[1]:
                self.log(event="cut_apart", at=t.xy, into=[q.xy for q in best[1]], fit=best[0])
                for q in best[1]:
                    q.whole = True
                    self.lay(q)
                out += best[1]
            else:
                out.append(t)
        return out

    def cast(self, T, moved, still=()):
        """Match words and things; what no word claims, or claims only for want of anything better, may be several things that touch."""
        C = self._cast(T, moved, still)
        place = [t for n in still if n is not None for t in C.get(id(n), [])]
        well = [t for n in moved if n is not None for t in C.get(id(n), []) if self.fits_word(n, t) > .4]
        out = [t for t in getattr(self, "outside", ()) if t.mask is not None and max((self.fits_beside(n, t) for n in still if n is not None), default=0) > .1]
        sure = [t for t in place if not out or any(t is u for u in getattr(self, "outside", ()))] + well             # what looks like the place may be two things that touch, when something beside the table could be it
        left = [t for t in self.loose(T) if not any(t is u for u in sure)]
        N = [n for n in moved if n is not None and (n.many or n.count or len(C.get(id(n), [])) == 0 or not any(t is u for t in C[id(n)] for u in well))]
        lacks = lambda C: sum(len(C.get(id(n), [])) == 0 for n in (*moved, *still) if n is not None)
        P = getattr(self, "pieces", None)
        if lacks(C) and P and len(P) > len(self.loose(T)):          # fewer things than are spoken of: two of them touch in the picture, but the first look told them apart
            D = self._cast(P, moved, still)
            if lacks(D) < lacks(C):
                self.log(event="told_apart", things=[t.xy for t in P])
                T[:] = P
                return D
        new = self.cut(left, N)
        if len(new) > len(left):
            T[:] = [t for t in T if not any(t is u for u in left)] + new
            C = self._cast(T, moved, still)
        return C

    def _cast(self, T, moved, still=()):
        """Which thing each phrase means, all phrases together: one thing cannot play two parts. moved: phrases of things to be carried; still: places."""
        from scipy.optimize import linear_sum_assignment
        L, N = self.loose(T), [(n, True) for n in moved if n is not None] + [(n, False) for n in still if n is not None]
        beside = [t for t in getattr(self, "outside", ()) if t.mask is not None]               # a place may also be next to the table
        nl = len(L)
        L = L + beside
        if not L or not N:
            return {}
        seats = [(k, i) for k, (n, _) in enumerate(N) for i in range(n.count or 1)]
        W = np.array([[self.fits_word(n, t, m) if i < nl else 0. if m else self.fits_beside(n, t) for i, t in enumerate(L)] for n, m in N])
        if nl > 1 and all(t.mask is not None for t in L[:nl]):
            W[:, :nl] *= np.minimum(1.3 * np.array(whole.striking(self.first, self.see, [t.mask for t in L[:nl]])), 1)
        for k, (n, m) in enumerate(N):                   # what looks just like the things to be moved is hardly the place for them
            for j, (o, mv) in enumerate(N):
                if not m and mv and o.noun in SIZES and o.noun != n.noun:
                    W[k] = W[k] * np.where(W[j] > .85 * W[k], 1 - .8 * W[j], 1.)
        for k, (n, m) in enumerate(N):                   # a place without a known size is rather the largest thing
            if not m and W[k].max() < .3:
                W[k] = .3 * W[k] + .3 * np.array([min(t.axes[0] * t.axes[1] / .02, 1.) for t in L])
        for k, (n, m) in enumerate(N):                   # "the left basket", "the middle one": where it is among its likes
            side = next((w for w in n.words if w in ("left", "right", "middle", "center", "front", "back")), None)
            like = np.flatnonzero(W[k] > .4 * W[k].max())
            if side and len(like) > 1:
                like = like[np.argsort([L[i].xy[1 if side in ("front", "back") else 0] for i in like])]
                at = like[0 if side in ("left", "front") else -1 if side in ("right", "back") else len(like) // 2]
                W[k] = W[k] * np.where(np.arange(len(L)) == at, 1., .2)
        A = np.log(np.maximum(np.array([W[k] for k, _ in seats]), 1e-4))
        r, c = linear_sum_assignment(-A)
        out = {id(n): [] for n, _ in N}
        for a, b in zip(r, c):
            out[id(N[seats[a][0]][0])].append(L[b])
        taken = set(c)
        for k, (n, m) in enumerate(N):                   # "all the ...": everything else that is like it
            if n.many and not n.count:
                rest = [b for b in range(len(L)) if b not in taken]
                top = W[k].max()
                own = [q for q, (_, mv) in enumerate(N) if mv == m]                     # the place has its thing already
                more = [b for b in rest if (b < nl or not m) and ((n.kind in ("thing", "tool") and n.noun not in SIZES) or W[k][b] > .12 * top and W[k][b] >= W[own][:, b].max() * .999)]
                taken |= set(more)
                out[id(n)] += [L[b] for b in more]
        self.log(event="cast", parts=[dict(word=n.noun, at=[t.xy for t in out[id(n)]], fit=[float(self.fits_word(n, t, m)) for t in out[id(n)]]) for n, m in N])
        return out

    @staticmethod
    def large(t):
        return t.axes[1] > .145 and not getattr(t, "apart", False)

    def solid_goal(self, t, s, np_=None):
        """The goal as a Solid; where the close-up says little, as the head camera sees it."""
        r, h = self.stature(t)
        if self.large(t):                                         # a box, a basket: its middle, and let go above its rim
            tall = float(np.clip(1.2 * SIZES[np_.noun][2] if np_ is not None and np_.noun in SIZES else .35 * t.axes[1], .03, .16))
            g = self.seen(t, tall)
            g.height, g.fit, g.box = tall, .5, True
            d = cv2.distanceTransform(np.pad(t.mask.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]            # flaps and handles stick out; the box itself is where the outline is widest
            y, x = np.nonzero(d > .93 * d.max())
            c = kin.unproject(np.c_[x, y].astype(float), TABLE + .2 * tall)[:, :2].mean(0)
            e = kin.unproject(np.array([[x.mean(), y.mean()], [x.mean() + d.max(), y.mean()]]), TABLE + .5 * tall)[:, :2]
            r = float(np.linalg.norm(e[1] - e[0]))
            a = np.linspace(-1, 1, 30)
            q = np.stack(np.meshgrid(a, a), -1).reshape(-1, 2)
            g.xy, g.pts, g.size, g.room = c, q[np.hypot(*q.T) <= 1] * r, (2 * r, 2 * r), r
            self.bins = [*getattr(self, "bins", ()), (c, max(.7 * r, .03))]
            return g
        if s is not None and (hasattr(s, "lathe") or getattr(s, "rim", False)):
            return s
        if s is not None and s.fit > .55 and (len(s.pts) * 1.5e-3 ** 2 > .4 * t.axes[0] * t.axes[1] or s.height > .09):              # (the outline of something tall is mostly its side)
            return s
        xy = np.asarray(self.stand(t), float)
        yaw = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        pts = np.concatenate([np.c_[np.cos(yaw), np.sin(yaw)] * min(t.axes[1] / 2, r or 9) * k for k in (1, .7, .4)])
        g = Solid(xy, pts, max(min(h, .20), .004))
        g.size, g.yaw, g.fit = tuple(t.axes[:2]), 0., .4
        return g

    def barrel(self, t, s=None):
        """The upright round body of something that also has a handle or a spout, from the head's and the hand's picture; .grip_ is the way from its middle to what sticks out."""
        if t.mask is None:
            return None
        V = [shape.View(kin.HEAD, t.mask, self.see)] + ([t.near_] if hasattr(t, "near_") else [])
        b = shape.barrel(V, self.stand(t))
        ok = b is not None and b[0] > .92 and b[1] > .45
        self.log(event="barrel", at=self.stand(t), views=len(V), fit=None if b is None else b[:2], xy=None if b is None else b[2], radii=None if b is None else b[3:5], height=None if b is None else b[5], ok=ok)
        if not ok:
            return None
        a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        r_ = (b[3] + b[4]) / 2
        g = Solid(b[2], np.concatenate([np.c_[np.cos(a), np.sin(a)] * r_ * k for k in (1, .7, .4)]), b[5])
        g.size, g.yaw, g.fit, g.rim, g.body = (2 * r_, 2 * r_), 0., b[0], True, b
        y, x = np.nonzero(t.mask)
        P = kin.unproject(np.c_[x, y].astype(float), TABLE + .5 * b[5])[:, :2] - b[2]
        far = P[np.hypot(*P.T) > np.percentile(np.hypot(*P.T), 95)]
        g.grip_ = far.mean(0)
        return g

    def mouth(self, t, s=None):
        """Something open at the top with any round outline (a vase), from the head's and the hand's picture: where its opening is and how high."""
        if t.mask is None or not hasattr(t, "near_"):          # from above alone a wide foot and a tall neck look the same
            return None
        b = shape.turned([shape.View(kin.HEAD, t.mask, self.see), t.near_], self.stand(t), reach=.09, top=.26, wide=.12)
        ok = b is not None and b[0] > .74 and min(b[4]) > .6 and len(b[2]) > 4
        if not ok and b is not None and s is not None and s.fit > .55:             # another way to look at it says the same place
            ok = b[0] > .62 and min(b[4]) > .55 and len(b[2]) > 4 and np.linalg.norm(np.asarray(b[1]) - s.xy) < .012
        k = len(b[2]) if b is not None else 0
        while ok and k > 4 and b[2][k - 2] - b[2][k - 1] > .0055:             # above the rim smaller and smaller discs still fit into the picture of the opening: they are air
            k -= 1
        if ok:
            b = (b[0], b[1], b[2][:k], b[3][:k], b[4])
        self.log(event="mouth", at=self.stand(t), xy=None if b is None else b[1], top=None if b is None else b[3][-1], radius=None if b is None else b[2], score=None if b is None else b[0], shares=None if b is None else b[4], ok=ok)
        if not ok:
            return None
        a, r_ = np.linspace(0, 2 * np.pi, 24, endpoint=False), float(b[2].max())
        g = Solid(np.asarray(b[1], float), np.concatenate([np.c_[np.cos(a), np.sin(a)] * r_ * k for k in (1, .7, .4)]), float(b[3][-1]) + .01)       # it may be one disc higher
        g.size, g.yaw, g.fit, g.rim, g.shares = (2 * r_, 2 * r_), 0., b[0], True, b[4]
        g.opening = float(np.max(b[2][-2:]))
        return g

    def beside(self, t):
        """A place next to the table: let go above the part of it that is nearest to the arms, a little inside its edge."""
        y, x = np.nonzero(t.mask)
        P = kin.unproject(np.c_[x, y].astype(float), TABLE)[:, :2]
        m = np.median(P, 0)
        near = P[np.abs(P[:, 1] - m[1]) < .06]
        side = np.sign(m[0]) or 1.
        edge = np.percentile(side * near[:, 0], 5)
        xy = np.array([side * min(edge + .05, max(edge, side * m[0])), np.clip(m[1], -.25, .15)])
        w = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        g = Solid(xy, np.c_[np.cos(w), np.sin(w)] * .05, .02)
        g.size, g.yaw, g.fit, g.out = (.1, .1), 0., .5, True
        self.log(event="beside", at=xy, seen=m)
        return g

    def places(self, g, S):
        """A spot in or on the goal for each thing, side by side along its longer side."""
        n = len(S)
        if n < 2 or getattr(g, "out", False):
            return [g.xy.copy()] * n
        if getattr(g, "box", False):                         # near its middle
            w = np.arange(n) * 2 * np.pi / n
            return [g.xy + min(.35 * g.room, .04) * np.array([np.cos(a), np.sin(a)]) for a in w]
        (_, (l, w), a) = cv2.minAreaRect(np.float32(g.pts * 1000))
        a = np.deg2rad(a + (0 if l >= w else 90))
        l, w = max(l, w) / 1000, min(l, w) / 1000
        u, v = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
        rows = max(1, min(n, int(round(np.sqrt(n * w / max(l, 1e-3))))))
        cols = int(np.ceil(n / rows))
        return [g.xy + u * l * ((i % cols + .5) / cols - .5) * .8 + v * w * ((i // cols + .5) / rows - .5) * .8 for i in range(n)]

    # ---------- putting ----------
    def do_place(self, a, T, acts):
        """Put things somewhere, look again, and do what is left."""
        if a.source is not None and a.things and (yield from self.unpack(a)):
            return
        if a.on is not None and a.on.noun in RODS and a.things and (yield from self.onto_poles(a, (yield from self.scene()))):
            return
        case = getattr(self, "shut_one", None)
        if case and case["slot"] and a.on is not None and any(t.noun == case["noun"] for t in a.things or ()):
            self.shut_one = None
            yield from self.stand_up(case["p"], case["slot"])
            return
        if getattr(self, "ajar", None) and a.on is not None and any(t.noun in self.ajar for t in a.things or ()):
            self.log(event="left_alone", because="it could not be closed")              # what has to be shut first does not go in open; the hands stay clear of what is done
            return
        if a.things and a.things[0].noun in BOWED and a.on is not None and a.on.noun in STANDS and (yield from self.hang_bow(a, (yield from self.scene()))):
            return
        G, was = None, []
        self.then_turn = any(x.do == "turn" for x in acts[[x is a for x in acts].index(True) + 1:])
        for k in range(4):
            G, was = yield from self.place_once(a, G, was)
            if not was:
                return
            self.mends = 0

    def like_boxes(self, T, G):
        """Containers of one name are alike: one of which only a part shows gets its height, its size and its middle from the others."""
        sure = [i for i, g in enumerate(G) if getattr(g, "box", False)]
        if not sure or len(sure) == len(G):
            return G
        def front(t):                                         # where its near side stands on the table
            y, x = np.nonzero(t.mask)
            return kin.unproject(np.array([[(x.min() + x.max()) / 2, np.percentile(y, 99)]]), TABLE)[0, :2]
        d = np.median([G[i].xy - front(T[i]) for i in sure], 0)
        m = G[sure[0]]
        for i in range(len(G)):
            if i not in sure:
                g = Solid(np.r_[front(T[i])[0], front(T[i])[1] + d[1]], m.pts.copy(), float(np.median([G[k].height for k in sure])))
                g.size, g.room, g.fit, g.box = m.size, float(np.median([G[k].room for k in sure])), .5, True
                self.log(event="like_the_other_boxes", was=(G[i].xy, G[i].height), now=g.xy, height=g.height)
                G[i] = g
        return G

    def true_rims(self, B, G):
        """How high the boxes really are and where their rims run, measured from their outlines; all of them are alike."""
        R = [kinds.open_box(m) for m in B]
        ok = [i for i, r in enumerate(R) if r is not None]
        if len(ok) < 2 or 2 * len(ok) < len(R):
            return
        h, w, d = (float(np.median([f(R[i]) for i in ok])) for f in (lambda r: r[4], lambda r: r[1] - r[0], lambda r: r[3] - r[2]))
        if np.ptp([R[i][4] for i in ok]) > .03 or min(w, d) < .06:
            return
        far = [(G[i].xy[0], (R[i][0] + R[i][1]) / 2) for i in ok if abs(G[i].xy[0]) > .1]
        k, dy = np.median([n / o for o, n in far]) if far else 1., np.median([(R[i][2] + R[i][3]) / 2 - G[i].xy[1] for i in ok])
        for i, g in enumerate(G):                                  # one whose outline runs into a shadow stands as the others do
            c = np.array([(R[i][0] + R[i][1]) / 2, (R[i][2] + R[i][3]) / 2]) if i in ok else np.array([g.xy[0] * k, g.xy[1] + dy])
            a = np.linspace(-1, 1, 30)
            q = np.stack(np.meshgrid(a, a), -1).reshape(-1, 2)
            g.room = .5 * min(w, d)
            g.xy, g.height, g.size, g.pts = c, h, (max(w, d), min(w, d)), q[np.hypot(*q.T) <= 1] * g.room
            self.fences[i] = (float(c[0] - w / 2), float(c[0] + w / 2), float(c[1] - d / 2), h)
            self.bins = [*getattr(self, "bins", ()), (c, max(.7 * g.room, .03))]
        self.log(event="rims", boxes=self.fences, height=h, room=.5 * min(w, d), seen=len(ok))

    def do_sort(self, a, T, acts):
        """Things of several kinds, one container for each kind: which belong together shows from how they look."""
        G, known = None, None
        for look in range(4):
            self.thin = "shade"
            T = yield from self.scene()
            self.thin = False
            v = self.head.v
            L = []
            for t in self.loose(T):                               # things that touch are taken apart first
                P = kinds.unjoin([t.mask]) if t.mask is not None and not self.large(t) else [None]
                L += [t] if len(P) < 2 else [eyes.thing_of(m, self.see, v) for m in P]
            big = [i for i, t in enumerate(L) if self.large(t)]
            B, more = kinds.containers(self.first, [t.mask for t in L], self.see, big, a.on.count) if big else ([], [])
            if G is None:
                if len(B) < 2:
                    self.log(event="cannot", do="sort", boxes=len(B))
                    return
                boxes = [eyes.thing_of(m, self.see, v) for m in B]
                G = self.like_boxes(boxes, [self.solid_goal(t, None, a.on) for t in boxes])
                area = np.any(B, 0)
                self.fences = []
                for m, g in zip(B, G):
                    y, x = np.nonzero(m)
                    p = kin.unproject(np.array([[np.percentile(x, 2), np.percentile(y, 98)], [np.percentile(x, 98), np.percentile(y, 98)]]), TABLE)[:, :2]
                    self.fences.append((float(p[0, 0]), float(p[1, 0]), float(p[:, 1].mean()), float(g.height)))
                self.true_rims(B, G)
                self.log(event="walls", walls=self.fences)
            small = [t for t in L if not self.large(t)] + [eyes.thing_of(m, self.see, v) for m in more]
            small = [t for t in small if (t.mask & area).sum() < .5 * t.mask.sum()]
            things, F = [], []
            for g, f in kinds.table_things(self.first, [t.mask for t in small]) if small else []:
                t = small[g[0]] if len(g) == 1 else eyes.thing_of(np.any([small[i].mask for i in g], 0), self.see, v)
                if not hasattr(t, "lies"):
                    self.lay(t)
                things.append(t), F.append(f)
            if not things:
                break
            names, S = getattr(a, "names", None), None
            if names:                                             # each kind has a name, and the name a place
                S = self.sure(things, (yield from self.closer(list(things))))
                for f, s in zip(F, S):
                    f["high"] = None if getattr(s, "guess", False) else float(s.height)
                if known is None:
                    g = kinds.by_name(F, [n for n, _ in names], [self.usual(n) for n, _ in names])
                    known = list(zip(g, F))
                else:                                             # what is left over was named before: it is the one it looks most like
                    g = [min(known, key=lambda k: kinds.apart(f, k[1], kinds.SORT))[0] for f in F]
                side = [int(round(q * (len(G) - 1))) for _, q in names]
                to = {i: side[j] for i, j in enumerate(g)}
                self.log(event="names", words=[" ".join([*n.words, str(n.noun)]) for n, _ in names], got=[int(j) for j in g], high=[f["high"] for f in F])
            elif known is None:
                K, _ = kinds.groups(F, min(len(G), len(F)), kinds.SORT)
                x = np.array([[abs(np.mean([things[i].xy[0] for i in k]) - g.xy[0]) for g in G] for k in K])           # the shorter way for each kind
                from scipy.optimize import linear_sum_assignment
                known = [(int(c), [F[i] for i in K[r]]) for r, c in zip(*linear_sum_assignment(x))]
                to = {i: int(c) for r, c in zip(*linear_sum_assignment(x)) for i in K[r]}
            else:                                                 # what is left over belongs to the kind it is most like
                to = {i: min(known, key=lambda k: min(kinds.apart(f, o, kinds.SORT) for o in k[1]))[0] for i, f in enumerate(F)}
            self.log(event="kinds", things=[t.xy for t in things], into=[to[i] for i in range(len(things))], boxes=[g.xy for g in G], look=look)
            if S is None:
                S = self.sure(things, (yield from self.closer(list(things))))
            for i, (t, s) in enumerate(zip(things, S)):            # two outlines crossing look like something with a waist, and one of the pictures speaks against it; and a weak close-up of something low is better than a post
                q, r = getattr(s, "near", None), s.profile[1] if hasattr(s, "profile") else None
                waist = r is not None and len(r) > 2 and s.backed[0] < .8 and s.backed[1] < .5 and (s.backed[2] < .4 or any(r[i] < .6 * min(r[:i].max(), r[i + 1:].max()) for i in range(1, len(r) - 1)))
                clear = q is not None and s.fit == .5 and q.fit > .8 and np.linalg.norm(q.xy - s.xy) < .045 and all(np.linalg.norm(q.xy - o.xy) > .05 for o in S if o is not None and o is not s)
                if clear or waist or q is not None and s.fit == .5 and s.height > .06 and q.fit > .3 and q.height < .06:
                    n = self.seen(t, None if waist else q.height)
                    if clear or not waist and np.linalg.norm(n.xy - q.xy) < .02:
                        n = q
                        for k in ("lathe", "hold", "top", "profile"):
                            n.__dict__.pop(k, None)
                    self.log(event="low_instead", at=n.xy, was=s.xy, height=n.height, tall=s.height, waist=bool(waist))
                    S[i] = n
            for s, f in zip(S, F):                                 # a ring, or something low that also fits a little vase: it does not stand
                if f["ring"] > .12 or s.fit > .75 and s.height < .045 and not hasattr(s, "disc"):
                    for q in ("lathe", "hold", "top", "profile"):
                        s.__dict__.pop(q, None)
                    s.height = min(s.height, .03) if f["ring"] > .12 else s.height
            self.log(event="solids", at=[s.xy for s in S], size=[s.size for s in S], height=[s.height for s in S], high=[float(high(s)) for s in S], hold=[float(getattr(s, "hold", 0) or 0) for s in S], kind=["rim" if getattr(s, "rim", False) else "lathe" if hasattr(s, "lathe") else "guess" if getattr(s, "guess", False) else "head" if s.fit == .5 else "close" for s in S], fit=[float(s.fit) for s in S], hole=[float(f["ring"]) for f in F])
            order = sorted(range(len(S)), key=lambda i: S[i].xy[0])
            west = [i for i in order if max(S[i].xy[0], G[to[i]].xy[0]) < .06]                        # what each hand can do without the other: two at a time
            east = [i for i in order[::-1] if min(S[i].xy[0], G[to[i]].xy[0]) > -.06 and i not in west]
            pairs = [(a_, b_) for a_, b_ in zip(west, east)]
            first = {a_ for a_, _ in pairs}
            order = [i for p in pairs for i in p] + [i for i in order if not any(i in p for p in pairs)]
            n0, self.brief = None, []
            for n, i in enumerate(order):
                s, g = S[i], G[to[i]]
                n1, a_ = len(self.queue), self.arm
                rest = [S[j] for j in order[n + 1:]]
                others = rest + [o for o in G if o is not g]
                z, d = g.height, np.array([0, -.41]) - g.xy
                side = self.places(g, [S[j] for j in order if to[j] == to[i]])[[j for j in order if to[j] == to[i]].index(i)]
                spots = [side, g.xy, g.xy + d / np.linalg.norm(d) * .4 * getattr(g, "room", .5 * min(g.size))]
                ways = [dict(z1=z, lift=.05, free_turn=True), dict(z1=z, lift=.02, free_turn=True), dict(z1=(.95 if self.fences else .75) * z, lift=.012, free_turn=True, share=.8)]
                if getattr(g, "box", False):                      # it only has to get over the rim
                    self.toss = np.asarray(side, float)
                gone = any(self.move(s, p, 0., near=others, near1=rest, _relay=direct, **w) for direct in (True, False) for w in ways for p in spots[:3 if direct else 1])
                if gone and n0 is not None and self.arm != a_ and self.mend is None and len(self.queue) > n1:
                    self.overlap(n0, n1, a_, self.arm)
                n0 = None
                if gone and i in first and self.mend is None:         # the other hand sets out as well
                    n0 = n1
                elif gone or self.queue:
                    yield
                self.toss = None
                if not gone:
                    self.log(event="left_out", at=s.xy)
            self.home()
            yield
            self.brief = None

    def do_turn(self, a, T, acts):
        if not getattr(self, "turned_it", False):
            self.log(event="cannot", do="turn")
        return
        yield

    def left_over(self, a, T, G, was):
        """What still stands about after a round: the things that never moved, and with "all the ..." whatever else suits the word."""
        inside = lambda t: any(np.linalg.norm(self.stand(t) - g.xy) < max(getattr(g, "room", 0.), .5 * max(g.size), .05) + .02 for g in G)
        T[:] = [t for t in T if t.base is not None or t.mask is None or not inside(t)]
        C = self.cast(T, a.things[:1]).get(id(a.things[0]), [])
        return [t for t in C if any(np.linalg.norm(self.stand(t) - w) < .05 for w in was) or a.things[0].many and self.fits_word(a.things[0], t, True) > (.2 if G and getattr(G[0], "out", False) else .3)]          # (fallen over, or rolled far away, it is harder to tell)

    def place_once(self, a, G, was):
        T = yield from self.scene()
        if G is None and (yield from self.into_slots(a, T)):
            return G, []
        if G is None:
            C = self.cast(T, a.things[:1], [a.on])
            goals, what = C.get(id(a.on), []), C.get(id(a.things[0]), []) if a.things else []
        else:
            goals, what = [], self.left_over(a, T, G, was)
        self.log(event="place", what=[t.xy for t in what], goal=[t.xy for t in goals], again=G is not None)
        if not what or not (goals or G):
            return G, []
        out = [any(t is o for o in getattr(self, "outside", ())) for t in goals]
        if len(goals) == 1 and (yield from self.do_hang(goals[0], what, T)):
            return G, []
        near_ones = [t for t, o in zip(goals, out) if not o and not self.large(t)]
        N = iter((yield from self.closer(near_ones)) if near_ones else [])
        G = G or [self.beside(t) if o else self.solid_goal(t, None if self.large(t) else next(N), a.on) for t, o in zip(goals, out)]
        S = self.sure(what, (yield from self.closer(list(what))))
        pit = goals[0] if len(goals) == 1 and not any(out) else getattr(self, "pit", None) if not goals else None
        if pit is not None and S and all(max(s.size) > 2.2 * min(s.size) and max(s.size) > .05 for s in S):         # long things, and openings to put them in
            left = yield from self.into_openings(pit, S, max(g.height for g in G))
            if len(left) < len(S):
                self.pit = pit
                return G, [np.asarray(self.stand(s.thing if hasattr(s, "thing") else t), float) for s, t in zip(S, what)]
        skip = set()
        far = lambda s: getattr(G[0], "out", False) and np.sign(G[0].xy[0]) * s.xy[0] < -.20         # more than one arm can do
        if len(G) == 1 and getattr(G[0], "out", False):      # what lies nearest goes first: one hand can do that alone, and it clears the way
            S = sorted(S, key=lambda s: (bool(getattr(s, "guess", False)), np.linalg.norm(s.xy - G[0].xy)))
        if any(far(s) for s in S):                       # by turns, so that one hand can bring the next one nearer while the other is on its way
            A, B = [s for s in S if not far(s)], [s for s in S if far(s)]
            S = [s for k in range(len(S)) for q in (A, B) for s in q[k:k + 1]]
        near = [g for g in G if g.height > .03]
        P = {id(g): self.places(g, S[i::len(G)]) for i, g in enumerate(G)}
        clear = [s for s in S if not getattr(s, "guess", False)]
        for i, s in enumerate(S):
            if clear and len(clear) < len(S) and getattr(s, "guess", False):         # half hidden behind another one: after that one has gone it can be seen
                self.log(event="later", at=s.xy)
                continue
            if i in skip or i and self.has_gone(s):
                continue
            g = G[i % len(G)]
            to = P[id(g)][i // len(G)]
            z = .05 if getattr(g, "out", False) else g.height if g.height > .012 else 0.
            rest = [o for o in S[i + 1:]]
            out_, box = getattr(g, "out", False), getattr(g, "box", False)
            if out_ or box:                                  # how it lands in a box does not matter, only that it gets over the rim; if that is too high to reach, a little lower
                ways = [dict(z1=z, lift=.09, free_turn=True), dict(z1=z, lift=.04, free_turn=True), dict(z1=z, lift=.02, free_turn=True, share=.8)] if box else \
                       [dict(z1=z, lift=.05, free_turn=True), dict(z1=.02, lift=.03, free_turn=True), dict(z1=.02, lift=.03, free_turn=True, share=.65), dict(z1=.02, lift=.03, free_turn=True, share=.45)]
            else:
                ways = [dict(z1=z)]
            others = rest + [o for o in near if o is not g or not (out_ or box)]
            spots = [to, g.xy]
            if box:                                          # up there the arms do not reach as far: the nearer part of the box will do
                d = np.array([0, -.41]) - g.xy
                spots += [g.xy + d / np.linalg.norm(d) * .55 * g.room, g.xy + np.array([0, -.55]) * g.room]
            self.toss = np.asarray(to, float) if out_ else None
            if out_:
                ok, n0 = False, len(self.queue)
                for kw in (dict(_relay=True, easy=True), *(() if far(s) else (dict(_relay=True, easy=.02),)), dict(_relay=False), dict(_relay=True)):          # one arm if nothing is in its way (or, not far off, hardly anything), else from hand to hand, else one arm all the same
                    if any(self.move(s, to, 0., near=others, near1=rest, **kw, **w) for w in ways):
                        ok = True
                        break
                if ok:
                    n1, a_, asked = len(self.queue), self.arm, time.time()
                    for j, w in ((j, w) for j in range(i + 1, len(S)) if j not in skip and far(S[j]) and not getattr(S[j], "guess", False) for w in (dict(lift=.05), dict(lift=.03, share=.65))):          # meanwhile the other hand brings one of the far ones nearer
                        if self.mend is not None or n1 <= n0 or time.time() - asked > 90:
                            break
                        o, others_ = S[j], [q for k, q in enumerate(S) if k > i and k != j and k not in skip]
                        r = self.relay(o, np.asarray(to, float), 0., z, 0., dict(near=others_ + near, near1=others_, free_turn=True, **w))
                        if r is not None:
                            skip.add(j)
                            self.trying = None
                            if self.arm != a_:
                                self.overlap(n0, n1, a_, self.arm)
                            if r != "later":
                                self.carry(r)
                            break
                    yield
                else:
                    self.log(event="left_out", at=s.xy)
                self.toss = None
                continue
            for direct in (True, False, None):               # with one arm if any way will do, else from hand to hand; at last closer to the rim than is good
                if direct is None:
                    if not box:
                        continue
                    ways, direct = [dict(z1=.7 * z, lift=.03, free_turn=True)], True
                if any(self.move(s, spot, 0., near=others, near1=rest, _relay=direct, **w) for w in ways for spot in (spots if direct else [spots[0], *spots[2:3]])):
                    yield
                    break
            else:
                self.log(event="left_out", at=s.xy)
        if getattr(G[0], "out", False) and getattr(self, "lost", False):  # something went wrong on the way: look again at once, without going to rest first
            self.lost = False
        else:
            self.home()
        yield
        return G, [np.asarray(self.stand(t), float) for t in what]

    def do_push(self, a, T, acts):
        """Something pushed onto a place that shows its outline ends up lying on it."""
        T = yield from self.scene()
        on = a.on or (a.things[1] if len(a.things) > 1 else None)
        if on is None or a.tool is not None or not a.things:
            self.log(event="cannot", do="push")
            return
        C = self.cast(T, a.things[:1], [on])
        what, flat = C.get(id(a.things[0]), [])[:1], C.get(id(on), [])[:1]
        self.log(event="push", what=[t.xy for t in what], goal=[t.xy for t in flat])
        if not what or not flat:
            return
        S = yield from self.closer(what + flat)
        if any(s is None for s in S):
            return
        A, B = S
        if B.height > A.height + .007 and B.height > .009:                 # the place is the flat one of the two
            A, B = B, A
        self.log(event="onto", height=(A.height, B.height), src=A.xy, dst=B.xy)
        self.sliding = True
        try:
            for look in range(3):
                w = self.pose_turn(A, B)
                e = float(np.linalg.norm(A.xy - B.xy))
                self.log(event="off_by", dist=e, turn=w)
                if look and e < .0035 and abs((w + np.pi) % (2 * np.pi) - np.pi) < np.deg2rad(2):
                    break
                if not self.move(A, B.xy, w, 0., lift=0.):
                    break
                self.home()
                yield
                T = yield from self.scene()
                L = sorted((t for t in self.loose(T)), key=lambda t: np.linalg.norm(t.xy - B.xy))[:1]
                if not L or np.linalg.norm(L[0].xy - B.xy) > .10:
                    break
                n = (yield from self.closer(L))[0]
                if n is None or n.fit < .7:
                    break
                n.height = A.height
                A = n
        finally:
            self.sliding = False

    # ---------- lifting ----------
    def necks(self, t, height, cell=.002, most=8):
        """Where a thing that is too broad for the hand is narrow: a handle, a stem, an edge that stands off. Short pieces of its outline (Solid), those nearest its middle first."""
        if t is None or t.mask is None:
            return []
        h = float(np.clip(height, .008, .06))
        y, x = np.nonzero(t.mask)
        P = kin.unproject(np.c_[x, y].astype(float), TABLE + .5 * h)[:, :2]
        c, r = P.mean(0), np.linalg.norm(P - P.mean(0), axis=1).max() + .02
        a = np.arange(-r, r, cell)
        A, B = np.meshgrid(a, a)
        found = []
        H, W = t.mask.shape
        for w in np.deg2rad(np.arange(0, 180, 15)):
            u, v = np.array([np.cos(w), np.sin(w)]), np.array([-np.sin(w), np.cos(w)])            # the fingers close along u
            q = kin.project(np.concatenate([c + A[..., None] * u + B[..., None] * v, np.full((*A.shape, 1), TABLE + .5 * h)], -1).reshape(-1, 3))
            ok = np.isfinite(q).all(1)
            q = np.where(ok[:, None], q, 0).round().astype(int)
            ok &= (q[:, 0] >= 0) & (q[:, 0] < W) & (q[:, 1] >= 0) & (q[:, 1] < H)
            M = np.zeros(len(q), bool)
            M[ok] = t.mask[q[ok, 1], q[ok, 0]]
            M = M.reshape(A.shape)
            for i in range(5, len(a) - 5, 2):
                d = np.diff(np.r_[0, M[i].astype(int), 0])
                for b, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
                    wide = (e - b) * cell
                    if not .006 < wide < .066 or M[i, max(b - 8, 0):b].any() or M[i, e:e + 8].any():                  # the fingers need room on both sides
                        continue
                    m = (b + e) // 2
                    if not (M[i - 5:i + 6, m].all()):                                          # as long as a finger is broad
                        continue
                    part = [np.flatnonzero(M[k, max(b - 6, 0):e + 6]) + max(b - 6, 0) for k in (i - 4, i, i + 4)]
                    lo, hi = min(p.min() for p in part if len(p)), max(p.max() for p in part if len(p)) + 1
                    if (hi - lo) * cell > .068:
                        continue
                    o = c + a[min((lo + hi) // 2, len(a) - 1)] * u + a[i] * v
                    found.append((np.linalg.norm(o - c) + .4 * (hi - lo) * cell + .5 * (hi - lo - e + b) * cell, o, u, v, (hi - lo) * cell))
        out = []
        for _, o, u, v, wide in sorted(found, key=lambda f_: f_[0]):
            if all(np.linalg.norm(o - n.xy) > .015 or abs(u @ n.along) < .8 for n in out):
                n = Solid(o, np.array([k * .5 * wide * u + j * v for k in np.linspace(-1, 1, max(3, int(wide / .002))) for j in np.arange(-.01, .0101, .002)]), min(height, max(1.3 * wide, .012)))
                n.along = u
                out.append(n)
                if len(out) == most:
                    break
        return out

    def do_pick(self, a, T, acts):
        T = yield from self.scene()
        what = self.single(T, a.things[0])[:a.things[0].count or 1]
        if not what:
            return
        n = a.things[0]
        if n.kind != "vessel" and not OPEN_ABOVE & {n.noun, *n.words}:
            for t in what:
                t.kind = "solid"                             # no rim to hold it by
        S = self.sure(what, (yield from self.closer(list(what))))
        ups = [(a.far or .10) + more for more in (.07, .03, .012)]          # a thing held beside its middle sags in the hand: higher than asked, if the arm gets there
        held = lambda g: float(np.ravel(self.obs["state"][f"{g['arm']}_ee_joint_state"])[0]) * .088 > min(.004, .3 * g["width"])
        for s in S[:2]:
            near = [Solid(np.asarray(self.stand(t)), np.array([[r, 0], [0, r], [-r, 0], [0, -r]]), h) for t in self.loose(T) if t is not s.thing for r, h in [self.stature(t)]]
            self.not_taller(a.things[0], s)
            g, up = None, ups[0]
            if a.things[0].noun in HOOPS:
                s, g, up = self.band(getattr(s, "thing", None) or what[0], s, ups)
            if g is None and self.sort_of(a.things[0]) == "gripped" and min(getattr(s, "size", (0, 0))) > 1.15 * WIDEST:             # clearly too broad for the fingers: what has a handle is held by it
                s, g, up = self.by_handle(getattr(s, "thing", None) or what[0], s, ups)
            if g is None and s.height < .014 and not hasattr(s, "lathe"):  # flat on the table: only an upright hand gets its fingertips low enough
                g = next((g_ for up in ups for g_ in [self.plan(s, s.xy, near=near, lift=up, tilts=(0,))] if g_ is not None), None)
                if g is not None:
                    g = {**g, "tip": min(g["tip"], .002)}
            for up in ups if g is None else ():
                g = self.plan(s, s.xy, near=near, lift=up) or self.plan(s, s.xy, lift=up)
                if g is not None:
                    break
            if g is None:                                    # a rounded thing just too broad for the hand: its outline is that of its widest place
                for k in (.93, .86):
                    o = copy.copy(s)
                    o.pts = s.pts * k
                    g = next((g_ for up in ups for g_ in [self.plan(o, o.xy, lift=up)] if g_ is not None), None)
                    if g is not None:
                        self.log(event="squeezed", at=s.xy, share=k, width=g["width"])
                        break
            if g is None:
                self.log(event="no_plan", src=s.xy)
                for n in self.necks(getattr(s, "thing", None) or what[0], s.height):
                    g = next((g_ for up in ups for g_ in [self.plan(n, n.xy, lift=up)] if g_ is not None), None)
                    if g is not None:
                        self.log(event="by_neck", at=s.xy, neck=n.xy, width=g["width"])
                        n.thing = getattr(s, "thing", None)
                        s = n
                        break
            if g is None:
                continue
            for share in (.35, .5, None):                    # nothing between the fingers after lifting: another grip, lower down
                self.take(g, .03)                            # just off the table: an empty hand shows at once
                yield
                if held(g):
                    self.raised(g, up)
                    yield
                if held(g):
                    self.higher(g, up)
                    break
                self.log(event="slipped", src=g["src"], width=g["width"])
                self.refused = [*self.refused, *[(np.asarray(g["src"], float)[:2], g["M0"])] * 3]          # and not the same way again
                was, g = g, self.plan(s, s.xy, near=near, lift=up, share=share) or self.plan(s, s.xy, lift=up)
                if g is None or np.linalg.norm(np.asarray(g["src"], float)[:2] - np.asarray(was["src"], float)[:2]) < .004 and abs(g["tip"] - was["tip"]) < .004 and np.abs(g["M0"] - was["M0"]).max() < .2:            # nothing new: somewhere else on it
                    n = next((n for n in self.necks(getattr(s, "thing", None) or what[0], s.height) if np.linalg.norm(n.xy - np.asarray(was["src"], float)[:2]) > .01 and self.plan(n, n.xy, lift=up) is not None), None)
                    if n is not None:
                        self.log(event="by_neck", at=s.xy, neck=n.xy)
                        n.thing = getattr(s, "thing", None)
                        s, g = n, self.plan(n, n.xy, lift=up)
                if g is None:
                    break
                g = self.deeper(g, was)
        self.stay = True

    def higher(self, g, up):
        """A thing gripped away from its middle hangs down and has risen less than the hand: a little further up, as far as the arm goes."""
        arm, M = g["arm"], g["M0"]
        for more in (.06, .04, .02):
            p = np.r_[g["src"], TABLE + g["z0"] + g["tip"] + up + more]
            if kin.ik(arm, p, M, self.last()[0][arm])[1] < .004:
                self.log(event="higher", by=more)
                self.line(arm, p, M, 0., .008)
                return

    def not_taller(self, n, s):
        """From above it is hard to tell how tall something is. Where it is as long and as broad as such things are when they lie, it is hardly much taller than they are."""
        size, z = self.usual(n), getattr(s, "size", None)
        if size is None or z is None or hasattr(s, "lathe") or max(z) < .7 * max(size[:2]) or min(z) < .7 * min(size[:2]) or size[2] > .8 * max(size[:2]):
            return
        low = 1.25 * size[2]
        if high(s) > low:
            self.log(event="not_taller", was=high(s), now=low)
            s.height = min(s.height, low)
            if hasattr(s, "top"):
                s.top = min(s.top, low)

    @staticmethod
    def deeper(g, was):
        """The fingers closed on nothing: the thing is flatter than it looked, so the next time lower, down to the table."""
        if was["tip"] > .03 or g["tip"] > .03:
            low = .45 * was["tip"]
            if g["tip"] > .75 * was["tip"] and kin.ik(g["arm"], np.r_[g["src"], TABLE + g["z0"] + low], g["M0"], g["qa"])[1] < .004:
                return {**g, "tip": low}
            return g
        lean = float(np.arccos(np.clip(-g["M0"][2, 0], -1, 1)))
        return {**g, "tip": min(g["tip"], max(.4 * was["tip"], .0015 + HALF * np.sin(lean)))}

    def take(self, g, up):
        """Grip and lift straight up, and keep it there."""
        arm, M = g["arm"], g["M0"]
        self.log(event="take", arm=arm, src=g["src"], width=g["width"], tip=g["tip"], up=up)
        old = self.out(arm)
        go = lambda: self._take(arm, g, M, up)
        if old:
            together(self, lambda: self.home(old), old, lambda: (self.hold(arm, self.last()[1][arm], 12), go()), arm)
        else:
            go()
        self.arm = arm

    def _take(self, arm, g, M, up):
        og = grip(g["width"] / 2 + self.MARGIN)
        grab = np.r_[g["src"], TABLE + g["z0"] + g["tip"]]
        pre, ep, _ = kin.ik(arm, grab - M[:, 0] * self.BACK, M, g["qa"])
        self.over(arm, pre if ep < .004 else g["qa"], og)
        self.line(arm, grab, M, og, .010)
        self.hold(arm, og, 2)
        for f in np.linspace(og, 0., 6)[1:]:
            self.hold(arm, float(f), 1)
        self.hold(arm, 0., 5)
        self.line(arm, grab + [0, 0, .008], M, 0., .004)
        self.line(arm, grab + [0, 0, up], M, 0., .012, ease=3)
        self.hold(arm, 0., 12 if up > .05 else 3)

    def by_handle(self, t, s, ups):
        """(the narrow piece of it, the grip, how far up), or (s, None, ...)."""
        N = [n for n in self.necks(t, s.height) if np.ptp(n.pts @ n.along) < .045]
        for up in ups:
            for n in N:
                g = self.plan(n, n.xy, lift=up)
                if g is not None:
                    self.log(event="by_handle", at=s.xy, neck=n.xy, width=g["width"])
                    n.thing = t
                    return n, g, up
        return s, None, ups[0]

    def band(self, t, s, ups):
        """A thin ring is taken by its band, one finger in the hole: (the piece of band, the grip, how far up), or (s, None, ...)."""
        if hasattr(s, "profile"):                            # the close-up shows it best
            c, r = np.asarray(s.xy, float), float(np.max(s.profile[1]))
        else:
            y, x = np.nonzero(cv2.morphologyEx(t.mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) if t.mask.sum() > 400 else t.mask)
            P = kin.unproject(np.c_[x, y].astype(float), TABLE + .005)[:, :2]
            lo, hi = np.percentile(P, (1, 99), axis=0)
            c, r = (lo + hi) / 2, float((hi - lo).mean() / 2)
        if .02 < r < .12:
            u, v = np.meshgrid(np.arange(-.006, .0061, .0015), np.arange(-.012, .0121, .0015))
            for up, w in [(u_, w_) for u_ in ups for w_ in np.deg2rad([-90, -60, -120, -30, -150, 0, 180, 90])]:
                e = np.array([np.cos(w), np.sin(w)])
                o = Solid(c + (r - .007) * e, np.c_[u.ravel(), v.ravel()] @ np.array([e, [-e[1], e[0]]]), .012)
                o.size, o.yaw, o.fit, o.thing, o.ridge = (.024, .012), float(w + np.pi / 2), .5, t, e           # (the fingers close across the band)
                g = self.plan(o, o.xy, lift=up, tilts=(0, 15))
                if g is not None:
                    self.log(event="band", at=c, radius=r, grip=o.xy)
                    return o, {**g, "tip": min(g["tip"], .003)}, up
        return s, None, ups[0]

    def raised(self, g, up):
        """Further up with what the hand holds."""
        arm = g["arm"]
        self.line(arm, np.r_[g["src"], TABLE + g["z0"] + g["tip"] + up], g["M0"], 0., .012, ease=3)
        self.hold(arm, 0., 12)

    # ---------- pouring ----------
    def do_pour(self, a, T, acts):
        for k in range(3):
            self.slipped = False
            yield from self.pour_once(a, acts)
            if not self.slipped:
                return

    def holds(self, arm, least):
        """Do the fingers of this hand, told to close, stand further apart than this (metres)?"""
        return float(np.ravel(self.obs["state"][f"{arm}_ee_joint_state"])[0]) * .088 > least

    def pour_once(self, a, acts):
        T = yield from self.scene()
        src = a.source or (a.things[-1] if a.things else None)
        if src is None or a.on is None:
            return
        C = self.cast(T, [src], [a.on])
        p, q = (C.get(id(n), [None])[:1] or [None] for n in (src, a.on))
        p, q = p[0], q[0]
        if p is None or q is None:
            self.log(event="cannot", do="pour")
            return
        self.log(event="pour", source=p.xy, into=q.xy)
        S = yield from self.closer([p, q])
        if S[0] is None:                                    # from close by nothing could be made out: go by the head picture
            xy, wide, tall = self.erect(p)
            s = self.post(p)
            s.xy, s.size, s.height = np.asarray(xy, float), (float(wide),) * 2, float(np.clip(tall, .04, .32))
            S = [s, *S[1:]]
            self.log(event="by_outline", at=s.xy, size=s.size, height=s.height)
        s, g = S[0], self.solid_goal(q, S[1])
        body = None if hasattr(q, "lies") or self.large(q) else self.barrel(q, S[1])
        straight = body.height if body is not None else None
        if body is not None and (body.body[1] < .88 or not hasattr(g, "lathe")):
            if hasattr(g, "lathe") and high(g) < .16:            # too low a guess and the thing being poured from hits it
                body.height = max(body.height, high(g))
            g = body
        else:
            body = None
        m = None if hasattr(q, "lies") else self.mouth(q, S[1])
        if m is not None and (body is None or min(m.shares) > body.body[1]):          # a foot, a belly, a neck: follows the outline better than a plain cylinder
            g = body = m
        g.rolls = any(n is not None and (n.kind == "ball" or n.many) for n in a.things[:1])
        if not hasattr(p, "lies"):                          # how tall it is shows best from the head, against the length of its outline
            sharp = hasattr(s, "lathe") or getattr(s, "rim", False)
            xy, wide, h = self.erect(p, s.xy if sharp else None)
            if sharp:
                self.log(event="as_high_as", was=high(s), now=h)
                s.top = s.height = float(np.clip(h, .04, .32))
            elif h > 1.6 * wide:
                off = float(np.hypot(*(xy - s.xy)))
                if off > .035 and wide < .085:              # the close-up is of something else (an outline too broad for a hand is of more than one thing, and says little)
                    self.log(event="stands_at", was=s.xy, now=xy, wide=wide)
                    s.xy = xy
                    s.size = (min(max(s.size), 1.05 * wide), min(min(s.size), 1.05 * wide))
                if h > high(s) + .01:
                    self.log(event="taller_than", was=high(s), now=h)
                    s.top = float(min(h, .32))
        s.neck = min(self.neck(p), float(min(s.size)))
        if body is None and q.mask is not None and not self.large(q) and not hasattr(q, "lies"):     # what stands in the way counts with its full height
            size = next((SIZES[w] for w in (a.on.noun, *a.on.words) if w in SIZES), None)
            tall = self.erect(q, S[1].xy if S[1] is not None and (hasattr(S[1], "lathe") or getattr(S[1], "rim", False)) else None)[2]
            tall = float(np.clip(tall, .75 * size[2], 1.3 * size[2])) if size else min(tall, .20)
            if tall > g.height:
                self.log(event="goal_taller", was=g.height, now=tall)
                g.height = float(tall)
        if body is not None and q.mask is not None and not self.large(q) and not hasattr(q, "lies"):          # the close-up saw only the foot of it?
            tall = min(self.erect(q, g.xy)[2], .20)
            if tall > 1.6 * g.height:
                self.log(event="goal_taller", was=g.height, now=tall)
                g.height = float(tall)
        if body is not None and straight and a.on.noun in ("cup", "mug") and not g.rolls:          # seen from above, taller and nearer look much the same; what falls far splashes far: as tall as the plain cylinder says, within what cups are
            tall = float(np.clip(straight, .8 * SIZES["cup"][2], 1.05 * SIZES["cup"][2]))
            self.log(event="cup_height", was=high(g), now=tall)
            g.height = tall
            if hasattr(g, "top"):
                g.top = tall
        if g.rolls and m is not None and straight and high(g) < max(high(m), straight):          # balls that knock against the rim are lost: of two measurements the higher one
            self.log(event="higher_rim", was=high(g), now=max(high(m), straight))
            g.height = max(high(m), straight)
            if hasattr(g, "top"):
                g.top = g.height
        way = self.plan_pour(s, g)
        if way is None:
            self.log(event="no_plan", src=s.xy, dst=g.xy)
            return
        arm, M, poses, back, w, back0 = way
        self.log(event="tilt", src=s.xy, tall=high(s), into=g.xy, over=g.height, arm=arm, hand=M[:, 0], width=w, steps=len(poses))
        og = grip(w / 2 + self.MARGIN)
        o = "right" if arm == "left" else "left"

        many = sum(b.do == "pour" for b in acts) > 2         # a lot to pour: no time to wait for the last drop each time
        fast = 1.9 if many else 1.
        calm = not many and not getattr(g, "rolls", False)   # a liquid that starts to run slowly does not shoot out far

        def go(first=True):
            if not first:
                for i, (x, R) in enumerate(poses[2:back]):
                    self.line(arm, x, R, 0., .012 if i < 2 else .0035 if i > 4 and calm else .005 * fast, ease=2)
                self.hold(arm, 0., 30 if many else 60)                       # until it has run out
                way, q0 = poses[back - 1:2:-1], [self.last()[0][arm]]          # upright again above the goal, the same way back: the last drops still fall into it
                lift = 0.
                for u in (.03, .02, .01):                    # a little higher, so that its foot does not catch on the edge
                    q = q0
                    for x, R in way:
                        q, ok = solve(arm, [x + [0, 0, u]], [R], [q[0]] if q is q0 else [q[0]])
                        if not ok[0]:
                            break
                    else:
                        lift = u
                        break
                self.log(event="turns_back", higher=lift)
                for i, (x, R) in enumerate(way if lift else way[1:]):
                    self.line(arm, x + [0, 0, lift], R, 0., .010 * fast, ease=2)
                self.hold(arm, 0., 5)
                for x, R in poses[back:]:
                    self.line(arm, x, R, 0., .014, ease=2)
                self.hold(arm, 0., 3)
                self.hold(arm, og, 6)
                x, R = poses[-1]
                self.line(arm, x - R[:, 0] * back0, R, og, .015)
                return
            p0, R0 = poses[0]
            q, ok = solve(arm, [p0 - R0[:, 0] * back0], [R0])
            if ok[0]:
                self.over(arm, q[0], og)                         # down beside it, not across it
            self.line(arm, p0, R0, og, .012)
            for f in np.linspace(og, 0., 6)[1:]:
                self.hold(arm, float(f), 1)
            self.hold(arm, 0., 5)
            self.line(arm, *poses[1], 0., .012, ease=2)
        if np.abs(np.asarray(self.last()[0][o]) - ASIDE[o]).max() > .05:                     # at rest the other hand hovers where this one may have to lift
            together(self, lambda: self.aside(o), o, lambda: (self.hold(arm, self.last()[1][arm], 14), go()), arm)
        else:
            go()
        yield
        if not self.holds(arm, min(.012, .4 * w)):
            self.log(event="empty_hand", at=s.xy)
            self.slipped = True
            self.hold(arm, og, 3)
        else:
            go(False)
        self.arm = arm
        self.home()
        yield

    @staticmethod
    def erect(t, at=None):
        """at: where its foot is, if known. (foot, width at the foot, height) of a standing thing from its outline in the head picture; it may be narrower at the top."""
        y, x = np.nonzero(t.mask)
        P = kin.unproject(np.c_[x, y].astype(float), TABLE)[:, :2]
        o = np.array([0, -.41])
        d = P.mean(0) - o
        d /= np.linalg.norm(d)
        n = np.array([-d[1], d[0]])
        u, v = (P - o) @ d, (P - o) @ n
        a, b = np.percentile(u, (.5, 99.5))
        low, end = v[u < a + .4 * (b - a)], v[u > b - .12 * (b - a)]
        wide = float(np.ptp(np.percentile(low, (2, 98))))
        neck = min(float(np.ptp(np.percentile(end, (2, 98)))), wide * 1.5)
        foot = a + wide / 2
        if at is not None:
            foot = float((np.asarray(at) - o) @ d)
        return o + d * foot + n * float(np.percentile(low, (2, 98)).mean()), wide, float((1.308 - TABLE) * max(1 - foot / (b - neck / 2), 0))

    @staticmethod
    def neck(t):
        """Width of a standing thing at its top end."""
        y, x = np.nonzero(t.mask)
        P = kin.unproject(np.c_[x, y].astype(float), TABLE)[:, :2] - [0, -.41]
        d = P.mean(0) / np.linalg.norm(P.mean(0))
        u, v = P @ d, P @ np.array([-d[1], d[0]])
        a, b = np.percentile(u, (.5, 99.5))
        end = v[u > b - .15 * (b - a)]
        return float(np.ptp(np.percentile(end, (3, 97)))) * .8 if len(end) else .08

    PAST = .014                                              # the fingers reach this far beyond the middle of an upright thing

    @staticmethod
    def lowest(u, H, tip, half, thin, G, r, lip, back=None, brim=0.):
        """How low the mouth may be at this tilt: the foot stays off the table and the side off the rim of what it pours into, and so does the finger that is under it then, unless it is well outside the rim. back: how far the mouth is held short of the middle."""
        foot = TABLE + .025 + H * np.cos(u) + half * np.sin(u)
        rim = G + .006 + thin / max(np.sin(u), .3) + r * max(np.cos(u), 0) / max(np.sin(u), .3)
        if back is not None and (back + H - tip - HALF) * np.sin(u) < brim:
            rim = max(rim, G + .009 + (half + PAD) * np.sin(u) + (H - tip) * np.cos(u) + HALF * abs(np.cos(u)))
        return max(lip, foot, rim)

    def plan_pour(self, s, g):
        return next((w for w in (self.pour_way(s, g, np.deg2rad(q), f) for f in (True, False) for q in (125, 110)) if w), None)

    def in_the_way(self, s, g, tip, ap, b, back, half=.05):
        """How deep (metres) hand and forearm run through what they pour into, or another tall thing, on their way in. half: half breadth of the open hand."""
        grab = np.r_[s.xy, TABLE + tip]
        k = np.linspace(.02, .16 + back, 16)
        wrist = grab - ap * .17
        far = np.r_[b, TABLE + .30]
        X = np.r_[grab - ap * k[:, None], wrist + (far - wrist) * np.linspace(.1, .6, 8)[:, None]]
        G = [(np.asarray(g.xy), min(.5 * max(g.size), .10) if hasattr(g, "size") else .05, g.height)]
        G += [(np.asarray(xy), r, h) for xy, r, h in getattr(self, "tall", []) if np.linalg.norm(xy - s.xy) > .06 and np.linalg.norm(xy - g.xy) > .08]
        return max(max(0., float(np.max(np.where(X[:, 2] - .045 < TABLE + h, r + q - np.hypot(*(X[:, :2] - xy).T), 0.)))) for (xy, r, h), q in zip(G, [half] + [.05] * len(G)))

    def pour_way(self, s, g, full, finger=True):
        """The hand comes from the side, lifts, and turns about its own direction, so that the mouth tips over the goal's middle."""
        H, w = high(s), float(min(s.size))
        if w > .100:
            return None
        w = min(w, .079)                                    # round things look a little wider than they are; the hand opens to 88 mm
        tip = float(np.clip(.6 * H, .045, H - .015)) if H > .06 else .5 * H
        if H > .12 and getattr(s, "neck", w) < .72 * w:            # it narrows towards the mouth: hold it where the side is still straight, or it slides through the fingers
            tip = .42 * H
            if hasattr(s, "profile"):
                z, r = s.profile
                full_ = r > .92 * np.percentile(r, 85)
                ok = [q for q in z if .25 * H < q < .62 * H and full_[(z > q - .012) & (z < q + .017)].all()]
                tip = float(np.clip(max(ok, default=tip), .05, .55 * H))
                w = float(min(max(w, 2 * r[(z > tip - .012) & (z < tip + .017)].max(initial=0.)), .079))        # as wide as it is there
        G, best = TABLE + g.height, None
        inner = max(g.opening, .42 * min(g.size) if hasattr(g, "size") else 0.) if hasattr(g, "opening") else None          # (the picture of an opening comes out rather too small)
        fly = float(np.clip(inner - .012, .012, .022)) if inner else .022          # what runs out flies on a little; over a narrow opening there is less to spare
        if getattr(g, "rolls", False):                      # balls drop off the lip rather than fly, one after the other
            fly = .005
        # (a hand that slopes down costs a lot: tipped over with it, the thing turns about the fingers by its own weight)
        back, brim = fly if finger else None, (g.opening if hasattr(g, "opening") else min(.5 * max(g.size), .06) if hasattr(g, "size") else .04) + .008
        side_cost = {a: 3 * max(-s.xy[0] * np.sign(kin.BASE[a][0]) - .10, 0) for a in ARMS}
        for arm, d, drop in sorted(((a, d, q) for a in ARMS for d in np.deg2rad(np.arange(-90, 91, 15)) for q in np.deg2rad((0, 15, 30, 45))), key=lambda k: .4 * abs(k[1]) + 1.5 * k[2] + side_cost[k[0]]):
            b = kin.BASE[arm][:2]
            line = np.arctan2(*(s.xy - b)[::-1])
            if best is not None and best[0] < .4 * abs(d) + 1.5 * drop + side_cost[arm] + .5 * best[2]:          # nothing better can follow
                break
            if True:
                if True:                                                 # how much the hand looks down
                    ap = np.r_[np.cos(line + d) * np.cos(drop), np.sin(line + d) * np.cos(drop), -np.sin(drop)]
                    side = np.array([-np.sin(line + d), np.cos(line + d), 0.])
                    M = np.stack([ap, side, np.cross(ap, side)], 1)
                    for e, level in ((1, True), (-1, True), (1, False), (-1, False)) if drop else ((1, False), (-1, False)):          # which way it tips; and whether a sloping hand levels out on the way there
                        up = kin_expm(-side * drop) if level else np.eye(3)
                        ax = up @ ap
                        turn = lambda u: kin_expm(-e * u * ax) @ up @ M
                        mouth = lambda u: kin_expm(-e * u * ax) @ up @ np.array([0, 0, H - tip])
                        safe = G + .03
                        lip = G + max(getattr(s, "neck", w) / 2 + .014, w / 2 - .008)          # the mouth goes close over the rim
                        P = [(np.r_[s.xy, TABLE + tip], M), (np.r_[s.xy, max(TABLE + tip + .06, safe + tip)], M)]
                        thin, r_ = getattr(s, "neck", w) / 2, min(.5 * max(g.size), .06) if hasattr(g, "size") else .04
                        for u in np.r_[0., np.deg2rad((25, 45, 60, 72)), np.linspace(np.deg2rad(85), full, 3 if getattr(g, "rolls", False) else 5)]:
                            m = mouth(u)
                            m = m + np.r_[m[:2] / max(np.hypot(*m[:2]), .02), 0] * fly * np.sin(u)
                            P.append((np.r_[g.xy - m[:2], safe + tip * np.cos(u) + w / 2 * np.sin(u) if u < .5 else self.lowest(u, H, tip, w / 2, thin, G, r_, lip, back, brim) - m[2]], turn(u)))
                        P = [(x + R[:, 0] * self.PAST, R) for x, R in P]
                        k = len(P)
                        P += [P[2], P[1], (P[0][0] + [0, 0, .004], M)]
                        for b0 in (max(self.BACK + .03, w / 2 + .06), w / 2 + .045, w / 2 + .03):     # start clear of it
                            ok, _, c = chain(arm, [(P[0][0] - ap * b0, M)] + P, 2.4)
                            if ok:
                                break
                        if ok:
                            deep = self.in_the_way(s, g, tip, ap, b, b0, max(.05, w / 2 + .055))
                            c += (1.5 + 40 * deep) * (deep > .012)
                            c += .4 * abs(d) + (1.5 if level else 5) * drop + 3 * max(-s.xy[0] * np.sign(b[0]) - .10, 0)          # not deep into the other arm's half
                            if best is None or c < best[0]:
                                best = c, (arm, M, P, k, w, b0), c - (.4 * abs(d) + (1.5 if level else 5) * drop + side_cost[arm])
        return best and best[1]


def kin_expm(w):
    from .base import expm
    return expm(np.asarray(w, float))
