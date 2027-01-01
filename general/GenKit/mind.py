"""Turns an instruction and what the cameras show into moves. One program for every instruction; nothing here knows a task by name."""
import time
import copy
import itertools

from pathlib import Path

import cv2
import numpy as np

from . import edges, eyes, kin, reader, shape, whole, words
from .belt import Belt
from .base import ARMS, UP, grasp_R, grip, solve, together
from .hands import WIDEST, Hands, Solid, high
from .skills import Skills
from .sums import Sums

TABLE = .765
DOWN = grasp_R([-1., 0, 0])                       # hand pointing straight down
HUES = {"red": 0, "orange": 25, "yellow": 55, "green": 115, "cyan": 180, "blue": 235, "purple": 275, "pink": 325, "mint": 150}
BROAD = {"green": 36, "blue": 20, "purple": 14}                     # these words cover a wide range of hues


def color_score(c, name):
    """How well a light-corrected colour (red share, green share, log brightness) fits a colour word, 0..1."""
    r, g = max(c[0], 0), max(c[1], 0)
    b = max(1 - r - g, 0)
    hi, lo = max(r, g, b), min(r, g, b)
    sat = (hi - lo) / max(hi, 1e-6)
    if name in ("white", "gray", "black"):
        want = {"white": .9, "gray": 0., "black": -1.8}[name]
        return float(np.exp(-(sat / .35) ** 2 - ((c[2] - want) / .9) ** 2))
    if name == "brown":
        name, sat = "orange", sat * .8
    a = np.array([r, g, b]) ** (1 / 2.2)
    hi, lo = a.max(), a.min()
    d = max(hi - lo, 1e-6)
    h = 60 * ((a[1] - a[2]) / d % 6 if hi == a[0] else (a[2] - a[0]) / d + 2 if hi == a[1] else (a[0] - a[1]) / d + 4)
    e = max(0., abs((h - HUES[name] + 180) % 360 - 180) - BROAD.get(name, 0))
    return float(np.exp(-(e / 22) ** 2) * min(1, sat / .4))


def colour_map(v, name):
    """color_score of many light-corrected colours at once (white, gray and black excepted)."""
    a = np.maximum(np.stack([v[..., 0], v[..., 1], 1 - v[..., 0] - v[..., 1]], -1), 0)
    hi, lo = a.max(-1), a.min(-1)
    sat = (hi - lo) / np.maximum(hi, 1e-6) * (.8 if name == "brown" else 1.)
    a = a ** (1 / 2.2)
    hi, lo = a.max(-1), a.min(-1)
    d = np.maximum(hi - lo, 1e-6)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    h = 60 * np.where(hi == r, ((g - b) / d) % 6, np.where(hi == g, (b - r) / d + 2, (r - g) / d + 4))
    e = np.maximum(0., np.abs((h - HUES["orange" if name == "brown" else name] + 180) % 360 - 180) - BROAD.get(name, 0))
    return np.exp(-(e / 22) ** 2) * np.minimum(1, sat / .4) * (v[..., 2] > -3.5)


def kind_score(t, kind, plain=True):
    """How well a rough outline fits a kind of thing, 0..1. t: eyes.Thing."""
    l, w = t.axes[:2]
    long = l / max(w, .004)
    fits = lambda v, lo, hi, s: float(np.exp(-(max(lo - v, 0, v - hi) / s) ** 2))
    if kind == "block":
        if not plain:                                    # "T-shaped block": any outline will do
            return fits(l, .02, .10, .03) * fits(w, .015, .08, .02)
        return fits(l, .022, .066, .02) * fits(w, .02, .056, .015) * fits(long, 1, 1.5, .35)
    if kind == "vessel":
        return fits(l, .05, .20, .04) * fits(long, 1, 1.8, .6)
    if kind == "button":
        return fits(l, .03, .09, .03) * fits(long, 1, 1.5, .5)
    if kind == "pad":
        return fits(l, .05, .25, .04) * fits(long, 1, 1.6, .6)
    if kind == "sign":
        return fits(l, .05, .15, .04) * fits(long, 1, 1.7, .5)
    if kind == "tool":
        return fits(long, 2.5, 99, 1.) * fits(l, .10, .9, .05)
    if kind == "figure":
        return fits(l, .02, .16, .04) * fits(long, 1, 2.6, .8)
    return fits(l, .02, .25, .05)



def kin_spot(cam):
    """The table point in the middle of a close-up."""
    return cam.unproject(np.array([320., 200.]), TABLE)[:2]


FINGERS = cv2.imread(str(Path(__file__).with_name("finger_mask.png")))

def rot2(w):
    return np.array([[np.cos(w), -np.sin(w)], [np.sin(w), np.cos(w)]])


class Policy(Skills, Sums, Belt, Hands):
    """decide() is called whenever nothing is queued; the plan is a generator that yields each time it wants a new picture."""

    busy = []           # things that already have a part to play, so that no other word means them
    crowded = False
    one_side = None     # the side length of the blocks, once it is known
    upright = False      # looking for things that stand up, not for blocks or bowls
    varied = False       # things of any shape, not a set of like ones
    gone = False        # the hand came up empty
    mend, mends = None, 0       # something to set right before the plan goes on
    dump = None         # path prefix for saving the close-up pictures (diagnosis only)

    def __init__(self, log=None, see=None, shell=None, clear=None):
        super().__init__(log)
        self.clear = clear          # what the head camera can see with the arms aside
        self.see, self.shell = see, shell
        self.gen, self.obs = None, None

    def decide(self, obs):
        self.obs = obs
        if self.gen is None:
            self.gen = self.run(str(obs["instruction"]))
        while self.mend is not None:                        # first set right what went wrong, then go on with the plan
            m = self.mend
            try:
                next(m)
                return
            except StopIteration:
                self.mend = None if self.mend is m else self.mend
                if self.queue:
                    return
        try:
            next(self.gen)
        except StopIteration:
            self.done = True

    # ---------- seeing ----------
    def picture(self, cam="cam_head"):
        return np.asarray(self.obs["vision"][cam]["color"])[..., :3].astype(np.uint8)

    @staticmethod
    def on_table(t):
        """Its foot counts: the picture of something tall leans outwards."""
        if abs(t.xy[0]) < .5 and -.36 < t.xy[1] < .36:
            return True
        y, x = np.nonzero(t.mask)
        P = kin.unproject(np.c_[x, y].astype(float), TABLE)[:, :2]
        r = np.hypot(P[:, 0], P[:, 1] + .41)
        f = P[r <= np.percentile(r, 15)].mean(0)
        return abs(f[0]) < .48 and -.36 < f[1] < .34 and abs(t.xy[0]) < .58 and abs(t.xy[1]) < .46

    def survey(self):
        """Everything on the table, from the head camera."""
        rgb = self.first = self.picture()
        self.snap = rgb.copy(), self.see.copy()
        if not hasattr(self, "light"):
            self.light = eyes.light_of(rgb, self.shell)
        v = eyes.looks(rgb, self.light)
        rough = eyes.blobs_of(eyes.contrast(v), self.see, np.ones_like(self.see))
        self.many = len([m for m in rough if m.sum() > 60]) > 9                          # cluttered: too little bare table for a second round
        T = [t for t in eyes.look(rgb, self.see, self.shell, light=self.light, twice=not self.many, tall=self.upright) if t.area > 1.2e-4 and t.axes[1] > .009]
        T, off = [t for t in T if self.on_table(t)], [t for t in T if not self.on_table(t)]
        near = cv2.dilate(np.any([t.mask for t in T], 0).astype(np.uint8), np.ones((25, 25), np.uint8)) > 0 if T else np.zeros_like(self.see)
        self.outside = [t for t in off if t.area > .004]
        self.leaning = [t for t in off if (t.mask & near).any()]            # the picture of something high near the edge reaches beyond the table
        self.head = shape.View(kin.HEAD, np.any([t.mask for t in T], 0) if T else np.zeros_like(self.see), self.see)
        self.head.v = v
        plain = np.zeros_like(self.see)
        for m in rough:
            plain |= m
        self.head.alt = shape.View(kin.HEAD, plain, self.see)
        self.head.slope = shape.slopes(self.picture())
        if self.dump:
            np.savez_compressed(f"{self.dump}_t{self.t}_head.npz".replace("wrist_", "head_"), rgb=rgb)
        T += [c for t in T for c in eyes.parts(v, t)]
        self.tall = []
        for t in T:
            if t.base is None:
                r, h = self.stature(t)
                if h > .05 and r < .05:
                    self.tall.append((self.stand(t), r + .015, h))
        self.log(event="survey", things=[dict(xy=t.xy, size=t.axes[:2], color=t.color, on=t.base.xy if t.base else None) for t in T])
        return T

    def table_looks(self):
        """Looks of the empty table in the head picture."""
        h = getattr(self, "head", None)
        if h is None or getattr(h, "fg", None) is None:
            return np.zeros((0, 3))
        if getattr(self, "bare_", (None,))[0] is not h:
            m = whole.table_area(h.fg.shape) & h.see & ~(cv2.dilate(h.fg.astype(np.uint8), np.ones((15, 15))) > 0)
            self.bare_ = h, h.v[m][::7]
        return self.bare_[1]

    def wrist_view(self, arm):
        rgb = self.picture(f"cam_{arm}_wrist")
        q = np.asarray(self.obs["state"][f"{arm}_arm_joint_state"], float)
        cam = kin.wrist(arm, q)
        if self.dump:
            np.savez_compressed(f"{self.dump}_t{self.t}_{arm}.npz", rgb=rgb, q=q)
        ys, xs = np.indices(rgb.shape[:2])
        P = cam.unproject(np.stack([xs, ys], -1), TABLE)
        see = (cam.depth(P) > 0) & (np.abs(P[..., 0]) < .6) & (np.abs(P[..., 1]) < .45)
        own = FINGERS[..., ARMS.index(arm)] > 0           # the robot's own open fingers, always at the same place in this picture
        see &= ~own
        raw, rgb = rgb, rgb.copy()
        w = (~cv2.dilate(own.astype(np.uint8), np.ones((9, 9))).astype(bool)).astype(np.float32)        # paint the fingers in the colour of the table next to them
        near = cv2.GaussianBlur(rgb.astype(np.float32) * w[..., None], (0, 0), 25) / (cv2.GaussianBlur(w, (0, 0), 25)[..., None] + 1e-4)
        far = np.median(rgb[~own], 0)
        some = np.clip(cv2.GaussianBlur(w, (0, 0), 25) * 20, 0, 1)[..., None]
        rgb[own] = (near * some + far * (1 - some))[own].astype(np.uint8)
        v = eyes.looks(rgb, self.light)
        C, all_ = eyes.contrast(v, 251), np.ones_like(see)
        fg = np.zeros_like(see)
        B = eyes.blobs_of(C, all_, all_, 150, 4, eyes.contrast(v, 251, raw=True))
        free = eyes.free_table(B, ~own, 15) if eyes.TWICE else None
        if free is not None:
            C = eyes.contrast(v, table=free, reach=60)
            B = eyes.blobs_of(C, all_, all_, 150, 4, eyes.contrast(v, raw=True, table=free, reach=60))
        for m in B:
            fg |= m
        if self.upright:
            fg = eyes.mend(fg, see)
            fg = eyes.unhole(fg, v, see, self.table_looks())
        w = shape.View(cam, fg, see)
        plain = np.zeros_like(see)               # the same without filling in dark parts: better where a shadow touches the thing
        for m in eyes.blobs_of(C, all_, all_, 150, 4):
            plain |= m
        w.alt = shape.View(cam, plain, see)
        w.v = v
        w.slope = shape.slopes(raw)
        return w

    def only(self, view, t):
        """The view with everything except this thing's own colour taken out, for a thing that lies on another one."""
        c, b = np.asarray(t.color), np.asarray(t.base_color)
        d = view.v[..., :2]
        near = np.abs(d - c[:2]).max(2) < np.abs(d - b[:2]).max(2)
        if np.abs(c[:2] - b[:2]).max() < .09:        # same hue, another brightness
            near = np.abs(view.v[..., 2] - c[2]) < np.abs(view.v[..., 2] - b[2])
        return shape.View(view.cam, view.fg & near, view.see)

    def uncross(self, jobs, xys, watch):
        """Two hands at once: the left one takes what is further left, or they meet in the middle. Returns (jobs, what has to wait)."""
        if len(jobs) == 2:
            x = {a: xys[i][0] for i, a, _ in jobs}
            if x["left"] > x["right"] - .05:
                new = [(i, w[1], w[2]) for i, a, _ in jobs for w in [watch(i, "right" if a == "left" else "left")] if w]
                if len(new) == 2 and x["left"] > x["right"] + .05:
                    return new, []
                return jobs[:1], [jobs[1][0]]
        return jobs, []

    def closer(self, things, T=()):
        """With T: a thing that turns out to be flat is a pad, so measure what stands on it instead. Look at each thing from close by, two at a time when both hands can; returns a Solid (or None) per spot."""
        xys = [self.stand(t) for t in things]
        out, left = [None] * len(xys), list(range(len(xys)))
        while left:
            jobs = []
            for i in list(left):
                free = [a for a in ARMS if a not in [j[1] for j in jobs]]
                if not free:
                    break
                r, h = self.stature(things[i])
                w = self.watch(xys[i], z=min(.02 + .3 * h, .05), arms=free, need=1.9 * max(h, 2 * r) if self.tall else 0.)
                if w and (not jobs or np.linalg.norm(np.asarray(xys[i]) - xys[jobs[0][0]]) > .22):
                    jobs.append((i, w[1], w[2]))
                    left.remove(i)
            if not jobs:
                self.log(event="cannot_watch", spots=[xys[i] for i in left])
                break
            jobs, dropped = self.uncross(jobs, xys, lambda i, a: self.watch(xys[i], z=min(.02 + .3 * self.stature(things[i])[1], .05), arms=(a,), need=1.9 * max(self.stature(things[i])[1], 2 * self.stature(things[i])[0]) if self.tall else 0.))
            left += dropped
            busy = [j[1] for j in jobs]
            f = {a: (lambda a=a, q=q: (self.lower(a, q, 1.), self.hold(a, 1., 4))) for _, a, q in jobs}
            if len(jobs) == 2:
                together(self, f[busy[0]], busy[0], f[busy[1]], busy[1])
            else:
                other = "right" if busy[0] == "left" else "left"
                if np.abs(self.last()[0][other]).max() > .05:
                    together(self, lambda: self.home(other), other, f[busy[0]], busy[0])
                else:
                    f[busy[0]]()
            yield
            for i, a, q in jobs:
                V, t = [self.head, self.wrist_view(a)], things[i]
                t.near_ = V[1]
                if t.base is not None:
                    if self.upright and hasattr(t, "kind"):
                        t.base.kind = t.kind
                    pad = self.measure(t.base.xy, V, t.base if self.upright else None)
                    if pad is not None and pad.height >= .012 and pad.size[1] < WIDEST + .003 and T:      # it is only a print on a solid thing
                        things[i], out[i] = t.base, pad
                        pad.thing = t.base
                        continue
                    out[i] = self.measure(xys[i], [self.only(x, t) for x in V])
                    if self.upright and pad is not None and pad.height > .03 and pad.fit > (out[i].fit if out[i] is not None else 0) + .1:        # a band of colour on something that stands
                        things[i], out[i] = t.base, pad
                        pad.thing = t.base
                        continue
                    if out[i] is not None and pad is not None and pad.height < .012:
                        out[i].z0, t.base.flat = pad.height, pad
                        out[i].height = max(out[i].height - pad.height, .004)
                else:
                    out[i] = self.measure(xys[i], V, t)
                on, t2 = sorted((u for u in T if u.base is t), key=lambda u: -u.area), None
                if on and out[i] is not None and out[i].height < .012:
                    pad, t2 = out[i], on[0]
                    m = self.measure(t2.xy, [self.only(x, t2) for x in V])
                    if m is not None and m.height >= .012 and m.fit > pad.fit and len(m.pts) > .7 * len(pad.pts):        # not something on it, but the thing itself, better seen
                        out[i] = m
                    elif m is not None and min(m.size) > .012 and m.height >= .012 and m.fit > max(.5, .7 * pad.fit) and len(m.pts) < .6 * len(pad.pts):           # else a mark or a shaded side
                        out[i], t = m, t2
                        out[i].z0, t.base.flat = pad.height, pad
                        out[i].height = max(out[i].height - pad.height, .004)
                    if t is not t2 and (m is not None or min(t2.axes[:2]) < .01):                            # nothing real on it: a mark or a shade
                        T[:] = [u for u in T if u.base is not t]
                if self.upright and not self.varied and out[i] is not None and not hasattr(out[i], "disc") and max(out[i].size) > 1.45 * min(out[i].size) and max(out[i].size) > .06:
                    self.log(event="two_in_one", at=out[i].xy, size=out[i].size, fit=out[i].fit)
                    out[i].fit = min(out[i].fit, .55)
                if self.upright and t.base is None and hasattr(t, "view1") and out[i] is not None and not hasattr(out[i], "disc"):       # both close-ups together say more than either
                    m = self.measure(out[i].xy, [*V, t.view1], t)
                    if m is not None and m.fit > out[i].fit - .12 and (hasattr(m, "disc") or max(m.size) < max(out[i].size)):
                        self.log(event="from_both", was=out[i].size, now=m.size, moved=float(np.linalg.norm(m.xy - out[i].xy)))
                        out[i] = m
                if self.upright and not self.varied and out[i] is not None and not hasattr(out[i], "disc") and min(out[i].size) > .07 and max(out[i].size) > .095:
                    self.log(event="too_wide", at=out[i].xy, size=out[i].size, fit=out[i].fit)              # its far side was guessed
                    out[i].fit = min(out[i].fit, .79)
                old = getattr(t, "before", None)
                if old is not None and (out[i] is None or out[i].fit < old.fit):         # the first look was the better one
                    out[i] = old
                if (out[i] is None or out[i].fit < (.8 if self.upright and not self.varied else .7)) and t.base is None and (self.stature(t)[1] > .045 or self.upright) and not hasattr(t, "again"):       # tall, and badly seen: look once more from another place
                    y, x = np.nonzero(t.mask)
                    t.again, t.before, t.view1 = True, out[i], V[1]
                    xys[i] = out[i].xy if out[i] is not None and out[i].fit > .5 else (np.asarray(xys[i]) + kin.unproject(np.array([x.mean(), np.percentile(y, 60)]), TABLE + .05)[:2]) / 2
                    self.log(event="again", at=xys[i])
                    left.append(i)
                    continue
                if out[i] is not None:
                    out[i].thing = t
                    if out[i].height > .045 and t.mask is not None and not hasattr(out[i], "lathe"):
                        out[i].top = self.top_of(t, out[i])
            self.arm = busy[0] if len(busy) == 1 else None
            for a in busy:
                self.rise(a)
        self.like_the_others(things, out)
        return out

    def like_the_others(self, things, out):
        """Several open round things of one size and a last one that was not recognised as such: does its outline fit one more of them?"""
        rims = [s for s in out if getattr(s, "rim", False)]
        for s in rims if len(rims) > 2 else []:               # one that seems far higher than all the others, on a rim that is only half seen
            h, t = np.median([o.height for o in rims if o is not s]), s.thing
            if s.fit < .85 and s.height > h + .03 and hasattr(t, "near_"):
                K = [shape.rim_edge([self.head, t.near_], p, .7) for p in self.round_seeds(t) if abs(p[3] - h) < .012]
                K = [k for k in K if k[0] > .5 and abs(k[3] - h) < .022 and self.cup_like(t, *k[1:])]
                self.log(event="not_that_high", at=s.xy, was=s.height, others=h, fits=[(k[0], k[3]) for k in K])
                if K:
                    e, m, rad, top = max(K, key=lambda k: k[0])
                    s.pts = s.pts * (2 * rad / s.size[0])
                    s.xy, s.size, s.height = m, (2 * rad, 2 * rad), top
        if len(rims) < 2 or np.ptp([s.size[0] for s in rims]) > .012 or np.ptp([s.height for s in rims]) > .012:
            return
        rad, top = np.median([s.size[0] for s in rims]) / 2, np.median([s.height for s in rims])
        for i, t in enumerate(things):
            if getattr(out[i], "rim", False) or t.mask is None or t.base is not None:
                continue
            Z = [p for p in self.round_seeds(t) if abs(p[2] - rad) < .2 * rad and abs(p[3] - top) < .012]
            C = [np.array(p[:2]) for p in Z]
            if hasattr(t, "near_"):
                C += [m for e, m, r, h in (shape.rim_edge([self.head, t.near_], (*c, rad, top), .6) for c in C[:2]) if e > .4 and abs(r - rad) < .008]
            C = [c for c in C[::-1] if self.cup_like(t, c, rad, top, .7)]
            self.log(event="like_the_others", at=self.stand(t), fits=len(C), radius=rad, height=top)
            if C:
                w = np.linspace(0, 2 * np.pi, 40, endpoint=False)
                s = Solid(C[0], np.concatenate([np.c_[np.cos(w), np.sin(w)] * rad * k for k in (1, .8, .6, .4, .2)]), float(top))
                s.rim, s.size, s.yaw, s.fit, s.thing = True, (2 * rad, 2 * rad), 0., .7, t
                out[i] = s

    def stand(self, t):
        """Where a thing touches the table, from its outline in the head picture: tall things reach away from the camera, so count from the near end."""
        if hasattr(t, "cube"):
            return t.cube[1]
        if hasattr(t, "foot_at"):
            return t.foot_at
        if hasattr(t, "lies"):
            return t.lies[0]
        y, x = np.nonzero(t.mask)
        P = kin.unproject(np.c_[x, y].astype(float), TABLE)[:, :2]
        g = np.array([0, -.41])
        d = P.mean(0) - g
        d /= np.linalg.norm(d)
        n = np.array([-d[1], d[0]])
        r, s = (P - g) @ d, (P - g) @ n
        a, b = np.percentile(r, (2, 98))
        low = s[r < a + .35 * (b - a)]
        wide = np.ptp(np.percentile(low, (4, 96)))
        if b - a < 1.35 * wide:                       # not taller than wide
            return t.xy
        return g + d * (a + .5 * wide) + n * np.median(low)

    def stature(self, t):
        """(radius, height) of an upright thing with this outline in the head picture."""
        if hasattr(t, "lies"):
            return t.axes[1] / 2, t.lies[1]
        y, x = np.nonzero(t.mask)
        P = kin.unproject(np.c_[x, y].astype(float), TABLE)[:, :2]
        g = np.array([0, -.41])
        d = P.mean(0) - g
        d /= np.linalg.norm(d)
        r, s = (P - g) @ d, (P - g) @ np.array([-d[1], d[0]])
        a, b = np.percentile(r, (1, 99))
        wide = np.ptp(np.percentile(s[r < a + .5 * (b - a)], (3, 97)))
        if hasattr(t, "foot_at"):                     # its foot is hidden, only its upper part shows
            return wide / 2, max((1.308 - TABLE) * (1 - np.linalg.norm(t.foot_at - g) / b), .02)
        if b - a < 1.35 * wide:
            return wide / 2, .02
        return wide / 2, (1.308 - TABLE) * (1 - (a + wide * .8) / b)

    def footprint(self, t, r, h):
        """Posts (centre, radius, height) for what may stand under this outline: large ones cut into strips along the line of sight, each no higher than the sight line over its far end."""
        y, x = np.nonzero(t.mask)
        P = kin.unproject(np.c_[x, y].astype(float), TABLE)[:, :2]
        g = np.array([0, -.41])
        d = P.mean(0) - g
        d /= np.linalg.norm(d)
        n = np.array([-d[1], d[0]])
        u, s = (P - g) @ d, (P - g) @ n
        (u0, u1), (s0, s1) = np.percentile(u, (1, 99)), np.percentile(s, (1, 99))
        if s1 - s0 < .07 and u1 - u0 < .10:
            return [(self.stand(t), r, h)]
        if s1 - s0 > 3.2 * r:                                # several things in one outline: its shape says nothing about the height
            h = min(h, .12)
        out, k = [], max(1, int(round((s1 - s0) / .03)))
        for i in range(k):
            m = (s >= s0 + (s1 - s0) * i / k) & (s <= s0 + (s1 - s0) * (i + 1) / k)
            if m.sum() < 8:
                continue
            a, b = np.percentile(u[m], (2, 98))
            for e in np.arange(a + .012, max(b, a + .013), .03):
                top = min(h, (1.308 - TABLE) * (1 - e / b))
                if top > .01:
                    out.append((g + d * e + n * (s0 + (s1 - s0) * (i + .5) / k), .026, top))
        return out or [(self.stand(t), r, h)]

    def top_of(self, t, s):
        """Height of its upper end: where the line of sight past the far end of its outline crosses its axis."""
        y, x = np.nonzero(t.mask)
        P = kin.unproject(np.c_[x, y].astype(float), TABLE)[:, :2] - [0, -.41]
        r = np.percentile(np.hypot(*P.T), 98.5)
        c = np.linalg.norm(s.xy - [0, -.41]) + .25 * min(s.size)
        return float(np.clip((1.308 - TABLE) * (1 - c / max(r, 1e-3)), s.height, max(.05, 1.6 * s.height)))

    def alone(self, view, t):
        """An upright thing from the close-up only; the head picture says where along its line of sight to look, and which answer fits.

        The head outline of a tall thing often misses its foot or includes its shadow, so it only votes with the overlap relative to the smaller of the two."""
        y, x = np.nonzero(t.mask)
        P = kin.unproject(np.c_[x, y].astype(float), TABLE)[:, :2]
        g = np.array([0, -.41])
        d = P.mean(0) - g
        d /= np.linalg.norm(d)
        r, s = (P - g) @ d, (P - g) @ np.array([-d[1], d[0]])
        far = r > np.percentile(r, 50)                                # the upper half: neither foot nor (mostly) shadow
        side = float(np.median(s[far]))
        best = None
        for k in np.arange(np.percentile(r, 1) - .02, np.percentile(r, 99), .028):
            xy = g + d * k + np.array([-d[1], d[0]]) * side
            u = view.cam.project(np.r_[xy, TABLE + .02])
            if view.cam.depth(np.r_[xy, TABLE]) < .04 or not (-60 < u[0] < 700 and -60 < u[1] < 540):
                continue
            win = shape.Window(xy, .07)
            for q, F, h, shares in shape.carve([view], win)[:12]:
                j, i = np.nonzero(F)
                C = np.c_[i, j] * win.cell + win.cell / 2 - win.half + win.xy
                hull = np.zeros(t.mask.shape, np.uint8)
                U = np.concatenate([kin.project(np.c_[C, np.full(len(C), TABLE + z)]) for z in (0., h)])
                cv2.fillConvexPoly(hull, cv2.convexHull(np.float32(U)).round().astype(np.int32), 1)
                hull = (hull > 0) & self.see
                o = float((hull & t.mask).sum() / max(min(hull.sum(), t.mask.sum()), 1))
                top = t.mask.copy()
                yy = np.flatnonzero(t.mask.any(1))
                top[int(yy[0] + .5 * len(yy)):] = False                        # the upper end must match: it gives the height
                o2 = float((hull & top).sum() / max((top | (hull & (np.arange(len(top))[:, None] < yy[0] + .5 * len(yy)))).sum(), 1))
                v = .5 * q + .2 * o + .3 * o2
                if best is None or v > best[0]:
                    best = (v, q, o2, F, h, win)
        return best

    def round_seeds(self, t):
        """Rims that would look like this outline from the head camera: one for every height."""
        y, x = np.nonzero(t.mask)
        u = np.array([x.mean(), y.mean()])
        half = np.ptp(np.percentile(x, (1, 99))) / 2
        a, b = np.percentile(y, (1, 99))
        out = []
        for v in ([u[1], a + .8 * half, b - .8 * half] if b - a > 1.8 * half else [u[1]]):       # a shadow may make the outline longer than the thing
            near = np.abs(y - v) < .25 * half
            w = [np.mean(x[near]) if near.any() else u[0], v]
            for h in np.arange(.03, .11, .01):
                c, e = kin.unproject(np.array(w), TABLE + h)[:2], kin.unproject(np.array(w) + [half, 0], TABLE + h)[:2]
                out.append((*c, float(np.linalg.norm(e - c)), h))
        return out

    def glance(self, xys):
        """Hold a wrist camera over the first of these spots, and the other one over a second spot if it can. Returns [(which, arm)]."""
        jobs = []
        for i, xy in enumerate(xys):
            free = [a for a in ARMS if a not in [j[1] for j in jobs]]
            if not free:
                break
            w = self.watch(xy, arms=free)
            if w and (not jobs or np.linalg.norm(np.asarray(xy) - xys[jobs[0][0]]) > .22):
                jobs.append((i, w[1], w[2]))
        jobs, _ = self.uncross(jobs, xys, lambda i, a: self.watch(xys[i], arms=(a,)))
        f = {a: (lambda a=a, q=q: (self.lower(a, q, 1.), self.hold(a, 1., 4))) for _, a, q in jobs}
        if len(jobs) == 2:
            together(self, f[jobs[0][1]], jobs[0][1], f[jobs[1][1]], jobs[1][1])
        elif jobs:
            a = jobs[0][1]
            other = "right" if a == "left" else "left"
            if np.abs(self.last()[0][other] - self.rest(other)).max() > .05:
                together(self, lambda: self.clear_off(other), other, f[a], a)
            else:
                f[a]()
        if jobs:
            yield
            self.arm = jobs[0][1] if len(jobs) == 1 else None
        return [(i, a) for i, a, _ in jobs]

    def rest(self, arm):
        return np.zeros(6)

    def clear_off(self, arm):
        self.home(arm)


    def block_spots(self):
        """Every place on the table where the head picture has the edges of a cube, best first."""
        rgb = self.picture()
        v = eyes.looks(rgb, self.light)
        unit = np.array([.05, .05, .38])                    # how unlike the table a patch of the size of a block's face is
        soft = cv2.GaussianBlur(np.float32(v), (0, 0), 5) / unit
        g = np.stack(np.meshgrid(np.arange(-.48, .49, .02), np.arange(-.33, .25, .02)), -1).reshape(-1, 2)
        u = kin.project(np.c_[g, np.full(len(g), TABLE)]).round().astype(int)
        u = u[(u >= 0).all(1) & (u[:, 0] < 640) & (u[:, 1] < 480)]
        u = u[self.see[u[:, 1], u[:, 0]]]
        ground = soft[u[:, 1], u[:, 0]]
        odd = lambda p: float(np.sort(np.linalg.norm(ground - p, axis=1))[int(.12 * len(ground))])
        fine = cv2.GaussianBlur(np.float32(v), (0, 0), 2) / unit           # for the narrow side faces: no mixing with what is next to them
        ground2 = fine[u[:, 1], u[:, 0]]
        odd2 = lambda p: float(np.sort(np.linalg.norm(ground2 - p, axis=1))[int(.12 * len(ground2))])
        usual = np.median([odd(p) for p in ground]) + 1e-6
        out = []
        for r in edges.scan(rgb, self.see, kin.HEAD, kin.HEAD.pos):
            xy = r[1:3]
            if r[0] < .1 or abs(xy[0]) > .52 or min(np.linalg.norm(xy - kin.BASE[k][:2]) for k in ARMS) > .72 or any(np.linalg.norm(xy - o.xy) < .010 for o in out):
                continue
            m = np.zeros(self.see.shape, np.uint8)
            cv2.fillConvexPoly(m, cv2.convexHull(np.float32(kin.project(shape.cube_corners(r[1:])))).round().astype(np.int32), 1)
            m = (m > 0) & self.see
            if m.sum() < 40:
                continue
            t = eyes.Thing(m, None, r[3], r[0], xy, (r[3], r[3], r[4]), np.median(v[m], 0), r[3] ** 2)
            t.cube = tuple(map(float, r[:1])) + (np.array(xy), float(r[3]), float(r[4]))
            f = np.clip(kin.project(np.array([[*xy, TABLE + r[3]]]))[0].round().astype(int), 0, [639, 479])
            o = odd(soft[f[1], f[0]])
            for a in r[4] + np.arange(4) * np.pi / 2:             # its sides are in another light than the table: they give away one that has the table's colour
                e = np.array([np.cos(a), np.sin(a)])
                c = np.r_[xy + e * r[3] / 2, TABLE + .4 * r[3]]
                if e @ (kin.HEAD.pos[:2] - c[:2]) > .5 * np.linalg.norm(kin.HEAD.pos[:2] - c[:2]):
                    f = np.clip(kin.project(c[None])[0].round().astype(int), 0, [639, 479])
                    o = max(o, .8 * odd2(fine[f[1], f[0]]))
            t.hue = np.median(np.float32(v)[(m)], 0) / unit
            t.new = min(1., o)
            t.rare = o / usual
            t.free = self.stands_free(r)
            out.append(t)
        for t in out:                                       # a printed pattern repeats: how many others of this colour look nearly as good
            t.alike = sum(o is not t and np.linalg.norm(o.xy - t.xy) > .04 and o.cube[0] > .75 * t.cube[0] and np.linalg.norm(o.hue - t.hue) < .8 for o in out)
        self.log(event="cubes", found=[dict(xy=t.xy, side=t.cube[2], score=t.cube[0]) for t in out[:14]])
        return out

    def stands_free(self, r):
        """How much what is seen right around a cube is one plain table, 0..1: a key or a printed square has more of the same around it."""
        if getattr(self, "plain_", (None,))[0] is not self.first:
            rgb = self.first
            self.plain_ = rgb, cv2.cvtColor(cv2.GaussianBlur(rgb, (0, 0), 1.2), cv2.COLOR_RGB2LAB).astype(float), whole.unlike(rgb, whole.table_area(rgb.shape), self.see)
        _, lab, u = self.plain_
        s, R = r[3], rot2(r[4])
        def hull(low, high):
            P = [np.r_[r[1:3] + R @ (np.array(q) * k * s), TABLE + z] for k, z in ((low, 0), (high, s)) for q in ((-1, -1), (-1, 1), (1, -1), (1, 1))]
            m = np.zeros(self.see.shape, np.uint8)
            cv2.fillConvexPoly(m, cv2.convexHull(np.float32(kin.project(np.array(P)))).round().astype(np.int32), 1)
            return m > 0
        ring = hull(1., .8) & ~hull(.62, .62) & self.see
        if ring.sum() < 20:
            return .5
        v = lab[ring]
        plain = float((np.linalg.norm((v - np.median(v, 0)) * [.6, 1, 1], axis=1) < 14).mean())
        return float(np.clip(plain / .7, 0, 1) * np.clip((1.8 - np.median(u[ring])) / 1.2, .2, 1))

    final = False

    def worth(self, c):
        """How much this looks like a block. A real one shows its edges in both pictures, a chance pattern mostly in one."""
        if hasattr(c, "pair"):
            return (c.pair[0] + min(c.pair[4])) / 2 * c.like + .12 * getattr(c, "free", .5) + .04 * c.new + .03 * np.clip(np.log2(c.rare) - 1, -1, 2) - .02 * getattr(c, "echo", 0) - .012 * min(4, max(0, getattr(c, "alike", 0) - 1)) - .04 * (getattr(c, "alike", 0) > 30) - .25 * max(0., 1.05 - c.rare)      # (what looks just like the table is rather a piece of its pattern)
        return (c.cube[0] - .1) * c.like + .2 * c.new + .2 * getattr(c, "free", .5) - .3 * self.final              # not seen from close by: a guess, good enough to go and look

    def pick_blocks(self, C, n, colors):
        """The n candidates that look most like cubes and are all of one size (and of these colours)."""
        val = self.worth
        P = [c for c in C if hasattr(c, "pair") and c.rare < 1.3]
        for c in P:                                         # coloured like the table, and many places look just as good: that is a pattern
            c.echo = min(4, max(0, sum(np.linalg.norm(o.pair[1] - c.pair[1]) > .03 and o.pair[0] > .8 * c.pair[0] for o in P) - 1))
        side = lambda c: c.pair[2] if hasattr(c, "pair") else c.cube[2]
        where = lambda c: c.pair[1] if hasattr(c, "pair") else c.cube[1]
        C = sorted((c for c in C if not getattr(c, "bad", False) and c.like > .25), key=lambda c: -val(c))
        best = (-9, None, [])
        for s in sorted({round(side(c), 3) for c in C[:12]}) if not self.one_side else [self.one_side - .0015]:
            G = [c for c in C if abs(np.log(side(c) / s)) < (.09 if hasattr(c, "pair") else .15)]
            if colors:
                per = [sorted((c for c in G if color_score(c.color, w) > .25), key=lambda c: -val(c) * color_score(c.color, w))[:4] for w in colors]
                sets = [g for g in itertools.product(*per) if all(np.linalg.norm(where(p) - where(q)) > .93 * s for p, q in itertools.combinations(g, 2))] if all(per) else []
                if not sets:
                    continue
                f = lambda g: sum(val(c) * color_score(c.color, w) for c, w in zip(g, colors))
                got = list(max(sets, key=f))
                m = f(got) / n
            else:
                got = []
                same = lambda c: val(c) - .5 * max(0., abs(np.log(side(c) / s)) - .02)               # and rather of exactly this size
                left, m = [c for c in G], 0.
                beside = lambda c: .08 * any(np.linalg.norm(where(c) - where(o)) < 1.35 * s for o in got)          # right next to one: rather its shadow or its side than another
                while left and len(got) < n:
                    c = max(left, key=lambda c: same(c) - beside(c))
                    left.remove(c)
                    if all(np.linalg.norm(where(c) - where(o)) > .93 * s for o in got):
                        m += (same(c) - beside(c)) / n
                        got.append(c)
            if m > best[0]:
                best = (m, s, got)
        return best

    def find_cubes(self, np_, T, n, used=()):
        """Cubes of one size: the head camera proposes places, a close-up of each decides."""
        if not hasattr(self, "small"):
            self.small = self.block_spots()
        C = [c for c in self.small if not any(c is u for u in used)]
        for c in C:
            c.like = max(color_score(c.color, w) for w in ([np_.color] if isinstance(np_.color, str) else np_.color)) if np_.color else 1.
        colors = None if np_.color is None or isinstance(np_.color, str) else np_.color
        want, sure = n or 3, .325
        head = edges.Shot(self.first, self.see, kin.HEAD)
        for look in range(10):
            m, s, best = self.pick_blocks(C, want, colors)
            todo = [c for c in best if not hasattr(c, "pair")]
            if not todo:
                if self.t > 150:
                    break
                if len(best) == want and min(c.pair[0] for c in best) > sure:
                    next_ = max([self.worth(c) for c in C if hasattr(c, "pair") and all(np.linalg.norm(c.pair[1] - o.pair[1]) > .8 * o.pair[2] for o in best)], default=0)
                    maybe = max([(c.cube[0] + .02 + .1 * getattr(c, "free", .5)) * c.like - .25 * max(0., 1.05 - c.rare) for c in C if not hasattr(c, "pair") and not getattr(c, "bad", False)], default=0)      # one not looked at yet could be as good as it seems from afar
                    if min(map(self.worth, best)) > max(next_ + .03, maybe) or self.t > 120:
                        break
                todo = [c for c in C if not hasattr(c, "pair") and not getattr(c, "bad", False) and c.cube[0] > .16 and c.like > .25]       # not convincing yet: look at the next ones
                if todo:
                    k = max(todo, key=lambda c: c.cube[0] + .2 * c.new + .2 * getattr(c, "free", .5))
                    todo = [k] + [c for c in todo if np.linalg.norm(c.cube[1] - k.cube[1]) > .10][:1]
                if not todo:
                    break
            if look > 3 and self.see is not self.clear and self.clear is not None and not used and not getattr(self, "looked_again", False) and len(best) == want and min(c.pair[0] if hasattr(c, "pair") else c.cube[0] for c in best) < .25:
                break                                       # perhaps a parked arm hides one: do not go on looking at poor places
            jobs = yield from self.glance([c.cube[1] for c in todo])
            if not jobs:
                todo[0].bad = True
                continue
            for i, arm in jobs:
                V, rgb = self.wrist_view(arm), self.picture(f"cam_{arm}_wrist")
                see = V.see & ~cv2.dilate((FINGERS[..., ARMS.index(arm)] > 0).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
                shots = {}
                for c in C:
                    p = np.r_[c.cube[1], TABLE + .015]
                    u = V.cam.project(p)
                    if V.cam.depth(p) < .05 or not (25 < u[0] < 615 and 25 < u[1] < 455):
                        continue
                    w = int(round(np.linalg.norm(V.cam.project(p + [.035, 0, 0]) - u) / 12)) * 12
                    if w not in shots:
                        shots[w] = edges.Shot(rgb, see, V.cam, width=w)
                    q = edges.both([head, shots[w]], (*c.cube[1], *c.cube[2:]))
                    if min(q[5]) < -.5 or np.linalg.norm(np.array(q[1:3]) - c.cube[1]) > .02:                 # hidden, or it slid to something else
                        if c is todo[i]:
                            c.bad = True
                        continue
                    if not hasattr(c, "pair") or q[0] > c.pair[0]:
                        c.pair = (q[0], np.array(q[1:3]), q[3], q[4], q[5])
                    if c is todo[i] or q[0] > .25:
                        self.log(event="checked", at=q[1:3], score=q[0], each=q[5], side=q[3])
                if not hasattr(todo[i], "pair"):
                    todo[i].bad = True
        self.final = True
        m, s, best = self.pick_blocks(C, want, colors)
        self.final = False
        if (len(best) < want or min(c.pair[0] if hasattr(c, "pair") else 0 for c in best) < .3) and self.see is not self.clear and self.clear is not None and not used and not getattr(self, "looked_again", False):
            self.log(event="poor_blocks", score=[c.pair[0] if hasattr(c, "pair") else None for c in best])       # the parked arms may hide one: take them away and look again
            self.looked_again = True
            self.aside()
            yield
            self.see = self.clear
            T[:] = self.survey()
            self.table = T
            old = [c for c in C if hasattr(c, "pair")]
            self.small = old + [c for c in self.block_spots() if all(np.linalg.norm(c.cube[1] - o.pair[1]) > .012 for o in old)]
            return (yield from self.find_cubes(np_, T, n, used))
        out = []
        for c in best:
            f, xy, side, yaw = c.pair[:4] if hasattr(c, "pair") else c.cube
            side += .0015                                   # the edges of real blocks are rounded a little
            g = (np.arange(int(round(side / .0015))) + .5) * .0015 - side / 2
            P = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
            co, si = np.cos(yaw), np.sin(yaw)
            o = Solid(np.array(xy), P @ np.array([[co, si], [-si, co]]), side)
            o.size, o.yaw, o.fit, o.thing = (side, side), yaw, min(.98, .56 + .8 * f), c          # on the scale of the other fits
            out.append(o)
        if out:                                             # one size for all
            side = float(np.median([o.height for o in out]))
            for o in out:
                o.height = side
        self.log(event="blocks", at=[o.xy for o in out], side=[o.size[0] for o in out], fit=[o.fit for o in out], value=m)
        return out if len(out) >= min(2, want) else []

    def taken(self, s):
        """Did the picture change where this thing stood? None if that place is not in view."""
        (a, sa), (b, sb) = self.before, (self.first, self.see)
        h = cv2.erode(self.silhouette(s).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        h &= sa & sb
        if h.sum() < 30:
            return None
        d = (eyes.looks(a, self.light) - eyes.looks(b, self.light))[h] / [.05, .05, .38]
        return float(np.percentile(np.linalg.norm(d, axis=1), 60))

    def restack(self, np_, T, S, site, base_yaw):
        """After stacking blocks: one that never left its place was no block. Look for the right one and put it on top."""
        real, moved = [S[0]], S[1:]
        for _ in range(2):
            self.aside()
            yield
            self.see = self.clear
            T = self.table = self.survey()
            was = [copy.copy(s) for s in moved]
            for s in was:                                    # (s.xy may be a place where it was handed over)
                s.xy = np.array(s.thing.pair[1]) if hasattr(s.thing, "pair") else s.xy
            v = [self.taken(s) for s in was]
            e = []                                          # are the edges of the block still to be seen where it stood?
            for s in moved:
                row = [[*(s.thing.pair[1] if hasattr(s.thing, "pair") else s.xy), s.height - .0015, s.yaw]]
                a_, b_ = (float(edges.refine(p, m, kin.HEAD, kin.HEAD.pos, [np.r_[0., row[0]]], size=row[0][2])[0][0]) for p, m in (self.before, (self.first, self.see)))
                e.append((a_, b_))
            false = [s for s, k, (a_, b_) in zip(moved, v, e) if k is not None and k < 4 and b_ > .75 * a_ or getattr(s.thing, "empty", False)]
            self.log(event="taken", edges=e, change=v, false=[s.xy for s in false])
            real += [s for s in moved if not any(s is f for f in false)]
            if not false:
                return
            for s in false:                               # a good fit that is still there: the fingers missed it, so look and try again
                s.thing.empty = False
                if s.fit > .85 and not hasattr(s.thing, "missed"):
                    s.thing.missed = True
                    s.thing.__dict__.pop("pair", None)
                else:
                    s.thing.bad = True
            away = [(s.xy, .02) for s in real + [f for f in false if f.thing.__dict__.get("bad")]] + [(np.asarray(site), .05)]
            ok = lambda c: not getattr(c, "bad", False) and all(np.linalg.norm(c.cube[1] - p) > r for p, r in away)
            old = [c for c in self.small if ok(c) and (hasattr(c, "pair") or hasattr(c, "missed"))]
            self.small = old + [c for c in self.block_spots() if ok(c) and all(np.linalg.norm(c.cube[1] - o.cube[1]) > .015 for o in old)]
            self.one_side, self.looked_again, self.before = float(np.median([s.height for s in real])), True, self.snap
            moved = yield from self.find_cubes(np_, T, len(false))
            z = sum(s.height for s in real)
            for s in moved:
                self.move(s, site, (base_yaw - s.yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4, z)
                z += s.height
                yield
                if getattr(getattr(s, "thing", None), "empty", False):
                    z -= s.height
            if not moved:
                return

    def measure(self, xy, views, thing=None):
        win = shape.Window(xy, .10)
        both = [views] + ([[v.alt for v in views]] if all(hasattr(v, "alt") for v in views) else [])

        def near(F):                 # the head camera cannot be wrong by more than this
            j, i = np.nonzero(F)
            m = np.array([i.mean(), j.mean()]) * win.cell + win.cell / 2 - win.half
            return np.hypot(*m) < .035 + .15 * np.ptp(i) * win.cell
        c = sorted((k for V in both for k in shape.carve(V, win) if near(k[1])), key=lambda k: -k[0])
        if thing is not None and thing.mask is not None and getattr(thing, "kind", "vessel") == "vessel":          # something round and open, too wide for the fingers?
            seeds = [p for p in self.round_seeds(thing) if 2 * p[2] > WIDEST + .01]
            got = [shape.rim_edge(views, p, 1.) for p in seeds[1::2]]
            Z = np.array(seeds or [(9, 9, 9, 9)])
            got = [k for k in got if .02 < k[3] < .12 and np.hypot(np.linalg.norm(k[1] - Z[:, :2], axis=1), Z[:, 3] - k[3]).min() < .03 and k[2] > .85 * Z[:, 2].min()]
            got = max(got, key=lambda k: k[0], default=None)
            if got and got[0] > .62 and len(views) > 1 and (not self.varied or self.cup_like(thing, *got[1:])):
                e, m, rad, top = got
                w = np.linspace(0, 2 * np.pi, 40, endpoint=False)
                pts = np.concatenate([np.c_[np.cos(w), np.sin(w)] * rad * k for k in (1, .8, .6, .4, .2)])
                s = Solid(m, pts, top)
                s.rim, s.size, s.yaw, s.fit = True, (2 * rad, 2 * rad), 0., e
                self.log(event="rim", xy=m, radius=rad, height=top, edge=e, seeds=1)
                return s
        q, F, h, shares = c[0] if c else (0., None, 0., [])
        lathe = None
        if thing is not None and thing.mask is not None and len(views) == 2 and q < .86 and self.stature(thing)[1] > .035:
            b = self.alone(views[1], thing)
            if b is not None:
                m = np.argwhere(b[3]).mean(0)[::-1] * b[5].cell + b[5].cell / 2 - b[5].half + b[5].xy
                if np.linalg.norm(m - xy) > .08:                   # that is its neighbour
                    self.log(event="neighbour", at=xy, xy=m)
                    b = None
            if b is not None and b[1] > .7 and b[2] > .5 and b[0] > .5 * q + .33:
                self.log(event="close_up_only", at=xy, vote=b[0], fit=b[1], top=b[2], both=q)
                q, F, h, win = b[1], b[3], b[4], b[5]
                shares = []
        if thing is not None and thing.mask is not None and len(views) >= 2 and (self.upright or (q < .87 or not shares) and self.stature(thing)[1] > .045):     # no straight column: perhaps something turned on a lathe
            mid = np.asarray(xy, float) if F is None else np.argwhere(F).mean(0)[::-1] * win.cell + win.cell / 2 - win.half + win.xy
            if self.varied and thing.base is None and len(views) == 2:           # its own outline from above, as high as it looks; one view that agrees clearly is enough
                others = cv2.dilate((self.head.fg & ~thing.mask).astype(np.uint8), np.ones((3, 3))) > 0
                b = shape.turned([shape.View(kin.HEAD, thing.mask, self.head.see & ~(others & ~thing.mask)), views[1]], self.stand(thing), top=float(np.clip(self.stature(thing)[1] + .06, .17 if self.upright else .10, .32)))
                if b is not None and b[0] <= .75 and max(b[4]) >= .8 and (b[4][0] > .5 or self.upright and b[4][1] >= .8) and len(b[2]) > 3 and not (getattr(self, "careful", False) and min(b[4]) < .1):          # (one view that rules it out is enough against it)
                    b = (.75, *b[1:])
            else:
                b = shape.turned(views, mid)
            if b is not None and b[0] > .7 and len(b[2]) > 3:
                lathe = float(b[3][-1]) + .005, float(b[2].max())
                hold = shape.hold(b[2], b[3], lathe[0], WIDEST) if lathe[0] > .06 else 0

            def higher(b, i):
                """Held just above its middle a small thing swings: half a step higher, where it is still about as wide."""
                r, z = b[2], b[3]
                return float(z[i] + (.5 * (z[i + 1] - z[i]) if 0 < i < len(z) - 1 and lathe[0] < .09 and r[i + 1] > .85 * r[i] else 0))
            odd = False
            if lathe and self.upright and F is not None:                    # a column with an impossible foot: two in one, or its far side only guessed
                _, l, w, _ = shape.box(F, win)
                odd = l > 1.45 * w and l > .06 or w > .07 and l > .095
            if lathe and not self.empty_there(xy) and (q < .87 or not shares or b[0] > q - .09 or odd):
                e, m, r, z, sh = b
                k = int(np.flatnonzero(r >= .8 * r.max())[-1])                # it can be held up to where it gets narrow
                w = np.linspace(0, 2 * np.pi, 40, endpoint=False)
                s = Solid(m, np.concatenate([np.c_[np.cos(w), np.sin(w)] * r[hold or k] * f for f in (1, .85, .7, .55, .4, .25, .1)]), float(z[k]))
                s.size, s.yaw, s.fit = (2 * float(r.max()), 2 * float(r[hold or k])), 0., .87 + .1 * (e - .7) / .3
                s.lathe, s.hold, s.disc = lathe, higher(b, hold), True
                s.top = lathe[0]
                s.profile = np.asarray(z, float), np.asarray(r, float)
                s.backed = float(np.mean(sh)), float(q), float(np.min(sh))            # how well the pictures agree with it, and with a straight column; the worst of them
                self.log(event="turned", at=xy, xy=m, height=z[k], top=z[-1], radius=r, score=e, shares=sh, column=q, moved=float(np.linalg.norm(m - mid)))
                return s
        if F is None:
            self.log(event="nothing_there", at=xy)
            return None
        j, i = np.nonzero(F)
        P = np.c_[i, j] * win.cell + win.cell / 2 - win.half + win.xy
        s = Solid(P.mean(0), P - P.mean(0), max(h, .004))
        _, l, w, yaw = shape.box(F, win)
        s.size, s.yaw, s.fit = (l, w), yaw, q
        if lathe:
            s.lathe, s.hold = lathe, higher(b, hold)
            s.top = lathe[0]
        s.other = [(k[0], k[1], k[2], win) for k in c] if any(k[1] is F for k in c) else []
        if min(l, w) > WIDEST and max(l, w) < 1.45 * min(l, w) and h > .012 and getattr(thing, "kind", "figure" if self.upright else "vessel") == "vessel":     # too wide for the fingers: a bowl is held by its rim
            f, c, rad, top = max((shape.round_fit(V, s.xy, (l + w) / 4, h) for V in both), key=lambda k: k[0])
            e, c2, rad2, top2 = shape.rim_edge(views, (*c, rad, top))
            if e > .55:
                f, c, rad, top = max(f, e), c2, rad2, top2
            if f > .62 and top > .02 and (not self.varied or thing is None or thing.mask is None or self.cup_like(thing, c, rad, top)):
                s.rim, s.xy, s.size, s.height = True, c, (2 * rad, 2 * rad), top
                self.log(event="rim", xy=c, radius=rad, height=top, fit=f, edge=e)
        self.log(event="measured", at=xy, xy=s.xy, height=h, size=(l, w), yaw=yaw, fit=q, shares=shares)
        if self.upright and thing is not None and thing.mask is not None and thing.base is None and q > .6 and not lathe:       # its foot is clear but not its height: believe the head camera about that
            r, tall = self.stature(thing)
            if tall > .045 and s.height < .4 * tall and .6 < (l + w) / 4 / r < 1.5 and l < 1.8 * w:         # (a long foot: it lies, pointing away from the camera)
                self.log(event="taller", was=s.height, now=.65 * tall)
                s.height = .65 * tall
        return s

    # ---------- meaning ----------
    def pick_out(self, np_, T, n=None, used=(), move=True):
        """The things a noun phrase talks about. move: they must fit between the fingers."""
        if self.crowded and np_.kind == "block" and not np_.words:
            if not hasattr(self, "small"):
                self.small = self.block_spots()
            T = self.small
        n = n or np_.count
        S = []
        for t in T:
            if any(t is u or t.base is u or u.base is t for u in used):
                continue
            s = kind_score(t, np_.kind, not np_.words)
            if np_.kind == "block" and not np_.words and s > .02:
                if not hasattr(t, "cube"):
                    t.cube = shape.cube_fit(t.mask, kin.HEAD, t.xy, .035, self.see)
                s = min(s ** .3, 1.) * float(np.clip((t.cube[0] - .55) / .35, .05, 1)) * float(np.exp(-(max(.022 - t.cube[2], 0, t.cube[2] - .055) / .01) ** 2))
            if move and min(np.linalg.norm(t.xy - kin.BASE[k][:2]) for k in ARMS) > .70:        # no hand gets there
                s *= .2
            if move and t.axes[1] > WIDEST + .003 and np_.kind != "vessel":
                s *= .1
            if np_.color:
                s *= color_score(t.color, np_.color)
            S.append((s, t))
        S.sort(key=lambda v: -v[0])
        good = [v for v in S if v[0] > .25]
        differ = "differ" in str(self.obs.get("instruction", "")).lower() if self.obs else False        # "with different textures": looks say nothing
        if n and n > 1 and len(good) > n and not np_.color:       # "the three blocks": the n that look most alike, on the table or on pads
            def odd(c):
                ids = {id(v[1]) for v in c}
                a = np.array([[*((np.log(v[1].cube[2]),) * 2 if hasattr(v[1], "cube") else np.log(v[1].axes[:2])), .3 * v[1].fit, *(.5 * v[1].color[:2] * (not differ))] for v in c])
                return (1.2 if self.crowded else 1) * a.std(0).sum() - (1. if self.crowded else .6) * np.mean([v[0] for v in c]) + .12 * np.mean([v[1].base is not None for v in c]) + .5 * np.std([v[1].base is not None for v in c]) + 9 * any(id(v[1].base) in ids for v in c)
            good = list(min(itertools.combinations(good[:14 if self.crowded else 12], n), key=odd))
        else:
            ok = {id(t) for _, t in good}
            S = [(s, t) for s, t in S if t.base is None or id(t.base) not in ok]        # rather the whole thing than a print on it
            good = [v for v in S if v[0] > .25]
        return [t for _, t in (good if n is None else (good + [v for v in S if v not in good])[:n])]

    def spot(self, size, avoid, near=(0, -.12)):
        """A free place on the table for something of this size, close to `near`."""
        best = None
        for x in np.arange(-.36, .361, .02):
            for y in np.arange(-.24, .061, .02):
                room = min([np.hypot(x - o[0], y - o[1]) - o[2] for o in avoid], default=9) - size / 2
                if room > .03:
                    c = np.hypot(x - near[0], y - near[1]) + 3 * max(0., .075 - room)          # an open hand needs room too
                    if best is None or c < best[0]:
                        best = (c, np.array([x, y]))
        return None if best is None else best[1]

    # ---------- acting ----------
    def run(self, text):
        acts = words.named(words.read(text))
        self.log(event="read", text=text, acts=[repr(a) for a in acts])
        if self.belt_wanted(text):                            # things that ride past: a matter of its own
            yield from self.on_belt(text)
            return
        A = self.decants(acts)                                # several pours: planned as one
        if A and (yield from self.do_decant(A, acts)):
            return
        A = self.separate(acts)
        if A:
            yield from self.do_each(A)
            return
        A = self.pack(acts, text)
        if A:
            yield from self.do_pack(*A)
            return
        A = self.nests(acts, text)
        if A and (yield from self.do_nest(A)):                # each thing into the recess it fits
            return
        A = self.fill_upright(acts, text)
        if A:
            yield from self.do_upright(*A)
            return
        T = self.survey()
        edge = cv2.dilate((~self.see).astype(np.uint8), np.ones((5, 5))) > 0
        rim = lambda m: m & (cv2.erode(m.astype(np.uint8), np.ones((3, 3))) == 0)
        hidden = [t for t in T if t.base is None and (rim(t.mask) & edge).sum() > .12 * rim(t.mask).sum() and t.xy[1] > -.28 and max([kind_score(t, w.kind, not w.words) for a in acts for w in a.things] or [0]) > .25]
        if all(w.kind == "block" and not w.words and a.do == "stack" for a in acts for w in a.things):
            hidden = []                          # the shape of a block is known, a part of it is enough
        if any(a.do in ("repeat", "wait") for a in acts):               # somebody else is at work: keep still
            hidden = []
        if hidden and self.clear is not None:                 # the parked arms hide a part of something: take them away and look again
            self.log(event="hidden", at=[t.xy for t in hidden])
            self.aside()
            yield
            self.see = self.clear
            T = self.survey()
        if any(w.kind == "block" and not w.words for a in acts for w in a.things) and len([t for t in T if t.base is None]) > 7 and self.clear is not None:           # a crowded table: see all of it
            self.crowded = True
            self.log(event="crowded", things=len(T))
            for t in T:                              # how high they are is not known: at most about as high as wide, unless they look taller
                if t.base is None and t.area > 1.5e-4:
                    r, h = self.stature(t)
                    self.clutter += self.footprint(t, r, max(h, min(1.6 * r, .08)))
            if self.see is not self.clear:
                self.aside()
                yield
                self.see = self.clear
                T = self.survey()
                if len([t for t in T if t.base is None]) <= 7:              # some of it belonged to the parked arms: it is not crowded at all
                    self.crowded, self.clutter = False, []
                    self.log(event="not_crowded", things=len(T))
        if not any(w.kind in ("block", "vessel") for a in acts for w in a.things):
            self.upright = True
            T = self.join(T)
        self.table = T
        for a in acts:
            if a.each:                       # "... after each move": done inside the other actions
                continue
            do = getattr(self, "do_" + a.do, None)
            if do is None:
                self.log(event="cannot", do=a.do)
                continue
            if self.tightens(a, text) and (yield from self.do_tighten(text)):      # rings over posts of the same colour, then turned down
                self.turned_it = True
                continue
            if self.fits(a, text) and (yield from self.do_fit(a, acts, text)):          # a small thing into a tight opening
                continue
            yield from do(a, T, acts)
        if getattr(self, "stay", False):                     # what was picked up stays in the hand
            self.hold(self.arm or "left", self.last()[1][self.arm or "left"], 5)
            return
        self.home(*[x for x in ARMS if np.abs(self.last()[0][x]).max() > .01] or ARMS[:1])

    def move(self, s, dst, dyaw=0., z1=0., over=0., **k):
        """over: height of a thing at dst that s is put over or nests in."""
        direct, easy = k.pop("_relay", False), k.pop("easy", False)
        same = copy.copy(s), np.array(dst, float), dyaw, z1, over, dict(k)
        if getattr(s, "rim", False):
            g = self.plan_rim(s, dst, z1, k.get("near", ()), k.get("near1", ()))
        else:
            if over:
                k["lift"] = max(.03, over + .008)
            g = self.plan(s, dst, dyaw, z1, low=True, **k)             # as low as it goes; the rehearsal says whether that is high enough
            if g is None and self.varied and z1 > .06:                 # far out the arm does not reach that high: rise on the way
                ways = [v for u in ((.05,) if self.exact is None else (.14, .11, .08, .05)) for v in [self.plan(s, dst, dyaw, z1, low=True, rise=u, **k)] if v is not None]
                if not ways and self.exact is not None:               # better a little askew than put down once more on the way
                    self.swerve = (0., .07, -.07, .14, -.14)
                    ways = [v for u in (.11, .05) for v in [self.plan(s, dst, dyaw, z1, low=True, rise=u, **k)] if v is not None]
                    self.swerve = (0.,)
                g = ways[0] if ways else None
                if len(ways) > 1:                                   # as high as it reaches before it sets out: there may be something on the way
                    g["more"] = g["more"][:4] + [w for v in ways[1:] for w in [v] + v["more"][:4]]
                self.log(event="rises", ok=g is not None, src=s.xy, dst=dst)
            if g is not None or k.get("near"):
                near, two = [*k.get("near", ()), *(o for o in k.get("near1", ()) if not any(o is v for v in k.get("near", ())))], lambda v: [v] + v["more"][:9 if self.exact is None else 24]
                g = self.rehearse(s, two(g), near) if g is not None else None
                if g is None or g["hits"]:           # something is in the way: pass higher
                    up = sorted((w for v in (self.plan(s, dst, dyaw, z1, low=True, **{**k, "lift": u}) for u in (.09, .14, .20)) if v is not None for w in two(v)), key=lambda v: v["cost"])
                    g = min([v for v in [g] + ([self.rehearse(s, up, near)] if up else []) if v is not None], default=None, key=lambda v: v["cost"] + v.get("harm", 0.))
                if g is not None and g["hits"] and not (easy and self.exact is not None):                   # go around
                    r = self.rehearse(s, self.around([g] + up[:2]), near)
                    if r is not None and r.get("harm", 0.) < .7 * g.get("harm", 0.):
                        g = r
                        self.log(event="around", via=g["via"], depth=g["hits"])
        self.depth = 1. if g is None else g.get("hits", 0)                   # how deep the best way found goes into something
        if easy and (g is None or g.get("hits", 0) > (.003 if easy is True else easy)):
            return False
        if (g is None or g.get("hits", 0) > (.03 if self.crowded else .012)) and not direct:            # (how high the clutter stands is only guessed)
            way, lay = self.relay(s, np.asarray(dst, float), dyaw, z1, over, k), (s.pts, getattr(s, "yaw", None), getattr(s, "ridge", None))
            g = way or g
            if way is not None:                                    # what is left to do starts from where it was put down; for whoever asked it is turned by dyaw, however it got there
                same = copy.copy(s), same[1], dyaw - s.spun, *same[3:]
                if s.spun:
                    s.pts = lay[0] @ rot2(-s.spun).T
                    if lay[1] is not None:
                        s.yaw = lay[1] - s.spun
                    if lay[2] is not None:
                        s.ridge = rot2(-s.spun) @ np.asarray(lay[2])[:2]
            if g == "later":
                self.trying = None
                return True
        if g is not None and g.get("hits"):
            self.log(event="brushes", depth=g["hits"], src=s.xy)
        if g is None:
            self.log(event="no_plan", src=s.xy, dst=dst)
            return False
        self.carry(g)
        self.came_empty = False
        self.moved(s.xy, dst)
        s.placed = g
        self.trying, self.last_g = (g["arm"], same, None), g
        r = max(s.size) / 2 if hasattr(s, "size") else np.hypot(*s.pts.T).max()
        self.built = [b for b in self.built if np.linalg.norm(b[0] - s.xy) > .02] + [(np.array(dst, float), r, z1 + high(s))]
        return True

    brief = None

    def engaged(self, arm):
        """Is something in this hand, or about to be, in what is still queued?"""
        return bool(self.queue) and (self.g[arm] < .02 or any(g[arm] < .02 for _, g in self.queue))

    def empty_there(self, xy):
        """Did the hand close on nothing here, high above the table? Then what looked like something standing is something low."""
        return sum(np.linalg.norm(np.asarray(xy, float)[:2] - p) < .06 for p in getattr(self, "empties", ())) > int(bool(self.upright))

    def nothing_held(self, obs):
        """The fingers closed, and they closed on nothing: up again, look for the thing and try again."""
        v, g = getattr(self, "trying", None), getattr(self, "last_g", None)
        if not v or v[2] is None or self.t - v[2] < 8 or self.mends > 3 or self.clear is None or getattr(v[1][0], "rim", False):
            return
        open_ = float(np.ravel(obs["state"][f"{v[0]}_ee_joint_state"])[0])
        if g["width"] < (.006 if g.get("turns") else .014) or open_ > .002:                   # (an empty hand closes all the way: whatever keeps the fingers apart, however thin, is held)
            return
        arm = v[0]
        self.log(event="nothing_held", at=g["src"], width=g["width"], fingers=open_)
        self.came_empty = True
        self.void_ = [*getattr(self, "void_", ()), (np.asarray(g["src"], float)[:2].copy(), g["tip"])]
        if g["tip"] > .05:
            self.empties = [*getattr(self, "empties", ()), np.asarray(g["src"], float)[:2].copy()]
        if (self.upright or getattr(self, "cramped", False)) and g["tip"] > .022:                  # perhaps the fingers closed above it, or where it is thin: lower next time
            self.lower_ = [*self.lower_, (np.asarray(g["src"], float).copy(), .35 * g["tip"])]
        v[1][0].slid = [*getattr(v[1][0], "slid", ()), np.asarray(g["M0"])[:, 1]]
        if g.get("turns") or getattr(self, "cramped", False):                                    # not the same way again, neither now nor after the next look
            self.refused.append((np.asarray(g["src"], float), g["M0"]))
        at, later = np.asarray(g["src"], float)[:2].copy(), False
        if self.brief is not None:                            # so many things: twice is enough for now, the others first
            self.brief.append(at)
            later = sum(np.linalg.norm(at - p) < .07 for p in self.brief) > 1
            if later:
                self.log(event="later", at=at)
        else:
            self.mends += 1
        if self.engaged("right" if arm == "left" else "left"):          # the other hand is carrying something: let it finish
            self.trying = None
            if not later:
                self.mend = self.once_more(np.asarray(g["src"], float).copy(), v[1], None)
            return
        self.queue, self.g = [], {**self.g, arm: 0.}
        p, M = kin.fk(arm, self.q[arm])[:2]
        for u in (.10, .06, .03):
            if kin.ik(arm, p + [0, 0, u], M, self.q[arm])[1] < .004:
                self.line(arm, p + [0, 0, u], M, 1., .02)
                break
        self.trying = None
        if later:
            return
        if getattr(self, "afresh", False):                    # the next look at all of them will show where it is
            self.home(arm)
            return
        if self.crowded and hasattr(getattr(v[1][0], "thing", None), "cube"):        # among so much else it was rather no block at all, or it lies otherwise than it looked
            v[1][0].thing.empty = True
            self.home(arm)
            return
        if getattr(v[1][0], "shows", None) is not None:      # its colour is known: make_sure() finds it wherever it went
            self.gone = True
            return
        self.mend = self.once_more(np.asarray(g["src"], float).copy(), v[1], None)

    def slides(self, obs):
        """A thing slowly squeezes out of the fingers when they hold it where it gets narrower: they go on closing. Back the way it came, down again, and lower next time."""
        v, g, s = getattr(self, "trying", None), getattr(self, "last_g", None), getattr(self, "grasp", None)
        if v and v[2] is not None and self.t - v[2] >= 8 and self.upright and g and g.get("tip", 0) > .022 and not getattr(v[1][0], "rim", False) and (s is None or s["g"] is not g):
            s = self.grasp = dict(g=g, v=v, t=self.t, w=None, trail=[])
        if not s:
            return
        w = .044 * float(np.ravel(obs["state"][f"{s['v'][0]}_ee_joint_state"])[0])
        if s["w"] is None or self.t - s["t"] <= 5:
            s["w"] = w
        s["ws"] = [*s.get("ws", ()), (self.t, w)][-4:]
        arm, gone = s["v"][0], s["w"] - w
        if self.t - s["t"] > 40 or self.g[arm] > .02 or w < .5 * s["w"]:
            self.grasp = None if self.t - s["t"] > 40 else s
            return
        if gone < .0006 or getattr(self, "slid_", 0) > 2 or self.engaged("right" if arm == "left" else "left"):
            return
        (t0, w0), ahead = s["ws"][0], next((i for i, (_, h) in enumerate(self.queue) if h[arm] > .02), len(self.queue))
        if (rate := (w0 - w) / max(self.t - t0, 1)) * ahead + gone < .003:          # it only settles between the pads: it will still be there when it is put down, and going back costs more
            self.log(event="settles", at=g["src"], tip=g["tip"], by=gone, rate=rate, ahead=ahead)
            return
        self.slid_ = getattr(self, "slid_", 0) + 1
        self.log(event="slides", at=g["src"], tip=g["tip"], by=gone, back=len(s["trail"]))
        self.lower_ = [*self.lower_, (np.asarray(g["src"], float).copy(), .015)]
        self.queue = [(q, {**h, arm: 0.}) for q, h in s["trail"][::-1]]
        M = kin.fk(arm, self.last()[0][arm])[1]
        self.hold(arm, 0., 2)
        og = grip(g["width"] / 2 + self.MARGIN)
        self.hold(arm, og, 6)
        p = kin.fk(arm, self.last()[0][arm])[0]
        self.line(arm, p - M[:, 0] * self.BACK, M, og, .012)
        self.off(arm)
        self.trying = self.grasp = None
        self.mend = self.once_more(np.asarray(g["src"], float).copy(), s["v"][1], None)

    def act(self, obs, n):
        self.nothing_held(obs)
        self.slides(obs)
        out = super().act(obs, n)
        s = getattr(self, "grasp", None)
        if s:
            s["trail"] += [({"left": o["left_arm_joint_state"], "right": o["right_arm_joint_state"]}, {"left": float(o["left_ee_joint_state"][0]), "right": float(o["right_ee_joint_state"][0])}) for o in out]
        v = getattr(self, "trying", None)
        if v and self.g[v[0]] < .02:                          # the fingers have been closed for a while: it reached the thing
            self.trying = (v[0], v[1], self.t) if v[2] is None else v if self.t - v[2] < 14 else None
        return out

    def bumped(self, q, off):
        """Something that was not seen stopped the hand on its way down to a thing: remember it, go back up and come another way."""
        v = getattr(self, "trying", None)
        if not v or np.abs(off[v[0]]).max() < .12 or getattr(self, "bumps_", 0) > 3:
            return
        if self.engaged("right" if v[0] == "left" else "left"):
            return
        self.bumps_ = getattr(self, "bumps_", 0) + 1
        arm, (s, dst, dyaw, z1, over, k), _ = v
        g = self.last_g
        self.refused.append((np.asarray(g["src"], float), g["M0"]))
        self.stops = [*getattr(self, "stops", ()), (np.asarray(g["src"], float), np.asarray(g["M0"])[:, 0])]            # not from that side again
        p, M = kin.fk(arm, q[arm])[:2]
        self.queue, self.q, self.g = [], q, {**self.g, arm: 1.}
        self.clutter.append((p[:2].copy(), .03, max(.02, p[2] - TABLE + .01)))
        self.log(event="something_there", at=p)
        for u in (.10, .06, .03):
            if kin.ik(arm, p + [0, 0, u], M, q[arm])[1] < .004:
                self.line(arm, p + [0, 0, u], M, 1., .02)
                break
        self.trying = None
        if getattr(self, "cramped", False) and hasattr(s, "ridge"):             # it may be turned as one likes: all the ways anew from the next look
            self.came_empty = True
            return
        self.move(s, dst, dyaw, z1, over, **k)

    def relay(self, s, dst, dyaw, z1, over, k):
        """No single arm can do it: put the thing down where the other arm can take it on. Returns the plan for the second half."""
        rim = getattr(s, "rim", False)
        plan = (lambda o, to, w, z, kk: self.plan_rim(o, to, z, kk.get("near", ()), kk.get("near1", ()))) if rim else (lambda o, to, w, z, kk: self.plan(o, to, w, z, **kk))
        first = self.bringer(s, dst)
        def onward(o, left):
            c = plan(o, dst, left, z1, k)
            if c is None and not rim and self.varied:                    # something tall cannot be lifted clear of everything: as low as it goes, if nothing is in the way
                c = self.plan(o, dst, left, z1, low=True, **k)
                if c is not None and k.get("near"):
                    c = self.rehearse(o, [c] + c["more"][:5], k["near"])
                    if c is not None and c.get("hits", 0) <= .002:
                        c = {**c, "hits": 0}
            elif c is not None and self.exact is not None:               # past what stands there already
                c = self.rehearse(o, [c] + c["more"][:9], ())
                c = {**c, "hits": 0} if c["hits"] <= .002 else c
            return c
        full = [(o.xy, max(np.hypot(*o.size) / 2 if hasattr(o, "size") else np.abs(o.pts).max(), .02)) for o in list(k.get("near", ())) + list(k.get("near1", ()))]
        lying = []
        if self.varied:                                  # things of any shape: keep clear of what they really cover
            here = [t for t in self.table if t.base is None and t.mask is not None]
            mine = [o for o in (*k.get("near", ()), *k.get("near1", ())) if getattr(o, "stands", False)]          # what was built so far: its very outline
            lying += [o.xy + o.pts for o in mine]
            full = [(o.xy, r) for o, (_, r) in zip(list(k.get("near", ())) + list(k.get("near1", ())), full) if not any(t is getattr(o, "thing", 0) for t in here) and not getattr(o, "box", False) and not any(o is q for q in mine)]
            for t in self.table:
                if t.base is None and t.mask is not None and t is not getattr(s, "thing", None) and t.area > 2e-4:
                    y, x = np.nonzero(t.mask[::3, ::3])
                    if len(x):
                        lying.append(kin.unproject(np.c_[x * 3, y * 3].astype(float), TABLE + .02)[:, :2])
        elif hasattr(self, "table"):
            full += [(t.xy, np.hypot(*t.axes[:2]) / 2) for t in self.table if t.base is None and t is not getattr(s, "thing", None) and t.area > 2e-4]
        R = np.abs(s.pts).max() + .02
        best = began_with = nearly = None
        why = dict(spots=0, room=0, onward=0, onward_hits=0, there=0, there_hits=0)
        shown = np.any([self.whole(o) for o in k.get("near", ())] or [np.zeros_like(self.see)], 0)
        def hides(v):                                       # there it would run together with another one in the head picture
            if not self.upright:
                return 0
            o = Solid(np.array(v), s.pts, max(s.height, getattr(s, "top", 0.)), 0.)
            h = self.silhouette(o)
            return int((h & shown).sum() > .05 * h.sum())
        spots = [(x, y, 0.) for x in np.arange(-.16, .161, .08) for y in np.arange(-.28, .021, .06)]
        far, slim = 2 * R, None
        if self.varied:                                  # a long thing needs little room beside its length: look where it really fits, also turned
            far, tried = 0., 0
            spots = [(x, y, w) for x in np.arange(-.20, .201, .05) for y in np.arange(-.29, .06, .05) for w in (0., np.pi / 2)]
            Z = [P for P in lying if len(P)]
            Z = np.concatenate(Z) if Z else np.zeros((0, 2))
            foot = s.pts[::max(1, len(s.pts) // 150)]
            gap = {v: min(np.sqrt(((Z[None] - (foot @ rot2(v[2]).T + v[:2])[:, None]) ** 2).sum(-1)).min(), 1.) if len(Z) else 1. for v in spots}
            slim = lambda v: gap[v] < .022
            spots = [v for v in spots if not slim(v)]
            tight = lambda v: 2. * max(0., .06 - gap[v]) if self.exact is None else 6. * max(0., .10 - gap[v])                       # close to something else it would run together with it in the picture, and there is little room for the fingers
        else:
            tight = lambda v: 0.
        for *via, spin in sorted(spots, key=lambda v: (hides(v[:2]), np.hypot(v[0], v[1] + .14) + .02 * (v[2] != 0) + tight(v))):
            if self.varied:
                tried += 1
                why["spots"] += 1
                if tried > 24:
                    break
            if any(np.hypot(via[0] - c[0], via[1] - c[1]) < r + R for c, r in full) or np.linalg.norm(np.array(via) - dst) < far or slim is None and any(np.hypot(*(P - via).T).min() < R for P in lying):
                why["room"] += 1
                continue
            if self.varied:
                now = getattr(self, "searched", None)                 # only so long may be spent on this between two pictures
                if now is None or now[0] is not self.obs:
                    now = self.searched = [self.obs, 0.]
                began_with = now[1] if tried == 1 or began_with is None else began_with
                if now[1] > 100 or now[1] - began_with > (25 if "share" not in k or now[1] < 60 else 40):          # and the next way to hold it wants its turn too
                    self.log(event="out_of_time", spent=now[1], tried=tried)
                    break
                began = time.time()
                try:
                    o = Solid(np.array(via), s.pts if not spin else s.pts @ rot2(spin).T, s.height, 0.)
                    o.__dict__.update({q: v for q, v in s.__dict__.items() if q not in ("xy", "z0", "pts")})
                    if spin and hasattr(s, "yaw"):
                        o.yaw = s.yaw + spin
                    if spin and getattr(s, "ridge", None) is not None:             # which way its sides slope turns with it
                        o.ridge = rot2(spin) @ np.asarray(s.ridge)[:2]
                    c = onward(o, dyaw - spin)         # can it go on from there at all?
                    if c is None or c.get("hits"):
                        why["onward" if c is None else "onward_hits"] += 1
                        continue
                    a = plan(s, np.array(via), spin, 0., {**{q: v for q, v in k.items() if q in ("near",)}, **first})
                    if a is not None and not rim and k.get("near"):
                        a = self.rehearse(s, [a] + a["more"][:5], k["near"])
                        if a["hits"]:
                            a = self.rehearse(s, self.around([a])[:6], k["near"]) or a
                    if a is None or a.get("hits", 0) > .001:
                        why["there" if a is None else "there_hits"] += 1
                        if a is not None and (nearly is None or a["hits"] < nearly[0]):
                            nearly = a["hits"], (a, via, o)
                        continue
                    best = a, via, o
                    break
                finally:
                    now[1] += time.time() - began
            a = plan(s, np.array(via), spin, 0., {**{q: v for q, v in k.items() if q in ("near",)}})
            if a is not None and not rim and k.get("near"):
                a = self.rehearse(s, [a] + a["more"][:9], k["near"])
                if a["hits"]:
                    a = self.rehearse(s, self.around([a]), k["near"]) or a
            if a is None or a.get("hits", 0) > .001:
                continue
            o = Solid(np.array(via), s.pts if not spin else s.pts @ rot2(spin).T, s.height, 0.)
            o.__dict__.update({q: v for q, v in s.__dict__.items() if q not in ("xy", "z0", "pts")})
            if spin and hasattr(s, "yaw"):
                o.yaw = s.yaw + spin
            if spin and getattr(s, "ridge", None) is not None:
                o.ridge = rot2(spin) @ np.asarray(s.ridge)[:2]
            c = plan(o, dst, dyaw - spin, z1, k)
            if c is None or c.get("hits"):
                continue
            best = a, via, o
            break
        if best is None and nearly is not None and (getattr(self, "toss", None) is not None or self.exact is not None) and nearly[0] < (.025 if self.exact is None else .006):          # what is thrown away may brush against another one; left lying it is lost for certain
            best = nearly[1]
            self.log(event="brushes", depth=nearly[0], via=best[1])
        if best is None:
            self.log(event="no_relay", src=s.xy, dst=dst, left_over=len(spots), **why)
            return None
        self.log(event="relay", via=best[1])
        self.carry(best[0])
        self.moved(s.xy, best[1])
        s.xy, s.z0 = np.array(best[1], float), 0.
        s.pts, s.spun = best[2].pts, spin                     # turned already by so much
        if hasattr(best[2], "yaw"):
            s.yaw = best[2].yaw
        if getattr(best[2], "ridge", None) is not None:
            s.ridge = best[2].ridge
        if self.upright and not rim and self.clear is not None:           # it swings and may not stand where it was meant to: the other hand looks first
            s.placed = best[0]
            v = copy.copy(s), dst.copy(), dyaw - spin, z1, over, dict(k)
            sure = not self.varied and getattr(self, "toss", None) is None and hasattr(s, "size") and min(s.size) > .3 * high(s) and best[0]["tip"] < .75 * high(s)          # it stands firmly: nobody has to look
            self.mend = self.straight_on(s.xy.copy(), v, s) if sure else self.once_more(s.xy.copy(), v, s, True)
            return "later"
        return onward(s, dyaw - spin)

    def bringer(self, s, dst):
        """For something that is thrown away beside the table: the hand on the far side brings it nearer, so that the other one is free meanwhile."""
        if getattr(self, "toss", None) is None or getattr(s, "rim", False):
            return {}
        arm = "right" if dst[0] < 0 else "left"
        return dict(arms=(arm,)) if np.linalg.norm(s.xy - kin.BASE[arm][:2]) < .70 else {}

    def as_expected(self, s, place, t):
        """It shows just the outline it should, at most a little beside: then its place follows from that and nobody has to look closer."""
        o = copy.copy(s)
        o.xy, o.z0 = np.asarray(place, float).copy(), 0.
        h = self.silhouette(o)
        if not h.any() or not t.mask.any():
            return None
        at = lambda m: np.argwhere(m)[:, ::-1].mean(0)
        a, b = at(h), at(t.mask)
        d = np.round(b - a).astype(int)
        g = np.roll(h, (d[1], d[0]), (0, 1))
        same = float((g & t.mask).sum() / max((g | t.mask).sum(), 1))
        z = TABLE + .5 * o.height
        off = (kin.unproject(b[None], z) - kin.unproject(a[None], z))[0, :2]
        if same < (.72 if o.height <= .06 else .45) or np.linalg.norm(off) > .06:
            self.log(event="as_expected", same=same, off=off)
            return None
        o.xy = o.xy + off
        if o.height > .06:                                     # something tall: nearer and taller look much the same, so both have to be tried
            g = o.xy - [0, -.41]
            g, h0, best = g / np.linalg.norm(g), o.height, None
            y, x = np.nonzero(t.mask)
            a, b, c, e = max(y.min() - 40, 0), y.max() + 40, max(x.min() - 40, 0), x.max() + 40
            m = t.mask[a:b, c:e]
            q = copy.copy(o)
            for f in np.arange(.7, 1.41, .05):
                for u in np.arange(-.045, .046, .005):
                    q.xy, q.height = o.xy + u * g, h0 * f
                    k = self.silhouette(q)[a:b, c:e]
                    v = float((k & m).sum() / max((k | m).sum(), 1)) - .02 * abs(f - 1)
                    if best is None or v > best[0]:
                        best = v, u, f
            o.xy, same = o.xy + best[1] * g, best[0]
            off = off + best[1] * g
        self.log(event="as_expected", same=same, off=off)
        if same < .72:
            return None
        o.fit = .7
        return o

    def straight_on(self, place, v, orig):
        """The other hand takes it on from where it was just put down. Should it come up empty, that shows in the fingers."""
        s, dst, dyaw, z1, over, k = v
        self.log(event="straight_on", at=place)
        if self.move(s, dst, dyaw, z1, over, _relay=True, **k):
            orig.placed = getattr(s, "placed", None)
        else:
            yield from self.once_more(place, v, orig, True)
        yield

    def once_more(self, place, v, orig=None, direct=False):
        """Look for the thing again near the place where it should be, and take it from there."""
        s, dst, dyaw, z1, over, k = v
        keep, fell = (self.see, self.head, self.first, self.snap), False
        self.aside()
        yield
        self.see = self.clear
        T = self.survey()
        others = [o for o in k.get("near", ()) if np.linalg.norm(o.xy - place) > .02]
        T = self.join(T, place, others) if self.upright else T
        if self.upright:
            T = self.without(T, others)
        d = lambda t: float(np.linalg.norm(self.stand(t) - place))
        C = [t for t in T if t.base is None and d(t) < .10 and all(np.linalg.norm(self.stand(t) - o.xy) > .5 * d(t) for o in others)]
        t = min(C, key=d, default=None)
        m = self.as_expected(s, place, t) if t is not None and getattr(self, "toss", None) is not None and direct else None
        if m is None:
            m = (yield from self.closer([t], T))[0] if t is not None else None
            if t is not None and s.height > .06 and t.base is None and t.mask is not None and getattr(self, "toss", None) is not None:          # it stood: has it fallen over?
                if not hasattr(t, "lies"):
                    self.lay(t)
                m = self.sure([t], [m])[0]
                fell = hasattr(t, "lies")
        self.see, self.head, self.first, self.snap = keep
        if self.upright and m is not None and (any(np.linalg.norm(m.xy - o.xy) < .03 for o in others) or np.linalg.norm(m.xy - self.stand(t)) > .05):          # that is another one
            self.log(event="another", at=m.xy)
            m = None
        if m is not None and (m.height < min(.012, .4 * s.height) or m.fit < .5 or np.linalg.norm(m.xy - place) > (.10 if not fell else .10 + .6 * high(s))):
            m = None
        if m is None and fell and np.linalg.norm(self.stand(t) - place) < .10 + .6 * high(s):         # it lies there, and is no longer held as if it stood
            m = self.seen(t)
            m.fit = .5
        self.log(event="once_more", at=place, seen=None if t is None else self.stand(t), found=None if m is None else m.xy)
        if t is None:
            self.lost = True
            return
        g = getattr(self, "last_g", None)
        here = np.asarray(self.stand(t) if m is None else m.xy, float)
        if self.upright and g and np.linalg.norm(here - place) < .06:              # it is still about there and yet the hand came up empty: take it in another way
            at = np.asarray(g["src"], float)[:2] - place                                             # where on the thing the hand was
            if np.linalg.norm(at) < min(.12, np.abs(s.pts).max() + .01):
                self.refused.append((here + at, g["M0"]))
        n = copy.copy(s)
        n.xy, n.z0 = np.array(self.stand(t) if m is None else m.xy, float), 0.
        if m is not None and fell:
            self.log(event="fallen", at=m.xy, size=m.size, height=m.height)
            n = copy.copy(m)
            n.z0 = 0.
        elif m is not None and getattr(m, "rim", False) and not getattr(s, "rim", False) and not self.upright:
            n = copy.copy(m)
            n.z0 = 0.
        elif m is not None and not hasattr(s, "lathe") and m.fit > .7:
            n.pts, n.size, n.yaw = m.pts, m.size, m.yaw
            dyaw = dyaw + (s.yaw - m.yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4
            if self.upright and m.height > .02:
                n.height = m.height
                if hasattr(m, "top"):
                    n.top = m.top
        if self.move(n, dst, dyaw, z1, over, _relay=direct, **k) and orig is not None and hasattr(n, "placed"):
            orig.placed = n.placed
        yield

    @staticmethod
    def glue(a, b, full):
        """One thing with this outline out of two pieces."""
        big = max(a, b, key=lambda t: t.mask.sum())
        n = eyes.Thing(full, big.foot, big.height, big.fit, (a.xy * a.area + b.xy * b.area) / (a.area + b.area), big.axes, big.color, a.area + b.area)
        P = kin.unproject(np.argwhere(full)[:, ::-1].astype(float), TABLE + .02)[:, :2]
        (_, _), (l, w), yaw = cv2.minAreaRect(np.float32(P * 1000))
        n.axes = (max(l, w) / 1000, min(l, w) / 1000, np.deg2rad(yaw + (90 if l < w else 0)))
        return n

    def fuse(self, a, b):
        """Two pieces in the head picture that turned out to be one upright thing from close by: the whole outline, if the pieces lie close together and it is higher than either."""
        if a is b or a.mask is None or b.mask is None:
            return None
        k = np.ones((15, 15), np.uint8)
        A, B = a.mask.astype(np.uint8), b.mask.astype(np.uint8)
        if not (cv2.dilate(A, k) & cv2.dilate(B, k)).any():
            return None
        c = np.concatenate(cv2.findContours(A | B, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0])
        hull = cv2.fillConvexPoly(np.zeros_like(A), cv2.convexHull(c), 1)
        if (A | B).sum() < .6 * hull.sum():
            return None
        n = self.glue(a, b, hull > 0)
        h = [self.stature(t)[1] for t in (n, a, b)]
        return n if h[0] > max(.035, 1.15 * max(h[1:])) else None

    def join(self, T, place=None, others=(), gap=None):
        """Upright things of several bands of colour come apart in the head picture: put pieces together that lie one above the other and make a clean outline."""
        T = list(T) + self.leaning
        far = lambda t, p: np.linalg.norm(self.stand(t) - p)
        two = lambda a, b: place is not None and any(far(a, place) < .05 and far(b, o.xy) < .04 < far(a, o.xy) and far(b, place) > .05 for o in others)
        unlike = (eyes.contrast(self.head.v, raw=True) > 1) & self.see
        while True:
            for a, b in itertools.combinations([t for t in T if t.base is None], 2):
                k = np.ones((7, 7), np.uint8)
                A, B = a.mask.astype(np.uint8), b.mask.astype(np.uint8)
                touch = (cv2.dilate(A, k) & cv2.dilate(B, k)) > 0
                u, w = b.xy - a.xy, (a.xy + b.xy) / 2 - [0, -.41]                # one behind the other as seen from the camera, perhaps with a part between them that is coloured much like the table
                line = abs(u @ w) > .85 * np.linalg.norm(u) * np.linalg.norm(w) and (cv2.dilate(A, np.ones((17, 17), np.uint8)) & cv2.dilate(B, np.ones((17, 17), np.uint8))).any()
                if not touch.any() and not line or two(a, b) or two(b, a):          # (what should be here and what is known to stand there are two things)
                    continue
                m = cv2.morphologyEx(A | B, cv2.MORPH_CLOSE, k)
                c = np.concatenate(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0])
                hull = cv2.fillConvexPoly(np.zeros_like(m), cv2.convexHull(c), 1)
                wide = min(np.ptp(np.nonzero(q)[1]) + 1 for q in (A, B))
                line = line and (hull & ~(unlike | (m > 0))).sum() < .06 * hull.sum()
                if not line and (not touch.any() or (hull & (1 - m)).sum() > .13 * hull.sum() or np.ptp(np.nonzero(touch)[1]) + 1 < .6 * wide):
                    continue
                n = self.glue(a, b, hull > 0)
                if gap is not None and (hull & (1 - m)).sum() > .06 * hull.sum() and gap(n, a, b):         # a notch at the side, and together they look like none of what is meant: two things
                    continue
                if line and self.stature(n)[1] > .17:
                    continue
                full = n.mask
                T = [t for t in T if t is not a and t is not b and t.base is not a and t.base is not b] + [n]
                self.head.fg |= full
                self.head.alt.fg |= full
                self.log(event="joined", at=[a.xy, b.xy])
                break
            else:
                T = [t for t in T if not any(t is u for u in self.leaning)]
                self.leaning = []
                return T

    def part(self, T, np_, n, used=()):
        """Fewer separate things than the text says: some touch or overlap in the picture. Cut the outlines at their narrowest waists until the number is right."""
        if self.upright and not used:                        # first put together what is one thing in bands of several colours, or its bands are counted as things
            T[:] = self.join(T, gap=lambda n, a, b: kind_score(n, np_.kind) < .1 < min(kind_score(a, np_.kind), kind_score(b, np_.kind)) and min(a.area, b.area) > .25 * max(a.area, b.area))
        tops = [t for t in T if t.base is None and t.area > 1.5e-4 and not any(t is u for u in used)]
        if len(tops) >= n:
            return False
        extra = []
        C = eyes.contrast(self.head.v, table=self.see & ~(cv2.dilate(self.head.fg.astype(np.uint8), np.ones((5, 5))) > 0))

        def piece(t, m):
            y, x = np.nonzero(m)
            P = kin.unproject(np.c_[x, y].astype(float), TABLE + .02)[:, :2]
            (_, _), (l, k), yaw = cv2.minAreaRect(np.float32(P * 1000))
            return eyes.Thing(m, t.foot, t.height, t.fit, P.mean(0), (max(l, k) / 1000, min(l, k) / 1000, np.deg2rad(yaw + (90 if l < k else 0))), np.median(self.head.v[m], 0), t.area * m.sum() / t.mask.sum())
        good = lambda t: kind_score(t, np_.kind) > .1
        while sum(map(good, tops)) < n:
            W = []
            for i, t in enumerate(tops):
                for m in [t.mask] + [eyes.filled(t.mask & (C > k)) for k in (1.5, 2., 2.5, 3.2, 4., 5.)]:       # what lies between two things may have been filled in
                    w = eyes.waist(m) if m.sum() > .4 * t.mask.sum() else None
                    if w and w[0] > .22:
                        ab = [piece(t, k) for k in w[1:]]
                        if all(map(good, ab)) and min(k.mask.sum() for k in ab) > .15 * t.mask.sum():
                            W.append((w[0], i, ab))
            if not W:
                return False
            odd = [w for w in W if not good(tops[w[1]])]              # rather cut what does not look like one of them
            _, i, ab = max(odd or W, key=lambda v: v[0])
            extra.append(tops.pop(i))
            tops += ab
        tops = [t for t in tops if good(t)]
        if not extra:
            return False
        A = np.array([max(t.axes[:2]) for t in tops])
        if A.min() < .3 * A.max():
            return False
        self.log(event="parted", at=[t.xy for t in extra], into=[t.xy for t in tops])
        T[:] = tops + [t for t in T if not any(t is e or t.base is e for e in extra) and not any(t is o for o in tops)]
        return True

    def find(self, np_, T, n=None, used=(), low=.007, cubes=False):
        """Pick things out and measure them from close by; whatever has no height was only a shadow or a print, so take the next best."""
        if (self.crowded or cubes and n) and np_.kind == "block" and not np_.words:
            S = yield from self.find_cubes(np_, T, n, used)
            if S and (self.crowded or len(S) == n and min(s.fit for s in S) > .72 and np.mean([s.fit for s in S]) > .78):
                return S
            if len(S) == n:                                 # doubtful: first see what the general way of looking finds
                other = yield from self.find(np_, T, n, used, low)
                if len(other) >= n:
                    return other
                for s in sorted(S, key=lambda s: s.fit):                    # each way of looking has its sure finds: put those together
                    new = [o for o in other if o.fit > .85 and all(np.linalg.norm(o.xy - k.xy) > .8 * max(k.size) for k in S if k is not s)]
                    if s.fit < .75 and new and not any(np.linalg.norm(o.xy - s.xy) < .5 * max(s.size) for o in other):
                        o = max(new, key=lambda o: o.fit)
                        self.log(event="instead", of=s.xy, at=o.xy, fit=(s.fit, o.fit))
                        S[[k is s for k in S].index(True)] = o
                return S
        used, got = list(used), []
        if n and np_.kind in ("vessel", "figure") and self.part(T, np_, n, used):
            self.table = T
        for _ in range(6):
            c = self.pick_out(np_, T, None if n is None else n - len(got), used + [t for t, _ in got])
            if n is not None and len(got) + len(c) < n and self.see is not self.clear and self.clear is not None and not self.crowded:
                self.log(event="too_few", found=len(got) + len(c), of=n)      # the parked arms may hide some: take them away and look again
                self.aside()
                yield
                self.see = self.clear
                new = self.survey()
                T[:] = self.join(new) if self.upright else new
                if np_.kind in ("vessel", "figure"):
                    self.part(T, np_, n)
                self.table = T
                used = [t for t in T if any(np.linalg.norm(self.stand(t) - s.xy) < max(.02, .45 * max(s.size)) for _, s in got) or any(np.linalg.norm(t.xy - u.xy) < .02 for u in used)]
                continue
            for t in c:
                t.kind = np_.kind
            if not c:
                break
            S = yield from self.closer(c, T)
            for t, s in zip(c, S):
                sure = s is not None and s.fit > .85 and t.base is None and not any(u.base is t for u in T) and np_.kind != "vessel" and max(s.size) < 2 * t.axes[0] + .02      # flat, but the same outline from both sides
                if s is not None and np_.kind == "block" and not np_.words and self.not_block(s):
                    s = None
                twin = [i for i, (_, o) in enumerate(got) if s is not None and np.linalg.norm(o.xy - s.xy) < max(.35 * (np.mean(o.size) + np.mean(s.size)) / 2, .4 * max(np.mean(o.size), np.mean(s.size)) if self.upright else 0.) and abs(o.z0 - s.z0) < .01]
                if twin:                                        # another piece of the same thing: keep the one that was seen better
                    self.log(event="same_thing", at=t.xy, fit=(got[twin[0]][1].fit, s.fit))
                    a, b = got[twin[0]][0], s.thing
                    whole = self.fuse(a, b) if self.upright and not hasattr(s, "lathe") and not hasattr(got[twin[0]][1], "lathe") else None
                    if whole is not None:
                        self.log(event="fused", at=(a.xy, b.xy), height=[self.stature(q)[1] for q in (a, b, whole)])
                        T[:] = [q for q in T if q is not a and q is not b and q.base is not a and q.base is not b] + [whole]
                        whole.kind = np_.kind
                        again = (yield from self.closer([whole], T))[0]
                        if again is not None and again.height >= low and again.fit > .6:
                            got[twin[0]] = (again.thing, again)
                            continue
                    body = self.upright and hasattr(s, "lathe") and not hasattr(got[twin[0]][1], "lathe") and s.fit > .85
                    if (s.fit > got[twin[0]][1].fit + .05 or body) and s.height >= low:
                        t = got[twin[0]][0]
                        got[twin[0]] = (s.thing, s)
                    used.append(t)
                    continue
                if s is not None and (s.height >= low or sure) and min(s.size) > .008:
                    s.height = max(s.height, .012)
                    if np_.kind == "block" and not np_.words and max(s.size) < 1.4 * min(s.size):          # a cube is as high as it is wide
                        s.height = float(np.median([s.height, *s.size]))
                    got.append((s.thing, s))
                else:
                    used.append(t)
                    self.log(event="not_a_thing", at=t.xy)
            if n is None or len(got) >= n:
                break
        if n is None and len(got) > 1:                   # no number given: the group of alike things that fits the word best
            w = sorted(got, key=lambda v: np.mean(v[1].size))
            G = [[w[0]]]
            for v in w[1:]:
                (G[-1].append(v) if np.mean(v[1].size) < 1.35 * np.mean(G[-1][-1][1].size) else G.append([v]))

            def fits(g):
                full = np.median([len(s.pts) * 1.5e-3 ** 2 / (s.size[0] * s.size[1]) for _, s in g])        # 1 = rectangle, .79 = disc
                return np.mean([kind_score(t, np_.kind) for t, _ in g]) + .15 * min(len(g), 4) + (4 * min(0, full - .92) if np_.kind == "block" else 0)
            got = max(G, key=fits)
            self.log(event="group", of=[len(g) for g in G], score=[fits(g) for g in G], size=[np.mean([np.mean(s.size) for _, s in g]) for g in G])
        if n and np_.kind == "vessel":
            if self.twins(got, T, n) and self.see is not self.clear and self.clear is not None and not self.crowded:
                self.aside()
                yield
                self.see = self.clear
                T[:] = self.survey()
                self.table = T
                self.log(event="twin_again", left=self.twins(got, T, n))
        self.agree([s for _, s in got])
        for _, s in got:
            self.moved(s.xy, s.xy, max(s.size) / 2, s.height)
        return [s for _, s in got]

    def twins(self, got, T, n):
        """Of n open round things most were measured well and are alike: a badly seen one is one more of them, so only its place has to be found. Returns how many are still missing."""
        sure = [s for _, s in got if getattr(s, "rim", False) and s.fit >= .9]
        if not sure or len(sure) >= n or np.ptp([np.mean(s.size) for s in sure]) > .14 * np.mean(sure[0].size) or np.ptp([s.height for s in sure]) > .016:
            return 0
        rad, top = float(np.median([np.mean(s.size) for s in sure])) / 2, float(np.median([s.height for s in sure]))
        w = np.linspace(0, 2 * np.pi, 40, endpoint=False)
        disc = np.concatenate([np.c_[np.cos(w), np.sin(w)] * rad * k for k in (1, .8, .6, .4, .2)])
        C, H = [], self.head
        for t in T:
            y, x = np.nonzero(t.mask) if t.mask is not None else ((), ())
            if len(x) < 150:
                continue
            for u in ((np.mean(x), np.mean(y)), *((np.percentile(x, k), np.mean(y)) for k in (25, 75)), *((np.mean(x), np.percentile(y, k)) for k in (25, 75))):
                c = kin.unproject(np.array([u], float), TABLE + top)[0, :2]
                if all(np.linalg.norm(c - o) > .015 for _, o, _ in C) and all(np.linalg.norm(c - s.xy) > rad for s in sure):
                    e, m, _, _ = shape.rim_edge([H], (*c, rad, top), 1., True)
                    u = np.round(kin.HEAD.project(np.c_[disc + m, np.full(len(disc), TABLE + top)])).astype(int)
                    u = u[(u >= 0).all(1) & (u[:, 0] < H.fg.shape[1]) & (u[:, 1] < H.fg.shape[0])]
                    v = H.see[u[:, 1], u[:, 0]]
                    full = float(H.fg[u[:, 1], u[:, 0]][v].mean()) if v.sum() > .4 * len(disc) else 0.
                    C.append((e + full if e + full > (1.88 if len(sure) > 1 else 1.9) else 0., m, t))
        for _ in range(n - len(sure)):
            C = [c for c in C if c[0] and all(np.linalg.norm(c[1] - s.xy) > 1.7 * rad for s in sure)]
            if not C:
                break
            q, m, t = max(C, key=lambda c: c[0])
            bad = [i for i, (_, s) in enumerate(got) if not any(s is o for o in sure)]
            i = min(bad, key=lambda i: np.linalg.norm(got[i][1].xy - m), default=None)
            s = Solid(m, disc.copy(), top)
            s.rim, s.size, s.yaw, s.fit, s.thing = True, (2 * rad, 2 * rad), 0., .9, t
            self.log(event="twin", at=m, score=q, radius=rad, height=top, was=None if i is None else (got[i][1].xy, got[i][1].size, got[i][1].height, got[i][1].fit))
            sure.append(s)
            if i is None:
                got.append((t, s))
            else:
                got[i] = (t, s)
        return n - len(sure)

    @staticmethod
    def not_block(s):
        """Up close: a block has a square-cornered footprint, is not much longer than wide, and neither flat nor a tower."""
        l, w = s.size
        full = len(s.pts) * 1.5e-3 ** 2 / (l * w)
        return s.fit > .6 and (l > 1.6 * w or l > .085 or s.height < .3 * w or s.height > 2.2 * l or full < .72)

    def agree(self, S):
        """Things of one name and about one size are most likely the same model: share the median size, which evens out a bad view."""
        flat = [s for s in S if getattr(s, "other", None) and s.height < .035]
        if len(flat) == len(S) > 1 and np.ptp([np.log(np.prod(s.size)) for s in S]) < .3:
            H = [{round(h, 3): (q, F, w) for q, F, h, w in reversed(s.other)} for s in S]
            both = [h for h in H[0] if h > .004 and all(h in k for k in H)]
            if both:
                h = max(both, key=lambda h: np.mean([k[h][0] for k in H]))
                for s, k in zip(S, H):
                    q, F, w = k[h]
                    j, i = np.nonzero(F)
                    P = np.c_[i, j] * w.cell + w.cell / 2 - w.half + w.xy
                    s.xy, s.pts, s.height = P.mean(0), P - P.mean(0), max(h, .012)
                    _, a, b, s.yaw = shape.box(F, w)
                    s.size = (a, b)
                self.log(event="same_height", height=h, yaw=[s.yaw for s in S], xy=[s.xy for s in S])
        for rim in (True, False):
            G = [s for s in S if getattr(s, "rim", False) == rim]
            if len(G) < 3:
                continue
            w = np.array([np.mean(s.size) for s in G])
            if np.ptp(w) < .14 * np.median(w):
                h = float(np.median([s.height for s in G]))
                for s in G:
                    s.height = h
                    if rim:
                        s.size = (float(np.median(w)),) * 2

    def do_stack(self, a, T, acts):
        n = a.things[-1].count
        if isinstance(a.order, list) and (a.sort is None or a.sort[0] == "z"):
            S, c = [], self.pick_out
            first = []                          # look at all of them at once, then replace what was wrong
            if a.things[0].kind == "block" and not a.things[0].words:         # cubes of one size, one of each colour?
                Q = yield from self.find_cubes(words.NP(a.things[0].noun, "block", len(a.order), tuple(a.order)), T, len(a.order))
                if len(Q) == len(a.order) and min(q.fit for q in Q) > .75 and np.mean([q.fit for q in Q]) > .78:
                    ok = lambda p: min(color_score(Q[i].thing.color, col) for i, col in zip(p, a.order))
                    p = max(itertools.permutations(range(len(Q))), key=lambda p: (sum(color_score(Q[i].thing.color, col) for i, col in zip(p, a.order))))
                    self.log(event="colours", fit=ok(p), at=[Q[i].xy for i in p])
                    if ok(p) > .7:
                        S = [Q[i] for i in p]
            for col in a.order if not S else ():
                first += c(words.NP(a.things[0].noun, a.things[0].kind, 1, col), T, 1, first)
            M = (yield from self.closer(first, T)) if first else []
            bad = [t for t, m in zip(first, M) if m is None or m.height < .012]
            for col, t, m in zip(a.order, first, M):          # (nothing to do if the cubes were found)
                if t in bad:
                    m = (yield from self.find(words.NP(a.things[0].noun, a.things[0].kind, 1, col), T, 1, first + bad)) or [None]
                    m = m[0]
                    bad.append(getattr(m, "thing", t))
                S.append(m)
            S = [s for s in S if s]
            if a.sort and a.sort[1] < 0:
                S = S[::-1]
        else:
            S = yield from self.find(a.things[-1], T, n, cubes=True)        # blocks: first try whether cubes of one size explain them
            if S:
                def effort(b):                       # what it takes to bring all the others onto this one
                    w = [self.plan_rim(s, b.xy, .38 * b.height) if getattr(s, "rim", False) else self.plan(s, b.xy, self.square(s, b), b.height * (1 + i)) for i, s in enumerate(o for o in S if o is not b)]
                    return sum(3. if g is None else min(g["cost"], 3.) for g in w)
                sure = [s.fit >= .82 or not hasattr(getattr(s, "thing", None), "cube") for s in S]          # a doubtful block comes last
                pile = sum(o.height * (.38 if getattr(o, "rim", False) else 1.) for o in S[1:]) + S[0].height
                wide = max(max(o.size) for o in S) / 2
                cost = [effort(s) + 3 * (any(sure) and not k) + 1.5 * (self.resting(s.xy, wide, pile) > 0) for s, k in zip(S, sure)]              # not where a hand rests
                if self.crowded:                     # only what is moved gets checked afterwards: the bottom one should be the surest
                    cost = [c + 5 * (max(o.fit for o in S) - s.fit) for c, s in zip(cost, S)]
                mid = S[int(np.argmin(cost))] if min(cost) < 1.5 * (len(S) - 1) else min((s for s, k in zip(S, sure) if k or not any(sure)), key=lambda s: np.linalg.norm(s.xy - [0, -.12]))        # build where the hands reach
                self.log(event="base", cost=cost)
                S = [mid] + sorted((s for s in S if s is not mid), key=lambda s: (s.fit < .82 and any(sure), np.linalg.norm(s.xy - mid.xy)))
        if len(S) < 2:
            return
        self.before = self.snap
        rest = lambda s: [o for o in S if o is not s and o is not S[0] and not hasattr(o, "placed")]
        level = {id(s): float(sum(o.height * (.38 if getattr(o, "rim", False) else 1.) for o in S[:i])) for i, s in enumerate(S)}          # how high each one will stand
        way = [self.plan_rim(s, S[0].xy, level[id(s)], rest(s)) if getattr(s, "rim", False) else self.plan(s, S[0].xy, self.square(s, S[0]), level[id(s)], near=rest(s)) for s in S[1:]]
        site, base_yaw, z = S[0].xy, S[0].yaw, S[0].height if not getattr(S[0], "rim", False) else .38 * S[0].height + .008       # bowls sink into each other, some less than others: rather let go a little high than push the lower one away
        price = lambda w: 4. if w is None else w["cost"] + 2 * (w.get("hits", 0) > 0)
        wide, pile = max(max(o.size) for o in S) / 2, level[id(S[-1])] + S[-1].height
        stay = sum(price(w) for w in way) + 1.5 * (self.resting(site, wide, pile) > 0)
        if stay > .9 * len(way):                                    # maybe better to bring the bottom one to the middle first
            best = (stay - .15, None)
            for c in ((0, -.12), np.mean([s.xy for s in S[1:]], 0), np.mean([s.xy for s in S], 0)):
                to = self.spot(max(np.hypot(*s.size) for s in S), [(*s.xy, np.hypot(*s.size) / 2) for s in S[1:]] + [(*p, r) for p, r, _ in self.clutter if all(np.linalg.norm(p - s.xy) > r + .01 for s in S)], c)
                if to is None:
                    continue
                f = (lambda s, z, near=(): self.plan_rim(s, to, z, near)) if getattr(S[0], "rim", False) else (lambda s, z, near=(): self.plan(s, to, 0. if s is S[0] else self.square(s, S[0]), z, near=near))
                v = 1.5 * (self.resting(to, wide, pile) > 0) + price(f(S[0], 0., S[1:])) + sum(price(f(s, level[id(s)], rest(s))) for s in S[1:])
                if v < best[0]:
                    best = (v, to)
            self.log(event="bottom", stay=stay, best=best[0], to=best[1])
            if best[1] is not None and self.move(S[0], best[1], 0., 0., near=S[1:]):
                site = best[1]
                yield
        for s in S[1:]:
            self.pile = [(np.asarray(site, float), 1.3 * wide, z)]
            self.move(s, site, (base_yaw - s.yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4, z, near=rest(s))
            self.pile = []
            z += s.height if not getattr(s, "rim", False) else .38 * s.height
            yield
            if getattr(getattr(s, "thing", None), "empty", False):       # nothing was carried there
                z -= s.height
        if self.clear is not None and a.things[-1].color is None and all(hasattr(getattr(s, "thing", None), "cube") for s in S) and (min(s.fit for s in S) < (.9 if self.crowded else .85) or any(getattr(s.thing, "empty", False) for s in S)):
            yield from self.restack(a.things[-1], T, S, site, base_yaw)

    @staticmethod
    def square(s, o):
        """Smallest turn that makes the sides of two things parallel."""
        return (o.yaw - s.yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4

    def do_cover(self, a, T, acts):
        """Put a lid over each thing. The lids are whatever open or upturned things stand around."""
        B = yield from self.find(a.things[0], T, a.things[0].count)
        if not B:
            return
        lids = [t for t in T if t.base is None and not any(t is b.thing or t is b.thing.base or np.linalg.norm(t.xy - b.xy) < .8 * max(b.size) for b in B) and kind_score(t, "vessel") > .2 and t.area > max(b.thing.area for b in B)]
        L = yield from self.closer(lids)
        L = [s for s in L if s and s.height > max(b.height for b in B)]
        for s in L:
            s.home = s.xy.copy()
        self.covered = []
        sign = a.order[1] if isinstance(a.order, tuple) else 1
        for b in sorted(B, key=lambda s: sign * s.xy[0]):
            if not L:
                break
            s = min(L, key=lambda s: np.linalg.norm(s.xy - b.xy))
            L = [o for o in L if o is not s]
            if self.move(s, b.xy, over=b.height, near=[o for o in B + L if o is not b]):
                s.xy = b.xy.copy()
                self.covered.append((b, s))
                yield

    def do_uncover(self, a, T, acts):
        C = list(getattr(self, "covered", []))
        if isinstance(a.order, list):
            todo = []
            for c in a.order:
                k = max(C, key=lambda v: color_score(v[0].thing.color, c), default=None)
                if k is not None:
                    todo.append(k)
                    C.remove(k)
        else:
            todo = sorted(C, key=lambda v: (a.order[1] if a.order else 1) * v[0].xy[0])
        for b, s in todo:
            self.move(s, s.home, over=b.height)
            s.xy = s.home
            yield

    def do_arrange(self, a, T, acts):
        """A row, ordered by size (or height, or as they stand)."""
        if a.extreme:
            yield from self.number_row(a, T, acts)
            return
        if a.on is not None and a.sort is None and a.order is None:       # sorted into something: things of a kind go together
            yield from self.do_sort(a, T, acts)
            return
        S = yield from self.find(a.things[0], T, a.things[0].count)
        n = a.things[0].count
        if n and 2 <= len(S) < n and self.clear is not None:            # not all of them found: look for what the known ones do not explain
            more = (yield from self.check(a.things[0], S)) or []
            S = S + [m for m in more if all(np.linalg.norm(m.xy - s.xy) > .025 for s in S)][:n - len(S)]
        for look in range(3):                               # put them in a row, look at the result, repair
            if self.upright:
                keep = []
                for s in sorted(S, key=lambda s: -s.fit):
                    if all(np.linalg.norm(s.xy - o.xy) > .3 * (np.mean(s.size) + np.mean(o.size)) for o in keep):
                        keep.append(s)
                    else:
                        self.log(event="twice", at=s.xy)
                if len(keep) < len(S):
                    S = keep
                    if n and look == 0 and len(S) >= 2 and self.clear is not None:
                        more = (yield from self.check(a.things[0], S)) or []
                        S = S + [m for m in more if all(np.linalg.norm(m.xy - s.xy) > .025 for s in S)][:n - len(S)]
            if len(S) < 2:
                return
            for s in S:
                t = getattr(s, "thing", None)
                if not hasattr(s, "top") and t is not None and t.mask is not None and max(s.height, self.stature(t)[1]) > .045:
                    s.top = self.top_of(t, s)
            def odd(s):                                     # the close-up contradicts what the head camera saw
                t = getattr(s, "thing", None)
                if t is None or t.mask is None:
                    return False
                r, h = self.stature(t)
                if s.height > .015 and hasattr(s, "lathe"):
                    return False
                if s.height / np.mean(s.size) < .45 * np.median([o.height / np.mean(o.size) for o in S]):           # and it is not shaped like the others
                    return True
                return h > .045 and not (s.height > .02 and s.fit > .88) and (s.height < .5 * h or not .55 < np.mean(s.size) / (2 * r) < 1.7)
            unsure = [s for s in S if s.fit < .62 or odd(s)] if look < 2 and self.clear is not None and a.things[0].count else []
            if len(S) - len(unsure) < 2:
                unsure = []
            self.waiting, self.waited = [s.xy.copy() for s in unsure], [copy.copy(s) for s in unsure]
            yield from self.row(a, S, unsure)               # what was badly seen has to wait until its neighbours are out of the way
            S = [s for s in S if not any(s is u for u in unsure)]
            self.log(event="tops", at=[s.xy for s in S], height=[s.height for s in S], top=[getattr(s, "top", 0.) for s in S])
            if look == 2 or self.clear is None:
                return
            S = yield from self.check(a.things[0], S)
            if S is None:
                return

    def check(self, np_, S):
        """After moving: is everything where it should be, and was nothing overlooked? None = all fine, else the things as they are now."""
        self.home()                                          # if all is well this was the last thing to do
        for k in ARMS:
            self.hold(k, 1., 4)
        yield
        self.aside()
        yield
        self.see = self.clear
        T = self.survey()
        T = self.table = self.join(T) if self.upright else T
        good, spare, fg = [], [t for t in T if t.base is None], self.head.fg & self.see
        cover, known, more = [], np.zeros_like(self.see), []
        plain = (eyes.contrast(self.head.v) > 1) & self.see         # what was put there and differs from the table is there, however its outline comes out
        hulls = [self.silhouette(s, max(1., getattr(s, "top", 0.) / max(s.height, .01)) if self.upright else 1.) for s in S]       # up to their very tops
        _, lab = cv2.connectedComponents(fg.astype(np.uint8), connectivity=4)
        small = []
        for s, whole in zip(S, hulls):                  # is there something where this one would show, up to its top?
            hull = self.silhouette(s)
            top = hull & ~self.silhouette(s, .6)
            cover.append(max((float((f & hull).sum() / max((hull & self.see).sum(), 1)), float((f & top).sum() / max((top & self.see).sum(), 1))) for f in ((fg, plain) if self.upright else (fg,))))
            if cover[-1][0] > (.7 if self.upright else .6) and cover[-1][1] > .5 and not getattr(s, "stuck", False):
                own = np.bincount(lab[hull & (lab > 0)]).argmax() if (hull & (lab > 0)).any() else -1
                rest = (lab == own) & ~(cv2.dilate(np.any(hulls, 0).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
                more.append(float(rest.sum() / hull.sum()))
                if self.upright and more[-1] > .6:
                    up = self.silhouette(s, 1.6 * max(1., getattr(s, "top", 0.) / max(s.height, .01))) & ~(cv2.dilate(np.any(hulls, 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & self.see
                    more[-1] = more[-1] if up.sum() < 20 or (up & (lab == own)).sum() > .6 * up.sum() else 0.
                if more[-1] > .6 and not hasattr(s, "again"):           # much more to see there than expected: it was measured too small
                    s.again = True
                    small.append(s)
                    continue
                good.append(s)
                known |= whole
        known = cv2.dilate(known.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        if self.upright:
            spare = self.without(spare, good)
            for t in spare:                                 # half hidden: it may be one that has been waiting where it was
                p = self.stand(t)
                d = (p - [0, -.41]) / np.linalg.norm(p - [0, -.41])
                for q in getattr(self, "waiting", ()):
                    u = q - p
                    if abs(u[0] * d[1] - u[1] * d[0]) < .035 and -.15 < u @ d < -.02 and all(np.linalg.norm(q - s.xy) > .03 for s in good):
                        t.foot_at = q
                        self.log(event="still_there", at=q, seemed=p)
        spare = [t for t in spare if (t.mask & known).sum() < .5 * t.mask.sum()]
        n = np_.count or len(S)
        self.log(event="check", there=len(good), of=n, spare=[t.xy for t in spare], cover=cover, more=more)
        if len(good) >= n:
            return None
        size = min(max(s.size) for s in S)
        spare = [t for t in spare if min(np.linalg.norm(self.stand(t) - k.xy) for k in good or S) > .02 and t.axes[0] > .4 * size and kind_score(t, np_.kind) > .02 and min(np.linalg.norm(t.xy - kin.BASE[k][:2]) for k in ARMS) < .74]
        new = []
        for t in sorted(spare, key=lambda t: -t.area)[:n - len(good) + 1]:
            t.kind = np_.kind
            new.append(t)
        M = (yield from self.closer(new, T)) if new else []
        M = [m for m in M if m is not None and m.height > .012 and m.fit > .5 and all(np.linalg.norm(m.xy - k.xy) > .02 for k in good)]
        if self.upright:                                    # seen by the head but not from close by: its outline has to do
            for t in new:
                r, h = self.stature(t)
                p = self.stand(t)
                if len(good) + len(M) < n and h > .04 and r > .008 and all(np.linalg.norm(p - o.xy) > .03 for o in good + M):
                    w = np.linspace(0, 2 * np.pi, 48, endpoint=False)
                    m = Solid(p, np.concatenate([np.c_[np.cos(w), np.sin(w)] * r * k for k in np.arange(.05, 1.01, .05)]), .65 * h)
                    m.size, m.yaw, m.fit, m.thing, m.top = (2 * r, 2 * r), 0., .63, t, h
                    M.append(m)
                    self.log(event="from_afar", at=p, radius=r, height=h)
            for s in getattr(self, "waited", ()):
                if len(good) + len(M) < n and all(np.linalg.norm(s.xy - o.xy) > .03 for o in good + M) and any(np.linalg.norm(self.stand(t) - s.xy) < .04 for t in new) and s.fit > .5:
                    self.log(event="as_first_seen", at=s.xy, fit=s.fit)
                    M.append(s)
        for m in M:
            self.moved(m.xy, m.xy, max(m.size) / 2, m.height)
        self.log(event="found_later", at=[m.xy for m in M])
        if self.upright:                                    # one of ours, close to where it was put: how large it is was seen better before it stood in the row
            missing, there = [s for s in S if not any(s is o for o in good + small)], 0
            for i, m in enumerate(M):
                s = min(missing, key=lambda s: np.linalg.norm(s.xy - m.xy), default=None)
                if s is not None and np.linalg.norm(s.xy - m.xy) < .03 and (m.fit < .75 or min(m.size) < .012 or .55 < np.mean(m.size) / np.mean(s.size) < 1.8):
                    missing = [o for o in missing if o is not s]
                    off = float(np.linalg.norm(s.xy - m.xy))
                    self.log(event="same_as_before", at=m.xy, off=off)
                    if off > .012:
                        s.xy = m.xy.copy()
                    there += off < .015
                    M[i] = s
            if len(good) + there >= n:
                return None
        return good + M[:n - len(good)] if M else None

    def whole(self, s):
        """Where it shows up to its very top."""
        return self.silhouette(s, max(1., getattr(s, "top", 0.) / max(s.height, .01)))

    def without(self, T, S):
        """Outlines that run into those of things already known: keep only what the known ones do not explain."""
        if not S:
            return T
        known = np.any([self.whole(s) for s in S], 0)
        known = cv2.dilate(known.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        out = []
        for t in T:
            share = (t.mask & known).sum() / max(t.mask.sum(), 1) if t.base is None and t.mask is not None else 0
            if share > .15:
                m = cv2.morphologyEx((t.mask & ~known).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
                n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
                k = max(range(1, n), key=lambda i: st[i, 4], default=0)
                if k and st[k, 4] > max(60, .2 * t.mask.sum()):
                    m = lab == k
                    y, x = np.nonzero(m)
                    P = kin.unproject(np.c_[x, y].astype(float), TABLE + .02)[:, :2]
                    (_, _), (l, w), yaw = cv2.minAreaRect(np.float32(P * 1000))
                    c = eyes.Thing(m, t.foot, t.height, t.fit, P.mean(0), (max(l, w) / 1000, min(l, w) / 1000, np.deg2rad(yaw + (90 if l < w else 0))), np.median(self.head.v[m], 0), t.area * m.sum() / t.mask.sum())
                    self.log(event="cut", at=t.xy, left=c.xy, share=share)
                    t = c
            out.append(t)
        return out

    def silhouette(self, s, share=1.):
        """Where this thing shows in the head picture (its lowest part only, if share < 1)."""
        P = s.xy + s.pts
        U = np.concatenate([kin.project(np.c_[P, np.full(len(P), TABLE + s.z0 + z)]) for z in (0., s.height * share)])
        hull = np.zeros(self.see.shape, np.uint8)
        cv2.fillConvexPoly(hull, cv2.convexHull(np.float32(U)).round().astype(np.int32), 1)
        return hull > 0

    def strain(self, arm, xy, z=.17):
        """0 = the hand can hold something high above this place in many ways, 1 = in none."""
        memo = self.__dict__.setdefault("memo", {})
        key = (arm, round(float(xy[0]) / .02), round(float(xy[1]) / .02))
        if key not in memo:
            W = np.deg2rad(np.arange(0, 360, 30))
            M = [grasp_R(np.array([np.cos(w), np.sin(w), 0]), g * np.array([-np.sin(w), np.cos(w), 0]), t) for w in W for g in (1, -1) for t in np.deg2rad((15, 30))]
            _, ok = solve(arm, np.repeat(np.r_[xy, TABLE + z][None], len(M), 0), np.array(M))
            memo[key] = max(0., 1 - ok.sum() / 8)
        return memo[key]

    @staticmethod
    def fill_in(S, x, y, w, gap=.028):
        """What stands in the row in the right order stays; the others get places between and beside. None if they do not fit."""
        up = 1 if x[-1] >= x[0] else -1
        X = [up * s.xy[0] if abs(s.xy[1] - y) < .015 else None for s in S]
        have = [v for v in X if v is not None]
        if len(have) < 2 or have != sorted(have):
            return None
        i = 0
        while i < len(X):
            if X[i] is not None:
                i += 1
                continue
            j = i
            while j < len(X) and X[j] is None:
                j += 1
            need = w[i:j].sum()                               # a run of empty places i..j-1
            if i and j < len(X):
                a, b = X[i - 1] + w[i - 1] / 2, X[j] - w[j] / 2
                g = (b - a - need) / (j - i + 1)
                if g < gap:
                    return None
                c = a
                for k in range(i, j):
                    X[k] = c + g + w[k] / 2
                    c = X[k] + w[k] / 2
            elif i:
                for k in range(i, j):
                    X[k] = X[k - 1] + w[k - 1] / 2 + .05 + w[k] / 2
            else:
                for k in range(j - 1, i - 1, -1):
                    X[k] = X[k + 1] - w[k + 1] / 2 - .05 - w[k] / 2
            i = j
        X = up * np.array(X)
        return X if np.abs(X).max() < .37 else None

    def row(self, a, S, wait=()):
        turned = all(hasattr(s, "lathe") for s in S)
        size = lambda s: s.lathe[0] + 2 * s.lathe[1] if turned else high(s) + .5 * sum(s.size)
        key, way = a.sort if a.sort else ("x", 1)
        S.sort(key=lambda s: way * {"size": size, "height": lambda s: s.height, "x": lambda s: s.xy[0]}.get(key, size)(s))
        if isinstance(a.order, tuple) and a.order[1] < 0:
            S = S[::-1]
        w = np.array([max(s.size) for s in S])
        gap = min(.06, (.62 - w.sum()) / (len(S) - 1))
        x = np.cumsum(w + gap) - w / 2 - gap
        x = x - (x[0] - w[0] / 2 + x[-1] + w[-1] / 2) / 2
        rows = []
        for y, dx in itertools.product((.03, .0, -.03, -.06, -.10, -.15, -.20), (0, -.05, .05, -.10, .10)):         # the row that crosses the fewest things and is easy to reach
            cross = sum(abs(s.xy[1] - y) < max(s.size) / 2 + .05 and np.abs(x + dx - s.xy[0]).min() < .10 for s in S)
            if np.abs(x + dx).max() > .36:
                continue
            hard = [min(max(self.strain(k, s.xy), self.strain(k, (u + dx, y))) for k in ARMS) for s, u in zip(S, x)]
            hard = sum(hard) + sum(h > .9 for h in hard)                 # no single hand can do that one: handing over takes as long as two moves
            rows.append((.6 * cross + 1.5 * hard + 1.5 * max(0, -y - .1) + 2 * abs(dx), y, dx))
        _, y, dx = min(rows)
        if getattr(self, "line_y", None) is None:
            self.log(event="line", cost=min(rows)[0], y=y, shift=dx)
            x = x + dx
        if getattr(self, "line_y", None) is not None:       # a repair: leave what already stands in the row where it is
            y = self.line_y
            put = [s.xy[0] - u for s, u in zip(S, x) if abs(s.xy[1] - y) < .012]
            x = x + (np.median(put) if put and np.abs(x + np.median(put)).max() < .36 else 0.)
            keep = self.fill_in(S, x, y, w)
            x = x if keep is None else keep
        self.line_y = y
        self.log(event="row", at=[s.xy for s in S], to=x, y=y, size=[s.size for s in S], height=[s.height for s in S], top=[high(s) for s in S], outline=[self.stature(s.thing) if getattr(getattr(s, "thing", None), "mask", None) is not None else None for s in S])
        todo = [(s, np.array([u, y])) for s, u in zip(S, x) if not any(s is w for w in wait)]
        if wait:
            self.log(event="unsure", at=[s.xy for s in wait])
        def wide(o):                                        # one that was badly seen: keep clear of what the head camera shows of it
            t = getattr(o, "thing", None)
            if not any(o is u for u in wait) or t is None or t.mask is None:
                return o
            r, h = self.stature(t)
            r = max(r, np.mean(o.size) / 2)
            w = np.linspace(0, 2 * np.pi, 24, endpoint=False)
            p = Solid((self.stand(t) + o.xy) / 2, np.concatenate([np.c_[np.cos(w), np.sin(w)] * r * k for k in (1, .7, .4)]), max(h, o.height))
            p.size = (2 * r, 2 * r)
            return p
        for _ in range(3 * len(S)):
            todo = [v for v in todo if np.linalg.norm(v[0].xy - v[1]) > .012]
            if not todo:
                break
            free = [v for v in todo if all(np.linalg.norm(o.xy - v[1]) > (max(o.size) + max(v[0].size)) / 2 + .012 for o in S if o is not v[0])]
            done = False
            def shuts(v):                                   # standing there it would leave no room for the hand that still has to fetch another one
                return high(v[0]) > .05 and any(o is not v[0] and np.linalg.norm(o.xy - v[1]) < max(v[0].size) / 2 + .075 for o, _ in todo)
            far = sorted(free, key=lambda v: (shuts(v), -np.linalg.norm(v[0].xy - v[1])))           # the longest way first, while the row is still empty
            for (s, dst), easy in [(v, True) for v in far] + [(v, False) for v in far]:
                rest = [wide(o) for o in S if o is not s]
                if self.move(s, dst, near=rest, near1=rest, free_turn=True, easy=easy):
                    s.xy, s.stuck, done = dst.copy(), False, True
                    yield
                    break
                s.stuck = not easy
            if not done:                                    # every place is taken: put one out of the way
                rest = [v for v in todo if not hasattr(v[0], "aside")]            # (those already waiting beside the row keep their turn)
                if not rest:
                    break
                shut = lambda v: sum(np.linalg.norm(v[0].xy - q) < (max(o.size) + max(v[0].size)) / 2 + .012 for o, q in todo if o is not v[0])
                s, dst = max(rest, key=lambda v: (shut(v), -np.linalg.norm(v[0].xy - v[1])))          # the one that stands in the way of the most others
                s.aside = True
                to = self.spot(max(s.size), [(*o.xy, max(o.size) / 2) for o in S if o is not s] + [(*v[1], max(v[0].size) / 2) for v in todo])
                rest = [o for o in S if o is not s]
                if to is None or not self.move(s, to, near=rest, near1=rest, free_turn=True):
                    continue
                s.xy = np.array(to)
                yield

    def do_align(self, a, T, acts):
        """Push the things into a straight row with a long straight tool."""
        tool = self.pick_out(a.tool or words.NP("ruler", "tool", 1), [t for t in T if t.axes[0] > 2.5 * t.axes[1]], 1, move=False)
        B = self.pick_out(a.things[0], T, a.things[0].count, tool)
        if not tool or len(B) < 2:
            return
        for tries in range(2):
            t = tool[0]
            c, yaw, half = t.xy, t.axes[2], t.axes[1] / 2
            P = np.array([b.xy for b in B])
            m = np.array([-np.sin(yaw), np.cos(yaw)])
            if ((P - c) @ m).mean() < 0:
                yaw, m = yaw + np.pi, -m
            size = np.median([min(b.axes[:2]) for b in B]) / 2
            ahead = (P - c) @ m - half - size
            if tries and np.ptp(ahead) < .005 and ahead.max() < .008:
                return

            def cost(w):
                u = np.array([np.cos(w), np.sin(w)])
                gap = np.diff(np.sort(P @ u)).min()
                return .3 * np.rad2deg(abs(w - yaw)) + 2000 * max(0, 2.6 * size + .005 - gap) + .5 * abs(np.rad2deg(np.arctan(np.tan(w))))
            path = None
            for end in sorted([yaw, *(yaw + np.deg2rad(np.arange(-25, 26, 2.5)))], key=cost)[:8]:
                travel = ((P - c) @ np.array([-np.sin(end), np.cos(end)])).max() - half - size + 3.6 * size
                for reach in ((.17, .14, .20, .11) if t.axes[0] > .35 else (.3 * t.axes[0], 0)):
                    path = path or self.sweep(c, yaw, end, half, travel, reach)
                if path:
                    break
            self.log(event="sweep", tool=c, yaw=yaw, end=end, travel=travel, half=half, ok=bool(path))
            if not path:
                return
            self.follow(path)
            self.home()
            yield
            T = self.survey()
            tool = self.pick_out(a.tool or words.NP("ruler", "tool", 1), [t for t in T if t.axes[0] > 2.5 * t.axes[1]], 1, move=False)
            B = self.pick_out(a.things[0], T, a.things[0].count, tool)
            if not tool or len(B) < 2 or self.t > 110:
                return

    def do_reset(self, a, T, acts):
        self.home()
        yield

    def after_move(self, T, acts):
        """Whatever the instruction wants after every single move."""
        for a in acts:
            if a.each and a.do == "press":
                yield from self.do_press(a, T, acts)

    def do_swap(self, a, T, acts):
        S = []
        for n in a.things:
            S += yield from self.find(n, T, n.count or (1 if len(a.things) > 1 else 2), [s.thing for s in S])
        if len(S) < 2:
            return
        A, B = S = S[:2]
        two = [s.thing for s in S]
        homes = [np.array(t.base.flat.xy) if hasattr(t.base, "flat") else s.xy.copy() for t, s in zip(two, S)]
        size = max(np.hypot(*s.size) for s in S)
        self.busy = two + [t.base for t in two if t.base is not None]
        z = [s.z0 for s in S]
        free, zf = None, 0.
        if a.tool is not None:              # "using the empty mat"
            taken = [t.base for t in two if t.base is not None]
            pads = [t for t in T if t.base is None and not any(t is b for b in taken)]
            full = lambda b: sorted(b.flat.size)[::-1] if hasattr(b, "flat") else b.axes          # the thing on it hides a part of it in the first picture
            named = [t for o in acts if o is not a for n in o.things if n.kind != a.tool.kind for t in self.pick_out(n, T, n.count or 1, self.busy, move=False)]      # the instruction calls these something else
            like = [(sum(abs(np.log(t.axes[k] / full(b)[k])) for k in (0, 1) for b in taken) + 1. * any(t is o for o in named) + 3 * np.abs(t.color[:2] - np.mean([b.color[:2] for b in taken], 0)).sum() if taken else -kind_score(t, a.tool.kind), i) for i, t in enumerate(pads)]
            if like:
                pad = pads[min(like)[1]]
                free, zf = np.array(pad.xy), z[0]
                self.busy = self.busy + [pad]
        if free is None:
            free = self.spot(size, [(*t.xy, np.hypot(*t.axes[:2]) / 2) for t in T if t.area > 2e-4], (homes[0] + homes[1]) / 2)
        turn = self.pose_turn(A, B) if a.keep_pose else 0.
        if a.keep_pose:
            turn, to_b, to_a = self.exchange(A, B, turn)
            if np.linalg.norm(to_b - B.xy) < .012 and np.linalg.norm(to_a - A.xy) < .012:
                homes = [to_a if np.allclose(homes[0], A.xy) else homes[0], to_b if np.allclose(homes[1], B.xy) else homes[1]]
        half = turn / 2 if abs(turn) > 1 else 0.               # the one that moves twice turns a part of the way each time: it saves time
        legs = lambda f: ((A, f, zf, half), (B, homes[0], z[0], -turn), (A, homes[1], z[1], turn - half))
        way = (None, None, None)
        if not any(getattr(s, "rim", False) for s in S):             # which hands, and which free place: look at all three moves together
            c = (homes[0] + homes[1]) / 2
            full = [(*t.xy, np.hypot(*t.axes[:2]) / 2) for t in T if t.area > 2e-4]
            F = [free] + ([] if a.tool is not None else [f for d in ((.12, 0), (-.12, 0), (0, .12), (0, -.1)) for f in [self.spot(size, full, c + d)] if f is not None and np.linalg.norm(f - free) > .03])
            best, now = None, self.arm
            for f in F:
                cost, at = {}, {id(A): A, id(B): B}
                for i, (s, dst, dz, w) in enumerate(legs(f)):
                    o = at[id(B if s is A else A)]
                    for k in ARMS:
                        self.arm = k
                        g = self.plan(at[id(s)], dst, w, dz, near=[o], near1=[o] if np.linalg.norm(o.xy - dst) > .02 else [], arms=(k,))
                        cost[i, k] = 9. if g is None else g["cost"]
                    n = Solid(np.array(dst, float), at[id(s)].turned(w), s.height, dz)
                    at[id(s)] = n
                for ks in itertools.product(ARMS, repeat=3):
                    v = sum(cost[i, k] for i, k in enumerate(ks)) + .35 * sum(p != q and p is not None for p, q in zip((now, *ks), ks))
                    if best is None or v < best[0]:
                        best = (v, ks, f)
            self.arm = now
            if best[0] < 9:
                _, way, free = best
            self.log(event="route", cost=best[0], arms=[str(k)[0] == "r" for k in best[1]], free=best[2])
        self.first_places = [Solid(s.xy.copy(), s.pts, s.height, s.z0) for s in S]
        for s in S:
            self.know(s)
        for (s, dst, dz, w), k in zip(legs(free), way):
            bare = self.bare(dst, dz, s)
            others = [o for o in S if o is not s]
            kw = dict(near=others, near1=[o for o in others if np.linalg.norm(o.xy - dst) > .02])
            if not (self.move(s, dst, w, dz, _relay=True, arms=(k,), **kw) if k else False) and not self.move(s, dst, w, dz, **kw):
                return
            s.xy, s.z0, s.pts, s.yaw = np.array(dst, float), dz, s.turned(w), s.yaw + w
            yield
            yield from self.make_sure(s, others, bare, a.keep_pose)
            yield from self.after_move(T, acts)

    # ---------- did it arrive? ----------
    UNIT = np.array([.05, .05, .38])

    def know(self, s):
        """Remember what colour it shows to the head camera."""
        m = cv2.erode(self.silhouette(s).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & self.head.see
        s.shows = np.median(self.head.v[m], 0) if m.sum() > 20 else None
        self.start = self.head.v, self.head.see

    def bare(self, dst, dz, s):
        """The colour of an empty place there: of what lies there, or of the table around."""
        for t in self.table or ():
            if t.mask is not None and any(u.base is t for u in self.table) and np.linalg.norm(t.xy - dst) < .4 * max(t.axes[:2]):
                return t.color
        m = np.zeros(self.see.shape, np.uint8)
        cv2.circle(m, tuple(int(v) for v in kin.project(np.r_[dst, TABLE + dz][None])[0].round()), 6, 1, -1)
        v, see = self.start
        stood = np.any([self.silhouette(o) for o in self.first_places], 0) if getattr(self, "first_places", None) else np.zeros_like(see)
        m = (m > 0) & see & ~stood
        if m.sum() > 20:
            return np.median(v[m], 0)
        ring = np.zeros(self.see.shape, np.uint8)
        cv2.circle(ring, tuple(int(v) for v in kin.project(np.r_[dst, TABLE + dz][None])[0].round()), 40, 1, -1)
        return np.median(v[(ring > 0) & see & ~self.head.fg], 0)

    def arrived(self, s, bare):
        """The hand has just let go and is above it: does the wrist picture show the thing's colour there, or that of the empty place? None = cannot tell."""
        if s.shows is None or self.arm is None or np.linalg.norm((s.shows - bare) / self.UNIT) < .6:
            return None
        V = self.wrist_view(self.arm)
        P = s.xy + .6 * s.pts
        P = np.c_[P, np.full(len(P), TABLE + s.z0 + s.height)]
        u = V.cam.project(P).round().astype(int)
        ok = (V.cam.depth(P) > .03) & (u >= 0).all(1) & (u[:, 0] < 640) & (u[:, 1] < 480)
        u = u[ok]
        u = u[V.see[u[:, 1], u[:, 0]]]
        if len(u) < .3 * len(P):
            return None
        c = V.v[u[:, 1], u[:, 0]]
        own, no = (np.linalg.norm((np.median(c, 0) - k) / self.UNIT) for k in (s.shows, bare))
        self.log(event="arrived", at=s.xy, like_itself=own, like_the_empty_place=no)
        return not (no < .5 * own and own > .6)

    def make_sure(self, s, others, bare, keep=False):
        """If it was lost on the way: find it by its colour, where nothing of the kind was before, and bring it again."""
        gone, self.gone = self.gone, False
        if not gone and self.arrived(s, bare) is not False:
            return
        dst, dz, pts, yaw = s.xy.copy(), s.z0, s.pts, s.yaw
        self.aside()
        yield
        self.see = self.clear
        self.table = T = self.survey()
        near = lambda v: np.linalg.norm((v - s.shows) / self.UNIT, axis=-1) < .4 * min(6., np.linalg.norm((s.shows - bare) / self.UNIT))
        v0, see0 = self.start
        known = cv2.dilate(np.any([self.silhouette(o) for o in others] or [np.zeros_like(self.see)], 0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        m = near(self.head.v) & self.see & ~known & ~(near(v0) & see0 & ~self.silhouette(s))
        first = np.any([self.silhouette(o) for o in getattr(self, "first_places", ())] or [np.zeros_like(self.see)], 0)
        m |= near(self.head.v) & self.see & ~known & first
        n, lab, st, cen = cv2.connectedComponentsWithStats(cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))
        size = self.silhouette(s).sum()
        k = max(range(1, n), key=lambda i: st[i, 4], default=0)
        self.log(event="lost", what=dst, parts=[int(q) for q in sorted(st[1:, 4])[::-1][:4]], size=int(size), at=kin.unproject(cen[k].astype(float), TABLE + s.height / 2)[:2] if k else None)
        if not k or st[k, 4] < .25 * size:
            return
        xy = kin.unproject(cen[k].astype(float), TABLE + s.height / 2)[:2]
        t = eyes.Thing(lab == k, None, s.height, 1., xy, (*s.size, 0.), s.shows, float(np.prod(s.size)))
        t.kind = "block"
        M = (yield from self.closer([t]))[0]
        if M is not None and M.fit > .6 and np.linalg.norm(M.xy - xy) < .03 and .5 < np.prod(M.size) / np.prod(s.size) < 1.8:
            xy, now = M.xy, M.pts
        else:
            now = pts
        w = shape.register(now, pts - pts.mean(0), 0.)[0] if keep else 0.
        s.xy, s.pts, s.z0 = np.array(xy, float), now, 0.
        rest = [o for o in others if np.linalg.norm(o.xy - dst) > .02]
        if self.move(s, dst, w, dz, near=others, near1=rest, _relay=True):
            s.xy, s.z0, s.pts, s.yaw = dst, dz, pts, yaw
            self.log(event="brought_again", to=dst)
            yield

    def exchange(self, A, B, w0):
        """(turn, place for A, place for B) so that each of two like things ends exactly where the other stood.

        The two footprints are laid on each other at every plausible height; the mean evens out an error in the height."""
        H = [{round(h, 3): (q, F, w) for q, F, h, w in reversed(getattr(s, "other", None) or [])} for s in (A, B)]
        both = [h for h in H[0] if .004 < h < .04 and h in H[1]]
        q = {h: H[0][h][0] + H[1][h][0] for h in both}
        got = []
        for h in both:
            if q[h] > max(q.values()) - .05:
                P = []
                for k in H:
                    _, F, w = k[h]
                    j, i = np.nonzero(F)
                    P.append(np.c_[i, j] * w.cell + w.cell / 2 - w.half + w.xy)
                a, b = P[0].mean(0), P[1].mean(0)
                w, d = shape.register(P[0] - a, P[1] - b, w0)
                if abs((w - w0 + np.pi) % (2 * np.pi) - np.pi) < np.deg2rad(12):
                    R = kin.rot(2, w)[:2, :2]
                    got.append((w - w0, *(b + d + R @ (A.xy - a)), *(a + R.T @ (B.xy - b - d))))
        if not got:
            return w0, B.xy, A.xy
        m = np.mean(got, 0)
        self.log(event="exchange", heights=both, turn=w0 + m[0], place_a=m[1:3], place_b=m[3:], spread=np.ptp(got, 0))
        # both are the same shape, and an outline seen from two sides only ever shows too much: keep what both footprints agree on
        R, P, Q = kin.rot(2, w0 + m[0])[:2, :2], A.xy + A.pts, B.xy + B.pts
        Y = (P - A.xy) @ R.T + m[1:3]
        keep = np.array([((Q - y) ** 2).sum(1).min() < .0016 ** 2 for y in Y])
        back = np.array([((Y - y) ** 2).sum(1).min() < .0016 ** 2 for y in Q])           # and the other way round
        if min(keep.mean(), back.mean()) < 1 and keep.mean() > .5 and back.mean() > .5:
            A.pts = A.pts[keep]
            B.pts = B.pts[back]
            for s in (A, B):
                (_, _), (l, w), yaw = cv2.minAreaRect(np.float32(s.pts * 1000))
                s.size = (max(l, w) / 1000, min(l, w) / 1000)
            self.log(event="shared_shape", kept=(keep.mean(), back.mean()))
        return w0 + m[0], m[1:3], m[3:]

    def pose_turn(self, A, B):
        """Turn that brings footprint A onto footprint B."""
        grid = lambda P: set(map(tuple, np.round(P / .003).astype(int)))
        b = grid(B.pts)
        score = [(len(grid(A.turned(w)) & b), w) for w in np.deg2rad(np.arange(-180, 180, 5))]
        w0 = max(score)[1]
        w0 = max((len(grid(A.turned(w)) & b), w) for w in w0 + np.deg2rad(np.arange(-5, 5.1, 1)))[1]
        d = (B.yaw - A.yaw - w0 + np.pi / 4) % (np.pi / 2) - np.pi / 4        # the straight sides say it more exactly
        self.log(event="turn", overlap=w0, sides=w0 + d)
        return w0 + d if abs(d) < np.deg2rad(12) else w0

    def do_press(self, a, T, acts):
        if getattr(self, "slotted", None) and a.things and a.things[0].noun in ("lever", "handle", "knob", "switch"):        # a part of the box that was just filled
            yield from self.push_lever(self.slotted)
            return
        B = sorted(self.pick_out(a.things[0], T, a.things[0].count or 1, self.busy, move=False), key=lambda t: t.xy[0])
        times = [a.times if isinstance(a.times, int) else 1] * len(B)
        if isinstance(a.times, words.NP):
            signs = sorted((t for t in self.pick_out(a.times, T, len(B), B, move=False)), key=lambda t: t.xy[0])
            times = [self.read_sign(s) or 1 for s in signs] + [1] * (len(B) - len(signs))
        confirm = next((c for c in acts if c.confirm and c is not a and c.do == "press"), None)
        if a.confirm and any(c.do == "press" and c is not a for c in acts):
            return                           # already done after each count
        ok = self.pick_out(confirm.things[0], T, 1, B, move=False) if confirm else []
        self.log(event="press", at=[b.xy for b in B], times=times, confirm=[t.xy for t in ok])
        todo = [t for t in B + ok if not hasattr(t, "solid")]
        for t, m in zip(todo, (yield from self.closer(todo)) if todo else []):      # the height of a button needs a second view
            t.solid = m
        for b, n in zip(B, times):
            self.tap(b, n)
            for c in ok:
                self.tap(c, 1)
        yield

    def tap(self, t, n):
        xy, top = (t.solid.xy, max(t.solid.height, .015)) if getattr(t, "solid", None) else (t.xy, .035)
        cost = {}
        for k in ARMS:                          # an arm that reaches the whole stroke; rather the one already in use
            _, ok = solve(k, [np.r_[xy, TABLE + z] for z in (.02, .05, .08)], [DOWN] * 3)
            cost[k] = np.linalg.norm(xy - kin.BASE[k][:2]) + (.12 if self.arm and k != self.arm else 0) + (0 if ok.all() else 5)
        arm = min(cost, key=cost.get)
        self.log(event="tap", arm=arm, xy=xy, top=top, times=n)
        self.press(arm, xy, top, n)

    def read_sign(self, t):
        n, q = reader.read(self.first, t.mask)
        self.log(event="sign", at=t.xy, number=n, score=q)
        return n
