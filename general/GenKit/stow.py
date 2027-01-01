"""Things packed into an open box, each lengthwise with its front to the side the sentence names."""
import itertools
import re
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.spatial import cKDTree

from . import entire, crate, cutout, kin
from .base import ARMS, ASIDE, TABLE, UP, expm, grasp_R, grip, solve
from .setright import Righter
from .upend import Rod, segment

WAYS = {"left": (-1., 0.), "right": (1., 0.), "back": (0., 1.), "away": (0., 1.), "forward": (0., 1.), "robot": (0., -1.), "you": (0., -1.), "front": (0., -1.)}


def heading(text):
    """The direction the fronts should point to, or None: "with their front sides facing left"."""
    m = re.search(r"\b(?:fronts?|heads?|faces?|noses?|tips?|toes?)(?:\s+(?:sides?|ends?|parts?))?\s+(?:all\s+)?(?:facing|pointing|turned|directed|towards?|to|oriented)\s+(?:to\s+|towards?\s+)?(?:the\s+)?(\w+)", text.lower())
    return np.array(WAYS[m.group(1)]) if m and m.group(1) in WAYS else None


def front(rod, rgb):
    """Direction (on the table) of the front of a lying thing, and why. A tool: the end that is not the handle. Other things: the wide opening or rear window is at the back,
    and on something dark all over the bright windscreen is nearer to the front."""
    w = rod.wide / max(np.median(rod.wide), 1e-6)
    if rod.length > 4. * np.median(rod.wide):
        dev = [float(np.mean(np.abs(np.log(np.clip(w[k], .15, 6))))) for k in (slice(1, 5), slice(-5, -1))]
        if max(dev) < .2:                                                # neither end looks special: does something very thin go on there?
            L = cv2.GaussianBlur(rgb.astype(np.float32).mean(2), (0, 0), .7)
            for k, e in enumerate((-1, 1)):
                a, b = np.meshgrid(np.linspace(.006, .040, 18) + rod.length / 2, np.linspace(-.02, .02, 21))
                uv = kin.HEAD.project(np.c_[(rod.c + e * a[..., None] * rod.d + b[..., None] * rod.n).reshape(-1, 2), np.full(a.size, rod.z)]).astype(np.float32).reshape(21, 18, 2)
                g = cv2.remap(L, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR)
                dev[k] = float(np.mean(g[7:14].max(0) - np.median(g, 0))) / 100
        ends = both_ends(rod, rgb)
        if ends is not None and abs(ends[0] - ends[1]) > .12 and (max(dev) < .45 or min(dev) > .5 * max(dev)):
            return (-rod.d if ends[0] > ends[1] else rod.d), f"ends {ends[0]:.2f} {ends[1]:.2f}"
        return (-rod.d if dev[0] > dev[1] else rod.d), f"tool {dev[0]:.2f} {dev[1]:.2f}"
    y, x = np.nonzero(rod.mask)
    P = kin.unproject(np.c_[x, y].astype(float), rod.z)[:, :2] - rod.c
    s, v = P @ rod.d / rod.length, P @ rod.n
    lum = np.log(rgb[y, x].astype(float).mean(1) + 8)
    inner = (np.abs(v) < .36 * rod.width) & (np.abs(s) < .43)
    if np.median(lum[inner]) < np.log(38):                                  # its lighter patch, not the lamps at its very ends
        k = inner & (np.abs(s) < .33) & (lum > np.log(62))
        if k.sum() > 12:
            m = float(np.median(s[k]))
            return (rod.d if m > 0 else -rod.d), f"windscreen {m:.2f}"
    m = cabin(rod.mask, y, x, s, v / rod.width, lum, inner)
    if m is not None:
        return (-rod.d if m > 0 else rod.d), f"cabin {m:.2f}"
    low = lum < min(np.log(48), np.percentile(lum[inner], 30))
    I = np.zeros(rod.mask.shape, np.uint8)
    k = low & (np.abs(v) < .47 * rod.width) & (np.abs(s) < .46)
    I[y[k], x[k]] = 1
    I = cv2.distanceTransform(I, cv2.DIST_L2, 3)
    top = float(I.max())
    if top > 3.4:
        a, b = np.unravel_index(int(I.argmax()), I.shape)
        m = float((kin.unproject(np.array([[b, a]], float), rod.z)[0, :2] - rod.c) @ rod.d / rod.length)
        L = cv2.connectedComponents((I > 1.2).astype(np.uint8), connectivity=4)[1]
        q = s[L[y, x] == L[a, b]]
        if q.min() < -.14 and q.max() > .14:                                # it reaches over the middle to both sides: no opening at one end but glass all round, further back than the middle
            m = float(q.min() + q.max()) / 2
            if abs(m) > .012:
                return (-rod.d if m > 0 else rod.d), f"glass {m:.2f}"
            m = 0.
        if abs(m) > .06:
            return (-rod.d if m > 0 else rod.d), f"opening {m:.2f} {top:.1f}"
    m = float((low & (s > .22)).sum() - (low & (s < -.22)).sum())                  # engine, spoiler: the darker end is the rear one
    return (-rod.d if m > 0 else rod.d), f"rear {m:.0f}"


def both_ends(rod, rgb):
    """How much the two ends of a tool (towards -d, +d) differ in width from its middle part, seen in the picture itself also beyond its outline: a head or a thin neck of another colour is often missing there."""
    half = rod.length / 2 + .055
    S, V = np.arange(-half, half + 1e-6, .0015), np.arange(-.045, .0451, .0015)
    P = rod.c + S[:, None, None] * rod.d + V[None, :, None] * rod.n
    uv = kin.HEAD.project(np.c_[P.reshape(-1, 2), np.full(P.size // 2, rod.z)]).astype(np.float32).reshape(len(S), len(V), 2)
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    I = cv2.remap(lab, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR)
    m = cv2.remap(rod.mask.astype(np.float32), uv[..., 0], uv[..., 1], cv2.INTER_LINEAR) > .5
    out = ~(cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & (np.abs(V)[None] > .5 * np.median(rod.wide) + .006)
    if out.sum() < 200:
        return None
    X = I[out]
    c = np.median(X, 0)
    w = np.maximum(1.5 * np.median(np.abs(X - c), 0), [3.5, 2.5, 2.5])
    far = np.sqrt((((I - c) / w * [.8, 1, 1]) ** 2).sum(-1))                      # unlike the table around it (a shadow is table that is darker: less weight)
    shade = (I[..., 0] < c[0]) & (np.abs(I[..., 1:] - c[1:]).max(-1) < 9 + .25 * (c[0] - I[..., 0])) & (I[..., 0] > .45 * c[0])
    on = (((far > 3.2) & ~shade) | m).astype(np.uint8)
    n, L = cv2.connectedComponents(cv2.morphologyEx(on, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)), connectivity=8)
    k = np.bincount(L[m], minlength=n) if m.any() else np.zeros(n)
    k[0] = 0
    if k.max() == 0:
        return None
    wide = (L == int(k.argmax())).sum(1) * .0015
    there = np.nonzero(wide > .0025)[0]
    a, b = there.min(), there.max()
    if b - a < 30:
        return None
    mid = np.median(wide[a:b + 1])
    part = max(4, int(.2 * (b - a)))
    f = lambda q: float(np.mean(np.abs(np.log(np.clip(q / mid, .15, 6)))))
    return f(wide[a + 1:a + part]), f(wide[b - part + 1:b])


def cabin(mask, y, x, s, v, lum, inner):
    """One large dark patch, set off clearly from a light body and about half as long as that (glass all round): where its middle lies along it; it sits further back than the middle. None if there is no such patch."""
    a = lum[inner]
    if len(a) < 60:
        return None
    best = None
    for c in np.linspace(a.min(), a.max(), 40)[1:-1]:                        # the cut that parts dark from light best
        k = a < c
        if .02 < k.mean() < .98:
            q = k.mean() * (1 - k.mean()) * (a[~k].mean() - a[k].mean()) ** 2
            if best is None or q > best[0]:
                best = q, c, a[~k].mean() - a[k].mean()
    if best is None or best[2] < 1.7:
        return None
    I = np.zeros(mask.shape, np.uint8)
    k = (lum < best[1]) & (np.abs(v) < .47) & (np.abs(s) < .47)
    I[y[k], x[k]] = 1
    n, L, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(I, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), connectivity=4)
    if n < 2:
        return None
    k = L[y, x] == 1 + int(st[1:, 4].argmax())
    m = float(s[k].min() + s[k].max()) / 2
    return m if .30 < k.mean() < .50 and .45 < np.ptp(s[k]) < .62 and abs(m) > .012 else None


def heavy(rod):
    """Where along it the middle of its weight lies (from its middle): what is wide is thick as well."""
    s = (np.arange(len(rod.wide)) + .5) / len(rod.wide) - .5
    w = np.minimum(rod.wide, 3 * np.median(rod.wide)) ** 2
    return float((s * w).sum() / max(w.sum(), 1e-9) * rod.length)


def balance(rod, front, flat):
    """Where along it (from its middle) it hangs level between the fingers: a flat one by what it is made of; a thick one just behind its middle, it is higher towards the rear than at the front."""
    return heavy(rod) if flat else -.007 * float(np.sign(rod.d @ front))


def body(rod, g, M, s, flat, short=1., swing=True, mid=None, fine=False):
    """Points around the outline of the thing, in the frame of the hand that holds it at g; with how it may swing between the fingers: the heavier side sinks."""
    n = len(rod.wide)
    k = np.unique(np.r_[0, 2, 5, 9, 14, 18, 21, n - 1, int(rod.wide.argmax())])
    if fine:
        k = np.unique(np.linspace(0, n - 1, max(9, int(rod.length / .008))).round().astype(int))
    a = ((k + .5) / n - .5) * rod.length * short
    a[0], a[-1] = -rod.length / 2 * short, rod.length / 2 * short
    P = np.concatenate([rod.c + a[:, None] * rod.d + (rod.off[k] + e * rod.wide[k] / 2)[:, None] * rod.n for e in (-1, 1)])
    P = np.c_[P, np.full(len(P), TABLE + (.010 if flat else .3 * min(rod.width, .08)))] - g
    if swing:
        lever = (heavy(rod) if mid is None else mid) - s
        out = [P]
        for w in ([np.sign(lever) * np.clip(abs(lever) / .025, .5, 1) * .9, -np.sign(lever) * .3] if abs(lever) > .006 else [.45, -.45]):
            out.append(P @ expm(np.r_[rod.n, 0] * w).T)                    # turned about the line between the fingers: the side of +d goes down for w > 0
        P = np.concatenate(out)
    return P @ M


class Stower(Righter):
    def pack(self, acts, text):
        """The act that packs several things into an open box with a given heading, or None."""
        way = heading(text)
        A = [a for a in acts if a.do == "place"]
        if way is None or len(A) != 1 or any(a.do not in ("place", "reset") for a in acts) or A[0].on is None or A[0].on.noun not in ("box", "carton", "crate", "case", "container", "basket", "bin", "tray"):
            return None
        return A[0], way

    def same_box(self, T):
        """The box seen before, wherever it was pushed to: its size and lid are known, only place and turn are looked for. (fit, p, what belongs to it) or None."""
        p, s = crate.find_again(self.box_[0], self.flap, self.first, self.see)
        if s < .68:
            self.log(event="box_lost", fit=s)
            return None
        if np.cos(p[2]) < 0:                                               # turned by more than a quarter: what was the back is the front now
            v = np.array([-np.sin(p[2]), np.cos(p[2])])
            p = np.r_[p[:2] + v * p[4], (p[2] + np.pi + np.pi) % (2 * np.pi) - np.pi, p[3:]]
            self.flap = self.flap[::-1]
        I = crate.outline(p, self.flap, self.first.shape[:2])
        m = I.copy()
        for t in T:
            if t.mask.sum() > 800 and (t.mask & I).sum() > .6 * t.mask.sum():
                m |= t.mask
        return s, p, SimpleNamespace(mask=m, xy=p[:2])

    def box_and_rest(self):
        T = self.clear_look()
        best = self.same_box(T) if getattr(self, "box_", None) is not None and hasattr(self, "flap") else None
        again = best is not None
        for t in [] if again else T:
            if t.mask.sum() > 2500 and t.near < .15:
                p, s = crate.open_box(t.mask, self.first)
                if p[4] > .08 and p[3] > .10 and p[5] > .04 and (best is None or s > best[0]):
                    best = s, p, t
        if not again and (best is None or best[0] < .75):                  # taken apart, because it reaches far back: all of it again
            whole = {id(b): b for _, b in cutout.WHOLE if b.sum() > 2500}
            near = [t.mask for t in T if t.mask.sum() > 400 and t.near < .15]          # or in pieces: those that touch each other
            n, L = cv2.connectedComponents(cv2.dilate(np.any(near, 0).astype(np.uint8), np.ones((11, 11), np.uint8))) if near else (0, None)
            for k in range(1, n):
                m = (L == k) & np.any(near, 0)
                if m.sum() > 2500:
                    whole[id(m)] = m
            for m in whole.values():
                p, s = crate.open_box(m, self.first)
                if p[4] > .08 and p[3] > .10 and p[5] > .04 and (best is None or s > best[0]):
                    best = s, p, SimpleNamespace(mask=m, xy=p[:2])
            if best is None or best[0] < .75:                              # something that touches it has become a part of it: only what has one colour
                f = cutout.features(self.first)
                for m in list(whole.values()):
                    for w in crate.one_colour(m, f):
                        p, s = crate.open_box(w, self.first)
                        if p[4] > .08 and p[3] > .10 and p[5] > .04 and s > .7 and (best is None or s > best[0]):
                            m_ = m.copy()
                            for t in T:
                                if (t.mask & w).sum() < .1 * t.mask.sum():
                                    m_ &= ~t.mask
                            best = s, p, SimpleNamespace(mask=m_ | w, plain=w, xy=p[:2])
                if hasattr(best and best[2], "plain"):
                    self.log(event="box_by_colour", seen=best[0], p=best[1])
        old = getattr(self, "box_", None)
        if old is not None and not again and (best is None or best[0] < .75 or np.linalg.norm(best[1][:2] - old[0][:2]) < .05):          # known already; what lies in it hides some of its edges
            p, s = crate.settle(crate.edge_field(self.first), np.r_[old[0][:3], old[0][3:]], (.006, .003))
            t = min(T, key=lambda t: np.linalg.norm(t.xy - (p[:2] + [0, .1])), default=None)
            if s > .5 and np.abs(p[3:] - old[0][3:]).max() < .02:
                best = s, np.r_[p[:3], old[0][3:]], best[2] if best is not None else t
            elif (best is None or best[0] < .68) and s > .35:
                best = old[1], old[0], t
            elif best is not None and best[0] < .68:                        # it is not there any more, and what was found is no box
                best = None
        if best is None or (best[0] < .65 and old is None) or best[2] is None:
            self.log(event="no_box", best=best and best[0])
            return None, [], T
        p = best[1]
        if old is None:
            self.box_ = p, best[0]
        B, _ = crate.corners(p)
        inside = lambda c: cv2.pointPolygonTest(np.float32(B[:, :2]), (float(c[0]), float(c[1])), True) > -.01
        out = []
        entire.complete([t for t in T if t is not best[2] and t.mask.sum() > 60 and t.axes[0] < .25 and t.xy[1] < .24 and not inside(t.xy)
                         and (t.mask & best[2].mask).sum() < .5 * t.mask.sum()], self.first, self.see & ~best[2].mask)
        for t in T:                                                        # no more than an outline, because it has the colour of the table: all that is within
            y, x = np.nonzero(t.mask)
            if t is not best[2] and 60 < len(x) and .05 < t.axes[0] < .25 and t.xy[1] < .24:
                C = cv2.convexHull(np.int32(np.c_[x, y]))
                if cv2.contourArea(C) > max(400, 4.5 * len(x)):
                    t.mask = cv2.fillConvexPoly(np.zeros(t.mask.shape, np.uint8), C, 1) > 0
                    for o in T:
                        if o is not t and (o.mask & t.mask).sum() > .7 * o.mask.sum() and o is not best[2]:
                            o.mask = np.zeros_like(o.mask)
        if old is None:
            v, F = crate.flaps_by_edges(p, self.first)                       # the two halves of its lid
            if v < .7:
                F = crate.flaps(p, best[2].mask, above=hasattr(best[2], "plain"))
            self.log(event="lid", fit=v, flaps=F)
            self.flap = F
            if v >= .7:
                I = crate.outline(p, F, best[2].mask.shape)                  # what belongs to them is no thing of its own
                U = best[2].mask | I
                for t in T:
                    if t is not best[2] and t.mask.sum() > 800 and (t.mask & I).sum() > .25 * t.mask.sum():
                        U |= t.mask
                best = *best[:2], SimpleNamespace(mask=U, xy=best[2].xy)
        T = [*T, *(SimpleNamespace(mask=m, xy=Rod(m, self.first, thick=.012).c, axes=(1., 1.), off=True) for m in entire.beside(best[2].mask, crate.outline(p, self.flap, best[2].mask.shape)))]
        for t in T:
            if t is best[2] or (not hasattr(t, "off") and (t.mask & best[2].mask).sum() > .5 * t.mask.sum()) or t.mask.sum() < 60 or t.xy[1] > .24 or abs(t.xy[0]) > .6 or t.xy[1] < -.42 or t.axes[0] < .06:
                continue
            r = Rod(t.mask, self.first, thick=.012)
            if inside(r.c) or abs(r.c[0]) > .56 or not -.40 < r.c[1] < .24:
                continue
            t.rod, (t.front, t.whyfront) = r, front(r, self.first)
            out.append(t)
        self.box_ = p, self.box_[1]
        self.wall = crate.walls(p, self.flap, .010)
        self.log(event="box", p=p, seen=best[0], flaps=self.flap, things=[dict(at=t.rod.c, front=t.front, why=t.whyfront, l=t.rod.length, w=t.rod.width) for t in out])
        return p, out, T

    def do_pack(self, a, way):
        self.survey()
        tries, self.laid, seen, self.brought, self.tried_, been, again_ = 0, [], 0, 0, [], [], 0
        while self.t < 1150 and tries < 12:
            tries += 1
            if self.t < 12:
                yield from self.clear_scene()
            else:
                yield from self.clear_box()
            p, R, T = self.box_and_rest()
            if p is not None and self.set_right(p, bool(R)):
                yield
                continue
            if p is None and getattr(self, "box_", None) is None and tries < 4:               # not seen yet: another picture, no two are quite the same
                continue
            if p is None or not R:
                break
            if len(R) + len(self.laid) > seen or (seen and len(R) > seen - len(self.laid)):          # one is still, or again, outside
                self.laid = self.laid[:max(0, seen - len(R))]
            seen = max(seen, len(R))
            best = self.try_leaning(lambda: self.stow_plan(p, R, way), lambda b: max(b["hits"]) / .009)
            if (best is None or max(best["hits"]) > .009) and self.brought < 5:        # the arm would get in the way: lay one down where the other hand can take it
                R2 = [t for t in R if all(np.linalg.norm(t.rod.c - k) > .05 for k in been)]          # each one only once
                b2 = self.try_leaning(lambda: self.stow_plan(p, R2, way, nearer=True, near=[t for t in R if not any(t is o for o in R2)]), lambda b: max(b["hits"]) / .012) if R2 else None
                if b2 is not None and max(b2["hits"]) < .012:
                    been += [np.array(b2["to"]), np.array(b2["t"].rod.c)]             # also where it is now: if it stays there it slipped, and the same again would not help
                    self.tried_.append((b2["t"].rod.c, b2["g"][:2], b2["M0"]))
                    self.brought += 1
                    self.stow_go(b2)
                    self.log(event="nearer", arm=b2["arm"], cost=b2["cost"], at=b2["t"].rod.c, to=b2["to"])
                    yield
                    continue
            if best is None or max(best["hits"]) > .015:                              # the box would be pushed and turned: rather lay things down anew, then try again
                again_ += 1
                if been and self.brought < 8 and again_ < 3:
                    self.brought, been = max(self.brought - 1, 0) if len(been) > 2 else 5, []
                    continue
                if best is None or max(best["hits"]) > .022:
                    break                                                             # else: nothing else is left to do, a little push is better than to stop
            self.stow_go(best)
            self.laid.append(best["wide"])
            self.tried_.append((best["t"].rod.c, best["g"][:2], best["M0"]))
            self.log(event="stow", **{k: best[k] for k in ("arm", "cost", "kind", "tilt", "lane", "z1", "roll", "hits", "near", "off")}, at=best["t"].rod.c, front=best["t"].front, why=best["t"].whyfront, via=len(best.get("via", ())), high=float(best["path"][3][0][2]), swing="swing" in best)
            yield
        self.home()
        yield

    def clear_box(self):
        """Hands aside, around the box."""
        for a in ARMS:
            if np.abs(self.last()[0][a] - ASIDE[a]).max() > .05:
                self.skirt(a, ASIDE[a], 1.)
        self.hold("left", self.last()[1]["left"], 3)
        yield
        self.see = self.clear if self.clear is not None else self.see

    def knocks(self, arm, Q, g=None, more=0.):
        """How deep the arm, and what it holds (points in the frame of the hand, radius), gets into the walls of the box: one number per pose."""
        if getattr(self, "wall", None) is None:                                      # the box has not been made out yet
            return np.zeros(len(Q))
        P, w, tip, R = kin.chains(arm, np.asarray(Q))
        if getattr(self, "grid_", (None,))[0] is not self.wall:
            self.grid_ = self.wall, cKDTree(self.wall)
        far = lambda X: self.grid_[1].query(X.reshape(-1, 3), distance_upper_bound=.2)[0].reshape(X.shape[:-1])
        d = far(P)
        out = (w + .006 + more - d).max(1)
        if g is not None:
            H = tip[:, None] + (np.einsum("nij,kj->nki", R, g[0]) if g[0].ndim == 2 else np.einsum("nij,nkj->nki", R, g[0]))
            out = np.maximum(out, (g[1] + more - far(H)).max(1))
        return np.maximum(out, 0)

    def skirt(self, arm, q1, g):
        """A joint move that keeps clear of the box, over a raised pose if need be."""
        q0 = self.last()[0][arm]
        p, R = kin.fk(arm, q0)
        ways = [[]]
        for d in ((0, 0, .08), (0, 0, .16), (0, -.08, .12), (0, -.14, .16)):
            q, e, _ = kin.ik(arm, p + np.array(d), R, q0)
            if e < .004:
                ways += [[q], [q, UP[arm]]]
        ways += [[UP[arm]]]
        p1, R1 = kin.fk(arm, q1)
        for d in ((0, 0, .10), (0, -.08, .14)):
            q, e, _ = kin.ik(arm, p1 + np.array(d), R1, q1)
            if e < .004:
                ways += [[q], [UP[arm], q]] + [[*w, q] for w in ways[1:9] if len(w) == 1]
        best = None
        for w in ways:
            W = [q0, *w, q1]
            Q = np.concatenate([a + (b - a) * np.linspace(0, 1, max(4, int(np.abs(b - a).max() / .08)))[:, None] for a, b in zip(W, W[1:])])
            k = self.knocks(arm, Q, more=.035)                                       # the arm lags behind and cuts corners: well clear is better
            v = 30 * float(np.maximum(0, k[4:] - .035).max(initial=0)) + 8 * float(k[4:].max(initial=0)) + 3 * float(np.maximum(0, k - .035).sum()) + .06 * sum(np.abs(b - a).max() for a, b in zip(W, W[1:])) + .05 * len(w)
            if best is None or v < best[0]:
                best = v, w
        for q in best[1]:
            self.joints(arm, q, g)
        self.joints(arm, q1, g)

    def stow_plan(self, p, R, way, nearer=False, near=()):
        x, y, ang, l, w, h = p
        u, v = np.array([np.cos(ang), np.sin(ang)]), np.array([-np.sin(ang), np.cos(ang)])
        side = u if abs(u @ way) >= abs(v @ way) else v
        side = side * np.sign(side @ way)
        wide = [min(t.rod.width, .45 * t.rod.length) for t in R]
        thin = [t.rod.length > 4 * np.median(t.rod.wide) for t in R]
        late = [k for k in self.laid if k > .035]
        spots = []
        if nearer:
            mid = np.array([x, y]) + v * w / 2
            for a, b in itertools.product(np.arange(-.14, .141, .04), np.arange(-.30, .09, .05)):
                c = np.array([a, b])
                if min(np.linalg.norm(c - q.rod.c - q.rod.d * k * q.rod.length) for q in [*R, *near] for k in (-.4, 0, .4)) > .10 and np.linalg.norm(c - mid) > .10 + .7 * max(l, w):
                    spots.append((c, .5 * abs(np.sign(mid[0]) * .08 - a) + .8 * abs(b + .18)))
            spots = sorted(spots, key=lambda k: k[1])[:6]
        C, G = [], 0
        for t, b, f in zip(R, wide, thin):
            if f:
                lanes = [(.75, 0.), (.45, .1)] if not any(k <= .035 for k in self.laid) else [(.45, 0.), (.25, .1)]
            else:
                far = 1 - (b / 2 + .010) / w
                lanes = [(far, 0.), (1 - far, .15)] if not late else [(1 - far, 0.)]
            first = .8 * (not f and any(thin))                                     # flat things on the floor, thick ones over them
            rod = t.rod
            turn = np.arctan2(side[1], side[0]) - np.arctan2(t.front[1], t.front[0])
            Q = expm(np.array([0, 0, 1.]) * ((turn + np.pi) % (2 * np.pi) - np.pi))
            n, mid_ = len(rod.wide), float(np.clip(balance(rod, t.front, f), -.3 * rod.length, .3 * rod.length))
            firm = 6 if f else 14                                                  # a thick one swings round if it is not held there
            for s in mid_ + np.arange(-.05, .051, .0167):
                k = int((s / rod.length + .5) * n)
                if not 2 <= k < n - 2:
                    continue
                b0 = float(np.median(rod.wide[k - 1:k + 2]))
                if b0 > .098:
                    continue
                g = np.r_[rod.c + rod.d * s + rod.n * float(np.median(rod.off[k - 1:k + 2])), TABLE + (.007 if f else .010)]          # the handle of a tool does not lie on the middle line of all of it
                op = min(b0 / 2 + .012, .043)
                for sg, tilt, lean in itertools.product((1, -1), np.deg2rad([-35, -18, 0, 18, 35]), getattr(self, "rolls", (0.,))):
                    o = sg * np.r_[rod.n, 0]
                    M0 = expm(np.r_[rod.d, 0] * lean) @ grasp_R(o, np.r_[rod.d, 0] * (1 if tilt >= 0 else -1), abs(tilt))
                    op = min(b0 / 2 + (.007 if lean else .012), .043)
                    if lean and op * np.sin(abs(lean)) > g[2] - TABLE:                                       # the lower finger would come down on the table
                        continue
                    tips = [g[:2] + e * (op + .006) * o[:2] for e in (1, -1)]
                    room = min([.05] + [segment(z, q.c - q.d * q.length / 2, q.c + q.d * q.length / 2) - q.width / 2 for q in (e.rod for e in [*R, *near] if e is not t) for z in tips])
                    if room < .002:
                        continue
                    again = .8 * (not f and abs(s - mid_) > .04) + 3. * sum(np.linalg.norm(c0 - rod.c) < .03 and np.linalg.norm(g0 - g[:2]) < .02 and np.trace(m0.T @ M0) > 2.8 for c0, g0, m0 in getattr(self, "tried_", ()))          # it slipped out of the hand there before
                    G += 1
                    hold_, slim_ = (body(rod, g, M0, s, f, mid=mid_), .010), (body(rod, g, M0, s, f, .8, False), .002)
                    if nearer:
                        if abs(rod.c[0] - mid[0]) < min(nearer, .12):
                            continue
                        c3 = np.r_[rod.c, 0]
                        for (to, bad), dev in itertools.product(spots, (0., .7, -.7)):
                            S = expm(np.array([0, 0, 1.]) * dev) @ Q
                            e, M1 = np.r_[to, 0] + S @ (g - c3), S @ M0
                            C.append(dict(t=t, id=G, wide=b, thin=f, g=g, M0=M0, op=op, held=(rod, g, M0, s, f, mid_), hold=hold_, slim=slim_, kind="nearer", tilt=tilt, lane=0., z1=.006, roll=0., to=to,
                                          path=[(g - M0[:, 0] * .08, M0), (g, M0), (g + [0, 0, .10], M0), (e + [0, 0, .10], M1), (e + [0, 0, .06], M1), (e + [0, 0, .006], M1)],
                                          cost=again + bad + (firm - 1) * abs(s - mid_) + .2 * abs(tilt) + .2 * abs(lean) + .2 * abs(dev) + 8 * max(0, .012 - room) + 6 * max(0, b0 - .055)))
                        continue
                    for (lane, bad), z1, roll in itertools.product(lanes, (.02,), np.deg2rad([0, 20, 38])):               # leaning back towards the robot: it settles flat when it is let go
                        S = expm(np.r_[u, 0] * roll) @ Q
                        M1, z1 = S @ M0, z1 + (b / 2) * np.sin(roll) + .02 * (not f and any(k <= .035 for k in self.laid))
                        to = np.array([x, y]) + v * w * lane
                        c3 = np.r_[rod.c, TABLE + (.010 if f else .025)]
                        e = np.r_[to, c3[2]] + S @ (g - c3)                                     # where the hand is when the thing lies on the floor there
                        for kind, up, wide_ in (("front", .045, 0.), ("front", .045, .08), ("front", .07, 0.), ("front", .09, 0.), ("front", .09, .08), ("front", .115, 0.), ("top", .15, 0.), ("top", .19, 0.)):
                            if kind == "front":
                                A, B = e + np.r_[-v * (w * lane + .13 + wide_), h + up], e + [0, 0, h + up]
                            else:
                                A, B = e + [0, 0, h + up] - np.r_[v * .05, 0], e + [0, 0, h + up]
                            C.append(dict(t=t, id=G, wide=b, thin=f, g=g, M0=M0, op=op, held=(rod, g, M0, s, f, mid_), hold=hold_, slim=slim_, kind=kind, tilt=tilt, lane=lane, z1=z1, roll=roll,
                                          path=[(g - M0[:, 0] * .08, M0), (g, M0), (g + [0, 0, max(.13, up + .03)], M0), (A, M1), (B, M1), (e + [0, 0, z1], M1)],
                                          cost=again + bad + first + firm * abs(s - mid_) + .2 * abs(tilt) + .2 * abs(lean) + .2 * (tilt < 0) + 3 * z1 + .5 * roll + 1.5 * abs(up - .10) + 1.2 * wide_ + 8 * max(0, .012 - room) + 6 * max(0, b0 - .055)))
        if not C:
            self.log(event="nothing_to_hold")
            return None
        why, best, ids = [], [], np.array([c["id"] for c in C])
        for arm in ARMS:
            if arm == getattr(self, "keeps", None):
                continue
            ok, q, qs = np.ones(len(C), bool), None, []
            cost, stages = np.array([c["cost"] for c in C]), [arm, len(C)]
            for k in range(6):
                P, M = np.array([c["path"][k][0] for c in C]), np.array([c["path"][k][1] for c in C])
                i = np.nonzero(ok)[0]
                z, good = np.zeros((len(C), 6)), np.zeros(len(C), bool)
                if k < 3:                                              # the same way to take hold for many ways to put it down
                    _, a, b = np.unique(ids[i], return_index=True, return_inverse=True)
                    a = i[a]
                    x_, y_ = solve(arm, P[a], M[a], *([] if q is None else [[q[a]]]))
                    z[i], good[i] = x_[b], y_[b]
                else:
                    z[i], good[i] = solve(arm, P[i], M[i], [q[i]])
                    if k == 3:
                        a = i[~good[i]]
                        z[a], good[a] = solve(arm, P[a], M[a])
                if q is not None:
                    j = np.abs(z - q).max(1)
                    good &= j < (2.8 if k == 3 else 1.3)
                    cost = cost + .1 * j
                ok &= good
                stages.append(int(ok.sum()))
                if not ok.any():
                    break
                q = z
                qs.append(q)
                i = np.nonzero(ok)[0]
                H = [c["slim" if k == 5 else "hold"] for c in C]
                if k in (0, 1, 2):
                    cost[i] += 25 * self.knocks(arm, q[i])
                else:
                    n, m_ = np.zeros(len(i)), np.array([len(H[a][0]) for a in i])
                    for m in np.unique(m_):
                        o = np.nonzero(m_ == m)[0]
                        n[o] = self.knocks(arm, q[i[o]], (np.stack([H[i[a]][0] for a in o]), H[i[o[0]]][1] + .014 * (k in (2, 3))))
                    cost[i] += (25 if k < 5 else 15) * n
            else:
                best += [(cost[i], arm, C[i], [z[i] for z in qs]) for i in np.argsort(np.where(ok, cost, 99))[:400] if ok[i]]
            why.append(stages)
        best.sort(key=lambda b: b[0])
        self.log(event="stow_ways", stages=why, best=[(round(float(b[0]), 2), b[1], b[2]["kind"], round(float(np.degrees(b[2]["tilt"])))) for b in best[:4]])
        top, n0 = None, (list(self.queue), self.arm, self.miss)
        n_way, tried = {}, []
        for cost, arm, c, qs in best:                                          # all the way in the mind; ways that differ, two of a kind
            k = arm, c["kind"], round(float(c["path"][4][0][2]), 3), round(float(np.linalg.norm(c["path"][3][0][:2] - c["path"][4][0][:2])), 2), c["tilt"], c["roll"], id(c["t"])
            n_way[k] = n_way.get(k, 0) + 1
            if n_way[k] > 2 or sum(min(m, 2) for m in n_way.values()) > 30:
                continue
            c = self.in_mind(dict(c, arm=arm, qs=qs), cost, h, nearer, n0)
            tried.append(c)
            if top is None or c["cost"] < top["cost"]:
                top = c
            if max(c["hits"]) < .004 and c["near"] < .012 and c["off"] < .12 and c["cost"] < cost + 1:
                break
        if top is not None and not nearer and (max(top["hits"]) > .004 or top["near"] > .012 or top["off"] > .12):       # over the lid it would touch: higher up, or around the front
            tried.sort(key=lambda c: c["cost"] - 60 * c["hits"][1] - 200 * max(0., max(c["hits"]) - .010) - 8 * max(0., c["off"] - .12))
            for c in [top, *(c for c in tried if c is not top)][:5]:
                for w in self.detours(c, p):
                    w = self.in_mind(w, c["plain"] + .1, h, nearer, n0)
                    if w["cost"] < top["cost"]:
                        top = w
                if max(top["hits"]) < .003 and top["near"] < .010 and top["off"] < .12:
                    break
        return top

    def in_mind(self, c, cost, h, nearer, n0):
        """The whole way gone through without moving: how deep it gets into the box before, over, in and after, how near over it, and what all that costs."""
        arm = c["arm"]
        log, self.log_f = self.log_f, None
        self.stow_go(c)
        Q = [m[0][arm] for m in self.queue[len(n0[0]):]]
        a, b = (k - len(n0[0]) for k in self.marks)
        low = [kin.fk(arm, k)[0][2] < TABLE + h + .035 and np.linalg.norm(kin.fk(arm, k)[0][:2] - c["path"][5][0][:2]) < .02 for k in Q[a:b]]          # going down between the walls: there it has to fit
        n_ = a + low.index(True) if any(low) and not nearer else b
        fine = body(*c["held"][:5], mid=c["held"][5], fine=True), c["hold"][1]
        over = Q[a:n_]
        over = [(1 - k) * q + k * r for q, r in zip(over, [*over[1:], *over[-1:]]) for k in (0, .5)]
        hits = [float(self.knocks(arm, Z, H, m).max(initial=0)) for Z, H, m in ((Q[:a], None, .012), (over, (fine[0], fine[1] + .004), .008), (Q[n_:b], c["slim"], 0.), (Q[b:], None, 0.)) if len(Z)]
        way_ = [k for k, m in zip(Q[a:b], range(b - a)) if kin.fk(arm, k)[0][2] > TABLE + .09][::3]                    # on the way over
        close = float(self.knocks(arm, way_, fine, more=.02).max(initial=0)) if way_ else 0.
        v = cost + 12 * close + 2 * (self.miss > n0[2]) + 60 * max(hits) + 200 * max(0., max(hits) - .010) + 10 * sum(hits) + .002 * len(Q)
        at, turned = kin.fk(arm, Q[b - 1])                                     # does the hand really get there? At the end of the wrist's range a straight move comes to a stop
        off = float(np.linalg.norm(kin.rotvec(c["path"][5][1] @ turned.T))) + 10 * max(0., float(np.linalg.norm(at - c["path"][5][0])) - .005)
        off += max(0., float(np.abs(np.array(Q)[:, 5]).max()) - 3.05)                # it may be reckoned on, but the wrist turns no further than that: the hand would stay behind
        v += 8 * max(0., off - .12)
        self.queue, self.arm, self.miss = list(n0[0]), *n0[1:]
        self.log_f = log
        return dict(c, plain=cost, cost=float(v), hits=hits, near=close, off=off)

    def detours(self, c, p):
        """The same hold and the same place, but higher over the box or around its front."""
        x, y, ang, l, w, h = p
        u, v = np.array([np.cos(ang), np.sin(ang)]), np.array([-np.sin(ang), np.cos(ang)])
        P = c["path"]
        at = lambda q: ((q[:2] - [x, y]) @ u, (q[:2] - [x, y]) @ v)
        to = lambda a, b, z: np.r_[np.array([x, y]) + u * a + v * b, z]
        for hi in (0., .05, .09):                                               # not straight but with all joints at once: gets round the end of the wrist's range
            e = P[3][0] + [0, 0, hi]
            q, far, _ = kin.ik(c["arm"], e, P[3][1], c["qs"][3])
            if far < .004:
                near_ = to(at(P[3][0])[0], min(-.14, at(P[3][0])[1]), e[2])
                q2, far, _ = kin.ik(c["arm"], near_, P[3][1], q)
                if far < .004:
                    yield dict(c, swing=q2, path=[*P[:2], (P[2][0] + [0, 0, hi], P[2][1]), (e, P[3][1]), (P[4][0] + [0, 0, hi], P[4][1]), P[5]])
                yield dict(c, swing=q, path=[*P[:2], (P[2][0] + [0, 0, hi], P[2][1]), (e, P[3][1]), (P[4][0] + [0, 0, hi], P[4][1]), P[5]])
        for hi, front in ((.04, None), (.08, None), (0., -.12), (0., -.18), (.05, -.14)):
            up = lambda q: (q[0] + [0, 0, hi], q[1])
            via = []
            z = P[3][0][2] + hi
            if front is not None:
                a, b = at(P[2][0])
                if b > front + .03:
                    via.append((to(a, front, z), P[2][1]))
                via.append((to(at(P[3][0])[0], min(front, at(P[3][0])[1]), z), P[3][1]))
            yield dict(c, path=[*P[:2], (np.r_[P[2][0][:2], max(P[2][0][2] + hi, z if hi else 0.)], P[2][1]), up(P[3]), up(P[4]), P[5]], via=via)

    def stow_go(self, c):
        arm, P, op, g = c["arm"], c["path"], grip(c["op"]), 0.
        o = "right" if arm == "left" else "left"
        if o != getattr(self, "keeps", None) and np.abs(self.last()[0][o] - ASIDE[o]).max() > .05:
            self.skirt(o, ASIDE[o], 1.)
        self.skirt(arm, c["qs"][0], op)
        self.line(arm, *P[1], op, .012)
        self.hold(arm, op, 2)
        for f in np.linspace(op, g, 6)[1:]:
            self.hold(arm, float(f), 1)
        self.hold(arm, g, 4)
        a = len(self.queue)
        self.line(arm, *P[2], g, .014, ease=2)
        for w in c.get("via", ()):
            self.line(arm, *w, g, .018)
        if "swing" in c:
            self.joints(arm, c["swing"], g, .12)
        self.line(arm, *P[3], g, .016)
        self.line(arm, *P[4], g, .012)
        self.line(arm, *P[5], g, .010)
        self.hold(arm, g, 3)
        b = len(self.queue)
        self.marks = a, b
        out = grip(min(c["op"] + .004, .043))
        self.hold(arm, out, 6)
        self.line(arm, P[4][0], P[5][1], out, .014)
        self.line(arm, P[4][0] + [0, 0, .06], P[5][1], out, .02)
        self.skirt(arm, ASIDE[arm], 1.)
        self.arm = arm
