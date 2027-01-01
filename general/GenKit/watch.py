"""Watching somebody else work: what was put away, and in which order. Then the same with the things that look alike."""
import cv2
import numpy as np

from . import alike, eyes, kin, kinds, whole


def light(rgb):
    """Half-size picture in which brightness counts less than colour."""
    return cv2.GaussianBlur(np.sqrt(cv2.resize(np.asarray(rgb, np.uint8), None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA).astype(np.float32)), (3, 3), 0)


def moved_away(F, area, big, rgb, see, least=25):
    """F: [(time, half-size picture)], from the first to the last. area: the table; big: outlines of the containers. Returns [(time it was last seen in its place, its outline in the first picture)] in that order, and how much changed in each container.
    One thing is carried at a time, so spots that changed for good at the same moment belong together, and touching things come apart."""
    first, last = F[0][1], F[-1][1]
    d = np.abs(first - last).max(2)
    small = lambda m: cv2.resize(m.astype(np.uint8), first.shape[1::-1], interpolation=cv2.INTER_AREA) > 0
    boxes = [cv2.dilate(small(m).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0 for m in big]
    clear = cv2.erode(cv2.resize(see.astype(np.uint8), first.shape[1::-1], interpolation=cv2.INTER_AREA), np.ones((5, 5), np.uint8)) > 0      # where one's own hands lay there is nothing to compare
    change = [float((d[b & clear] > 1.2).mean()) if (b & clear).any() else 0. for b in boxes]
    free = small(area) & ~np.any(boxes, 0) if boxes else small(area)
    free &= clear
    k = (d > .9) & free
    if k.sum() < least:
        return [], change
    away = np.zeros(d.shape, int)                                       # number of the last picture in which the spot was still as in the first
    for n, (t, f) in enumerate(F):
        away[np.abs(f - first).max(2) < .45 * d] = n
    away[~k] = -1
    ratio = (first ** 2 + 4) / (last ** 2 + 4)
    shade = (ratio.max(2) - ratio.min(2) < .14) & (ratio.min(2) > .35) & (ratio.max(2) < 1.)          # only darker than the bare table: a shadow
    body = k & ~shade
    left, found = body.copy(), []
    tool = np.ones((3, 3), np.uint8)
    for _ in range(12):                                                 # the thing with most to see first, then the next, at another moment
        best = None
        for n in range(len(F)):
            m = left & (np.abs(away - n) <= 3)
            if m.sum() < least:
                continue
            c, lab = cv2.connectedComponents(cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, tool))
            mass = np.bincount(lab.ravel(), weights=(np.minimum(d, 5) * m).ravel(), minlength=c)
            mass[0] = 0
            g = int(np.argmax(mass))
            if best is None or mass[g] > best[0]:
                best = (float(mass[g]), n, lab, mass, g)
        if best is None or found and best[0] < .12 * found[0][0]:
            break
        w, n, lab, mass, g = best
        near = cv2.dilate((lab == g).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        q = np.isin(lab, [i for i in range(1, len(mass)) if mass[i] > .06 * w and (near & (lab == i)).any()])
        found.append((w, n, q))
        left &= np.abs(away - n) > 7                                    # one hand cannot fetch two things that fast
    moved_away.found = [(round(w), F[n][0], int(q.sum())) for w, n, q in found]
    out = [(F[n][0], cv2.resize(cv2.morphologyEx(q.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)), see.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0) for _, n, q in sorted(found, key=lambda v: v[1]) if q.sum() >= least]
    return out, change


def looks_of(rgb, m):
    """Size, shape and colours of one thing."""
    f = kinds.features(rgb, m)
    ink = kinds.cut_out(rgb, m)[0]
    f["palette"] = alike.palette(cv2.cvtColor((kinds.cut_out.true ** (1 / 2.2)).astype(np.float32), cv2.COLOR_RGB2LAB)[ink])
    return f


def unlike(a, b):
    """How unlike two things are that may be the very same model, lying otherwise and in another light."""
    d = [abs(np.log(a["long"] / b["long"])), abs(np.log(a["wide"] / b["wide"])), abs(a["air"] - b["air"]), 1 - float((a["paint"] * b["paint"]).sum()), 1 - alike.same_colours(a["palette"], b["palette"])]
    return float(np.minimum(d, 2) @ [.8, .7, .9, 2.8, 3.3])


def left_at(o, ref, F, last):
    """(number of the picture after which the thing with outline o was gone, the share of its pixels that say so, how many they are). ref: the half-size picture it is seen in."""
    q = cv2.resize(o.astype(np.uint8), ref.shape[1::-1], interpolation=cv2.INTER_AREA) > 0
    d = np.abs(ref - last).max(2)
    k = q & (d > .9)
    if k.sum() < 12:
        return None
    there = np.stack([np.abs(f[k] - ref[k]).max(1) < .45 * d[k] for f in F])                # pictures x pixels
    s = there.mean(1)
    if s.max() < .5:
        return None
    best = int(np.flatnonzero(s > .6 * s.max())[-1])                                       # the last time most of it was still to be seen
    near = there[max(best - 3, 0):best + 1].any(0) & (there[best + 4:best + 20].mean(0) < .5 if best + 4 < len(F) else True)
    n = np.where(there.any(0), 0, -99)
    other = np.zeros(q.shape, np.uint8)
    other[k] = ~near & (n > -99)
    left_at.other = cv2.resize(cv2.morphologyEx(other, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)), o.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0           # belongs to something else
    return best, float(near.sum() / q.sum()), int(near.sum()), float(there[:max(int(best), 1)].mean(1).max()), int(np.argmax(there.mean(1) > .7))


def whole_things_that_left(film, F, order, boxes, area, see):
    """[(time, outline, picture)]: for everything taken away the whole thing as it lay there, not only the part of it or of its shadow that changed most. order: what moved_away() found."""
    last, times = F[-1][1], [t for t, _ in order]
    Fs, T = [f for _, f in F], [t for t, _ in F]
    box = np.any(boxes, 0) if len(boxes) else np.zeros(see.shape, bool)
    cuts = sorted({film[0][0], *times, film[-1][0]})
    spans = [(film[0][0], t) for t in times] + [(a, b) for a, b in zip(cuts, cuts[1:]) if b - a > 15] + [((a + b) / 2, b) for a, b in zip(cuts, cuts[1:]) if b - a > 60]
    half = cv2.resize(area.astype(np.uint8), Fs[0].shape[1::-1], interpolation=cv2.INTER_AREA) > 0
    ended = max([t for t, f, g in zip(T[1:], Fs[1:], Fs) if (np.abs(f - g).max(2)[half] > .9).sum() > 12], default=T[-1])
    begun = [film[0][0], *times]
    usual = float(np.median(np.diff(times))) if len(times) > 2 else 1e9
    gaps = [(a, b) for a, b in zip(begun, begun[1:]) if b - a > (.9 if a == begun[0] else 1.5) * usual]                 # so long without anything being taken: something was, unnoticed
    spans += [s for a, b in gaps for s in ((a, a + 20), (a, a + .35 * (b - a)), (a, a + .5 * (b - a)), (a + .25 * (b - a), a + .6 * (b - a)))]
    C = []
    for a, b in spans:
        P = [p for u, p in film if a <= u < b]
        if len(P) < 3:
            continue
        P = np.median(np.stack([P[i] for i in np.unique(np.linspace(0, len(P) - 1, 11).round().astype(int))]), 0).astype(np.uint8)
        ref = light(P)
        for o in whole.masks(P, see, thin=True):
            if not 60 < o.sum() < 6000 or (o & area).sum() < .7 * o.sum() or (o & box).sum() > .3 * o.sum():
                continue
            v = left_at(o, ref, Fs, last)
            if v is not None and left_at.other.sum() > .06 * o.sum():
                z, lab, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx((o & ~(cv2.dilate(left_at.other.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))
                if z < 2:
                    continue
                V = [(w, q) for q in (lab == i for i in range(1, z) if st[i, 4] > 60) for w in [left_at(q, ref, Fs, last)] if w is not None]
                if not V:
                    continue
                v, o = max(V, key=lambda w: w[0][2] * w[0][1])
            if v is None or v[1] < .45 or v[0] < 1 or v[0] >= len(Fs) - 2 or v[3] < .8:
                continue
            C.append((v[2] * v[1], T[v[0]], o, P, v[1], T[v[4]]))
    C.sort(key=lambda c: -c[0])
    whole_things_that_left.found = [(round(c[0]), c[1], round(c[4], 2), c[5], [int(w) for w in np.array(np.nonzero(c[2])[::-1]).mean(1)]) for c in C]
    out = []
    for t, m in order:                                        # the thing itself for each part that was seen to go
        wide = cv2.dilate(m.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
        c = next((c for c in C if abs(c[1] - t) <= 25 and (c[2] & wide).sum() > .15 * min(c[2].sum(), m.sum())), None)
        if c is None:
            out.append((t, m, None))                          # (a remnant of something already known goes below)
        elif not any(q[2] is not None and (q[1] & c[2]).sum() > .5 * min(q[1].sum(), c[2].sum()) for q in out):
            out.append((c[1], c[2], c[3]))
    near = lambda m: cv2.dilate(m.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    out = [q for q in out if q[2] is not None or not any(o[2] is not None and (near(o[1]) & q[1]).sum() > .5 * q[1].sum() for o in out)]
    for c in C:                                               # and what nobody had noticed: one hand cannot fetch two things that fast
        if c[1] > ended - 45:                                 # only hidden, by the hand that goes back to its place
            continue
        if c[0] > 25 and c[4] > .6 and c[5] < max([q[0] for q in out if q[0] < c[1]], default=c[1]) and all(abs(c[1] - q[0]) > 35 for q in out) and not any((q[1] & c[2]).sum() > .3 * min(q[1].sum(), c[2].sum()) for q in out):
            out.append((c[1], c[2], c[3]))
    return sorted(out, key=lambda q: q[0])


def before_it_left(film, t, m, see):
    """The thing with outline m as it lay there until t, without the hands that passed over it: (picture, outline)."""
    P = [f for u, f in film if u < t] or [film[0][1]]
    P = [P[i] for i in np.unique(np.linspace(0, len(P) - 1, 15).round().astype(int))]
    rgb = np.median(np.stack(P), 0).astype(np.uint8)
    best, wide = None, cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    for thin in (False, True):
        for o in whole.masks(rgb, see, thin=thin):
            o = o & wide
            if (o & m).sum() > .3 * min(o.sum(), m.sum()) and o.sum() > .25 * m.sum() and (best is None or (o & m).sum() > (best & m).sum()):
                best = o
        if best is not None:
            break
    return rgb, m if best is None else best


def leaning_on(rgb, m, least=120):
    """What only touches a large thing from outside but shares its outline m: [outlines], told by a colour of its own and by reaching the outer edge. What lies inside is surrounded and stays."""
    v = cv2.cvtColor(cv2.GaussianBlur(rgb, (3, 3), 0).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    c = np.median(v[m], 0)
    far = cv2.dilate(m.astype(np.uint8), np.ones((51, 51), np.uint8)) - cv2.dilate(m.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    table = np.median(v[far], 0) if far.sum() > 200 else np.full(3, 1e3)
    wood = (np.linalg.norm(v[..., 1:] - table[1:] * np.clip(v[..., :1] / max(table[0], 1.), .3, 1.2), axis=2) < 12) & (v[..., 0] < table[0] + 15)      # the table, also in the shade
    odd = m & ~wood & ((np.linalg.norm(v[..., 1:] - c[1:], axis=2) > 18) | (v[..., 0] < c[0] - 45))
    k, lab, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(odd.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)), connectivity=8)
    out = []
    for i in range(1, k):
        if not least < st[i, 4] < .3 * m.sum():
            continue
        q = lab == i
        rim = cv2.dilate(q.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        rim &= ~(cv2.dilate(q.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
        if (rim & ~m).sum() > .3 * rim.sum():
            out.append(q)
    return out


class Watcher:
    SPLIT = .3                     # by how much the parts must look more like what was shown than the whole does

    def set_apart(self, T):
        """Things that touch a container become things of their own."""
        new = []
        for t in list(T):
            if t.mask is not None and self.large(t):
                for q in leaning_on(self.first, t.mask):
                    t.mask = t.mask & ~(cv2.dilate(q.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
                    k, lab, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx((q & ~self.like_table(q)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))
                    i = 1 + int(np.argmax(st[1:, 4])) if k > 1 else 0
                    if i and st[i, 4] > max(120, .15 * q.sum()):              # without the shade it stands in
                        q = cv2.morphologyEx((lab == i).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)) > 0
                    n = eyes.thing_of(q, self.see, self.head.v)
                    n.apart = True
                    self.lay(n)
                    new.append(n)
        if new:
            self.log(event="set_apart", at=[t.xy for t in new])
        return T + new

    def lost_on_the_way(self, obs):
        """The fingers held something and now, still told to hold it, they have closed all the way: it slipped out. Stop, up, and look again."""
        h = getattr(self, "felt_", None)
        if h is None:
            return
        g = getattr(self, "last_g", None)
        if not g or not self.queue:
            h.clear()
            return
        arm = g["arm"]
        if self.g[arm] > .02 or g["width"] < .004 or getattr(self, "trying", None) is not None:          # (while it is being gripped nothing_held() looks after it)
            h.clear()
            return
        w = float(np.ravel(obs["state"][f"{arm}_ee_joint_state"])[0])
        h.append(w)
        if len(h) < 2 or w > .002 or max(h[:-1]) < .02 and h[-2] > .002 or not any(q[1][arm] > .02 for q in self.queue):
            return
        self.log(event="lost", src=g["src"], held=max(h[:-1]))
        h.clear()
        self.came_empty, self.trying, self.queue, self.g = True, None, [], {**self.g, arm: 0.}
        p, M = kin.fk(arm, self.q[arm])[:2]
        for u in (.10, .06, .03):
            if p[2] + u < 1.1 and kin.ik(arm, p + [0, 0, u], M, self.q[arm])[1] < .004:
                self.line(arm, p + [0, 0, u], M, 1., .02)
                break
        self.home()

    def act(self, obs, n):
        self.lost_on_the_way(obs)
        return super().act(obs, n)

    def whole_ones_shown(self, order, boxes):
        """(order, [(picture, outline)]) with whole things instead of the parts that changed."""
        see = self.see_then
        new = whole_things_that_left(self.film, self.seen_, order, boxes, whole.table_area(see.shape, .60, (-.36, .50)), see)
        self.log(event="left", times=[t for t, _, _ in new], whole=[p is not None for _, _, p in new], before=[t for t, _ in order])
        return [(t, m) for t, m, _ in new], [(p, m) if p is not None else before_it_left(self.film, t, m, see) for t, m, p in new]

    def only_table(self, m):
        """The share of an outline that shows the table itself, in the light or in the shade."""
        return float(self.like_table(m)[m].mean())

    def like_table(self, m):
        """Where it looks like the table around the outline m."""
        v = cv2.cvtColor(cv2.GaussianBlur(self.first, (3, 3), 0).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
        far = cv2.dilate(m.astype(np.uint8), np.ones((41, 41), np.uint8)) - cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        far &= ~self.head.fg if self.head.fg.shape == far.shape else far
        if far.sum() < 150:
            return np.zeros(m.shape, bool)
        c = np.median(v[far], 0)
        return (np.linalg.norm(v[..., 1:] - c[1:], axis=2) < 17) & (v[..., 0] < 1.25 * c[0] + 3) & (v[..., 0] > .4 * c[0])

    def compared(self, T, box, model):
        """The single things that lie outside the container, and how unlike each is to every one of the things shown."""
        L, v = [], self.head.v
        for t in self.loose(T):
            if self.large(t) or t.mask is None or (t.mask & box.mask).sum() > .5 * t.mask.sum() or min(np.hypot(*(t.xy - kin.BASE[a][:2])) for a in kin.BASE) > .74:
                continue
            rim = cv2.dilate(t.mask.astype(np.uint8), np.ones((5, 5), np.uint8)) - t.mask > 0
            if (rim & cv2.dilate(box.mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)).sum() > .12 * rim.sum() and self.only_table(t.mask) > .6:
                continue                                      # the shade of the container
            P = kinds.unjoin([t.mask])
            if len(P) > 1:                                    # two things that touch, or one with a neck? Whichever looks more like what was shown
                near = [min(unlike(looks_of(self.first, m), q) for q in model) for m in (t.mask, *P)]
                P = P if near[0] > np.mean(near[1:]) + self.SPLIT else [t.mask]
            L += [t] if len(P) < 2 else [eyes.thing_of(m, self.see, v) for m in P]
        things, D = [], []
        for q, _ in kinds.table_things(self.first, [t.mask for t in L]) if L else []:
            t = L[q[0]] if len(q) == 1 else eyes.thing_of(np.any([L[i].mask for i in q], 0), self.see, v)
            if not hasattr(t, "lies"):
                self.lay(t)
            f = looks_of(self.first, t.mask)
            things.append(t), D.append([unlike(f, m) for m in model])
        return things, D

    def look_on(self, longest=1300, rest=60):
        """Hands still, eyes open, until nothing has moved for a while. Leaves [(time, picture)] in self.seen_."""
        self.whole_first, F = self.picture().copy(), [(self.t, light(self.picture()))]
        self.film = [(self.t, self.whole_first)]
        area = cv2.resize(whole.table_area(self.whole_first.shape, .60, (-.36, .50)).astype(np.uint8), F[0][1].shape[1::-1], interpolation=cv2.INTER_AREA) > 0
        start, quiet = None, self.t
        while self.t < longest:
            yield
            f = light(self.picture())
            if (np.abs(f - F[-1][1]).max(2)[area] > .9).sum() > 12:
                start, quiet = start or self.t, self.t
            F.append((self.t, f))
            self.film.append((self.t, self.picture().copy()))
            if self.t - quiet >= (rest if start else 150):
                break
        self.seen_ = F
        if self.dump:
            P = np.stack([p for _, p in self.film])
            np.savez_compressed(self.dump.replace("wrist_", "film_") + ".npz", t=[t for t, _ in self.film], d=np.concatenate([P[:1], np.diff(P, axis=0)]))
        self.log(event="watched", began=start, ended=quiet, pictures=len(F))

    def do_repeat(self, a, T, acts):
        """Somebody shows what goes away in which order; then the same is done with one's own things, into the container nobody has used."""
        self.thin, self.careful, self.felt_ = True, True, []                      # a thin band is a thing too
        yield from self.repeat_what_was_shown(a)
        self.thin = self.careful = self.felt_ = None

    def repeat_what_was_shown(self, a):
        yield from self.look_on()
        rgb, see, F = self.whole_first, self.see.copy(), self.seen_
        self.see_then = see
        T = self.set_apart((yield from self.scene()))
        vessels = lambda T: [t for t in [*T, *self.outside] if t.mask is not None and self.large(t)]
        big = vessels(T)
        order, change = moved_away(F, whole.table_area(rgb.shape, .60, (-.36, .50)), [t.mask for t in big], rgb, see)
        order, seen = self.whole_ones_shown(order, [t.mask for t in big])
        self.log(event="shown", times=[t for t, _ in order], at=[eyes.thing_of(m, self.see, self.head.v).xy for _, m in order], boxes=[t.xy for t in big], change=change)
        if not order or not big:
            self.log(event="cannot", do="repeat")
            return
        mine = [t for t, c in zip(big, change) if c < max(.02, .3 * max(change))] or big
        near = lambda t: min(np.hypot(*(t.xy - kin.BASE[a][:2])) for a in kin.BASE) < .72           # one's own is within reach
        ours = [t for t in mine if near(t)]
        for _ in range(2):                                    # only the other one's so far: look again before taking that one
            if ours:
                break
            self.log(event="whose", boxes=[t.xy for t in big], change=change)
            T = self.set_apart((yield from self.scene()))
            ours = [t for t in vessels(T) if near(t) and all(np.linalg.norm(t.xy - b.xy) > .12 for b in big)]
        mine = ours or [t for t in big if near(t)] or mine
        said = self.cast(T, a.things[:1], [a.on]).get(id(a.on), []) if a.on is not None else []
        box = next((t for t in said if any(t is o for o in mine)), min(mine, key=lambda t: np.hypot(*(t.xy - [0, -.41]))))
        g = self.solid_goal(box, None, a.on)
        model = [looks_of(*s) for s in seen]
        self.film = None
        done = set()
        for look in range(9):
            if look:
                T = self.set_apart((yield from self.scene()))
                for t in vessels(T):                          # whatever hid a part of it has moved: the view that shows most of it counts
                    if np.linalg.norm(t.xy - box.xy) < .08:
                        n = self.solid_goal(t, None, a.on)
                        if g.room < n.room < 1.3 * g.room:
                            g, box = n, t
            things, D = self.compared(T, box, model)
            todo = [i for i in range(len(order)) if i not in done]
            from scipy.optimize import linear_sum_assignment
            if things and not todo:                           # all done, and yet something like it still lies there?
                todo = [int(c) for r, c in zip(*linear_sum_assignment(np.array(D))) if D[r][c] < 2]
                self.log(event="still_there", which=todo)
                done -= set(todo)
            if not things or not todo:
                break
            D = np.array(D)[:, todo]
            pair = {todo[c]: r for r, c in zip(*linear_sum_assignment(D))}
            self.log(event="alike", at=[t.xy for t in things], order=[pair.get(i, -1) for i in todo], cost=D)
            job = [i for i in todo if i in pair]
            S = dict(zip(job, self.sure([things[pair[i]] for i in job], (yield from self.closer([things[pair[i]] for i in job])))))
            here = np.array([0, -.41]) - g.xy                 # what is seen of a box is its rim, which seems to lie further out than it does: aim nearer
            here *= .25 * getattr(g, "room", 0.) / np.linalg.norm(here)
            spots = {i: g.xy + .8 * (p - g.xy) + here for i, p in enumerate(self.places(g, list(range(len(order)))))}
            for n, i in enumerate(job):
                s, rest = S[i], [S[j] for j in job[n + 1:]] + [self.seen(t) for k, t in enumerate(things) if k not in pair.values()]
                z, d = g.height, np.array([0, -.41]) - g.xy
                to = [spots[i], g.xy, g.xy + d / np.linalg.norm(d) * .4 * getattr(g, "room", .5 * min(g.size))]
                ways = [dict(z1=z, lift=.05, free_turn=True), dict(z1=z, lift=.02, free_turn=True), dict(z1=.75 * z, lift=.02, free_turn=True, share=.8)]
                self.toss = np.asarray(spots[i], float) if getattr(g, "box", False) else None
                self.came_empty, spot = False, next((p for direct in (True, False) for w in ways for p in to[:3 if direct else 1] if self.move(s, p, 0., near=rest, near1=rest, _relay=direct, **w)), None)
                if spot is not None:
                    yield
                    self.mends, self.toss = 0, None
                    if self.came_empty or getattr(self, "last_g", None) is None or np.linalg.norm(np.asarray(self.last_g["dst"], float)[:2] - spot) > .05:           # it did not get there: the next one has to wait
                        self.log(event="did_not_arrive", at=s.xy)
                        break
                    done.add(i)
                else:
                    self.toss = None
                    self.log(event="left_out", at=s.xy)
                    break                                     # the order matters: not the next one before this one
            self.home()
            yield
