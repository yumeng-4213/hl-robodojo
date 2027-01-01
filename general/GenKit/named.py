"""One thing is named among many that lie about: which one is it? Clean outlines without shadows, touching things taken apart, and clues about the outline that go with everyday words."""
import cv2
import numpy as np

from . import eyes, kin, kinds, whole
from .lexicon import BOXY, GROWN, RINGS

TABLE = .765
ROUND = set("""cup mug bowl plate dish saucer pot can tin jar bottle vase glass tumbler beaker bucket ball baseball football basketball tennisball coin medal button clock alarmclock bell handbell
    spool candle lid compass plum globe yoyo frisbee puck drum cupcake muffin egg bulb lightbulb planter flowerpot""".split()) | (GROWN - set("banana carrot cucumber eggplant corn chili radish broccoli strawberry grape".split())) | RINGS
STRAIGHT = BOXY | set("powerbank bank keyboard laptop puzzle ticket postcard letter".split())
PLAIN = set("speaker radio camera soap sponge charger bag pouch sack".split())             # one solid body without arms
GRIPPED = set("""hammer mallet wrench spanner spatula spoon fork knife ladle shovel spade trowel brush broom racket paddle roller saucepan pan skillet wok plier pliers cutter scissor scissors shears screwdriver crimper axe
    hatchet saw hacksaw razor peeler whisk tongs tool clipper tweezers magnifier mop rake hoe ax cleaver""".split())
SHAPED = set("""doll figure figurine statue statuette plush teddy bear dinosaur unicorn animal elephant dog cat horse cow pig sheep rabbit lion tiger giraffe bird dove pigeon owl parrot eagle penguin frog turtle duck chicken fish
    shark whale crab monkey fox deer snail dragon robot flower plant cactus shell conch coral cluster airplane plane helicopter drone skull angel""".split())
WHEELED = set("car truck bus van taxi train tractor jeep".split())
FREE = set("toy doll figure figurine statue statuette plush model sculpture ornament bag pouch sack".split())          # these come in any size
STANDS = set("bottle can tin jar tumbler vase spool candle".split())                                     # as long as they lie, their outline is straight on both sides
PAIRS = set("sunglasses glasses goggles scissors pliers tweezers clippers headphones earphones earmuffs binoculars tongs shears".split())     # two halves, one thing
OPEN = set("headphone headphones earphone sunglasse sunglasses glasses goggles scissor scissors hanger coathanger".split())      # mostly air


def self_round(P):
    """Across the largest circle within an outline (mm)."""
    q = np.int32(np.round(P - P.min(0))) + 2
    m = np.zeros(q.max(0)[::-1] + 3, np.uint8)
    cv2.fillPoly(m, [q], 1)
    return 2 * float(cv2.distanceTransform(m, cv2.DIST_L2, 5).max())


SIZED = .9


class Namer:
    def single(self, T, n):
        """The thing this phrase means, as a list like cast() gives it. The table's things are taken apart in T where that helps."""
        L = [t for t in self.loose(T) if t.mask is not None]
        pair = n.many and not n.count and any(w in PAIRS for w in (n.noun, n.noun + "s"))
        if n.many and not pair or (n.count or 1) > 1 or len(L) < 3 or any(w in ("left", "right", "middle", "center", "front", "back") or "shape" in w for w in n.words):
            return self.cast(T, [n]).get(id(n), [])
        C = []                                              # (fit, thing, the others it came apart from, which outline)
        for i, t in enumerate(L):
            for share, Q in self.fell_into(t, n):
                for q in Q:
                    C.append((share * self.cut_free(q, Q) * self.suits_name(n, q), q, Q, i))
        if not C:
            return self.cast(T, [n]).get(id(n), [])
        clear = np.minimum(1.3 * np.array(whole.striking(self.first, self.see, [c[1].mask for c in C])), 1) ** .5
        C = [(c[0] * k, *c[1:]) for c, k in zip(C, clear)]
        C.sort(key=lambda c: -c[0])
        self.meant_ = C
        f, q, Q, i = C[0]
        for o in Q:
            o.whole = True
            if not hasattr(o, "lies") and not self.large(o):
                self.lay(o)
        T[:] = [t for t in T if t is not L[i]] + Q
        self.log(event="single", word=n.noun, at=q.xy, fit=f, parts=len(Q), next=[(round(c[0], 2), *np.round(c[1].xy, 2)) for c in C[1:6]])
        return [q]

    def fell_into(self, t, n):
        """[(how likely, things)]: an outline without its shadow, as one thing or as several."""
        of = lambda m: eyes.thing_of(m, self.see, self.head.v)
        P = [p for p in kinds.tidy(self.first, [t.mask], self.see) if p.sum() >= 60]
        if not P:
            return [(1., [t])]
        out = [(1. if len(P) == 1 else .95, [of(p) for p in P])]
        if len(P) > 1:
            out.append((.9, [of(np.any(P, 0))]))
        for k, p in enumerate(P):
            rest = [of(o) for j, o in enumerate(P) if j != k]
            thin = whole.by_neck(p)
            for share, ways in ((.9, thin), (.75, whole.by_colour(self.first, p)), (.75, whole.by_notch(p))):
                for W in ways[:6]:
                    out.append((share, [*(of(w) for w in W), *rest]))
        return [(s, [q for q in Q if q is not None]) for s, Q in out]

    @staticmethod
    def cut_free(q, Q):
        """Two things touch at a small part of their edge; what was cut across its middle is a piece of something."""
        rest = [o.mask for o in Q if o is not q]
        if not rest:
            return 1.
        edge = q.mask & ~(cv2.erode(q.mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        near = cv2.dilate(np.any(rest, 0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        return 1 - .7 * float(np.clip(((edge & near).sum() / max(edge.sum(), 1) - .08) / .2, 0, 1))

    def sort_of(self, n):
        """Which sort of outline goes with a phrase: the noun tells first, then the words before it."""
        if n.noun in RINGS and not self.looped(n):
            return None
        if {"watering", "trophy"} & set(n.words):
            return None
        for w in (n.noun, *(() if n.noun in ("opener", "dispenser", "holder", "rack", "box", "bag", "case", "slice") else n.words[::-1])):
            w = str(w).replace("-", "")
            for q in (w, w[:-1] if w.endswith("s") else w):
                for name, S in (("wheeled", WHEELED), ("gripped", GRIPPED), ("shaped", SHAPED), ("straight", STRAIGHT), ("round", ROUND), ("plain", PLAIN)):
                    if q in S:
                        return name
        return None

    @staticmethod
    def edges_of(t):
        """On the table: how much of its box the hull fills, how much of its box the thing fills, length by width, length by the largest circle within."""
        if not hasattr(t, "outline_"):
            c = max(cv2.findContours(t.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
            P = np.float32(1000 * kin.unproject(c[:, 0].astype(float), TABLE + .008)[:, :2])
            (_, (a, b), _) = cv2.minAreaRect(P)
            box = max(a * b, 1.)
            t.outline_ = cv2.contourArea(cv2.convexHull(P)) / box, cv2.contourArea(P.reshape(-1, 1, 2)) / box, max(a, b) / max(min(a, b), 1.), max(a, b) / max(self_round(P), 1.)
        return t.outline_

    def suits_name(self, n, t):
        """fits_word with more clues: straight edges, a handle, strong colours, things that come in any size."""
        s, size = self.fits_word(n, t, True), self.usual(n)
        words = [str(w).replace("-", "") for w in (n.noun, *n.words)]
        if size is None and self.sort_of(n) == "shaped":                              # an animal or a figure nobody knows the size of
            size = .10, .07, .09
            s *= (.02 + .98 * self.looks_like(t, size)) / .5
        if size is not None:                                                          # (most things come in more than one size, these in any)
            a = self.looks_like(t, size)
            if any(w in ("pan", "saucepan", "skillet", "wok") for w in words):
                a = max(a, .9 * self.looks_like(t, (size[1] * 1.1, size[1] * 1.1, size[2])))
            b = max(self.looks_like(t, [k * v for v in size]) * (1 - (.35 if any(w in FREE for w in words) else SIZED) * abs(np.log(k))) for k in (1.4, 1.2, .85, .7, .55))
            s *= (.02 + .98 * max(a, b)) / (.02 + .98 * a)
        if n.color in ("red", "orange", "blue", "purple", "pink") and not {"dark", "light", "pale"} & set(words):          # wood and chocolate are of a red hue too, but weak
            s *= .3 + .7 * min(1., self.strong(t) / .3)
        if n.color not in (None, "white", "gray", "black", "brown") and "mint" not in words and t.mask is not None:          # called by a colour: most of it has it
            s *= .5 + .5 * min(1., self.share(t, n.color) / .5)
        pale = n.color in ("white", "gray", "black") or {"mint", "metal", "steel", "stainless"} & set(words) or any("twotone" in w and set(w.split("twotone")) <= {"black", "white", "gray", "grey"} for w in words)
        if pale:
            s *= 1 - .6 * float(np.clip((self.strong(t) - .12) / .3, 0, 1))
        if n.color == "green" and "mint" in words and t.mask is not None:
            m = self.mint(t)
            s *= max(m, .5) / m
        box, full, long, reach = self.edges_of(t)
        up = lambda v, lo, hi: float(np.clip((v - lo) / (hi - lo), 0, 1))
        sort = self.sort_of(n)
        if sort in ("round", "shaped") and not (long > 1.7 and any(w in STANDS for w in words)):
            s *= 1 - .6 * up(box, .87, .94)
        if sort == "wheeled":
            s *= (1 - .5 * up(box, .935, .965)) * (.5 + .5 * up(long, 1.15, 1.5))
        if any(w in OPEN for w in words):
            s *= 1 - .5 * up(full, .60, .80)
        if sort == "straight":
            s *= .5 + .5 * up(box, .78, .88)
        if sort in ("round", "straight", "shaped", "wheeled") and not self.looped(n):
            s *= .4 + .6 * up(full, .40, .58)
        if sort in ("round", "straight", "plain", "wheeled") and not self.looped(n):
            s *= .5 + .5 * up(full / max(box, .01), .80, .92)
        if self.looped(n) and t.mask is not None:
            ring = max(self.hollow(t), kinds.features(self.first, t.mask)["ring"])
            s *= (.5 + .5 * min(1., ring / .3)) / (.5 + .5 * min(1., self.hollow(t) / .3))
        if sort == "gripped":
            s *= (1 - .5 * up(full, .66, .82) * (1 - up(reach, 2.3, 2.8))) * (.5 + .5 * up(reach, 1.25, 1.55))
        return s

    def strong(self, t):
        """The share of an outline in strong colours."""
        if not hasattr(t, "vivid_"):
            c = cv2.cvtColor(((self.first[t.mask].astype(np.float32) / 255).reshape(-1, 1, 3)), cv2.COLOR_RGB2LAB).reshape(-1, 3)
            t.vivid_ = float((np.hypot(c[:, 1], c[:, 2]) > 42).mean())
        return t.vivid_
