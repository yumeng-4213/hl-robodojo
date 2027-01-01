"""general_pickup: the words name one known thing; find its mesh in the clutter, pinch it anywhere it can be pinched, lift."""
import itertools
import json
import os

import cv2
import numpy as np

from .. import body, kin, scene, things
from ..base import ARMS, ASIDE, grasp_R, grip, solve, together
from ..hand import grips, pinches, solid
from ..sorter import Sorter

TABLE = .765
NAMES = json.load(open(os.path.join(scene.HERE, "objs", "names.json")))
WORDS = {v: k for k, v in NAMES.items()}


def named(text):
    """Thing meant by the instruction: its phrase is in the text (else most words in common)."""
    t = " ".join(text.lower().replace("-", " ").replace(".", " ").split())
    K = {" ".join(k.lower().replace("-", " ").split()): v for k, v in NAMES.items()}
    hit = [k for k in K if k in t]
    if hit:
        return K[max(hit, key=len)]
    w = set(t.split())
    return K[max(K, key=lambda k: len(w & set(k.split())) / len(set(k.split())))]


GRIPS = os.path.join(scene.HERE, "objs", "grips.json")
GRIPS = json.load(open(GRIPS)) if os.path.exists(GRIPS) else {}          # how grips on each thing went in practice: [height, x, y, angle, tries, held] in its own frame
EXPLORE = float(os.environ.get("HL_EXPLORE", 0))          # practice only: spread the choice to learn which grips hold
WMAX = .083
DRAW = int(os.environ.get("HL_DRAW", 0))
WAY = os.environ.get("HL_WAY")          # practice only: "lean" or "two": try only grips of this kind


CLOSED = np.load(os.path.join(scene.HERE, "objs", "closed.npz"))          # the empty closed hand in the wrist picture, and the pixels that show it


def shut(rgb, arm):
    """How much the hand looks like closed with nothing in it, 0..1."""
    d = np.abs(rgb[240:][::2, ::2].astype(int) - CLOSED[arm].astype(int)).max(2)
    return float((d[CLOSED[arm + "_use"]] < 30).mean())


def own_frame(f, p, o):
    """Centre and angle (0..180 degrees) of a grip as seen from the thing itself."""
    c, s = np.cos(f["yaw"]), np.sin(f["yaw"])
    d = np.asarray(p)[:2] - f["t"][:2]
    return c * d[0] + s * d[1], -s * d[0] + c * d[1], float((np.degrees(np.arctan2(o[1], o[0]) - f["yaw"])) % 180)


def practised(f, z, G, tilt=0):
    """Change the cost of each grip by what happened with grips like it in practice."""
    T = [q for q in GRIPS.get("%s#%d" % (f["name"], f["k"]), ()) if (abs(q[6] - tilt) < 13 if tilt > 30 else q[6] < (8 if z < .006 and q[0] < .006 else 40))]          # flat things: only what an upright hand did counts
    out = []
    for c, p, o, *r in G:
        x, y, a = own_frame(f, p, o)
        if EXPLORE:
            k = hash((round(z / .012), round(a / 20), round(x / .015), round(y / .015), f.get("salt", 0)))
            c = c * .5 + EXPLORE * (k % 1000) / 1000
        n = h = 0.
        for q in T:
            da = abs((a - q[3] + 90) % 180 - 90)
            w = max(0., 1 - (abs(z - q[0]) / .012 + np.hypot(x - q[1], y - q[2]) / .014 + da / 25) / 1.5)
            n, h = n + w * q[4], h + w * q[5]
        c += 1.6 * (1 - (h + .35 * .9) / (n + .9)) if T else 0.
        out.append((c, p, o, *r))
    return sorted(out, key=lambda v: v[0])


def options(a):
    f, near, arm, old, tall, start = a
    P = f["P"]
    q = scene.obj(f["name"]).skin()
    skin = q[0] @ f["R"].T + f["t"], q[1] @ f["R"].T
    p = Policy()
    p.walls, p.ROOM, p.start, p.EXIT = tall, .004, start, False
    h, best = P[:, 2].max() - TABLE, None
    Z = sorted({round(float(z), 4) for z in (min(.004, .4 * h), .15 * h, .3 * h, .4 * h, .5 * h, .65 * h, .8 * h, h - .02, h - .035, h - .055) if .0012 <= z <= max(.004, h - .004)})
    up = np.r_[f["t"][:2], f["t"][2] + .135]
    for z in Z:
        zt = TABLE + z
        G = pinches(P, zt, yaws=f["yaw"] + np.deg2rad(np.arange(0, 180, 15)), far=10., wmax=WMAX)
        G = practised(f, z, [g[:4] for g in solid(G, skin, zt, keep=200, top=300)])
        G = [g for g in G if not any(abs(z - q[0]) < .006 and np.hypot(*(g[1] - q[1])) < .015 and abs(g[2] @ q[2]) > .8 for q in old)]
        # spread the choice: the best few of every direction
        seen, H = {}, []
        for g in G:
            k = int(np.degrees(np.arctan2(g[2][1], g[2][0])) // 30)
            seen[k] = seen.get(k, 0) + 1
            if seen[k] <= 6:
                H.append(g)
        for tilts, more in (((0,), 0.), ((15, 30, 45), .6)) if z < .006 else (((0, 15, 30, 45), 0.),):          # a flat thing slips out of a hand that leans
            g = p.plan(H, zt, f["t"], [(0., up, more + .15 * (z < .012 and h > .03) + .8 * max(0., z / h - .55) * (h > .03))], zt + .1, tilts=tilts, arms=(arm,), near0=near, park_cost=0., top=40)
            if g and (best is None or g["cost"] < best["cost"]):
                best = g
    return best


def leaning(a):
    """Grips with the hand leaning by 35 to 65 degrees. The thing is looked at along the hand's own direction, so what is narrower below can be taken from the side."""
    f, near, arm, old, tall, start = a
    P, c = f["P"], np.r_[f["P"].mean(0)[:2], TABLE]
    q = scene.obj(f["name"]).skin()
    S, N = q[0] @ f["R"].T + f["t"] - c, q[1] @ f["R"].T
    fwd = c[:2] - kin.BASE[arm][:2]
    fwd = fwd / np.linalg.norm(fwd)
    C = []
    for tilt in (35, 50, 65):
        t = np.deg2rad(tilt)
        for w in f["yaw"] + np.deg2rad(np.arange(0, 360, 15)):
            o = np.array([np.cos(w), np.sin(w), 0])
            lean = np.array([-o[1], o[0], 0])
            if lean[:2] @ fwd < -.1:
                continue
            up = np.array([0, 0, np.cos(t)]) - np.sin(t) * lean          # away from what the hand points at
            R = np.stack([o, np.cross(up, o), up])
            V = (P - c) @ R.T
            lift = np.array([0, 0, TABLE + .2])
            lo, hi = V[:, 2].min(), V[:, 2].max()
            for z in np.arange(lo + .006, hi - .004, .012):
                G = pinches(V[::2] + lift, lift[2] + z, yaws=(0.,), far=10., wmax=WMAX)
                for g in solid([g[:4] for g in G], (S @ R.T + lift, N @ R.T), lift[2] + z, keep=3, top=40):
                    p = np.r_[g[1], z] @ R + c
                    if p[2] < TABLE + .004 + .009 * np.sin(t):
                        continue
                    d = practised(f, p[2] - TABLE, [(g[0], p[:2], o[:2], g[3])], tilt)[0]
                    C.append((d[0] + .3 * t + .5 * (np.ptp(P[:, 2]) < .03), p, o[:2], g[3], tilt, lean))          # low things slip out of it
    C.sort(key=lambda v: v[0])
    best, n, seen = None, 0, []
    m = Policy()
    m.walls, m.ROOM, m.start, m.EXIT = tall, .004, start, False
    up = np.r_[f["t"][:2], f["t"][2] + .135]
    for c, p, o, w, tilt, lean in C:
        if n >= 16 or (best and c >= best["cost"]):
            break
        if any(np.linalg.norm(p - b) < .012 and o @ d > .9 and tilt == e for b, d, e in seen) or any(abs(p[2] - TABLE - b[0]) < .006 and np.hypot(*(p[:2] - b[1])) < .015 and abs(o @ b[2]) > .8 for b in old):
            continue
        seen.append((p, o, tilt))
        n += 1
        g = m.plan([(c, p[:2], o, w)], p[2], f["t"], [(0., up, 0.)], p[2] + .1, tilts=(tilt,), arms=(arm,), near0=near, park_cost=0., thing=P[::3])
        if g and g["M0"][:2, 0] @ lean[:2] > 0 and (best is None or g["cost"] < best["cost"]):
            best = g
    return best


PRESS, AWAY, CUP = float(os.environ.get("HL_PRESS", .030)), .022, 0.
FORK, FORKED = .018, float(os.environ.get("HL_FORK", .7))          # both fingertips of a hand against the thing, this far from the middle; how much better that is        # how far the two closed hands push into the thing, start beside it, and are open


def two_hands(a):
    """two_far() where the thing lies; else after one hand has pushed it towards the middle."""
    best = two_far(a, 0.)
    x = a[0]["P"].mean(0)[0]
    if (best is None or best["cost"] > 1.35) and abs(x) > .16:
        for s in (.08, .15, .22):
            if s < abs(x) + .02:
                g = two_far(a, -np.sign(x) * s)
                if g and (best is None or g["cost"] + .25 < best["cost"]):
                    best = dict(g, cost=g["cost"] + .25)
                    break
    return best


def two_far(a, push):
    """The thing between both hands, one on each side: for what is too wide for one. Returns the cheapest plan or None."""
    f, near, tall, start, z = a
    P, q = f["P"], scene.obj(f["name"]).skin()
    skin, zt, mid = (q[0] @ f["R"].T + f["t"], q[1] @ f["R"].T), TABLE + z, f["P"].mean(0)
    G = solid(grips(P, zt, yaws=f["yaw"] + np.deg2rad(np.arange(0, 180, 10)), off=(0., -.008, .008), centre=mid, wmax=.26, wmin=.045, far=10.), skin, zt, keep=80, top=400)
    G = [(g[0] - 1.5 * g[3] - 40 * max(0., g[3] - .070) + .4 * g[3] + .5 * (1 - abs(g[2][0])) + 1.7, g[1], g[2] if g[2][0] > 0 else -g[2], g[3]) for g in G]          # best with one hand left, one right
    if push:          # only straight along the way it is pushed
        G = [(c + 2.5 * (1 - o[0]), p + [push, push * o[1] / o[0]], o, w) for c, p, o, w in G if o[0] > .94]
        if not G:
            return
    G.sort(key=lambda g: g[0])
    G = G[:14] + G[14:][::max(1, (len(G) - 14) // 14)]
    C = {}
    for arm, e in dict(left=-1, right=1).items():
        K = []
        for n, (_, p, o, w) in enumerate(G):
            u = np.r_[-e * o, 0]                     # this hand pushes that way
            side = np.r_[p + e * o * w / 2, zt]
            if not .1 < np.hypot(*(side[:2] - kin.BASE[arm][:2])) < .80:
                continue
            if near is not None and len(near):
                d = near[:, :2] - side[:2] - e * o * .012 - e * o * AWAY * .5
                if ((np.abs(d @ o) < .012 + AWAY / 2) & (np.abs(d @ [-o[1], o[0]]) < CUP + .028)).any():
                    continue
            def add(cost, M, cup, back):
                at = side - u * back
                b = np.r_[push, push * o[1] / o[0], 0] if push * e < 0 else np.zeros(3)          # this one brings it there
                K.append((cost, n, M, cup, np.array([at - u * AWAY - b, at + u * PRESS, at + u * (PRESS + .010) + [0, 0, .127], at - u * AWAY - b + [0, 0, .07]])))
            out = np.r_[side[:2] - kin.BASE[arm][:2], 0]
            out /= np.linalg.norm(out)
            for tilt, turn, s in itertools.product(np.deg2rad((0, 15, 40, 60)), np.deg2rad((-45, 0, 45)), (1, -1)):          # the hand leans about the way the arm reaches
                lean = kin.rot(2, turn) @ out
                if not (tilt == 0 and turn < 0 or lean @ u < -.3 and tilt):          # not with the palm over the thing
                    M = grasp_R(s * np.array([-lean[1], lean[0], 0]), lean, tilt)
                    add(.3 * tilt, M, CUP, .024 * abs(u @ M[:, 1]) + .009 * np.linalg.norm(u - u @ M[:, 1] * M[:, 1]))
            for tilt, turn, s in itertools.product(np.deg2rad((0, 15, 30, 45, 60)), np.deg2rad((0, -15, 15)), (1, -1)):
                v = kin.rot(2, turn) @ u
                add(.3 * tilt + .25 * abs(turn) - FORKED, grasp_R(s * np.array([-v[1], v[0], 0]), v, tilt), FORK, .009)
        if not K:
            return
        M, A = np.array([k[2] for k in K]), np.array([k[4] for k in K])
        j, ok = solve(arm, A[:, 0], M)
        I = np.nonzero(ok)[0]
        if len(I) == 0:
            return
        K, M, A, j = [K[i] for i in I], M[I], A[I], j[I]
        ok, r = np.ones(len(I), bool), [j]
        for i in (1, 2, 3):
            v, o1 = solve(arm, A[:, i], M, [j])
            ok &= o1 & (np.abs(v - j).max(1) < 1.8)
            r.append(v)
        c = {}
        for i in np.argsort([k[0] + .1 * abs(q[5]) for k, q in zip(K, j)]):
            n = K[i][1]
            if ok[i] and len(c.get(n, ())) < 6:
                c.setdefault(n, []).append(dict(cost=float(K[i][0] + .1 * abs(j[i, 5])), M=M[i], A=A[i], over=r[3][i], cup=K[i][3], push=push * e < 0, qs=np.array([q[i] for q in r])))
        C[arm] = c
    def clear(arm, c):
        """The best way for this hand that keeps it clear of what stands around."""
        for v in c:
            if tall is None or body.gap_arm(arm, v["qs"], v["cup"], tall).min() > .004:
                return v
    for c, n in sorted((G[n][0] + C["left"][n][0]["cost"] + C["right"][n][0]["cost"], n) for n in C["left"] if n in C["right"])[:30]:
        l, r = clear("left", C["left"][n]), clear("right", C["right"][n])
        if l and r:
            return dict(cost=float(G[n][0] + l["cost"] + r["cost"]), w=float(G[n][3]), p0=np.r_[G[n][1], zt], o=G[n][2], left=l, right=r)
    return


def draw_out(a):
    """Press on the thing from above with closed fingertips and draw it away from what stands close by. Returns (cost, arm, M, from, to) or None."""
    f, near, arm, tall = a
    P, c = f["P"], f["P"].mean(0)[:2]
    top = P[np.hypot(*(P[:, :2] - c).T) < .010, 2].max(initial=0.)
    if top < TABLE + .008:
        return
    Q = P[::max(1, len(P) // 300), :2]
    gap = lambda d: float(np.sqrt((((Q + d)[:, None] - near[None]) ** 2).sum(2)).min())
    g0, D = gap(np.zeros(2)), []
    for w in np.deg2rad(np.arange(0, 360, 20)):
        o = np.array([np.cos(w), np.sin(w)])
        for far in (.05, .07, .09, .115):
            e = c + o * far
            if not (-.36 < e[0] < .36 and -.24 < e[1] < .08):
                continue
            g = [gap(o * far * k) for k in (.25, .5, .75, 1.)]
            if min(g[:3]) < min(g0, .012) - .002 or g[3] < .024 or g[3] < g0 + .012:
                continue
            D.append((3 * far - 25 * min(g[3], .045), o * far))
    D.sort(key=lambda q: q[0])
    C = []
    for (k, d), tilt, az, s in itertools.product(D[:12], (0., .3, .6), (90, 45, 135, 0, 180), (1, -1)):
        if tilt == 0 and az > 90:
            continue
        u = np.array([np.cos(np.radians(az)), np.sin(np.radians(az))])
        X, Y = np.r_[u * np.sin(tilt), -np.cos(tilt)], s * np.array([-u[1], u[0], 0.])
        C.append((k + .3 * tilt, np.c_[X, Y, np.cross(X, Y)], np.r_[c, top - .012], np.r_[c + d, top - .012]))
    if not C:
        return
    A, B, M = (np.array([q[i] for q in C]) for i in (2, 3, 1))
    q, ok = solve(arm, A + [0, 0, .06], M)
    S = [q]
    for T in (A, .5 * (A + B), B, B + [0, 0, .08]):
        q, o = solve(arm, T, M, [S[-1]])
        ok &= o & (np.abs(q - S[-1]).max(1) < .9)
        S.append(q)
    for i in sorted(np.nonzero(ok)[0], key=lambda i: C[i][0]):
        if tall is None or body.gap_arm(arm, np.array([q[i] for q in S]), 0., tall).min() > .004:
            return (float(C[i][0]), arm, C[i][1], A[i], B[i])
    return


class Policy(Sorter):
    LIMIT = 200
    drawn = False
    FAST, SPEED, HOLD = 1.3, .02, (1, 6, 1, 2, 5)
    g0 = f0 = None
    g0 = None
    MARGIN = .012

    phase, level, bad = "start", 0, ()

    def decide(self, obs):
        rgb = np.asarray(obs["vision"]["cam_head"]["color"]).astype(np.uint8)
        self.stage += 1
        if self.phase == "start":
            i = obs["instruction"]
            self.name = named(i if isinstance(i, str) else str(i))
            self.log(event="words", text=str(i), name=self.name)
            self.aside()
            self.phase = "look"
        elif self.phase == "drop":          # both hands, and it is not up
            self.aside()
            self.phase = "look"
        elif self.phase == "look":
            self.look(rgb)
        elif self.phase == "hand":
            arm = self.g0["arm"]
            c = shut(np.asarray(obs["vision"]["cam_%s_wrist" % arm]["color"]), arm)
            lost = c > .86 and self.g0["w"] > .007
            self.log(event="hand", shut=c, lost=lost, level=self.level)
            if lost or self.level > 2:          # slipped out, or it is up and still does not count: look again
                p, M = kin.fk(arm, self.last()[0][arm])
                self.line(arm, np.r_[p[:2], max(p[2], TABLE + .14)], M, 0. if lost else 1., .02)
                self.aside(arm)
                self.phase = "look"
            else:
                self.higher()
        else:
            self.done = True

    def higher(self):
        """The next part of the way up."""
        g, self.level = self.g0, self.level + 1
        arm, p = g["arm"], g["p0"]
        if self.level == 1:
            self.line(arm, p + [0, 0, .128], g["M0"], 0., .016)
            self.hold(arm, 0., 1)
            return
        if self.level == 2:
            q = self.last()[0][arm]
            home = kin.BASE[arm][:2] - p[:2]
            home = np.r_[home / np.linalg.norm(home), 0]
            for up, back in itertools.product((.25, .215, .185, .16), (0., .05, .10, .15)):          # held off its middle a thing hangs down: higher, as far as the arm reaches
                t = p + [0, 0, up] + back * home
                a, e, _ = kin.ik(arm, t, g["M0"], q)
                if e < .004 and np.abs(a).max() < 3.1:
                    self.line(arm, t, g["M0"], 0., .012)
                    break
            self.hold(arm, 0., 3)
            return
        self.hold(arm, 0., 15)

    def look(self, rgb):
        """Find the thing, and start to take it."""
        self.level = 0
        k = {}
        if self.bad:          # the hand came back empty from there: maybe it is something else that looks the same
            k = dict(bad=self.bad)
        if self.f0 and self.f0["score"] > 1.65 and self.f0["score"] > self.f0["other"] + .12:          # it was that one: it cannot be far
            x, y, w = self.f0["x"], self.f0["y"], self.f0["yaw"]
            k = dict(xs=(x - .07, x + .07), ys=(y - .07, y + .07), yaws=tuple(w + np.arange(-1.2, 1.3, .3)), step=.01)
        f, F = things.seek(rgb, self.name, scene.ASIDE, words=WORDS[self.name], **k)
        f["t"] = f["t"] + [.0010, -.0013, 0]      # steady offset of drawn outlines
        f["P"] = scene.obj(self.name).p @ f["R"].T + f["t"]
        self.log(event="see", name=self.name, x=f["x"], y=f["y"], yaw=f["yaw"], score=f["score"], other=f["other"])
        near = self.others(f, F)
        self.tall = self.stands(f, F)
        self.rgb, self.f, self.near = rgb, f, near
        f["salt"] = int(1e6 * abs(f["x"] + f["y"])) + self.stage          # used for exploring in practice only
        old = ()
        if self.g0 and np.hypot(*(f["t"] - self.f0["t"])[:2]) < .02:          # not the same grip again
            v = self.g0
            old = ((v["p0"][2] - TABLE, v["p0"][:2], v["M0"][:2, 1] / np.linalg.norm(v["M0"][:2, 1])),)
        self.f0 = f
        self.bad = [*self.bad, (f["x"], f["y"])]
        self.go(old)

    def go(self, old=(), arms=ARMS):
        f, g = self.f, None
        for i, (N, W) in enumerate(((self.near, self.tall), (self.near, None), (None, None))):
            D = [d for d in things.spread(options, [(f, N, a, old, W, {b: self.last()[0][b] for b in ARMS}) for a in arms]) if d]
            if WAY == "lean" or not D or min(d["cost"] for d in D) > .75:          # nothing good from above
                D = [d for d in things.spread(leaning, [(f, N, a, old, W, {b: self.last()[0][b] for b in ARMS}) for a in arms]) if d] + (D if WAY != "lean" else [])
            for d in D:
                d["cost"] += .8 * i          # may touch a neighbour, but better than a grip that slips
                if g is None or d["cost"] < g["cost"]:
                    g, how = d, i
            if g and g["cost"] < 1.5 + .8 * i:
                break
        if g is None or g["cost"] > .95 and self.t < 100 or WAY == "two":          # too wide for one hand
            h = f["P"][:, 2].max() - TABLE
            Z = sorted({max(.004, .25 * h), max(.004, .4 * h), max(.004, .55 * h)})
            D = [d for d in things.spread(two_hands, [(f, self.near, self.tall, None, z) for z in Z]) if d]
            if not D and self.wide():          # hands may push a low neighbour aside, one hand alone would lose it anyway
                D = [d for d in things.spread(two_hands, [(f, None, self.tall, None, z) for z in Z]) if d]
            d = min(D, key=lambda d: d["cost"]) if D else None
            if d and h < .022:          # too flat to press between two hands: they slid over it every time
                d["cost"] += 1.3
            self.log(event="two", cost=d and d["cost"], one=g and g["cost"])
            if d and (g is None or WAY == "two" or d["cost"] < g["cost"] + (.15 if self.wide() else -.9)):
                self.g0 = None
                self.squeeze(d)
                return
        if DRAW and (g is None or how) and self.t < 60 and not self.drawn and self.near is not None and len(self.near) and np.ptp(f["P"][:, 2]) < .085:
            D = [d for d in things.spread(draw_out, [(f, self.near, a, self.tall) for a in ARMS]) if d]
            self.log(event="draw", found=len(D), one=g and g["cost"])
            if D:
                _, arm, M, a, b = min(D, key=lambda d: d[0])
                self.drawn, self.g0, self.bad = True, None, self.bad[:-1]
                self.log(event="drag", arm=arm, src=a, to=b, hand=M[:, 0])
                q, _ = solve(arm, a[None] + [0, 0, .06], M[None])
                self.joints(arm, q[0], 0.)
                self.line(arm, a, M, 0., .010)
                self.hold(arm, 0., 2)
                self.line(arm, b, M, 0., .008)
                self.line(arm, b + [0, 0, .08], M, 0., .02)
                self.aside(arm)
                self.f0 = dict(f, x=f["x"] + .5 * (b - a)[0], y=f["y"] + .5 * (b - a)[1])
                self.phase = "look"
                return
        self.g0 = g
        if g is None:
            self.log(event="no_plan")
            self.phase = "end"
            return
        self.log(event="move", arm=g["arm"], src=g["p0"], hand=g["M0"][:, 0], open_dir=g["M0"][:, 1], width=g["w"], cost=g["cost"], how=how, tall=len(self.tall or ()), own=[g["p0"][2] - TABLE, *own_frame(f, g["p0"], g["M0"][:2, 1])], k=f["k"], tilt=float(np.degrees(np.arccos(np.clip(-g["M0"][2, 0], -1, 1)))))
        g["up0"] = g["p0"][2] + .02
        h = f["P"][:, 2].max() - TABLE
        if h < .032:          # flat: fingertips right down on the table, and wait until they are there
            g["p0"] = np.r_[g["p0"][:2], min(g["p0"][2], TABLE - .003 if h < .016 or g["p0"][2] < TABLE + .005 else 9.)]
            self.HOLD = (4, *self.HOLD[1:])
        self.take(g)
        arm, q = g["arm"], self.last()[0][g["arm"]]          # straight up, fast and without a stop: what slides out slowly still gets there
        for top in (.20, .18, .16, .145, .13):
            a, e, _ = kin.ik(arm, g["p0"] + [0, 0, top], g["M0"], q)
            if e < .004 and np.abs(a).max() < 3.1:
                break
        for z, v in ((.008, .008), (.020, .012), (.036, .016), (.056, .020), (top, .024)):          # but no jolt
            self.line(arm, g["p0"] + [0, 0, z], g["M0"], 0., v + 1e-6)
        self.level = 1
        self.phase = "hand"

    def wide(self):
        """One hand hardly ever held it in practice."""
        T = GRIPS.get("%s#%d" % (self.f["name"], self.f["k"]), ())
        return len(T) > 4 and sum(q[5] for q in T) < .15 * len(T)

    def squeeze(self, d):
        """Both hands press the thing between them and go up together."""
        self.log(event="both", p=d["p0"], o=d["o"], width=d["w"], cost=d["cost"], cups=[d[a]["cup"] for a in ARMS], hands=[d[a]["M"][:, 0] for a in ARMS])

        def go(arm):
            v = d[arm]
            g = grip(v["cup"])
            self.joints(arm, v["over"], g)
            self.line(arm, v["A"][0], v["M"], g, .012)
            self.hold(arm, g, 2)
            if v["push"]:
                self.line(arm, v["A"][1] - (v["A"][1] - v["A"][0]) / np.linalg.norm(v["A"][1] - v["A"][0]) * (PRESS + .004), v["M"], g, .012)
        def up(arm):
            v = d[arm]
            g = grip(v["cup"])
            self.line(arm, v["A"][1], v["M"], g, .005)
            self.hold(arm, g, 6)
            self.line(arm, v["A"][2], v["M"], g, .006)
            self.hold(arm, g, 8)
        for k in (go, up):
            together(self, lambda: k("left"), "left", lambda: k("right"), "right")
        self.phase = "drop"

    @staticmethod
    def others(f, F):
        """Table points under whatever else stands around."""
        r, c, s = scene.draw(scene.obj(f["name"]), f["R"], f["t"], flat=True, pad=8)[:3]
        M = F == 1
        M[r, c] &= ~(cv2.dilate(s.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
        M = cv2.morphologyEx(M.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        v, u = np.nonzero(M)
        if len(u) == 0:
            return None
        q = np.array([kin.unproject(np.array([a, b]), TABLE + .01)[:2] for a, b in zip(u[::7], v[::7])])
        return q[np.hypot(*(q - f["P"].mean(0)[:2]).T) < .30]

    @staticmethod
    def stands(f, F):
        """What else stands around, as upright boxes: foot from the lowest pixel of each column, height from the highest one
        (a flat thing lying further back looks the same: better too careful)."""
        r, c, s = scene.draw(scene.obj(f["name"]), f["R"], f["t"], flat=True, pad=8)[:3]
        M = F == 1
        M[r, c] &= ~(cv2.dilate(s.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
        M = cv2.morphologyEx(M.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, l = cv2.connectedComponents(M)
        out, Z, c0 = [], np.arange(0, .3, .01), f["P"].mean(0)[:2]
        for i in range(1, n):
            v, u = np.nonzero(l == i)
            if len(v) < 40:
                continue
            for a in range(u.min(), u.max() + 1, 5):
                k = v[u == a]
                if len(k) == 0:
                    continue
                x, y = kin.unproject(np.array([a, k.max()], float), TABLE)[:2]
                if np.hypot(x - c0[0], y - c0[1]) > .28:
                    continue
                q = kin.project(np.c_[np.full(len(Z), x), np.full(len(Z), y), TABLE + Z])[:, 1]
                h = Z[int(np.abs(q - k.min()).argmin())]
                if h > .05:
                    out.append((x - .006, y, TABLE, x + .006, y + .03, TABLE + h))
        return out or None
