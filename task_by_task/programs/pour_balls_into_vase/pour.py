"""Pouring: hold a vessel from the side, tip it about the hand's own axis with the pouring lip kept over one point, stand it up again."""
import numpy as np

from . import kin
from .clear import between, depth
from .base import grip
from .belt import deepest
from .path import Path, about, frame

UPW = np.array([0, 0, 1.])


class Vessel:
    """A vessel gripped `hold` above its base. Heights and radii in metres."""

    def __init__(self, height, lip, base, hold, half, room=.012, clear=.015, deep=0.):
        self.up, self.down, self.lip, self.base, self.half, self.open, self.clear = height - hold, hold, lip, base, half, half + room, clear
        self.hold = hold
        self.deep = deep                                           # how far the fingertips reach beyond the vessel's middle


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def hold_frame(d, dip, sg, level=False):
    """The hand around the vessel. level: the camera on the hand looks up with either arm (it would touch the table on a low vessel)."""
    return frame(np.cos(dip) * d - np.sin(dip) * UPW, np.array([d[1], -d[0], 0]) * (-1. if level else sg))


def tip_over(p, vessel, src, dst, top, d, turn, dip, sg, table=.765, near=.015, tilts=((60, 80, 2.), (80, 126, .9)), wait=25, back=0., across=0., down_tilt=-5., put=None, put_z=0., grab=True, lean=0., lift=.04, away=.09, floor=None, high=False, level=False, guard=None, pace=1., soft=False):
    """Queue on path p: grip the vessel standing at src (x, y), pour over dst (x, y) whose opening is at height top, and return upright.
    d: horizontal approach direction; turn: hand yaw until pouring; dip: downward slope of the hand; sg: +1 left arm, -1 right arm.
    soft: start lifting very slowly (a jerk turns a vessel that is held between two fingertips).
    pace: speed of carrying the vessel there and back (1 = quick; a vessel held between two fingertips swings when it is carried quickly).
    back, across: the lip stays this much before / to the left of the middle of the opening; one number, or one per arm.
    near: height of the lip over the opening. put: (x, y) where the vessel is set down afterwards. floor(tilt in degrees) -> least lip height above `top`."""
    back, across = [v[p.arm] if isinstance(v, dict) else v for v in (back, across)]
    V = vessel
    side = np.array([d[1], -d[0], 0]) * sg
    a = np.cos(dip) * d - np.sin(dip) * UPW
    M = hold_frame(d, dip, sg, level)
    G = np.array([*src, table + V.hold]) + V.deep * a
    before = p.copy()
    og = grip(V.open)
    n0 = len(p)
    p.go(G - away * a, M, og)
    if p.ok and guard:                                             # (radius, height) of the standing vessel: do not brush it on the way, rather come down from above
        around = [(*src, guard[0], table + guard[1])]
        near0 = depth(p.arm, [(before.q, before.g)], around, None, 0)[0]           # the hand may start close beside it
        p.brush = max(0., depth(p.arm, p.out, around, None, n0)[0] - near0)
        if p.brush > .003:
            for h in (.06, .10, .15):
                o = before.copy()
                o.go(G - away * a + [0, 0, h], M, og)
                o.line(G - away * a, M, og, .02)
                if o.ok:
                    t = max(0., depth(o.arm, o.out, around, None, n0)[0] - near0)
                    if t < p.brush - .001:
                        p.take(o)
                        p.brush = t
                    if t < .003:
                        break
    if not p.ok:
        return p
    R = kin.rot(2, turn)
    s1 = R @ side

    def hand(xy, th, lipz, yaw=1.):
        """Hand pose with the pouring lip at (xy, lipz) and the vessel tipped by th; yaw 0..1 is how far the hand has turned."""
        Q = kin.rot(2, turn * yaw)
        s = Q @ side
        T = about(np.cross(UPW, s), th)
        lip = T @ (V.lip * s + V.up * UPW)
        E = T @ Q @ M
        return np.array([*xy, lipz]) - lip + V.deep * E[:, 0], E

    spare = 0.

    def low(th):
        """Lowest lip height that keeps the base off the table."""
        return table + V.clear + spare + drop(th)
    drop = lambda th: (V.up + V.down) * np.cos(th) + max(0., V.base - V.lip) * np.sin(th)   # lip above the lowest point of the vessel
    if high:                                                       # tall target: go up first, cross above it
        lift = max(lift, top + .015 - table)
    height = lambda th: max(top + near + (floor(np.rad2deg(th)) if floor else 0.), low(th))
    th0 = np.deg2rad(tilts[0][0])
    q = p.q
    for t in (0, .5 * (tilts[0][0] + tilts[-1][1]), tilts[-1][1]):  # quick look at three key poses before the long way
        q, ep, er = kin.ik(p.arm, *hand(np.array(dst) - back * s1[:2] + across * np.array([-s1[1], s1[0]]), np.deg2rad(t), height(np.deg2rad(t))), q, 30)
        if ep > .01 or er > .1:
            p._bad("key pose")
            return p
    p.line(G, M, og, .012).hold(2).hold(5, 0.).hold(2)
    p0 = np.array(src) + V.lip * side[:2]
    p1 = np.array(dst) - back * s1[:2] + across * np.array([-s1[1], s1[0]])
    z0 = table + V.up + V.down
    if soft:
        for h, v in ((.004, .0008), (.012, .0016), (.03, .003), (.055, .005), (.09, .008)):
            if h < lift - .01:
                p.line(G + [0, 0, h], M, 0., v)
    p.line(G + [0, 0, lift], M, 0., .010 if lift < .08 or soft else .014)
    z0 += lift
    n = int(max(np.linalg.norm(p1 - p0) / .013, th0 / .055, abs(height(th0) - z0) / .012, abs(turn) / .06, 1) / pace) + 1

    def across(q0, q1, n):
        for i in range(1, n + 1):
            u = q0 + (q1 - q0) * i / n
            v = smooth(u)
            th = th0 * v
            if p.ok:
                p.pose(*hand(p0 + (p1 - p0) * v, th, max((1 - v) * z0 + v * height(th0), low(th), top + .012 + drop(th) if high else 0.), v), 0.)
    across(0., 1., int(1.3 * n))
    for lo, hi, st in tilts:
        for t in np.arange(lo, hi, st):
            if p.ok:
                p.pose(*hand(p1, np.deg2rad(t), height(np.deg2rad(t))), 0.)
    p.hold(wait)
    end = tilts[-1][1]
    spare = .014                                                   # turning back is quick: keep the base well off the table
    for t in np.arange(end, tilts[0][0], down_tilt):
        if p.ok:
            p.pose(*hand(p1, np.deg2rad(t), height(np.deg2rad(t))), 0.)
    if put is None:
        m = 32
        for i in range(1, m + 1):
            th = th0 * (1 - smooth(i / m))
            if p.ok:
                p.pose(*hand(p1 - .12 * s1[:2] * smooth(1.25 * i / m), th, max(height(th), low(th))), 0.)
        return p.hold(3)
    keep = p0
    p0 = np.array(put) + V.lip * side[:2]
    z0 = table + V.up + V.down + lift
    across(1., 0., int(1.3 * n))
    p0 = keep
    g = np.array([*put, table + V.hold + put_z]) + V.deep * a
    if lift > .08:
        p.line(g + [0, 0, .03], M, 0., .014)
    p.line(g, M, 0., .008).hold(4).hold(5, og).hold(2)
    p.line(g - away * a, M, og, .014)
    return p


def profile(P, step=.012):
    """Balls (height above the base, radius) along the axis of an upright vessel, from its surface points."""
    h = P[:, 2] - P[:, 2].min()
    r = np.hypot(P[:, 0], P[:, 1])
    return [(c, float(r[abs(h - c) <= step].max())) for c in np.arange(step, h.max(), step) if (abs(h - c) <= step).any()]


def knock(p, vessel, balls, up, target, start=0, spare=.006):
    """How deep the held vessel (balls along its axis, whose direction in the hand is up) runs into the points of the target on its way, with a little to spare."""
    d = 0.
    c = np.array([up * (h - vessel.down) - [vessel.deep, 0, 0] for h, _ in balls])
    r = np.array([b for _, b in balls])
    for q, g in p.out[start::2]:
        if g < .05:
            t, R = kin.fk(p.arm, q)
            X = c @ R.T + t
            if np.hypot(*(X[:, :2] - target[:, :2].mean(0)).T).min() < .16:
                d = max(d, float((r[:, None] - np.linalg.norm(X[:, None] - target[None], axis=2)).max()) + spare)
    return d


def graze(p, vessel, cloud, turn, target, start=0, spare=.006):
    """The same with the surface points of the vessel (upright, base at zero, middle at x = y = 0): how much nearer than `spare` it gets to the points of the target (a cKDTree)."""
    X = (cloud - [0, 0, vessel.down]) @ turn - [vessel.deep, 0, 0]          # in the hand
    d = 9.
    for q, g in p.out[start::2]:
        if g < .05:
            t, R = kin.fk(p.arm, q)
            if np.hypot(*(t - vessel.deep * R[:, 0] - target.mean)[:2]) < .16:
                d = min(d, float(target.query(X @ R.T + t)[0].min()))
    return max(0., spare - d)


def search(pol, vessel, src, dst, top, arm=None, path=None, stages=None, limit=None, sides=(1,), avoid=(), target=None, balls=None, rest=None, cloud=None, close=0., ease=60, **kw):
    """Try approach directions, turns and slopes; returns the cheapest path that works, or None.
    ease: worth of joints that stay away from their limits.
    close: a hand that comes nearer to the target than the 3 mm by no more than this is good enough to stop the search.
    cloud: surface points of the vessel, for the same more exactly (graze).
    balls: profile() of the vessel, when it must not knock against the target on its way.
    rest: joints of each arm while the other one works; the working arm must not run into them.
    avoid: things (x, y, radius, top) that arm and vessel should not touch."""
    def touching(p):
        """How deep the hand gets into the target (its points), with 3 mm to spare."""
        W = [(*kin.fk(p.arm, q), max(g * .054 - .01, vessel.half)) for q, g in p.out[(len(path) if path and path.arm == p.arm else 0):][::3]]
        d = deepest(target, *zip(*W)) if W else -.02
        return max(0., d + .003)
    if cloud is not None:
        from scipy.spatial import KDTree
        tree = KDTree(target)
        tree.mean = target.mean(0)
    worst = lambda b: max(getattr(b[1], k, 0.) - (close if k == "touch" else .005 if k == "deep" and cloud is not None else 0.) for k in ("deep", "brush", "touch", "knock", "cross"))
    best = None
    arms = [arm] if arm else ["left", "right"] if src[0] < 0 else ["right", "left"]
    for (turns, dips, angles), side in [(s, k) for s in stages or STAGES for k in sides]:   # side -1: tip backhand, away from the other arm
        for arm in arms:
            sg = side * (1. if arm == "left" else -1.)
            for a0, turn, dip in np.deg2rad([(a, t, e) for a in angles for t in turns for e in dips]):
                d = np.array([sg * np.sin(a0), np.cos(a0), 0])
                p = path.copy() if path and path.arm == arm else Path(arm)
                tip_over(p, vessel, src, dst, top, d, -sg * turn, dip, sg, **kw)
                if p.ok and (limit is None or len(p) < limit):
                    c = len(p) - ease * min(p.slack, .3) + 20 * dip + 4000 * getattr(p, "brush", 0.)
                    deep = 0.
                    if best is not None and c >= best[0]:          # the rest only adds to the cost
                        continue
                    if rest is not None:
                        cross = between(arm, p.out[(len(path) if path and path.arm == arm else 0):][16::3], rest["left" if arm == "right" else "right"])
                        c += 2000 * cross
                        p.cross = max(0., cross - .022)                # that much is only the roundness of the model
                        if best is not None and c >= best[0]:
                            continue
                    if target is not None:
                        p.touch = touching(p)
                        c += 9000 * p.touch
                        if balls is not None and (best is None or c < best[0]):
                            u = hold_frame(d, dip, sg, kw.get("level", False)).T @ UPW
                            p.knock = knock(p, vessel, balls, u, target, len(path) if path and path.arm == p.arm else 0)
                            c += 9000 * p.knock
                        if cloud is not None and (best is None or c < best[0]):
                            p.knock = graze(p, vessel, cloud, hold_frame(d, dip, sg, kw.get("level", False)), tree, len(path) if path and path.arm == p.arm else 0)
                            c += 9000 * p.knock
                    if avoid:
                        up = hold_frame(d, dip, sg, kw.get("level", False)).T @ UPW
                        held = [(*(up * h), vessel.base if h < .02 else max(vessel.lip, .4 * vessel.base)) for h in np.linspace(.01 - vessel.down, vessel.up, 9)]
                        deep, n = depth(arm, p.out, avoid, held, len(path) if path and path.arm == arm else 0)
                        c += 3000 * deep + 2 * n
                        p.deep = deep
                    if best is None or c < best[0]:
                        best = (c, p, np.rad2deg((a0, turn, dip)), side)
            if best and worst(best) < (.004 if target is None else .001):
                break
        if best and worst(best) < (.004 if target is None else .001):
            break
    if best is None:
        return None
    pol.log(event="pour", arm=best[1].arm, steps=len(best[1]), angles=best[2], side=best[3], slack=best[1].slack, deep=getattr(best[1], "deep", 0.), brush=getattr(best[1], "brush", 0.), touch=getattr(best[1], "touch", 0.), knock=getattr(best[1], "knock", 0.), cross=getattr(best[1], "cross", 0.))
    return best[1]


STAGES = (((0, 20, -20, 40), (0, 15), range(0, 71, 14)), ((0, -20, 20, 40, -40), (0, 15), range(-40, 81, 10)),
          (range(16, 52, 6), (5, 11), range(28, 60, 4)), ((-60, -50, -30, 0, 30, 50, 60, 75), (15, 30), range(-60, 101, 10)))
