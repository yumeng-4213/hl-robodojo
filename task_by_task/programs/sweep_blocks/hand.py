"""Picking things up from above and setting them down again, one hand at a time, with room for the fingers beside other things."""
import numpy as np

from . import kin
from .base import HOME, grip
from .path import frame, reachable

SLOPES = np.deg2rad((0, 14, -14, 28, -28, 40, -40))


class Hold:
    """Where a thing is held: point p, direction yaw of its long side (the hand opens across it), half width there.
    sides=4: any of its four sides will do, 2: only across the long side. tip: fingertips this far above (+) or below (-) p."""

    def __init__(self, p, yaw, half, sides=4, tip=0.):
        self.p, self.yaw, self.half, self.sides, self.tip = np.asarray(p, float), yaw, half, sides, tip


def clash(tip, M, half, pts, thick=.013, wide=.013):
    """How many points of other things are where the open fingers or the palm would be."""
    x = (pts - tip) @ M
    a, o, n = x[:, 0], np.abs(x[:, 1]), np.abs(x[:, 2])
    fingers = (a > -.07) & (a < .004) & (o > half - .002) & (o < half + thick) & (n < wide)
    palm = (a <= -.07) & (a > -.20) & (o < .065) & (n < .045)
    return int((fingers | palm).sum())


def views(thing):
    """(opening direction, slope) choices, flat hands first."""
    for b in SLOPES:
        for k in range(4):
            if thing.sides == 2 and k % 2 == 0:
                continue
            w = thing.yaw + k * np.pi / 2
            yield np.array([np.cos(w), np.sin(w), 0]), b


def pick_place(p0, other, thing, goal, yaw, pts, only=None, lift=.07, room=.012, away=.06, most=4, free=False):
    """Path of one hand that brings the thing to goal (its point p there) with its long side along yaw; the other arm goes home first.
    Returns (cost, this path, other path) or None. only: allowed turn in units of the symmetry (0: exactly yaw). free: any direction will do."""
    other = other.copy()
    if len(other):
        other.home()
    if not other.ok:
        return None
    wait = max(0, len(other) - 14 - len(p0))
    out = []
    G = []
    for o, b in views(thing):
        side = np.cross([0, 0, 1.], o)
        M = frame(-np.cos(b) * np.array([0, 0, 1.]) + np.sin(b) * side, o)
        tip = thing.p + [0, 0, thing.tip]
        if np.linalg.norm(tip[:2] - kin.BASE[p0.arm][:2]) > .70:
            return None
        G.append((clash(tip, M, thing.half + room, pts) + 3 * abs(b), len(G), M, tip))
    n = 4 if thing.sides == 4 else 2
    turns = [yaw - thing.yaw + 2 * np.pi * k / n for k in range(n)] if only is None else [yaw - thing.yaw]
    if free:
        turns = np.deg2rad(np.arange(0, 360, 22.5))
    turns = sorted(((t + np.pi) % (2 * np.pi) - np.pi for t in turns), key=abs)
    og = grip(thing.half + room)
    e = np.asarray(goal) + [0, 0, thing.tip + .003]
    if np.linalg.norm(goal[:2] - kin.BASE[p0.arm][:2]) > .72:
        return None
    G = sorted((g for g in G if g[0] <= 12), key=lambda g: g[:2])
    ok = reachable(p0.arm, [g[3] for g in G] + [g[3] + [0, 0, lift] for g in G], [g[2] for g in G] * 2).reshape(2, -1).all(0) if G else []
    G = [g for g, k in zip(G, ok) if k]
    J = [(g, kin.rot(2, t)) for g in G for t in turns]
    ok = reachable(p0.arm, [e] * len(J) + [e + [0, 0, lift]] * len(J), [Q @ g[2] for g, Q in J] * 2).reshape(2, -1).all(0) if J else []
    for (c, _, M, tip), _ in [(g, 0) for g in G]:
        T = [Q for (g, Q), k in zip(J, ok) if k and g[2] is M]
        if not T:
            continue
        p = p0.copy().hold(wait) if wait else p0.copy()
        n0 = len(p0)
        p.go(tip + [0, 0, away], M, og)
        p.line(tip, M, og, .012).hold(2).hold(5, 0.).hold(1)
        p.line(tip + [0, 0, lift], M, 0., .014)
        if not p.ok:
            continue
        for Q in T[:3]:
            q = p.copy()
            q.go(e + [0, 0, lift], Q @ M, 0.)
            q.line(e, Q @ M, 0., .010).hold(2).hold(4, og).hold(1)
            q.line(e + [0, 0, lift], Q @ M, og, .016)
            if q.ok:
                out.append((len(q) - n0 + 5 * c, q))
                break
        if len(out) >= most:
            break
    if not out:
        return None
    c, q = min(out, key=lambda x: x[0])
    return c, q, other
