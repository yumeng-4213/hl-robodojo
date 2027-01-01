"""Play queued motions faster where that is safe. The arms follow their joints within .02 rad, so free moves need not be slow."""
import numpy as np

from . import kin
from .base import ARMS


def quicken(pol, low, fast=.55, carry=.75, shut=.4, top=.2):
    """Re-time pol.queue: an empty hand above `low` moves in `fast` of its time, a closed one in `carry`, everything else as planned.
    low: a height, or a function that tells whether a fingertip is near something."""
    if len(pol.queue) < 4:
        return
    Q = [(pol.q, pol.g), *pol.queue]
    w = np.ones(len(pol.queue))
    for i in range(len(w)):
        (q0, g0), (q1, g1) = Q[i], Q[i + 1]
        W = []
        for a in ARMS:
            d, turn = np.abs(q1[a] - q0[a]).max(), abs(g1[a] - g0[a]) > 1e-4
            if d < 1e-4 and not turn:
                continue
            p, r = kin.fk(a, q0[a])[0], kin.fk(a, q1[a])[0]
            near = low(p) or low(r) if callable(low) else min(p[2], r[2]) < low
            empty = min(g0[a], g1[a]) > shut
            W.append(max(d / top, 1. if near or turn and not empty else fast if empty else carry))
        w[i] = max(W, default=1.)
    w = np.array([w[max(0, i - 1):i + 2].max() * .5 + w[i] * .5 for i in range(len(w))])      # no jump of the speed
    at = np.r_[0, np.cumsum(w)]
    N = int(np.ceil(at[-1] - 1e-6))
    new = []
    for t in np.linspace(at[-1] / N, at[-1], N):
        i = min(int(np.searchsorted(at, t - 1e-9)) - 1, len(w) - 1)
        f, (q0, g0), (q1, g1) = (t - at[i]) / w[i], Q[i], Q[i + 1]
        new.append(({a: (1 - f) * q0[a] + f * q1[a] for a in ARMS}, {a: (1 - f) * g0[a] + f * g1[a] for a in ARMS}))
    pol.log(event="tempo", steps=len(pol.queue), now=len(new))
    pol.queue = new
