"""Check many candidate hand paths at once."""
import numpy as np

from . import kin
from .base import QMAX, QMIN, SEEDS


WIDE = np.array([2.7, 3.5, 3.2, 1.9, 1.565, 3.1])          # limits when the usual ones leave no way


def chains(arm, P, M, jump=1.8, seeds=SEEDS, start=None, tol=.002, iters=22, wide=False):
    """P: N x K x 3 points, M: N x K x 3 x 3 hand directions, reached one after another. Returns (reachable N, joints N x K x 6, cost N).
    The cost grows with wrist angles and with joint travel. start: joints the arm comes from (adds the travel to the first pose)."""
    lo, hi = (np.r_[-WIDE[0], QMIN[1:3], -WIDE[3:]], WIDE) if wide else (QMIN, QMAX)
    P, M = np.asarray(P, float), np.asarray(M, float)
    N, K = P.shape[:2]
    best_ok, best_Q, best_c = np.zeros(N, bool), np.zeros((N, K, 6)), np.full(N, np.inf)
    for s in seeds:
        ok, Q, q = ~best_ok, np.zeros((N, K, 6)), np.broadcast_to(s, (N, 6)).astype(float)
        cost = np.zeros(N)
        for k in range(K):
            i = np.flatnonzero(ok)
            if len(i) == 0:
                break
            r, ep, er = kin.ik_batch(arm, P[i, k], M[i, k], q[i], iters)
            good = (ep < tol) & (er < .02) & (r > lo).all(1) & (r < hi).all(1)
            if k:
                d = np.abs(r - Q[i, k - 1]).max(1)
                good &= d < jump
                cost[i] += .05 * d
            Q[i, k], q = r, q.copy()
            q[i] = r
            cost[i] = np.maximum(cost[i], .3 * np.maximum(np.abs(r[:, 5]) - .8, np.abs(r[:, 4]) - .8))
            ok[i] = good
        if start is not None:
            cost = cost + .15 * np.abs(Q[:, 0] - start).max(1)
        new = ok & (cost < best_c)
        best_ok |= new
        best_Q[new], best_c[new] = Q[new], cost[new]
    return best_ok, best_Q, best_c


def choose(cands, start=None, jump=1.8, tol=.002, step=48, many=1, wide=False, key=None):
    """cands: list of (cost, arm, [(p, M), ...], anything). Returns (cost, arm, joints K x 6, anything) of the cheapest reachable one, or None.
    Cheap candidates are tried first, in groups of `step`. many > 1: a list of up to that many, best first."""
    # key: number of a pose that is hard to reach; ways where that pose alone is out of reach are dropped first
    if key is not None:
        keep = []
        for arm in ("left", "right"):
            C = [c for c in cands if c[1] == arm]
            if C:
                ok = chains(arm, np.array([[c[2][key][0]] for c in C]), np.array([[c[2][key][1]] for c in C]), tol=tol, wide=wide)[0]
                keep += [c for c, k in zip(C, ok) if k]
        cands = keep
    found = []
    todo = sorted(cands, key=lambda c: c[0])
    while todo:
        if len(found) >= many and sorted(f[0] for f in found)[many - 1] < todo[0][0]:
            break
        part, todo = todo[:step], todo[step:]
        for arm in ("left", "right"):
            C = [c for c in part if c[1] == arm]
            for n in sorted({len(c[2]) for c in C}):
                D = [c for c in C if len(c[2]) == n]
                ok, Q, cost = chains(arm, np.array([[p for p, _ in c[2]] for c in D]), np.array([[m for _, m in c[2]] for c in D]), jump, start=None if start is None else start[arm], tol=tol, wide=wide)
                found += [(float(D[i][0] + cost[i]), arm, Q[i], D[i][3]) for i in np.flatnonzero(ok)]
    found.sort(key=lambda f: f[0])
    if many > 1:
        return found[:many]
    return found[0] if found else None
