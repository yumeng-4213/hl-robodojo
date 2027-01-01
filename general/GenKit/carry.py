"""Hands for a flat thing with two broad faces: taken at one edge, handed over to the other hand in the air, stood on edge into a narrow slot. Plans only."""
import itertools

import numpy as np

from . import kin
from .base import ARMS, SEEDS, TABLE, solve

Z = np.array([0, 0, 1.])
MORE = list(SEEDS) + [np.array(s, float) for s in ((0, 1.5, 2.4, 1., 0, 1.5), (0, 1.5, 2.4, 1., 0, -1.5), (0, .8, 1.6, -.5, 1.2, 1.5), (0, .8, 1.6, -.5, -1.2, -1.5), (0, 1.6, 2.2, -.8, 0, 1.5), (0, 1.6, 2.2, -.8, 0, -1.5))]
ROOM = -.004                    # the arms are taken a little thicker than they are
OTHER = {"left": "right", "right": "left"}


def hand(L, o, p, d, f):
    """Hand pose that holds the flat thing (frame L, middle o) at p, pointing along d, both in its plane; f: which way round."""
    a, y = L[:, 0] * d[0] + L[:, 1] * d[1], f * L[:, 2]
    return o + L[:, 0] * p[0] + L[:, 1] * p[1], np.stack([a, y, np.cross(a, y)], 1)


def flat(p):
    """Frame and middle of the shut case that lies at p."""
    c, s = np.cos(p[2]), np.sin(p[2])
    L = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
    return L, np.r_[p[:2], TABLE + p[3]] + L[:, 1] * p[5] / 2


def upright(slot, sx, D, up):
    """Frame and middle when it stands in the slot on its front edge, `up` above the slot's floor."""
    s = np.r_[slot["dir"], 0] * sx
    return np.stack([s, Z, np.cross(s, Z)], 1), np.r_[slot["mid"], slot["floor"] + D / 2 + up]


def apart(qa, a, qb, b):
    """Room between the two arms."""
    P, r = kin.chain(a, qa)
    Q, s = kin.chain(b, qb)
    return float((np.linalg.norm(P[:, None] - Q[None], axis=2) - r[:, None] - s[None]).min())


def many(arm, poses, seeds=MORE):
    return solve(arm, [p for p, _ in poses], [M for _, M in poses], seeds)


def low(arm, q):
    P, r = kin.chain(arm, q)
    return float((P[:-2, 2] - r[:-2]).min()) - TABLE


def plan(p, slot, now, high=.05, overhang=.014):
    """p: where the shut case lies; slot: dict(mid, dir, floor, top). Returns the cheapest way, or None and why not."""
    W, D = p[4], p[5]
    L0, o0 = flat(p)
    why = {}
    G = []                                                               # grips of the second hand, by a side edge
    for e, h, t, f in itertools.product((1, -1), (.02, .035, .0), np.deg2rad((20, 30, 40, 50, 10)), (1, -1)):
        G.append((e, h, t, f, np.array([e * (W / 2 - .026), h]), np.array([-e * np.cos(t), -np.sin(t)])))
    over = slot["top"] - slot["floor"] + .035
    second = {}
    for arm in ARMS:
        K, P = [], []
        for g in G:
            for sx in (1, -1):
                K.append((g, sx))
                for up in (over, over / 2, 0.):
                    P.append(hand(*upright(slot, sx, D, up), g[4], g[5], g[3]))
        q, ok = many(arm, P)
        for i, k in enumerate(K):
            j = slice(3 * i, 3 * i + 3)
            if ok[j].all() and np.abs(np.diff(q[j], axis=0)).max() < 1. and min(low(arm, v) for v in q[j]) > .005:
                second.setdefault(arm, []).append((*k, q[j]))
    why["second"] = {a: len(v) for a, v in second.items()}
    first = {}
    for arm in ARMS:
        K, P = [], []
        for x0, w, pitch, f in itertools.product((0., .03, -.03, .055, -.055), np.deg2rad((0, 20, -20, 40, -40)), np.deg2rad((0, 12)), (1, -1)):
            d = np.array([np.sin(w), np.cos(w)])
            pt, M = hand(L0, o0, np.array([x0, -D / 2]) + d * overhang, d, f)
            if pitch:                                                    # comes in a little from above
                r = np.cross(M[:, 0], Z)
                c, s = np.cos(pitch), np.sin(pitch)
                k = np.array([[0, -r[2], r[1]], [r[2], 0, -r[0]], [-r[1], r[0], 0]])
                M = (np.eye(3) - s * k + (1 - c) * k @ k) @ M
            K.append((x0, w, pitch, f, L0.T @ (pt - o0), L0.T @ M))
            P += [(pt - M[:, 0] * .07, M), (pt, M), (pt + Z * .08, M)]
        q, ok = many(arm, P)
        for i, k in enumerate(K):
            j = slice(3 * i, 3 * i + 3)
            if ok[j].all() and np.abs(np.diff(q[j], axis=0)).max() < 1. and min(low(arm, v) for v in q[j]) > .005:
                first.setdefault(arm, []).append((*k, q[j]))
    why["first"] = {a: len(v) for a, v in first.items()}
    best = None
    for a in ARMS:
        b = OTHER[a]
        if a not in first or b not in second:
            continue
        F = sorted(first[a], key=lambda k: np.abs(k[6][0] - now[a]).max() + abs(k[0]) * 4 + 2 * abs(k[1]) + k[2])[:10]
        S = sorted(second[b], key=lambda k: np.abs(k[2][0][3:]).max() + .5 * abs(k[0][2] - np.deg2rad(30)))[:16]
        C = [(np.array([x, y, z]), kin.rot(2, yw) @ kin.rot(0, pi)) for x, y, z, yw, pi in itertools.product((-.10, -.02, .06, .12), (-.14, -.04), (TABLE + .16, TABLE + .23), np.deg2rad((-30, 0, 30)), np.deg2rad((0, 25)))]
        Pf = [(o + L @ k[4], L @ k[5]) for o, L in C for k in F]
        Ps = [hand(L, o, k[0][4], k[0][5], k[0][3]) for o, L in C for k in S]
        qf, okf = many(a, Pf, MORE[:4])
        qs, oks = many(b, Ps, MORE)
        why["meet_" + a] = int(okf.sum()), int(oks.sum())
        R, no, near = [], [0, 0, 0], -9.
        for c in range(len(C)):
            for i, k in enumerate(F):
                u = c * len(F) + i
                if not okf[u]:
                    continue
                for j, m in enumerate(S):
                    v = c * len(S) + j
                    if oks[v] and k[0] * m[0][0] <= .031:                # not both at the same corner
                        R.append((np.abs(k[6][2] - qf[u]).max() + 1.2 * np.abs(qs[v] - m[2][0]).max() + .4 * np.abs(qs[v] - now[b]).max() + 1.5 * abs(k[1]) + 2 * abs(k[0]), c, i, j, u, v))
        for cost, c, i, j, u, v in sorted(R, key=lambda r: r[0])[:2500]:
            if best is not None and cost >= best["cost"]:
                break
            if min(low(a, qf[u]), low(b, qs[v])) < .01:
                no[0] += 1
                continue
            gap = apart(qf[u], a, qs[v], b)
            if gap < ROOM:
                no[1] += 1
                near = max(near, gap)
                continue
            pt, M = Ps[v]
            back, ok = many(b, [(pt - M[:, 0] * .09, M)], [qs[v]])
            pf, Mf = Pf[u]
            off, ok2 = many(a, [(pf - Mf[:, 0] * .09, Mf)], [qf[u]])
            if not ok[0] or not ok2[0] or apart(qf[u], a, back[0], b) < ROOM:
                no[2] += 1
                continue
            best = dict(cost=float(cost), first=a, second=b, take=F[i], hold=S[j], at=C[c], q_first=qf[u], q_second=qs[v], q_back=back[0], q_off=off[0], pose_first=Pf[u], pose_second=Ps[v])
            break
        why["refused_" + a] = len(R), no, near
    return best, why
