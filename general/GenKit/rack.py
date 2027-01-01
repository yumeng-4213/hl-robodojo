"""A post with arms: a mug tree, a coat stand. Read in space from one picture: the post stands upright on its foot, and its arms are alike, so slope and length are common to them."""
import itertools

import cv2
import numpy as np
from scipy.optimize import least_squares

from . import kin

TABLE = .765


def spread(rgb, m):
    """The outline m followed upwards beyond the table, as long as the colour stays the same."""
    lab = cv2.cvtColor(cv2.GaussianBlur(rgb, (3, 3), 0), cv2.COLOR_RGB2LAB).astype(np.float32)
    core = cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    c = lab[core if core.sum() > 200 else m]
    k = min(5, len(c) // 50 + 1)
    cv2.setRNGSeed(1)
    _, g, C = cv2.kmeans(c[:: max(1, len(c) // 4000)], k, None, (3, 20, .5), 2, cv2.KMEANS_PP_CENTERS)
    C = C[np.bincount(g.ravel(), minlength=k) > .08 * len(g)]
    d = np.min([np.linalg.norm((lab - q) * [.45, 1.3, 1.3], axis=2) for q in C], 0)
    y0 = np.nonzero(m)[0].min()
    n, l = cv2.connectedComponents(((d < 14) | m).astype(np.uint8))
    out = np.isin(l, np.unique(l[m])) & (l > 0)
    out[y0 + 12:] &= m[y0 + 12:]                       # only further up: below, the outline is known
    x = np.nonzero(m.any(0))[0]
    out[:, :max(0, x[0] - 60)] = False
    out[:, x[-1] + 60:] = False
    return out


def read(rgb, mask, see):
    """dict(xy=foot, arms=[(root, tip)] in space, ...) or None."""
    m = spread(rgb, mask)
    D = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    y, x = np.nonzero(D > .97 * D.max())
    c0 = np.array([x.mean(), y.mean()])
    YY, XX = np.indices(mask.shape)
    near = np.hypot(XX - c0[0], YY - c0[1]) < 1.6 * D.max()
    foot = cv2.morphologyEx((mask & near).astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(1.1 * D.max()) | 1,) * 2)) > 0
    fy, fx = np.nonzero(foot)
    P = kin.unproject(np.c_[fx, fy].astype(float), TABLE + .01)[:, :2]
    (cx, cy), r = cv2.minEnclosingCircle(np.float32(P * 1000))
    base = np.array([cx, cy]) / 1000
    Z = np.arange(.02, .50, .002)
    axis = kin.project(np.c_[np.tile(base, (len(Z), 1)), TABLE + Z])
    H, W = m.shape
    ok = np.isfinite(axis).all(1) & (axis[:, 0] > 2) & (axis[:, 0] < W - 3) & (axis[:, 1] > 2) & (axis[:, 1] < H - 3)
    Z, axis = Z[ok], axis[ok]
    # breadth of the post: across the axis, the usual run of outline
    t = np.gradient(axis, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    q = np.c_[-t[:, 1], t[:, 0]]
    s = np.arange(-60, 61)
    G = axis[:, None] + s[None, :, None] * q[:, None]
    gx, gy = np.round(G[..., 0]).astype(int).clip(0, W - 1), np.round(G[..., 1]).astype(int).clip(0, H - 1)
    F = m[gy, gx]
    lo, hi = np.zeros(len(Z)), np.zeros(len(Z))
    for i in range(len(Z)):
        a = np.nonzero(F[i, 50:71])[0]
        if len(a) == 0:
            continue
        c = 50 + a[np.argmin(abs(a - 10))]
        l_ = c
        while l_ > 0 and F[i, l_ - 1]:
            l_ -= 1
        h_ = c
        while h_ < 120 and F[i, h_ + 1]:
            h_ += 1
        lo[i], hi[i] = s[l_], s[h_]
    up = Z > .06
    wide = float(np.median((hi - lo)[up & (hi > lo)])) if (up & (hi > lo)).any() else 0
    mid = float(np.median(((hi + lo) / 2)[up & (hi > lo)])) if wide else 0
    line = np.zeros(m.shape, np.uint8)
    A = np.round(axis + mid * q).astype(np.int32)
    cv2.polylines(line, [A.reshape(-1, 1, 2)], False, 1, int(round(wide)) + 5)
    left = (m & ~foot & (line == 0)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(left)
    arms = []
    for i in range(1, n):
        if st[i, 4] < 40:
            continue
        yy, xx = np.nonzero(lab == i)
        U = np.c_[xx, yy].astype(float)
        c = U.mean(0)
        w, v = np.linalg.eigh(np.cov((U - c).T))
        if w[1] < 9 * w[0]:
            continue
        u = v[:, 1]
        e = (U - c) @ u
        a, b = c + u * e.min(), c + u * e.max()
        da, db = np.linalg.norm(axis - a, axis=1).min(), np.linalg.norm(axis - b, axis=1).min()
        root, tip = (a, b) if da < db else (b, a)
        if min(da, db) > wide + 12:
            continue
        # where its line meets the axis
        dr = (root - tip) / np.linalg.norm(root - tip)
        off = (axis - tip) @ np.array([-dr[1], dr[0]])
        k = int(np.argmin(np.abs(off) + 1e3 * (((axis - tip) @ dr) < 0)))
        arms.append((float(Z[k]), tip, U))
    return dict(xy=base, foot=r / 1000, arms=arms, mask=m, wide=wide, axis=axis, Z=Z)


def solve(R, tier=.03, usual=25.):
    """[(root height, azimuth, slope, length)]: slope and length shared by all arms, the arms of one tier spread evenly. From one side two answers fit a picture nearly as well; things are hung on arms that point upwards, so that one is taken."""
    A, T = sorted(R["arms"], key=lambda a: a[0]), []
    while A:
        T.append([a for a in A if abs(a[0] - A[0][0]) < tier])
        A = [a for a in A if not any(a is b for b in T[-1])]
    best = None
    az = np.linspace(-np.pi, np.pi, 181)[:-1]
    for L in np.arange(.05, .161, .005):
        for el in np.deg2rad(np.arange(0, 61, 5)):
            X = np.c_[R["xy"][0] + L * np.cos(el) * np.cos(az), R["xy"][1] + L * np.cos(el) * np.sin(az)]
            total, found = .06 * abs(np.rad2deg(el) - usual) * len(T), []
            for t in T:
                D = [np.linalg.norm(kin.project(np.c_[X, np.full(len(X), TABLE + z + L * np.sin(el))]) - tip, axis=1) for z, tip, _ in t]
                if len(t) == 1:
                    k = int(np.argmin(D[0]))
                    total += min(D[0][k], 12)
                    found.append((t[0][0], az[k], D[0][k]))
                    continue
                top = None
                for n in range(len(t), 7):                          # so many arms in this tier, not all of them seen
                    f = (az[:, None] - az[None]) * n / (2 * np.pi)
                    ks = [np.argsort(d)[:12] for d in D]
                    for c in itertools.product(*ks):
                        off = max(abs(f[c[0], q] - round(f[c[0], q])) for q in c[1:])
                        if len({round(f[c[0], q]) % n for q in c}) < len(c):
                            continue
                        e = float(np.mean([min(D[i][q], 12) for i, q in enumerate(c)])) + 6 * off + .5 * (n - len(t))
                        if top is None or e < top[0]:
                            top = e, c
                    if len(t) > 2:
                        break
                if top is None:
                    total += 12
                    continue
                total += top[0]
                found += [(t[i][0], az[q], D[i][q]) for i, q in enumerate(top[1])]
            if best is None or total < best[0]:
                best = total, L, el, found
    if best is None:
        return None
    return dict(cost=float(best[0]), long=float(best[1]), slope=float(best[2]), arms=[(float(z), float(a), float(d)) for z, a, d in best[3]])


def even(R, S):
    """even_ with all arms; if they do not make a regular post, with one of them left out (something else that is long and thin)."""
    E = even_(R, R["arms"])
    if len(R["arms"]) > 3 and (E is None or E["cost"] > 8):
        F = min((e for e in (even_(R, [a for j, a in enumerate(R["arms"]) if j != i]) for i in range(len(R["arms"]))) if e is not None), key=lambda e: e["score"], default=None)
        if E is None or F is not None and F["cost"] < .25 * E["cost"]:          # the end of one arm was seen in the wrong place
            E = F
    return E


def even_(R, arms, tier=.03, usual=25., near=.004, cap=14.):
    """The same arms read as a regular post: n arms to a tier evenly round it, the tiers in line with each other or turned by half a step, one slope and length.
    Seen from one side an arm that rises more and comes nearer looks the same; what is regular in space tells the two apart. None if no regular post fits the picture."""
    A, T = sorted(arms, key=lambda a: a[0]), []
    while A:
        T.append([a for a in A if abs(a[0] - A[0][0]) < tier])
        A = [a for a in A if not any(a is b for b in T[-1])]
    if sum(len(t) for t in T) < 2:
        return None
    H = [float(np.mean([a[0] for a in t])) for t in T]
    az, found = np.deg2rad(np.arange(360)), []
    for L in np.arange(.06, .151, .01):
        for el in np.arange(0, 56, 5.):
            e = np.deg2rad(el)
            X = np.c_[R["xy"][0] + L * np.cos(e) * np.cos(az), R["xy"][1] + L * np.cos(e) * np.sin(az)]
            D = [[np.minimum(np.linalg.norm(kin.project(np.c_[X, np.full(360, TABLE + z + L * np.sin(e))]) - tip, axis=1), cap) for z, tip, _ in t] for t in T]
            for n in range(max(2, max(map(len, T))), 7):
                s = 360 // n
                for f in range(0, s, 4):
                    tot, pick = 2. * (n - 2) + 8. * (n % 2) + .04 * abs(el - usual), []
                    for d in D:
                        opts = []
                        for h in (0, s // 2):
                            k = (f + h + s * np.arange(n)) % 360
                            c = np.array([q[k] for q in d])
                            j = c.argmin(1)
                            opts.append((c.min(1).sum() + 20 * (len(set(j.tolist())) < len(j)), h, j))
                        o = min(opts, key=lambda o: o[0])
                        tot += o[0]
                        pick.append(o[1:])
                    found.append((tot, L, e, f, n, s, pick))
    found.sort(key=lambda q: q[0])
    best = None
    seen = []
    for tot, L, e, f, n, s, pick in found[:400]:
        key = (n, tuple((h, tuple(j.tolist())) for h, j in pick))
        if any(k == key and abs(f - g) < 25 and abs(e - q) < .2 for k, g, q in seen):
            continue
        seen.append((key, f, e))
        if len(seen) > 12:
            break
        W = [(z, tip, np.deg2rad(h + s * j_)) for t, (h, j) in zip(T, pick) for (z, tip, _), j_ in zip(t, j)]
        K = np.repeat(np.arange(len(T)), [len(t) for t in T])                 # the arms of a tier leave the post at one height; each by itself is read a few millimetres off
        Z, P, O = np.array(H)[K], np.array([w[1] for w in W]), np.array([w[2] for w in W])

        def res(p):
            a = p[2] + O
            Q = np.c_[R["xy"][0] + p[0] / 100 + p[3] * np.cos(p[4]) * np.cos(a), R["xy"][1] + p[1] / 100 + p[3] * np.cos(p[4]) * np.sin(a), TABLE + Z + p[5:][K] / 100 + p[3] * np.sin(p[4])]
            return np.r_[(kin.project(Q) - P).ravel(), p[0] / (100 * near) * 1.5, p[1] / (100 * near) * 1.5, (np.rad2deg(p[4]) - usual) / 15, p[5:] / (100 * near) * 1.5]
        q = least_squares(res, [0, 0, np.deg2rad(f), L, e, *[0.] * len(T)], loss="soft_l1", f_scale=3., bounds=([-1.5, -1.5, -10, .04, -.2, *[-1.5] * len(T)], [1.5, 1.5, 10, .18, 1.2, *[1.5] * len(T)]))
        px = np.linalg.norm(res(q.x)[:2 * len(W)].reshape(-1, 2), axis=1)
        c = float(q.cost * 2 + 3. * (n - 2) + 12. * (n % 2))                  # arms mostly stand opposite each other: another number only if that does not fit
        c += 4. * lacking(R, q.x, [(z + d / 100, q.x[2], h) for z, d, (h, _) in zip(H, q.x[5:], pick)], n)
        if best is None or c < best[0]:
            best = c, q.x, n, px, [(z + d / 100, *w[1:]) for z, d, w in zip(Z, q.x[5:][K], W)], [h for h, _ in pick], s
    c, p, n, px, W, hs, s = best
    if px.max() > 9 or px.mean() > 5:
        return None
    turn = lambda a: float((a + np.pi) % (2 * np.pi) - np.pi)
    return dict(score=c, cost=float(px.sum()), long=float(p[3]), slope=float(p[4]), xy=R["xy"] + p[:2] / 100, n=n, arms=[(float(z), turn(p[2] + o), float(d)) for (z, _, o), d in zip(W, px)])


def lacking(R, p, tiers, n):
    """How many arms such a post should show that are nowhere in the picture."""
    m = cv2.dilate(R["mask"].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    H, W = m.shape
    count = 0
    for z, f, h in tiers:
        for i in range(n):
            a = f + np.deg2rad(h) + 2 * np.pi * i / n
            s = np.linspace(.4, .95, 20) * p[3]
            P = np.c_[R["xy"][0] + p[0] / 100 + s * np.cos(p[4]) * np.cos(a), R["xy"][1] + p[1] / 100 + s * np.cos(p[4]) * np.sin(a), TABLE + z + s * np.sin(p[4])]
            u = np.round(kin.project(P)).astype(int)
            ok = (u >= 0).all(1) & (u[:, 0] < W) & (u[:, 1] < H)
            count += ok.sum() > 10 and m[u[ok, 1], u[ok, 0]].mean() < .5
    return count


def more(R, S):
    """[(root height, azimuth)] of the arms that were read, and of others like them that the picture agrees with: at the same heights, opposite or in the same directions as in other tiers."""
    out = [(z, a) for z, a, d in S["arms"] if d < 6]
    if not out:
        return []
    tiers = []
    for z, _ in sorted(out):
        if not tiers or z - tiers[-1] > .03:
            tiers.append(z)
    turn = lambda a, b: abs((a - b + np.pi) % (2 * np.pi) - np.pi)
    H, W = R["mask"].shape
    for z in tiers:
        for a in [a + k * np.pi for _, a in list(out) for k in (1, 0)]:
            if any(abs(z - y) < .03 and turn(a, b) < .9 for y, b in out):
                continue
            s = np.linspace(.35, .92, 24) * S["long"]
            P = np.c_[R["xy"][0] + s * np.cos(S["slope"]) * np.cos(a), R["xy"][1] + s * np.cos(S["slope"]) * np.sin(a), TABLE + z + s * np.sin(S["slope"])]
            u = np.round(kin.project(P)).astype(int)
            if (u < 1).any() or (u[:, 0] >= W - 1).any() or (u[:, 1] >= H - 1).any():
                continue
            m = cv2.dilate(R["mask"].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            if m[u[:, 1], u[:, 0]].mean() > .93:
                out.append((z, float((a + np.pi) % (2 * np.pi) - np.pi)))
    return out
