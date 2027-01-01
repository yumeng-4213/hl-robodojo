"""Where a hand can close on something of which only a height map is known (cells of CELL metres; NaN: nothing there)."""
import cv2
import numpy as np

WIDEST, PAD, HALF = .083, .013, .0125          # what fits between the fingers, how thick a finger is, half its breadth
PALM = .072                                    # from the fingertips to where the hand gets wide


def grips(h, cell, low=.007, turns=12, most=60, room=.008):
    """h: height map of one thing (rows y, columns x), NaN where it is not. others: heights of what stands near it, same size.

    Returns a list of dicts, best first: cost, at (x, y from the corner of the map), z (fingertips above the ground), angle of the opening
    direction, half the width of the thing there, half the opening to come down with."""
    top = np.nan_to_num(h, nan=0.).astype(np.float32)
    ny, nx = top.shape
    y, x = np.nonzero(top > .004)
    if len(y) < 12:
        return []
    w = top[y, x]
    com = np.array([(x * w).sum(), (y * w).sum()]) / w.sum()                 # the middle of what is there
    high = float(np.percentile(w, 98))
    n = int(np.ceil(np.hypot(nx, ny))) + 40
    c = n / 2
    pad, half = int(round(PAD / cell)), max(int(round(HALF / cell)), 2)
    out = []
    Z = sorted({round(float(z), 4) for z in np.r_[low, np.arange(low + .008, max(high - .010, low + .001), .010)]})
    for a in np.arange(turns) * np.pi / turns:
        # turned so that the opening direction lies along the columns
        M = np.array([[np.cos(a), np.sin(a), c - com[0] * np.cos(a) - com[1] * np.sin(a)], [-np.sin(a), np.cos(a), c + com[0] * np.sin(a) - com[1] * np.cos(a)]])
        t = cv2.warpAffine(top, M, (n, n), flags=cv2.INTER_NEAREST)
        rows = np.flatnonzero((t > .004).any(1))
        whole = np.percentile((t > .004).sum(1)[rows], 60) * cell                  # how wide it mostly is in this direction
        for v0 in range(max(rows[0], half), min(rows[-1], n - half - 1) + 1, 3):
            strip = t[v0 - half:v0 + half + 1]
            tall = strip.max(0)
            for z in Z:
                full = tall > z - .004
                e = np.flatnonzero(np.diff(np.r_[0, full.astype(np.int8), 0]))
                runs = e.reshape(-1, 2)
                for i in range(len(runs)):
                    for j in range(i, len(runs)):
                        u0, u1 = runs[i][0], runs[j][1]
                        if (u1 - u0) * cell > WIDEST:
                            break
                        gap = lambda side: (u0 - (runs[i - 1][1] if i else -99)) if side == 0 else ((runs[j + 1][0] if j + 1 < len(runs) else n + 99) - u1)
                        if min(gap(0), gap(1)) < pad + 2:
                            continue
                        inner = strip[:, u0:u1]
                        on = inner > z + .003
                        some = on.any(1)
                        if some.mean() < .55:
                            continue
                        l, r = on.argmax(1)[some], inner.shape[1] - on[:, ::-1].argmax(1)[some]
                        k = np.flatnonzero(some)
                        sl, sr = (np.polyfit(k, l, 1)[0], np.polyfit(k, r, 1)[0]) if len(k) > 3 else (.5, -.5)
                        slope, wedge = abs(sl) + abs(sr), abs(sl - sr)          # sides that run together squeeze the thing out of the hand
                        rough = (np.ptp(np.percentile(l, (10, 90))) + np.ptp(np.percentile(r, (10, 90)))) * cell
                        edge = [np.median(inner[some][np.arange(some.sum()), np.clip(l + 1, 0, inner.shape[1] - 1)]), np.median(inner[some][np.arange(some.sum()), np.clip(r - 2, 0, inner.shape[1] - 1)])]
                        deep = min(edge) - z                                   # how much of the finger stands beside it
                        wide = (u1 - u0) * cell
                        off = np.array([(u0 + u1) / 2 - c, v0 - c]) * cell     # from the middle of the thing
                        crown = float(strip[:, u0:u1].max())
                        cost = 7. * np.hypot(*off) + 30 * max(0., np.hypot(*off) - .015) + 25 * max(0., .020 - deep) + 35 * max(0., rough - .003) + .5 * max(0., slope - .15) + 3. * max(0., wedge - .6) + 30 * max(0., crown - z - PALM) \
                            + 20 * max(0., z - max(.35 * high, low)) + 4 * abs(z + .012 - .5 * high) * (high > .05) + 4 * max(0., wide - .062) + .25 * (1 - some.mean()) + 60 * max(0., .018 - wide) + 1.5 * max(0., .5 - wide / whole)
                        q = com + [np.cos(a) * off[0] / cell - np.sin(a) * off[1] / cell, np.sin(a) * off[0] / cell + np.cos(a) * off[1] / cell]
                        free = min(gap(0), gap(1)) * cell - PAD
                        out.append(dict(cost=float(cost), at=(q + .5) * cell, z=z, angle=float(a), half=wide / 2, open=min(.044, wide / 2 + min(room, max(.003, free / 2))), deep=float(deep), crown=crown))
    out.sort(key=lambda g: g["cost"])
    keep = []
    for g in out:
        if all(np.hypot(*(g["at"] - o["at"])) > .006 or abs(g["z"] - o["z"]) > .012 or abs((g["angle"] - o["angle"] + np.pi / 2) % np.pi - np.pi / 2) > .2 for o in keep):
            keep.append(g)
            if len(keep) >= most:
                break
    return keep
