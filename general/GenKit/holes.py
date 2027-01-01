"""Openings in the top of a thing: where something could be put in. From colour and shape only, nothing about which thing it is."""
import cv2
import numpy as np

TABLE = .765


def enclosed(rgb, near=None, least=30):
    """The best of several ways to split the colours, see _enclosed()."""
    R = [r for r in (_enclosed(rgb, near, least, k) for k in (3, 4, 5, 7)) if r]
    return max(R, key=lambda r: r[2])[:2] if R else []


def variants(rgb, near=None, least=30):
    return [r[0] for r in (_enclosed(rgb, near, least, k) for k in (3, 4, 5, 7)) if r]


def best_plate(cam, V, B, heights=np.arange(0, .13, .002)):
    """plate() for several ways to outline the openings in the close-up: the one that agrees best and gives the roundest."""
    R = [r for r in (plate((cam, o), B, heights) for o in V) if r]
    return min(R, key=lambda r: r[2] + .25 * float(np.median([p[2] - p[1] for p in r[1]])) - 2e-5 * len(r[1])) if R else None


def _enclosed(rgb, near, least, k):
    """Closed patches of another colour inside a patch of one colour: [(mask, centre u v, area, roundness)], for the colour that has most of them."""
    lab = cv2.cvtColor(cv2.GaussianBlur(rgb, (0, 0), .8), cv2.COLOR_RGB2LAB).astype(np.float32) * [.5, 1, 1]
    lab = lab.astype(np.float32)
    H, W = lab.shape[:2]
    sel = np.ones((H, W), bool) if near is None else near
    X = lab[sel]
    if len(X) < 200:
        return []
    cv2.setRNGSeed(0)
    _, L, C = cv2.kmeans(X[::max(1, len(X) // 6000)], k, None, (3, 30, .5), 3, cv2.KMEANS_PP_CENTERS)
    lb = np.linalg.norm(lab[:, :, None] - C[None, None], axis=3).argmin(2)
    best = []
    for c in range(k):
        top = ((lb == c) & sel).astype(np.uint8)
        n, cc, st, _ = cv2.connectedComponentsWithStats(top, connectivity=8)
        for i in range(1, n):
            if st[i, 4] < 8 * least:
                continue
            m = cc == i
            full = np.zeros((H, W), np.uint8)
            cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(full, cs, -1, 1, -1)
            q, hc, hs, ctr = cv2.connectedComponentsWithStats(((full > 0) & ~m).astype(np.uint8), connectivity=4)
            out = []
            for j in range(1, q):
                if hs[j, 4] < least:
                    continue
                h = hc == j
                ct = max(cv2.findContours(h.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)
                if len(ct) < 6:
                    continue
                (u, v), (a, b), ang = cv2.fitEllipse(ct)
                out.append(dict(uv=(u, v), axes=(a, b), ang=ang, area=int(hs[j, 4]), full=hs[j, 4] / (np.pi * a * b / 4 + 1e-6), contour=ct[:, 0]))
            edge = max(1., np.sqrt(least / 12))                             # small ones look fuller than they are, by their border
            good = sum(abs(o["area"] / (np.pi / 4 * (o["axes"][0] + edge) * (o["axes"][1] + edge)) - .95) < .15 for o in out) + 1e-6 * sum(o["area"] for o in out)
            if out and (not best or good > best[0]):
                best = good, out, full > 0
    return best and (best[1], best[2], best[0])


def on_plane(cam, o, z):
    """(centre, radius along, radius across) of an outline taken to lie at height z over the table."""
    P = cam.unproject(o["contour"].astype(float), TABLE + z)[:, :2]
    (x, y), (a, b), _ = cv2.fitEllipse(np.float32(P * 1000))
    return np.array([x, y]) / 1000, min(a, b) / 2000, max(a, b) / 2000


def plate(A, B, heights=np.arange(0, .13, .002)):
    """The height at which the openings seen by two cameras fall together. A, B: (cam, openings). Returns (height, [(centre, radius)], misfit)."""
    best = None
    for z in heights:
        a, b = ([on_plane(c, o, z) for o in O if .75 < o["full"] < 1.45] for c, O in (A, B))
        if not a or not b:
            return None
        D = np.array([[np.linalg.norm(p[0] - q[0]) + .5 * abs(p[2] - q[2]) for q in b] for p in a])
        n = min(len(a), len(b))
        e = np.sort(np.minimum(D.min(1), .01))[:max(1, int(.8 * n))].mean()
        if best is None or e < best[2]:
            best = z, a, e, len(a), len(b)
    return best


def slit(cam, o, z):
    """(middle, direction from its wide to its narrow end, length, width) of a long opening at height z."""
    P = cam.unproject(o["contour"].astype(float), TABLE + z)[:, :2]
    m, (a, b), ang = cv2.minAreaRect(np.float32(P * 1000))
    m, t = np.array(m) / 1000, np.deg2rad(ang + (0 if a >= b else 90))
    d = np.array([np.cos(t), np.sin(t)])
    L, W = max(a, b) / 1000, min(a, b) / 1000
    u, v = (P - m) @ d, (P - m) @ np.array([-d[1], d[0]])
    wide = [np.ptp(v[k]) if k.sum() > 2 else 0. for k in (u < -.12 * L, u > .12 * L)]
    return m, d if wide[0] >= wide[1] else -d, L, W
