"""Narrow openings in the top of a thing, seen as dark marks; how high the top is shows from two cameras at once. From pictures only, nothing about which thing it is."""
import cv2
import numpy as np

TABLE = .765


def bright(rgb):
    return cv2.GaussianBlur(rgb.max(2).astype(np.float32), (0, 0), .8)


def marks(rgb, inside, least=12, size=31, dark=.66):
    """Dark patches within a face: list of masks, the largest first. inside: where the face is."""
    t = bright(rgb)
    w = cv2.erode(inside.astype(np.uint8), np.ones((3, 3))) > 0
    paint = np.where(inside, t, np.median(t[inside]) if inside.any() else 0).astype(np.uint8)
    ground = cv2.medianBlur(paint, size).astype(np.float32)
    m = w & (t < dark * ground)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    return [lab == i for i in sorted(range(1, n), key=lambda i: -st[i, 4]) if st[i, 4] >= least]


def sample(img, cam, P):
    uv = cam.project(P).astype(np.float32)
    return cv2.remap(img, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def height(A, B, region, heights, cell=.001, blur=1.6, pad=.010):
    """The height at which two pictures of the same marks fall together. A, B: (rgb, cam), region: mask in A around the marks. Returns (height, how well)."""
    a, b = (np.log(bright(r) + 8.) for r, _ in (A, B))
    y, x = np.nonzero(region)
    out = []
    for z in heights:
        P = A[1].unproject(np.c_[x, y].astype(float), TABLE + z)[:, :2]
        lo, hi = np.percentile(P, 1, 0) - pad, np.percentile(P, 99, 0) + pad
        X, Y = np.meshgrid(np.arange(lo[0], hi[0], cell), np.arange(lo[1], hi[1], cell))
        G = np.stack([X, Y, np.full_like(X, TABLE + z)], -1)
        p, q = sample(a, A[1], G), sample(b, B[1], G)
        p = cv2.GaussianBlur(p, (0, 0), blur)                                # the near picture is much sharper
        q = cv2.GaussianBlur(q, (0, 0), .5)
        p, q = (v - cv2.GaussianBlur(v, (0, 0), 7) for v in (p, q))
        k = 4
        p, q = p[k:-k, k:-k].ravel(), q[k:-k, k:-k].ravel()
        out.append(float((p - p.mean()) @ (q - q.mean()) / (np.linalg.norm(p - p.mean()) * np.linalg.norm(q - q.mean()) + 1e-6)))
    out = np.array(out)
    i = int(out.argmax())
    z = float(heights[i])
    if 0 < i < len(out) - 1:
        l, m, r = out[i - 1:i + 2]
        z += .5 * (l - r) / (l - 2 * m + r - 1e-9) * float(heights[1] - heights[0])
    return z, float(out[i]), out


def slit(m, cam, z):
    """One dark patch as an opening at height z: middle, direction (from its wide to its narrow end), length, width, how far the wide end is from the middle."""
    y, x = np.nonzero(m)
    c = max(cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0].astype(float)
    P, Q = (cam.unproject(v, TABLE + z)[:, :2] for v in (np.c_[x, y].astype(float), c))
    (cx, cy), (a, b), ang = cv2.minAreaRect(np.float32(Q * 1000))
    t = np.deg2rad(ang + (0 if a >= b else 90))
    d, mid = np.array([np.cos(t), np.sin(t)]), np.array([cx, cy]) / 1000
    if max(a, b) > 1.5 * min(a, b):                                             # its long axis shows best in all its pixels
        w, V = np.linalg.eigh(np.cov((P - P.mean(0)).T))
        d = V[:, 1] * (1 if V[:, 1] @ d > 0 else -1)
        n = np.array([-d[1], d[0]])
        u, v = (Q - P.mean(0)) @ d, (Q - P.mean(0)) @ n
        mid = P.mean(0) + d * (u.min() + u.max()) / 2 + n * (v.min() + v.max()) / 2
        a, b = np.ptp(u) * 1000, np.ptp(v) * 1000
    L, W = max(a, b) / 1000, min(a, b) / 1000
    u, v = (P - mid) @ d, (P - mid) @ np.array([-d[1], d[0]])
    w = [np.ptp(v[k]) if k.sum() > 4 else 0. for k in (u < -.12 * L, u > .12 * L)]
    if w[1] > w[0]:
        d, w = -d, w[::-1]
    return dict(mid=mid, dir=d, long=float(L), wide=float(W), round=mid - d * (L / 2 - w[0] / 2), odd=float(w[0] / max(w[1], 1e-4)), area=len(x))


def pairs(S, lo=.008, hi=.020):
    """Two like slits side by side: (middle, direction from one to the other, distance)."""
    out = []
    for i in range(len(S)):
        for j in range(i + 1, len(S)):
            a, b = S[i], S[j]
            d = b["mid"] - a["mid"]
            r = np.linalg.norm(d)
            if lo < r < hi and abs(a["dir"] @ b["dir"]) > .97 and abs(d @ a["dir"]) < .22 * r and .6 < a["long"] / b["long"] < 1.6:
                out.append(((a["mid"] + b["mid"]) / 2, d / r, float(r)))
    return out


def gashes(rgb, see, size=31, least=14, most=600, dark=.5, black=75, slim=1.6, rim=2):
    """Small dark long patches with a lighter rim all round: what an opening looks like from above. [dict(mask, uv, slim, deep)], the clearest first."""
    t = bright(rgb)
    ground = cv2.medianBlur(t.astype(np.uint8), size).astype(np.float32)
    m = see & (t < dark * ground) & (t < black)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    out = []
    H, W = m.shape
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if not least <= area <= most or min(x, y) < 6 or x + w > W - 6 or y + h > H - 6:
            continue
        s = slice(y - 6, y + h + 6), slice(x - 6, x + w + 6)
        k = (lab[s] == i).astype(np.uint8)
        c = max(cv2.findContours(k, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)
        (_, (a, b), _) = cv2.minAreaRect(c)
        a, b = max(a, b) + 1, min(a, b) + 1
        ring = (cv2.dilate(k, np.ones((2 * rim + 5, 2 * rim + 5))) > 0) & ~(cv2.dilate(k, np.ones((2 * rim + 1, 2 * rim + 1))) > 0)
        if a < slim * b or area < .5 * a * b or not see[s][ring].all():
            continue
        deep = float(np.percentile(t[s][ring], 12) / max(np.median(t[s][k > 0]), 6))
        if deep < 1.35:
            continue
        yy, xx = np.nonzero(k)
        out.append(dict(mask=lab == i, uv=np.array([xx.mean() + x - 6, yy.mean() + y - 6]), slim=float(a / b), deep=deep, area=int(area)))
    return sorted(out, key=lambda o: -min(o["deep"], 4) * np.sqrt(o["area"]))


def crossing(A, a, B, b):
    """Where the lines of sight of pixel a in camera A and pixel b in camera B meet: (point, how far they miss each other)."""
    r = []
    for cam, uv in ((A, a), (B, b)):
        p = np.asarray(cam.unproject(np.asarray(uv, float)[None], TABLE))[0]
        d = p - cam.pos
        r.append((np.asarray(cam.pos, float), d / np.linalg.norm(d)))
    (o1, d1), (o2, d2) = r
    n = np.array([[d1 @ d1, -d1 @ d2], [d1 @ d2, -d2 @ d2]])
    s, t = np.linalg.solve(n, [(o2 - o1) @ d1, (o2 - o1) @ d2])
    p, q = o1 + s * d1, o2 + t * d2
    return (p + q) / 2, float(np.linalg.norm(p - q))


def openings(rgb, see):
    """The same in the head picture, where they are only a few pixels wide: looked for at several brightnesses."""
    out = []
    for dark, black, rim in ((.5, 75, 2), (.6, 100, 1), (.72, 125, 1)):
        for o in gashes(rgb, see, dark=dark, black=black, rim=rim, slim=1.6 if dark < .7 else 2.5):
            if o["deep"] > 1.7:
                i = next((i for i, k in enumerate(out) if np.hypot(*(k["uv"] - o["uv"])) < 6), None)
                if i is None:
                    out.append(o)
                elif o["area"] < 1.8 * out[i]["area"] and o["deep"] > .7 * out[i]["deep"]:           # more of the same one
                    out[i] = o
    for o in list(out):                                        # one broken in two
        for k in out:
            if k is not o and any(o is x for x in out) and np.hypot(*(k["uv"] - o["uv"])) < 16 and min(k["slim"], o["slim"]) > 2.5:
                w = k["area"] + o["area"]
                k.update(uv=(k["uv"] * k["area"] + o["uv"] * o["area"]) / w, mask=k["mask"] | o["mask"], area=w)
                out = [x for x in out if x is not o]
                break
    return sorted(out, key=lambda o: -min(o["deep"], 4) * np.sqrt(o["area"]))


def grown(o, rgb, see, size=101, dark=.68):
    """The whole opening around its darkest part: some of its walls catch light."""
    t = bright(rgb)
    ground = cv2.medianBlur(t.astype(np.uint8), size).astype(np.float32)
    n, lab, st, _ = cv2.connectedComponentsWithStats((see & (t < dark * ground)).astype(np.uint8), connectivity=8)
    k = np.bincount(lab[o["mask"]]).argmax()
    m = lab == k
    return m if k and m.sum() < 2.5 * o["mask"].sum() else o["mask"]


def crisp(rgb, rough, see, grow=9):
    """A sharper outline of what a rough mask covers, from the colours inside and around it."""
    y, x = np.nonzero(rough)
    g = 40
    s = slice(max(y.min() - g, 0), y.max() + g), slice(max(x.min() - g, 0), x.max() + g)
    r = rough[s].astype(np.uint8)
    k = np.full(r.shape, cv2.GC_BGD, np.uint8)
    k[cv2.dilate(r, np.ones((2 * grow + 1, 2 * grow + 1))) > 0] = cv2.GC_PR_BGD
    k[r > 0] = cv2.GC_PR_FGD
    k[~see[s]] = cv2.GC_BGD
    img = cv2.resize(np.ascontiguousarray(rgb[s]), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    k = cv2.resize(k, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    try:
        cv2.grabCut(img, k, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return rough
    q = ((k == cv2.GC_FGD) | (k == cv2.GC_PR_FGD)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(q, connectivity=8)
    if n < 2:
        return rough
    q = (lab == 1 + st[1:, 4].argmax()).astype(np.uint8)
    q = cv2.resize(q, (r.shape[1], r.shape[0]), interpolation=cv2.INTER_AREA) > 0
    out = np.zeros_like(rough)
    out[s] = q
    return out if .3 < out.sum() / rough.sum() < 1.5 else rough


def slits(rgb, see, least=16, most=1500, slim=1.7):
    """Thin dark lines in a light face, also faint ones."""
    t = bright(rgb).astype(np.float32)
    top = cv2.morphologyEx(t, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
    m = see & (top > 110) & (t < .80 * top)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if not least <= area <= most or min(x, y) < 6 or x + w > m.shape[1] - 6 or y + h > m.shape[0] - 6:
            continue
        k = (lab[y - 4:y + h + 4, x - 4:x + w + 4] == i).astype(np.uint8)
        c = max(cv2.findContours(k, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)
        (_, (a, b), _) = cv2.minAreaRect(c)
        a, b = max(a, b) + 1, min(a, b) + 1
        ring = (cv2.dilate(k, np.ones((7, 7))) > 0) & ~(cv2.dilate(k, np.ones((3, 3))) > 0)
        f = t[y - 4:y + h + 4, x - 4:x + w + 4]
        if a < slim * b or area < .5 * a * b or np.percentile(f[ring], 15) < 1.15 * f[k > 0].mean():
            continue
        yy, xx = np.nonzero(k)
        out.append(dict(mask=lab == i, uv=np.array([xx.mean() + x - 4, yy.mean() + y - 4]), slim=float(a / b), area=int(area)))
    return out


def stands_out(rgb, zone, rough=None):
    """What differs in colour from the table around it, within a zone: sharp to the pixel. rough: about where."""
    y, x = np.nonzero(zone)
    s = slice(max(y.min() - 12, 0), y.max() + 12), slice(max(x.min() - 12, 0), x.max() + 12)
    lab = cv2.cvtColor(cv2.GaussianBlur(rgb[s], (3, 3), 0), cv2.COLOR_RGB2LAB).astype(np.float32)
    z = zone[s]
    rim = z & ~(cv2.erode(z.astype(np.uint8), np.ones((13, 13))) > 0)
    out = np.zeros(zone.shape, bool)
    if rim.sum() < 50:
        return rough
    c, S = lab[rim].mean(0), np.cov(lab[rim].T) + np.eye(3) * 4
    d = np.sqrt(np.maximum(np.einsum("...i,ij,...j", lab - c, np.linalg.inv(S), lab - c), 0))
    v = np.clip(d[z] * 8, 0, 255).astype(np.uint8)
    cut = max(cv2.threshold(v.reshape(-1, 1), 0, 255, cv2.THRESH_OTSU)[0] / 8, 3.)
    m = (z & (d > cut)).astype(np.uint8)
    n, l, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n < 2 or st[1:, 4].max() < 150:
        return rough
    out[s] = l == 1 + st[1:, 4].argmax()
    if rough is not None and not .3 < out.sum() / max(rough.sum(), 1) < 1.5:
        return rough
    return out


def golden(rgb, see, least=5):
    """Middle of the largest patch of yellow metal in the head picture."""
    r, g, b = (rgb[..., i].astype(float) for i in range(3))
    m = see & (g > 1.6 * b) & (g > .66 * r) & (r > 70)
    n, lab, st, c = cv2.connectedComponentsWithStats(cv2.dilate(m.astype(np.uint8), np.ones((2, 2))), connectivity=8)
    if n < 2:
        return None
    k = [(m & (lab == i)).sum() for i in range(1, n)]
    i = int(np.argmax(k))
    if k[i] < least:
        return None
    y, x = np.nonzero(m & (lab == i + 1))
    return np.array([x.mean(), y.mean()])
