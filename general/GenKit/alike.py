"""Recognising a thing again: by its colours, its size and its shape. And finding a picture that is put up somewhere, with a thing shown on it."""
import cv2
import numpy as np

AB, L_ = 24, 5                    # cells of the colour histogram: 24 x 24 over the colour plane, 5 shades


def lab(rgb):
    return cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)


def palette(px):
    """Smoothed colour histogram of some Lab pixels. What has a colour tells more than what is white, grey or black."""
    h = np.zeros((L_, AB, AB), np.float32)
    if not len(px):
        return h
    c = np.clip((px[:, 1:] + 96) / 8, 0, AB - 1.001)
    l = np.clip(px[:, 0] / 100 * L_ - .5, 0, L_ - 1.001)
    i, f = c.astype(int), c - c.astype(int)
    k, g = l.astype(int), l - l.astype(int)
    tell = 1 + 2 * np.minimum(np.hypot(px[:, 1], px[:, 2]) / 30, 1)
    for dz in (0, 1):
        for da in (0, 1):
            for db in (0, 1):
                w = (g if dz else 1 - g) * (f[:, 0] if da else 1 - f[:, 0]) * (f[:, 1] if db else 1 - f[:, 1])
                np.add.at(h, (k + dz, i[:, 0] + da, i[:, 1] + db), w * tell)
    h = np.stack([cv2.GaussianBlur(q, (0, 0), .8) for q in h])
    return h / h.sum()


def same_colours(a, b):
    """0..1: how much two histograms have in common; shades may differ a little, for the light is not the same everywhere."""
    exact = np.minimum(a, b).sum()
    hue = np.minimum(a.sum(0), b.sum(0)).sum()
    return float(.4 * exact + .6 * hue)


def shape_of(mask):
    """(long side / short side, how much of its box it fills) of an outline."""
    c, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not c:
        return 1., 1.
    p = np.concatenate(c)
    (_, (a, b), _) = cv2.minAreaRect(p)
    a, b = max(a, b, 1.), max(min(a, b), 1.)
    return a / b, float(mask.sum()) / (a * b)


def sheet(v, q):
    """(score, box, ink mask, colour of the paper) if the four corners q hold a plain sheet with something on it, else None. v: the picture in Lab."""
    m = np.zeros(v.shape[:2], np.uint8)
    cv2.fillPoly(m, [np.int32(q)], 1)
    m = cv2.erode(m, np.ones((5, 5), np.uint8)) > 0
    if m.sum() < 400:
        return None
    px = v[m]
    rim = m & ~(cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    paper = np.median(v[rim], 0)                              # what it is printed on shows all around
    plain = (np.linalg.norm(v[rim] - paper, axis=1) < 9).mean()
    d = np.linalg.norm(px - paper, axis=1)
    tell = float(np.clip(3.5 * np.median(np.linalg.norm(v[rim] - paper, axis=1)), 3., 8.))        # something pale on white paper shows only a little
    ink = (d > tell).mean()
    if plain < .8 or not .02 < ink < .8 or paper[0] < 55:
        return None
    k = m & (np.linalg.norm(v - paper, axis=2) > tell)
    return plain * min(1., ink / .08) * np.sqrt(m.sum()), q, k, paper


def framed_sheet(v, p):
    """The corners of a lighter rectangle that fills much of the sheet p: what looked like a sheet is only its frame. None: there is none."""
    _, q, _, paper = p
    m = np.zeros(v.shape[:2], np.uint8)
    cv2.fillPoly(m, [np.int32(q)], 1)
    light = m & (v[..., 0] > paper[0] + 8) & (np.abs(v[..., 1:]).max(2) < 8)
    n, lab_, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(light.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), connectivity=4)
    if n < 2:
        return None
    i = 1 + int(st[1:, 4].argmax())
    hull = cv2.convexHull(np.concatenate(cv2.findContours((lab_ == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]))
    box = cv2.boxPoints(cv2.minAreaRect(hull))
    a, b = cv2.contourArea(hull), cv2.contourArea(box)
    if a < .9 * b or not .2 < b / max(cv2.contourArea(np.float32(q)), 1.) < .96:
        return None
    return box.astype(float)


def pictures(rgb, ground=None):
    """Flat light sheets with four corners and something shown on them: [(score, box, ink mask, whole picture's rows and columns)]."""
    v = lab(rgb)
    g = np.uint8(np.clip(v[..., 0] * 2.55, 0, 255))
    out = []
    for lo, hi in ((20, 60), (50, 140)):
        e = cv2.dilate(cv2.Canny(g, lo, hi), np.ones((2, 2), np.uint8))
        for c in cv2.findContours(e, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
            a = cv2.contourArea(c)
            if not 600 < a < 40000:
                continue
            q = cv2.approxPolyDP(c, .04 * cv2.arcLength(c, True), True)
            if len(q) != 4 or not cv2.isContourConvex(q):
                continue
            q = q[:, 0].astype(float)
            s = np.roll(q, -1, 0) - q
            n = np.linalg.norm(s, axis=1)
            cos = [abs(s[i] @ s[(i + 1) % 4]) / (n[i] * n[(i + 1) % 4]) for i in range(4)]
            if max(cos) > .3 or min(n) < 18:
                continue
            p = sheet(v, q)
            if p is not None:
                f = framed_sheet(v, p)                         # the thing shown may touch the edge of the sheet, which then has no four corners of its own
                p = f is not None and sheet(v, f) or p
                out.append(p)
    if not out:                                                 # neither has four free corners: a light rectangle will do
        light = cv2.morphologyEx(((v[..., 0] > 70) & (np.abs(v[..., 1:]).max(2) < 8)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        for c in cv2.findContours(light, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            hull, (_, (a, b), _) = cv2.convexHull(c), cv2.minAreaRect(c)
            if 600 < a * b < 40000 and min(a, b) > 18 and cv2.contourArea(hull) > .93 * a * b:
                p = sheet(v, cv2.boxPoints(cv2.minAreaRect(c)).astype(float))
                out += [p] if p is not None else []
    # a sheet in a frame: the frame has four corners too, but the sheet is the lighter one inside
    area = lambda o: cv2.contourArea(np.float32(o[1]))
    inside = lambda o, p: all(cv2.pointPolygonTest(np.float32(p[1]), tuple(map(float, c)), True) > -3 for c in o[1])
    keep = [p for p in out if not any(o is not p and inside(o, p) and .2 * area(p) < area(o) < .96 * area(p) and o[3][0] > p[3][0] + 4 for o in out)]
    return sorted(keep, key=lambda o: -o[0])


def dressed(rgb, mask, bare):
    """Pixels (Lab) of a thing without the shadow around it. bare: the picture without the thing."""
    r = (rgb[mask].astype(np.float32) + 2) / (bare[mask] + 2)
    dim = (r.max(1) - r.min(1) < .16) & (r.mean(1) < 1.05)
    v = lab(rgb)[mask]
    return v[~dim] if (~dim).mean() > .3 else v


def outlines(size):
    """How long it may look for its breadth, from the front, the side or above. size: length, breadth, height."""
    a, b, c = (max(float(q), .004) for q in size)
    return [max(p, q) / min(p, q) for p, q in ((a, b), (a, c), (b, c))]


def upright(mask):
    """An outline turned along its long side and brought to a standard size."""
    y, x = np.nonzero(mask)
    p = np.c_[x, y].astype(np.float32)
    c = p.mean(0)
    v = np.linalg.eigh(np.cov((p - c).T) + 1e-6 * np.eye(2))[1][:, ::-1].T * 50 / np.sqrt(len(p))
    return cv2.warpAffine(mask.astype(np.uint8), np.c_[v, 64 - v @ c], (128, 128), flags=cv2.INTER_NEAREST) > 0


def same_outline(a, b):
    """0..1: how well one outline covers the other, turned and mirrored as it fits best."""
    a, b = upright(a), upright(b)
    return max(float((a & w).sum() / max((a | w).sum(), 1)) for w in (b, b[::-1], b[:, ::-1], b[::-1, ::-1]))


def suits(photo, px, size, outline=None):
    """0..1: could a thing with these pixels (Lab) and this size be the one on the photo? outline: its mask in the picture."""
    d = min(abs(np.log(o / photo["shape"][0])) for o in outlines(size))
    px = px.copy()                                             # the light on the photo is not the light on the thing
    px[:, 0] = np.clip(px[:, 0] * np.clip(photo["light"] / max(float(np.percentile(px[:, 0], 90)), 20.), 1 / 1.5, 1.5), 0, 100)
    form = .55 + .45 * float(np.exp(-.5 * (max(0., d - .1) / .3) ** 2))
    if outline is not None and size[2] < .62 * size[1]:         # something flat is seen from above as it is on its photo
        form *= .6 + .4 * float(np.clip((same_outline(photo["mask"], outline) - .5) / .3, 0, 1))
    # that something white is as white as the photo says little: many things are
    return float(1 / (1 + np.exp(-(6.6 * np.log(same_colours(photo["palette"], palette(px)) + .03) + 1.75 * form + 7.7 * vivid(photo["palette"]) - 3.))))


def vivid(h):
    """0..1: how much of a histogram has a colour."""
    c = np.arange(AB) * 8 - 96.
    return float((h.sum(0) * np.minimum(np.hypot(c[:, None], c[None]) / 30, 1)).sum())


def shown(rgb, later=None):
    """The thing shown on a picture: dict with its colours and outline, or None. later: another look; a picture put up somewhere stays there."""
    P = pictures(rgb)
    if later is not None:
        d = np.abs(cv2.GaussianBlur(rgb, (3, 3), 0).astype(np.float32) - cv2.GaussianBlur(later, (3, 3), 0)).max(2)
        still = lambda q: (d[cv2.fillPoly(np.zeros(d.shape, np.uint8), [np.int32(q)], 1) > 0] > 14).mean() < .06
        P = [p for p in P if still(p[1])]
    if not P:
        return None
    _, q, k, paper = P[0]
    k = cv2.morphologyEx(k.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, i, st, _ = cv2.connectedComponentsWithStats(k, connectivity=8)
    k = np.isin(i, 1 + np.flatnonzero(st[1:, 4] > .06 * st[1:, 4].max())) & (k > 0)            # without specks
    f = cv2.morphologyEx(cv2.morphologyEx(k.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    C = [c for c in cv2.findContours(f, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0] if len(c) > 8]
    if len(C) > 1:                                              # white on white: the middle of it does not show, but its ends do
        cv2.fillConvexPoly(f, cv2.convexHull(np.concatenate(C)), 1)
    elif C:
        cv2.drawContours(f, C, -1, 1, -1)
    k = f > 0 if C else k
    v = lab(rgb)
    v = v * [100 / max(paper[0], 60), 1, 1] - [0, paper[1], paper[2]]          # the paper is taken for white
    k_ = cv2.erode(k.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0
    px = v[k_ if k_.sum() > 60 else k]
    return dict(palette=palette(px), light=float(np.percentile(px[:, 0], 90)), shape=shape_of(k), box=q, mask=k)
