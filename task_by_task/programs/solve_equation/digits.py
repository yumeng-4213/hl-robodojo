"""The coloured plastic digits: which digit, where, and how it is turned. Each digit's known shape is drawn into the picture and compared."""
import functools

import cv2
import numpy as np

from . import kin, scene

TABLE = .765
Z = (.0068, .0075, .0077, .0078, .0077, .0078, .0081, .0078, .0074, .0081)    # height of the middle of a lying digit
WOOD = cv2.blur(scene.ASIDE[..., 0], (9, 9))
GREEN = cv2.blur(scene.ASIDE[..., 1], (9, 9))
TURN = np.deg2rad(52)


def paint(rgb):
    """Pixels in one of the three strong digit colours, as three masks (yellow, red, blue)."""
    h, s, v = np.moveaxis(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(int), 2, 0)
    a = rgb.astype(int)
    yellow = (h > 20) & (h < 36) & (s > 130) & (v > 95)
    red = ((h < 12) | (h > 174)) & (((a[..., 0] > 1.23 * WOOD) & (s > 130)) | ((a[..., 1] < .6 * GREEN) & (s > 185) & (h < 10)))
    blue = (h > 105) & (h < 132) & (s > 110) & (v > 55)
    m = [yellow, red, blue]
    for k in m:
        k[:62] = False
        k[380:] = False
    return m


@functools.lru_cache(None)
def shape(d):
    return scene.obj(f"number_{d}")


def score(m, see, d, x, y, w, z=0., up=2):
    return scene.iou(m, see, shape(d), scene.yawR(w), np.array([x, y, TABLE + z + Z[d]]), up)


def relief(gray, m, d, x, y, w, z=0.):
    """How well light and shade on the drawn digit agree with the picture (correlation)."""
    r, c, f, im = scene.draw(shape(d), scene.yawR(w), np.array([x, y, TABLE + z + Z[d]]))
    f = cv2.erode(f.astype(np.uint8), np.ones((2, 2))) > 0
    a, b = gray[r, c][f], cv2.GaussianBlur(im[..., 0].astype(np.float32), (3, 3), 0)[f]
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 30 else 0.


def read(m, see, x, y, z=0., yaws=np.deg2rad((-45, -30, -15, 0, 15, 30, 45)), limit=TURN, gray=None):
    """Best digit for one patch of colour centred near (x, y). Returns (score, digit, x, y, yaw, runner-up score)."""
    F = []
    for d in range(10):
        F += [(score(m, see, d, x, y, w, z, 1), d, w) for w in yaws]
    F.sort(reverse=True)
    out, seen, table = [], [], {}
    for q, d, w in F:
        table[d] = max(table.get(d, 0.), q)
    for q, d, w in F:
        if seen.count(d) >= 2 or len(seen) >= 8:
            continue
        seen.append(d)
        q, a, b, c = scene.refine(lambda a, b, c: score(m, see, d, a, b, c, z) if abs(c) < limit else 0., x, y, w)
        out.append((q, d, a, b, c))
        table[d] = max(table[d], q)
    out.sort(reverse=True)
    near = [v for v in out if v[0] > out[0][0] - .07]
    if gray is not None and len({v[1] for v in near}) > 1:
        near.sort(key=lambda v: -(v[0] + .35 * relief(gray, m, *v[1:], z)))
        out = near + [v for v in out if v not in near]
    second = max([v[0] for v in out if v[1] != out[0][1]] + [0.])
    return (*out[0], second, table)


def split(m, see, gray):
    """Two digits in one patch: divided in the middle first, then each one is read again without the pixels of the other."""
    z = TABLE + .008
    P = np.array(scene.clusters(m, 2, z))
    v, u = np.nonzero(m)
    k = np.linalg.norm(np.c_[u, v][:, None] - kin.project(np.c_[P, [z, z]])[None], axis=2).argmin(1)
    M = [np.zeros(m.shape, bool) for _ in P]
    for i in (0, 1):
        M[i][v[k == i], u[k == i]] = True
    out = [None, None]
    for turn in range(2):
        for i in (0, 1):
            if M[i].sum() < 90:
                return None
            w = np.nonzero(M[i])
            q = read(M[i], see, *kin.unproject(np.array([w[1].mean(), w[0].mean()]), z)[:2], gray=gray)
            out[i] = q, int(M[i].sum())
            r, c, s = scene.draw(shape(q[1]), scene.yawR(q[4]), np.array([q[2], q[3], TABLE + Z[q[1]]]), flat=True)[:3]
            f = np.zeros(m.shape, np.uint8)
            f[r, c] = s
            j = 1 - i
            if turn == 0:          # what this one covers is not the other one, and the other way round
                M[j] = m & ~(f > 0)
                n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(M[j].astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)), connectivity=8)
                if n > 1:
                    M[j] = lab == 1 + int(st[1:, 4].argmax())
    return out


def find(rgb, see=scene.CLEAR, skip=()):
    """All digits lying on the table (or on pads: skip is a list of (x, y) already known)."""
    out, gray = [], rgb.max(2).astype(np.float32)
    for c, m in enumerate(paint(rgb)):
        m = m & see
        n, lab, st, cen = cv2.connectedComponentsWithStats(cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)), connectivity=8)
        for i in range(1, n):
            if not 110 < st[i, 4] < 1500:
                continue
            x, y = kin.unproject(np.array(cen[i]), TABLE + .008)[:2]
            if any(np.hypot(x - a, y - b) < .03 for a, b in skip):
                continue
            one = m & (lab == i) | (m & (cv2.dilate((lab == i).astype(np.uint8), np.ones((3, 3))) > 0))
            q = read(one, see, x, y, gray=gray)
            Q = [(q, st[i, 4])]
            if q[0] < .8 and st[i, 4] > 260:          # two pieces of one colour side by side look like one
                two = split(one, see, gray)
                if two and min(v[0][0] for v in two) > max(.6, q[0]):
                    Q = two
            for q, n1 in Q:
                out.append(dict(score=q[0], digit=q[1], x=q[2], y=q[3], yaw=q[4], second=q[5], table=q[6], colour=c, area=int(n1)))
    return out


def points(d, x, y, w, z=0.):
    """Surface points of a digit lying there."""
    return shape(d).p @ scene.yawR(w).T + [x, y, TABLE + z + Z[d]]
