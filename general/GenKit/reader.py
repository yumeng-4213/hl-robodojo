"""Reads a printed number off a sign: blobs of ink are compared with digits drawn from ordinary fonts (digits.npz, made by make())."""
import os

import cv2
import numpy as np

W, H = 28, 28
FILE = os.path.join(os.path.dirname(__file__), "digits.npz")


def _fit(m):
    ys, xs = np.nonzero(m)
    c = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32)
    w = int(np.clip(round(H * c.shape[1] / c.shape[0]), 3, W))            # true width, centred
    g = np.zeros((H, W), np.float32)
    g[:, (W - w) // 2:(W - w) // 2 + w] = cv2.resize(c, (w, H), interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(g, (5, 5), 0)
    return (g - g.mean()) / (g.std() + 1e-6), c.shape[1] / c.shape[0]


def make(fonts):
    from PIL import Image, ImageDraw, ImageFont
    T, A, D = [], [], []
    for f in fonts:
        F = ImageFont.truetype(f, 80)
        for d in range(10):
            im = Image.new("L", (120, 120))
            ImageDraw.Draw(im).text((30, 10), str(d), 255, F)
            t, a = _fit(np.asarray(im) > 127)
            T.append(t), A.append(a), D.append(d)
            if d == 1:                              # many typefaces draw the 1 without a foot
                m = np.asarray(im) > 127
                ys = np.nonzero(m)[0]
                m = m.copy()
                m[ys.max() - int(.2 * np.ptp(ys)):] = False
                t, a = _fit(m)
                T.append(t), A.append(a), D.append(d)
    np.savez_compressed(FILE, t=np.array(T, np.float32), a=np.array(A), d=np.array(D))


def read(rgb, mask):
    """(number or None, worst digit score). mask: the sign's pixels."""
    Z = np.load(FILE)
    ys, xs = np.nonzero(mask)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    k = 4
    big = lambda a, f: cv2.resize(a[y0:y1, x0:x1], None, fx=k, fy=k, interpolation=f)
    g = big(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cv2.INTER_CUBIC).astype(np.float32)
    m = cv2.erode(big(mask.astype(np.uint8), cv2.INTER_NEAREST), np.ones((3 * k, 3 * k))) > 0
    if m.sum() < 400:
        return None, 0.
    best = (None, 0.)
    paper = np.median(g[m])
    for ink in (g < (paper + np.percentile(g[m], 1)) / 2, g > (paper + np.percentile(g[m], 99)) / 2):       # dark on light, light on dark
        n, lab, st, _ = cv2.connectedComponentsWithStats((ink & m).astype(np.uint8), connectivity=8)
        out = []
        for i in range(1, n):
            x, y, w, h, a = st[i]
            if h < .25 * (y1 - y0) * k or a < .01 * m.sum() or w > 1.4 * h:
                continue
            t, asp = _fit(lab == i)
            s = (Z["t"] * t).mean((1, 2)) - .3 * np.abs(np.log(Z["a"] / asp))
            j = int(s.argmax())
            out.append((x, int(Z["d"][j]), float(s[j])))
        if out:
            out.sort()
            q = min(o[2] for o in out)
            if q > best[1]:
                best = int("".join(str(o[1]) for o in out)), q
    return best if best[1] > .55 else (None, best[1])
