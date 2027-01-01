"""Cube outlines in the head picture and a local position/yaw fit."""
import os

import cv2
import numpy as np

from . import kin

_ref = cv2.imread(os.path.join(os.path.dirname(__file__), "empty_table.png"), cv2.IMREAD_UNCHANGED)
SEEN = _ref[..., 3] > 0      # pixels not covered by the parked arms


def outline(x, y, side, height, yaw=0., z0=.765):
    h = side / 2
    c, s = np.cos(yaw), np.sin(yaw)
    P = np.array([[x + c * a - s * b, y + s * a + c * b, z] for z in (z0, z0 + height) for a, b in ((-h, -h), (h, -h), (h, h), (-h, h))])
    return cv2.convexHull(np.float32(kin.project(P)))[:, 0]


def iou(mask, x, y, side, height, yaw, z0, pad=8, up=2, clear=None):
    p = outline(x, y, side, height, yaw, z0)
    c0, r0 = np.maximum(np.floor(p.min(0)).astype(int) - pad, 0)
    c1, r1 = np.ceil(p.max(0)).astype(int) + pad
    m, see = mask[r0:r1, c0:c1], (SEEN if clear is None else clear)[r0:r1, c0:c1]
    if m.size == 0:
        return 0.
    m, see = (cv2.resize(v.astype(np.uint8), None, fx=up, fy=up, interpolation=cv2.INTER_NEAREST) > 0 for v in (m, see))
    f = np.zeros(m.shape, np.uint8)
    cv2.fillConvexPoly(f, np.int32(np.round(((p - (c0, r0) + .5) * up - .5) * 16)), 1, shift=4)
    f = f > 0
    return (f & m & see).sum() / max(1, ((f | m) & see).sum() + .15 * (f & ~see).sum())


def fit(mask, x, y, side, height, z0=.765, yaws=np.deg2rad(np.arange(-45, 45, 7.5)), move=True, clear=None):
    """Best (x, y, yaw, iou) near a start position."""
    best = max((iou(mask, x, y, side, height, w, z0, clear=clear), x, y, w) for w in yaws)
    step, dw = .006, np.deg2rad(5)
    while step > .0004:
        q, x, y, w = best
        tries = [(0, 0, dw), (0, 0, -dw)] + ([(step, 0, 0), (-step, 0, 0), (0, step, 0), (0, -step, 0)] if move else [])
        new = max((iou(mask, x + a, y + b, side, height, w + d, z0, clear=clear), x + a, y + b, w + d) for a, b, d in tries)
        if new[0] > best[0]:
            best = new
        else:
            step, dw = step / 2, dw / 2
    q, x, y, w = best
    return x, y, (w + np.pi / 4) % (np.pi / 2) - np.pi / 4, q
