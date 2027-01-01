"""Digits drawn from strokes, thin to very bold, as they are written everywhere."""
import cv2
import numpy as np


def _arc(c, r, a, b, n=24):
    t = np.deg2rad(np.linspace(a, b, n))
    return np.c_[c[0] + r[0] * np.cos(t), c[1] - r[1] * np.sin(t)]


# strokes in a box 60 wide and 100 high, y down
PATHS = {
    "0": [[_arc((30, 50), (30, 50), 0, 360, 60)]],
    "1": [[np.array([[8, 22], [34, 0], [34, 100]])], [np.array([[34, 0], [34, 100]]), np.array([[8, 22], [34, 0]]), np.array([[10, 100], [58, 100]])]],
    "2": [[np.r_[_arc((30, 30), (28, 30), 165, -25), np.array([[2, 100], [60, 100]])]]],
    "3": [[np.r_[_arc((28, 26), (27, 26), 150, -90), _arc((28, 74), (31, 27), 90, -150)]], [np.r_[np.array([[4, 0], [56, 0], [28, 42]]), _arc((28, 71), (31, 29), 80, -150)]]],
    "4": [[np.array([[46, 100], [46, 0], [0, 68], [62, 68]])], [np.array([[42, 100], [42, 0], [0, 70], [60, 70]])]],
    "5": [[np.r_[np.array([[54, 0], [10, 0], [6, 44]]), _arc((28, 69), (31, 31), 125, -150)]]],
    "6": [[np.r_[_arc((44, 58), (42, 58), 80, 180), _arc((30, 70), (29, 30), 180, 540, 50)]], [np.r_[np.array([[42, 0]]), _arc((30, 70), (29, 30), 150, 510, 50)]]],
    "7": [[np.array([[0, 0], [58, 0], [20, 100]])]],
    "8": [[_arc((30, 25), (24, 25), 0, 360, 40), _arc((30, 74), (30, 26), 0, 360, 40)]],
}
PATHS["6"].append([np.r_[_arc((31, 30), (29, 30), 40, 180), np.array([[2, 70]])], _arc((30, 70), (29, 30), 0, 360, 50)])           # its top curled over
PATHS["9"] = [[np.array([60, 100]) - q for q in p] for p in PATHS["6"]]


def drawn():
    out = []
    for k, forms in PATHS.items():
        for form in forms:
            for thick in (12, 20, 28, 36):
                for wide in (1., 1.25):
                    m = np.zeros((180, 180), np.uint8)
                    s = (100 - thick * .5) / 100
                    for q in form:
                        cv2.polylines(m, [np.int32(np.round(q * [s * wide, s] + 45))], False, 255, thick, cv2.LINE_AA)
                    out.append((k, m.astype(np.float32) / 255))
    return out
