"""Round openings of equal size in the top of a thing, from their edges only (they may have the colour of what is around them): two cameras must agree."""
import cv2
import numpy as np

from .shape import Window

CELL = .0015


def _even(rgb, win, cam, z):
    """Direction of the brightness edges of a picture laid on the level at height z, all but the faintest equally strong."""
    H = win.homography(cam, z)
    if H is None:
        return None
    g = cv2.warpPerspective(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32), H, (win.n, win.n), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    g = cv2.GaussianBlur(g, (0, 0), 1.)
    x, y = cv2.Sobel(g, cv2.CV_32F, 1, 0, scale=1 / 8), cv2.Sobel(g, cv2.CV_32F, 0, 1, scale=1 / 8)
    m = np.hypot(x, y) + 1.5
    return x / m, y / m


def _ring(r):
    n = int(np.ceil(r + 2))
    y, x = np.mgrid[-n:n + 1, -n:n + 1].astype(np.float32)
    d = np.hypot(x, y) + 1e-6
    w = np.exp(-((d - r) / .8) ** 2)
    w /= w.sum()
    return x / d * w, y / d * w


def find(views, xy, half, n, heights=np.arange(.01, .10, .006), radii=np.arange(.012, .045, .0015)):
    """views: [(rgb, cam)]. The n round openings: (height, radius, centres, score of each)."""
    win, best = Window(xy, half, CELL), None

    def at(z, r):
        kx, ky = _ring(r / CELL)
        S = sum(np.abs(cv2.filter2D(x, -1, kx) + cv2.filter2D(y, -1, ky)) for x, y in E[z]) / len(E[z])
        out, near = [], np.zeros(S.shape, np.uint8)
        for _ in range(n):
            j, i = np.unravel_index((S * near if out else S).argmax(), S.shape)
            out.append((float(S[j, i]), win.xy - win.half + (np.array([i, j]) + .5) * CELL))
            cv2.circle(S, (int(i), int(j)), int(1.9 * r / CELL), 0., -1)            # they do not overlap
            cv2.circle(near, (int(i), int(j)), int(4. * r / CELL), 1, -1)           # and lie side by side
        return out

    E = {}
    for z in heights:
        E[z] = [e for e in (_even(rgb, win, cam, z) for rgb, cam in views) if e is not None]
        if len(E[z]) < len(views):
            continue
        for r in radii:
            o = at(z, r)
            v = float(np.mean([s for s, _ in o]) + .5 * min(s for s, _ in o))
            if best is None or v > best[0]:
                best = v, float(z), float(r), [c for _, c in o], [s for s, _ in o]
    return best and best[1:]
