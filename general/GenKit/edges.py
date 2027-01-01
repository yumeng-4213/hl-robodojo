"""Small solid cubes found by their edges: nine straight lines with flat faces between them, wherever they stand and however they are lit."""
import itertools

import cv2
import numpy as np

TABLE = .765
MIX = None
_C = np.array(list(itertools.product((-.5, .5), (-.5, .5), (0, 1.))))                    # corners of the unit cube standing on the table
_N = np.array([[-1, 0], [1, 0], [0, -1], [0, 1]], float)                                  # outward directions of the four upright faces
_on = [np.abs(_C[:, k // 2] - (-.5, .5)[k % 2]) < .1 for k in range(4)] + [_C[:, 2] > .5]      # corners of each upright face, and of the top
_E = [(i, j) for i in range(8) for j in range(i) if np.abs(_C[i] - _C[j]).sum() == 1]
_EF = np.array([[f[i] and f[j] for f in _on] for i, j in _E])                               # which of the five faces each edge belongs to
_E = np.array(_E)
_FC = np.array([_C[f].mean(0) for f in _on])


def slopes(rgb, blur):
    """Colour gradients of a picture (Lab units per pixel): H x W x 6."""
    lab = cv2.cvtColor(np.float32(rgb) / 255, cv2.COLOR_RGB2LAB)
    lab[..., 0] = 116 * np.cbrt(np.clip(((lab[..., 0] + 16) / 116) ** 3, 1e-4, None)) * .8        # brightness counts a little less than hue
    lab = cv2.GaussianBlur(lab, (0, 0), blur)
    return np.dstack([cv2.Sobel(lab, cv2.CV_32F, 1, 0, ksize=3) / 8, cv2.Sobel(lab, cv2.CV_32F, 0, 1, ksize=3) / 8])


def score(G, see, cam, H, per=5, soft=2.5, side_steps=(0,), eye=None):
    """How well a cube (x, y, side, yaw) explains the picture edges, for every row of H: about 0 for clutter, towards 1 for a cube in plain view."""
    H = np.asarray(H, np.float32)
    n = len(H)
    co, si = np.cos(H[:, 3]), np.sin(H[:, 3])
    c = _C[None] * H[:, 2, None, None]
    P = np.dstack([c[..., 0] * co[:, None] - c[..., 1] * si[:, None] + H[:, 0, None], c[..., 0] * si[:, None] + c[..., 1] * co[:, None] + H[:, 1, None], c[..., 2] + TABLE])
    U = cam.project(P.reshape(-1, 3)).reshape(n, 8, 2).astype(np.float32)
    fn = np.stack([_N[:, 0] * co[:, None] - _N[:, 1] * si[:, None], _N[:, 0] * si[:, None] + _N[:, 1] * co[:, None]], -1)      # n x 4 x 2
    d = eye[None, None, :2] - (H[:, None, :2] + fn * H[:, 2, None, None] / 2)
    vis = np.concatenate([(fn * d).sum(-1) > .15 * np.linalg.norm(d, axis=-1), np.ones((n, 1), bool)], 1)                 # n x 5
    w = (vis[:, None] & _EF[None]).any(-1)                                               # n x 12 visible edges
    a, b = U[:, _E[:, 0]], U[:, _E[:, 1]]
    ab = b - a
    L = np.linalg.norm(ab, axis=-1) + 1e-6
    nrm = np.stack([-ab[..., 1], ab[..., 0]], -1) / L[..., None]
    t = (np.arange(per) + .5) / per
    best = None
    hh, ww = see.shape
    for off in side_steps:
        X = a[:, :, None] + ab[:, :, None] * t[None, None, :, None] + off * nrm[:, :, None]
        u, v = np.rint(X[..., 0]).astype(np.int32), np.rint(X[..., 1]).astype(np.int32)
        ok = (u >= 0) & (v >= 0) & (u < ww) & (v < hh)
        u, v = np.clip(u, 0, ww - 1), np.clip(v, 0, hh - 1)
        ok &= see[v, u]
        g = G[v, u]
        m = np.linalg.norm(g[..., :3] * nrm[:, :, None, :1] + g[..., 3:] * nrm[:, :, None, 1:], axis=-1)
        m = np.where(ok, m, 0)
        best = (m, ok) if best is None else (np.maximum(m, best[0]), ok | best[1])
    m, ok = best
    s = m / (m + soft)
    good = ok.sum(-1)
    e = (s * ok).sum(-1) / np.maximum(good, 1)                                           # per edge
    seen = w & (good > .5 * per)
    line = (e * seen).sum(1) / np.maximum(seen.sum(1), 1)
    weak = np.where(seen, e, 1.).min(1)
    # the faces must be flat
    fc = np.concatenate([_FC[None] + k * (_C[[np.flatnonzero(f)[q] for f in _on]] - _FC)[None] for q, k in ((0, 0), (0, .45), (1, .45), (2, .45), (3, .45))])      # 5 x 5 x 3
    c = fc[None] * H[:, 2, None, None, None]
    P = np.stack([c[..., 0] * co[:, None, None] - c[..., 1] * si[:, None, None] + H[:, 0, None, None], c[..., 0] * si[:, None, None] + c[..., 1] * co[:, None, None] + H[:, 1, None, None], c[..., 2] + TABLE], -1)
    X = cam.project(P.reshape(-1, 3)).reshape(n, 5, 5, 2)
    u, v = np.clip(np.rint(X[..., 0]).astype(np.int32), 0, ww - 1), np.clip(np.rint(X[..., 1]).astype(np.int32), 0, hh - 1)
    q = np.linalg.norm(G[v, u], axis=-1)
    q = q / (q + soft) * vis[:, None]
    flat = q.sum((1, 2)) / (5 * vis.sum(1))
    part = seen.sum(1) / np.maximum(w.sum(1), 1)                                         # share of its edges in view
    if MIX is None:
        v = .75 * line + .25 * weak - .8 * flat
    else:
        k = np.sort(np.where(seen, e, 9.), 1)
        low = np.where(k[:, :3] < 9, k[:, :3], 0).mean(1)                                # its three faintest edges
        v = MIX[0] * line + MIX[1] * weak + MIX[2] * low - MIX[3] * flat
    return np.where(part > .55, v, -1.)


def scan(rgb, see, cam, eye, sides=(.027, .032, .038, .044), box=(-.5, .5, -.35, .27), step=.006, turns=8, most=200):
    """The best cubes anywhere on the table: rows of (score, x, y, side, yaw)."""
    G = slopes(rgb, 1.6)
    x, y = np.arange(box[0], box[1], step), np.arange(box[2], box[3], step)
    XY = np.stack(np.meshgrid(x, y), -1).reshape(-1, 2)
    edge = cv2.dilate(np.float32(np.linalg.norm(G, axis=-1)), np.ones((9, 9)))              # nothing to find where the table is plain
    u = np.rint(cam.project(np.c_[XY, np.full(len(XY), TABLE + .015)])).astype(int)
    ok = (u[:, 0] >= 0) & (u[:, 1] >= 0) & (u[:, 0] < see.shape[1]) & (u[:, 1] < see.shape[0])
    XY, u = XY[ok], u[ok]
    XY = XY[(edge[u[:, 1], u[:, 0]] > 1.2) & see[u[:, 1], u[:, 0]]]
    yaw = np.arange(turns) * np.pi / 2 / turns
    out = []
    K = np.array(list(itertools.product(sides, yaw)), np.float32)
    for i in range(0, len(XY), 1500):
        B = XY[i:i + 1500]
        H = np.concatenate([np.repeat(B, len(K), 0), np.tile(K, (len(B), 1))], 1)
        s = score(G, see, cam, H, per=3, eye=eye).reshape(len(B), len(K))
        k = s.argmax(1)
        out.append(np.c_[s.max(1), B, K[k]])
    out = np.concatenate(out)
    out = out[np.argsort(-out[:, 0])][:4000]
    keep = []
    for r in out:
        if all(np.hypot(*(r[1:3] - k[1:3])) > .014 for k in keep):
            keep.append(r)
            if len(keep) == most:
                break
    return refine(rgb, see, cam, eye, keep)


def refine(rgb, see, cam, eye, seeds, size=None):
    G = slopes(rgb, .8)
    out = []
    rng = np.random.default_rng(0)
    for r in seeds:
        c, w = np.array(r[1:5], float), np.array([.005, .005, .004, .15])
        b = -1
        for _ in range(5):
            H = c + rng.normal(size=(400, 4)) * w
            H[0] = c
            H[:, 2] = np.clip(H[:, 2], .022, .055) if size is None else size
            s = score(G, see, cam, H, per=6, side_steps=(-1, 0, 1) if w[0] > .002 else (0,), eye=eye)
            k = np.argsort(-s)[:12]
            c, b, w = H[k[0]], s[k[0]], w * .55
        out.append(np.r_[b, c])
    return np.array(sorted(out, key=lambda r: -r[0]))


class Shot:
    """One picture prepared for scoring: scaled so that a block is about 30 pixels wide."""

    def __init__(self, rgb, see, cam, blur=.8, width=None):
        self.cam, self.k = cam, 1.
        if width is not None and width > 40:
            self.k = 32. / width
            rgb = cv2.resize(rgb, None, fx=self.k, fy=self.k, interpolation=cv2.INTER_AREA)
            see = cv2.resize(np.float32(see), rgb.shape[1::-1], interpolation=cv2.INTER_LINEAR) > .9
        self.G, self.see, self.pos = slopes(rgb, blur), see, np.asarray(cam.pos, float)

    def project(self, P):
        return (self.cam.project(P) + .5) * self.k - .5

    def score(self, H, **k):
        return score(self.G, self.see, self, H, eye=self.pos, **k)


def both(shots, seed, size=None, rounds=6, n=500, spread=(.005, .005, .004, .2)):
    """The one cube that explains the edges in every picture: (mean score, x, y, side, yaw, score per picture)."""
    c, w, b = np.array(seed, float), np.array(spread), -9
    rng = np.random.default_rng(0)
    if size is not None:
        c[2] = size
    for r in range(rounds):
        H = c + rng.normal(size=(n, 4)) * w
        H[0] = c
        if r == 0:
            H[1:, 3] = rng.uniform(0, np.pi / 2, n - 1)
        H[:, 2] = np.clip(H[:, 2], .022, .055) if size is None else size
        S = np.array([s.score(H, per=6, side_steps=(-1, 0, 1) if w[0] > .0015 else (0,)) for s in shots])
        v = S.mean(0)
        k = int(v.argmax())
        c, b, e, w = H[k], v[k], S[:, k], w * .6
    return (float(b), *map(float, c), [round(float(q), 2) for q in e])
