"""How far a planned arm path would push into things standing on the table. Things are upright cylinders (x, y, radius, z of the top)."""
import numpy as np

from . import kin

# points of the hand in the fingertip frame (approach, opening, across) with a radius; the fingers are added per step
PALM = np.array([[a, o, 0, .036] for a in (-.17, -.135, -.10) for o in (-.045, 0, .045)])


def chain(arm, Q):
    """Joint origins (n, 6, 3), fingertip points (n, 3) and hand directions (n, 3, 3) for many joint rows."""
    n = len(Q)
    p, M, P = np.tile(kin.BASE[arm], (n, 1)), np.tile(kin.rot(2, np.pi / 2), (n, 1, 1)), []
    for j, (o, F, ax) in enumerate(kin._FIX):
        p = p + M @ o
        M = M @ F
        P.append(p)
        M = M @ kin._rot_b(ax, Q[:, j])
    return np.stack(P, 1), p + kin.TIP * M[:, :, 0], M


def body(arm, Q, G, held=None):
    """Sample points (n, k, 3) and radii (n, k) of the arm, its hand and what it holds (rows of approach, opening, across, radius)."""
    P, T, M = chain(arm, Q)
    n = len(Q)
    out, rad = [], []

    def seg(a, b, r, k):
        for u in np.linspace(0, 1, k):
            out.append(a + u * (b - a)), rad.append(np.full(n, r))
    seg(P[:, 1], P[:, 2], .045, 5)
    e = P[:, 2] + (P[:, 3] - P[:, 2])
    seg(P[:, 2], e, .042, 5)
    seg(P[:, 3], P[:, 5], .040, 3)

    def add(L, on=None):
        for a, o, c, r in L:
            out.append(T + a * M[:, :, 0] + np.reshape(o, (-1, 1)) * M[:, :, 1] + c * M[:, :, 2])
            rad.append(np.full(n, r) if on is None else np.where(on, r, -9.))
    add(PALM)
    h = np.clip(G * .054 - .01, 0, .044) + .010
    add([(a, s * h, 0, .011) for a in (-.07, -.045, -.02, -.002) for s in (-1, 1)])
    if held is not None:
        add(held, G < .05)
    return np.stack(out, 1), np.stack(rad, 1)


def depth(arm, steps, things, held=None, start=0, margin=.004):
    """(deepest push in metres, number of steps that touch) of path steps[start:] against the things."""
    if not things or len(steps) <= start:
        return 0., 0
    Q, G = np.array([s[0] for s in steps[start:]]), np.array([s[1] for s in steps[start:]])
    X, r0 = body(arm, Q, G, held)
    d = np.full(len(Q), -1.)
    k = 0 if held is None else len(held)
    for x, y, rad, top, *skip in things:                # a fifth entry: what the hand holds may be over this thing
        r = r0.copy()
        if skip and k:
            r[:, -k:] = -9.
        side = rad + r - np.hypot(X[..., 0] - x, X[..., 1] - y)
        over = top + r - X[..., 2]
        d = np.maximum(d, np.minimum(side, over).max(1))
    d = d + margin
    return float(max(d.max(), 0.)), int((d > 0).sum())


COLUMN = .045


def between(arm, steps, pose, margin=.0):
    """How deep the moving arm (steps of joints and gripper) gets into the other arm standing still in `pose`, in metres; 0: clear."""
    if not steps:
        return 0.
    other = "right" if arm == "left" else "left"
    X, r = body(arm, np.array([s[0] for s in steps]), np.array([s[1] for s in steps]))
    Y, s = body(other, np.array([pose]), np.array([1.]))
    b = chain(other, np.array([pose]))[0][0, 1]                # its shoulder stands on a column
    Y, s = np.concatenate([Y, [[[b[0], b[1], z] for z in np.linspace(.78, b[2], 4)]]], 1), np.concatenate([s, np.full((1, 4), COLUMN)], 1)
    d = np.linalg.norm(X[:, :, None] - Y[0][None, None], axis=3)
    return float(max(0., (r[:, :, None] + s[0][None, None] - d).max() + margin))
