"""X5 arm kinematics from the URDF numbers. Poses are in the sim env frame, metres and radians; quaternions are wxyz."""
from math import cos, sin

import numpy as np

_J = [  # origin xyz, fixed roll about x, rotation axis (0=x, 1=y, 2=z)
    ((0, 0, .0605), 0, 2), ((.02, 0, .04), 0, 1), ((-.264, 0, 0), np.pi, 1),
    ((.245, 0, -.056), 0, 1), ((.06775, .0005, -.0865), 0, 2), ((.02895, 0, .0865), -np.pi, 0)]
BASE = {"left": np.array([-.3, -.45, .765]), "right": np.array([.3, -.45, .765])}
TIP = .1576  # fingertip distance along the link6 x axis


def rot(axis, a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[[1, 0, 0], [0, c, -s], [0, s, c]], [[c, 0, s], [0, 1, 0], [-s, 0, c]], [[c, -s, 0], [s, c, 0], [0, 0, 1]]][axis], float)


_FIX = [(np.array(p, float), rot(0, r), ax) for p, r, ax in _J]


_O, _AX = [p for p, _, _ in _J], [ax for _, _, ax in _J]
_B0, _X0 = {k: tuple(float(v) for v in b) for k, b in BASE.items()}, [tuple(float(v) for v in c) for c in rot(2, np.pi / 2).T]
_FLIP = [F[1, 1] < 0 for _, F, _ in _FIX]                   # the fixed turns are none or half a turn about x: two columns change their sign


def fk(arm, q, jac=False):
    """Fingertip-centre position and link6 rotation (columns: x = approach, y = finger opening direction)."""
    px, py, pz = _B0[arm]
    (ax, ay, az), (bx, by, bz), (cx, cy, cz) = _X0           # the three columns
    P, A = [], []
    for (ox, oy, oz), flip, k, a in zip(_O, _FLIP, _AX, q):
        px, py, pz = px + ax * ox + bx * oy + cx * oz, py + ay * ox + by * oy + cy * oz, pz + az * ox + bz * oy + cz * oz
        if flip:
            bx, by, bz, cx, cy, cz = -bx, -by, -bz, -cx, -cy, -cz
        c, s = cos(a), sin(a)
        if jac:
            P.append((px, py, pz)), A.append(((ax, ay, az), (bx, by, bz), (cx, cy, cz))[k])
        if k == 0:
            bx, by, bz, cx, cy, cz = c * bx + s * cx, c * by + s * cy, c * bz + s * cz, c * cx - s * bx, c * cy - s * by, c * cz - s * bz
        elif k == 1:
            ax, ay, az, cx, cy, cz = c * ax - s * cx, c * ay - s * cy, c * az - s * cz, s * ax + c * cx, s * ay + c * cy, s * az + c * cz
        else:
            ax, ay, az, bx, by, bz = c * ax + s * bx, c * ay + s * by, c * az + s * bz, c * bx - s * ax, c * by - s * ay, c * bz - s * az
    x, y, z = px + TIP * ax, py + TIP * ay, pz + TIP * az
    t, R = np.array([x, y, z]), np.array([[ax, bx, cx], [ay, by, cy], [az, bz, cz]])
    if not jac:
        return t, R
    C = [(u[1] * (z - o[2]) - u[2] * (y - o[1]), u[2] * (x - o[0]) - u[0] * (z - o[2]), u[0] * (y - o[1]) - u[1] * (x - o[0]), *u) for u, o in zip(A, P)]
    return t, R, np.array(C).T


def chain(arm, q):
    """Points along the arm from the elbow to the fingertips, with the radius of the arm there."""
    p, R, P = BASE[arm].copy(), rot(2, np.pi / 2), []
    for (o, F, ax), a in zip(_FIX, q):
        p = p + R @ o
        R = R @ F @ rot(ax, a)
        P.append(p)
    x, tip = R[:, 0], p + TIP * R[:, 0]
    out = [(P[2] + (P[3] - P[2]) * k, .045) for k in (0, .25, .5, .75, 1.)] + [(P[3] + (P[5] - P[3]) * k, .045) for k in (.5, 1.)]
    out += [(tip - x * b, r) for b, r in ((0., .012), (.03, .02), (.06, .035), (.10, .05))]
    eye = wrist(arm, q).pos                                  # the camera sticks out on one side of the hand
    out += [(eye, .03), ((eye + tip - x * .10) / 2, .03)]
    return np.array([v for v, _ in out]), np.array([r for _, r in out])


def chains(arm, Q):
    """chain() for many poses at once: points (poses, 17, 3), their radii, fingertips, hand rotations."""
    Q = np.asarray(Q, float)
    p, R, P = np.tile(BASE[arm], (len(Q), 1)), np.tile(rot(2, np.pi / 2), (len(Q), 1, 1)), []
    for i, (o, F, ax) in enumerate(_FIX):
        p = p + R @ o
        R = R @ F @ _rot_b(ax, Q[:, i])
        P.append(p)
    x, tip = R[:, :, 0], p + TIP * R[:, :, 0]
    out = [(P[2] + (P[3] - P[2]) * k, .045) for k in (0, .25, .5, .75, 1.)] + [(P[3] + (P[5] - P[3]) * k, .045) for k in (.5, 1.)]
    out += [(tip - x * b, r) for b, r in ((0., .012), (.03, .02), (.06, .035), (.10, .05))]
    eye = p + R @ _WP
    out += [(eye, .03), ((eye + tip - x * .10) / 2, .03)]
    y = R[:, :, 1]
    out += [(tip - x * .085 + y * e, .028) for e in (-.045, .045)] + [(eye + y * e, .02) for e in (-.032, .032)]          # the rail of the fingers and the camera are wide
    return np.stack([v for v, _ in out], 1), np.array([r for _, r in out]), tip, R


def rotvec(R):
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2
    s, c = np.linalg.norm(w), (np.trace(R) - 1) / 2
    if s < 1e-8:
        return w if c > 0 else np.array([np.pi, 0, 0])
    return w / s * np.arctan2(s, c)


def ik(arm, t, R, q0, iters=40):
    """Damped least squares from q0. Returns (joints, position error m, rotation error rad)."""
    q = np.array(q0, float)
    for _ in range(iters):
        p, Rq, J = fk(arm, q, True)
        e = np.r_[t - p, rotvec(R @ Rq.T)]
        if np.linalg.norm(e[:3]) < 2e-4 and np.linalg.norm(e[3:]) < 2e-3:
            break
        W = np.r_[np.ones(3), .3 * np.ones(3)]
        Jw = J * W[:, None]
        dq = Jw.T @ np.linalg.solve(Jw @ Jw.T + 1e-5 * np.eye(6), e * W)
        q = q + dq * min(1, .3 / (np.abs(dq).max() + 1e-9))
    p, Rq = fk(arm, q)
    return q, float(np.linalg.norm(t - p)), float(np.linalg.norm(rotvec(R @ Rq.T)))


def _rot_b(ax, a):
    c, s, o, i = np.cos(a), np.sin(a), np.zeros_like(a), np.ones_like(a)
    m = [[i, o, o, o, c, -s, o, s, c], [c, o, s, o, i, o, -s, o, c], [c, -s, o, s, c, o, o, o, i]][ax]
    return np.stack(m, -1).reshape(*a.shape, 3, 3)


def _walk(arm, Q):
    """For many poses at once: where the joints are, their axes, and the last link (place, columns of its rotation)."""
    p, (x, y, z), P, A = np.tile(BASE[arm], (len(Q), 1)), [np.tile(c, (len(Q), 1)) for c in _X0], [], []
    for (ox, oy, oz), flip, k, c, s in zip(_O, _FLIP, _AX, np.cos(Q).T[..., None], np.sin(Q).T[..., None]):
        p = p + x * ox + y * oy + z * oz
        if flip:
            y, z = -y, -z
        P.append(p), A.append((x, y, z)[k])
        if k == 0:
            y, z = c * y + s * z, c * z - s * y
        elif k == 1:
            x, z = c * x - s * z, s * x + c * z
        else:
            x, y = c * x + s * y, c * y - s * x
    return P, A, p, np.stack([x, y, z], -1)


def ik_batch(arm, T, R, Q, iters=40):
    """ik() for N problems at once: T Nx3, R Nx3x3, Q Nx6. Returns (Q, position errors, rotation errors)."""
    Q, T, R = np.array(Q, float), np.asarray(T, float), np.asarray(R, float)
    W = np.r_[np.ones(3), .3 * np.ones(3)]
    ep, er, on = np.zeros(len(Q)), np.zeros(len(Q)), np.arange(len(Q))
    for it in range(iters + 1):
        P, A, p, M = _walk(arm, Q[on])
        t = p + TIP * M[:, :, 0]
        D = R[on] @ M.transpose(0, 2, 1)
        w = np.stack([D[:, 2, 1] - D[:, 1, 2], D[:, 0, 2] - D[:, 2, 0], D[:, 1, 0] - D[:, 0, 1]], -1) / 2
        sn = np.sqrt((w * w).sum(1))
        ang = np.arctan2(sn, (D[:, 0, 0] + D[:, 1, 1] + D[:, 2, 2] - 1) / 2)
        e = np.concatenate([T[on] - t, w * (ang / np.maximum(sn, 1e-9))[:, None]], 1)
        ep[on], er[on] = np.sqrt((e[:, :3] ** 2).sum(1)), ang
        if it == iters:
            break
        a, d = np.stack(A, -1), t[:, :, None] - np.stack(P, -1)
        J = np.concatenate([a[:, [1, 2, 0]] * d[:, [2, 0, 1]] - a[:, [2, 0, 1]] * d[:, [1, 2, 0]], .3 * a], 1)
        dq = (J.transpose(0, 2, 1) @ np.linalg.solve(J @ J.transpose(0, 2, 1) + 1e-5 * np.eye(6), (e * W)[..., None]))[..., 0]
        far = np.abs(dq).max(1)
        Q[on] += dq * np.minimum(1, .3 / (far[:, None] + 1e-9))
        on = on[far > 1e-7]                                   # those that have come to rest are done
        if not len(on):
            break
    return Q, ep, er


def quat_R(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


class Cam:
    """A pinhole camera at `pos` looking along the -z axis of R (columns: right, up, back)."""

    def __init__(self, pos, R, f, size=(640, 480)):
        self.pos, self.R, self.f, self.cx, self.cy = np.asarray(pos, float), R, f, size[0] / 2, size[1] / 2

    def project(self, P):
        c = (np.asarray(P, float) - self.pos) @ self.R
        d = np.maximum(-c[..., 2], 1e-3)
        return np.stack([self.cx + self.f * c[..., 0] / d, self.cy - self.f * c[..., 1] / d], -1)

    def depth(self, P):
        return -((np.asarray(P, float) - self.pos) @ self.R)[..., 2]

    def unproject(self, uv, z):
        """Points at height z on the rays through these pixels; the ray may also go up, then the point lies behind the camera."""
        uv = np.asarray(uv, float)
        d = np.stack([(uv[..., 0] - self.cx) / self.f, (self.cy - uv[..., 1]) / self.f, -np.ones(uv.shape[:-1])], -1) @ self.R.T
        return self.pos + d * ((z - self.pos[2]) / np.where(np.abs(d[..., 2]) < 1e-6, -1e-6, d[..., 2]))[..., None]


# Head camera: fixed, looking down and forward (30 degrees off vertical). Numbers from the robot's own camera settings.
HEAD = Cam([0, -.41, 1.308], rot(0, np.pi / 6), 640 * 10 / 22.212)
project, unproject = HEAD.project, HEAD.unproject

# Wrist camera on link6: mount joints from the URDF, then the lens settings of the camera model.
_MOUNT = rot(2, -np.pi) @ (np.eye(3))
_WR = _MOUNT @ rot(2, np.pi) @ rot(1, .3491)
_WP = np.array([.057, 0, 0]) + _MOUNT @ np.array([-.0275, 0, .05]) + _WR @ np.array([0, 0, .001])
_WL = _WR @ rot(1, np.deg2rad(-80)) @ rot(2, np.deg2rad(-90))


def wrist(arm, q):
    """The wrist camera of this arm at these joint angles."""
    t, R = fk(arm, q)
    return Cam(t - TIP * R[:, 0] + R @ _WP, R @ _WL, 640 * 13 / 20.955)
