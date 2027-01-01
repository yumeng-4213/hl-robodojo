"""X5 arm kinematics from the URDF numbers. Poses are in the sim env frame, metres and radians; quaternions are wxyz."""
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


def fk(arm, q, jac=False):
    """Fingertip-centre position and link6 rotation (columns: x = approach, y = finger opening direction)."""
    p, R, P, A = BASE[arm].copy(), rot(2, np.pi / 2), [], []
    for (o, F, ax), a in zip(_FIX, q):
        p = p + R @ o
        R = R @ F
        P.append(p), A.append(R[:, ax])
        R = R @ rot(ax, a)
    t = p + TIP * R[:, 0]
    if not jac:
        return t, R
    return t, R, np.vstack([np.array([np.cross(a, t - o) for a, o in zip(A, P)]).T, np.array(A).T])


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


def ik_batch(arm, T, R, Q, iters=40):
    """ik() for N problems at once: T Nx3, R Nx3x3, Q Nx6. Returns (Q, position errors, rotation errors). Those that have arrived are left out of further steps."""
    Q = np.array(Q, float)
    n = len(Q)
    W = np.r_[np.ones(3), .3 * np.ones(3)]
    ep, er, I = np.full(n, 9.), np.full(n, 9.), np.arange(n)
    T, R, B = np.asarray(T, float), np.asarray(R, float), rot(2, np.pi / 2)
    for it in range(iters + 1):
        if len(I) == 0:
            break
        q = Q[I]
        n = len(I)
        p, M = np.tile(BASE[arm], (n, 1)), np.tile(B, (n, 1, 1))
        P, A = np.empty((n, 3, 6)), np.empty((n, 3, 6))
        C, S = np.cos(q), np.sin(q)
        for j, (o, F, ax) in enumerate(_FIX):
            p = p + M @ o
            M = M @ F
            P[:, :, j], A[:, :, j] = p, M[:, :, ax]
            u, v = (ax + 1) % 3, (ax + 2) % 3          # turning about one axis mixes the two other columns
            a, b, c, s = M[:, :, u].copy(), M[:, :, v].copy(), C[:, j, None], S[:, j, None]
            M[:, :, u], M[:, :, v] = c * a + s * b, c * b - s * a
        t = p + TIP * M[:, :, 0]
        D = R[I] @ M.transpose(0, 2, 1)
        w = np.stack([D[:, 2, 1] - D[:, 1, 2], D[:, 0, 2] - D[:, 2, 0], D[:, 1, 0] - D[:, 0, 1]], -1) / 2
        sn = np.sqrt((w * w).sum(1))
        ang = np.arctan2(sn, (D[:, 0, 0] + D[:, 1, 1] + D[:, 2, 2] - 1) / 2)
        dt = T[I] - t
        ep[I], er[I] = np.sqrt((dt * dt).sum(1)), ang
        k = (ep[I] > 1e-5) | (ang > 1e-4)
        if it == iters:
            break
        if not k.all():
            I, q, t, P, A, dt, w, ang, sn = I[k], q[k], t[k], P[k], A[k], dt[k], w[k], ang[k], sn[k]
            if len(I) == 0:
                break
        e = np.concatenate([dt, w * (ang / np.maximum(sn, 1e-9))[:, None]], 1)
        d = t[:, :, None] - P
        J = np.empty((len(I), 6, 6))
        J[:, 0], J[:, 1], J[:, 2] = A[:, 1] * d[:, 2] - A[:, 2] * d[:, 1], A[:, 2] * d[:, 0] - A[:, 0] * d[:, 2], A[:, 0] * d[:, 1] - A[:, 1] * d[:, 0]
        J[:, 3:] = .3 * A
        K = J.transpose(0, 2, 1)
        dq = (K @ np.linalg.solve(J @ K + 1e-5 * np.eye(6), (e * W)[..., None]))[..., 0]
        Q[I] = q + dq * np.minimum(1, .3 / (np.abs(dq).max(1, keepdims=True) + 1e-9))
    return Q, ep, er


def quat_R(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


# Head camera: fixed, pinhole, looking down and forward (30 degrees off vertical).
F, CX, CY, CAM = 640 * 10 / 22.212, 320., 240., np.array([0, -.41, 1.308])
_RC = rot(0, np.pi / 6)


def project(P):
    c = (np.asarray(P, float) - CAM) @ _RC
    return np.stack([CX + F * c[..., 0] / -c[..., 2], CY - F * c[..., 1] / -c[..., 2]], -1)


def unproject(uv, z):
    uv = np.asarray(uv, float)
    d = np.stack([(uv[..., 0] - CX) / F, (CY - uv[..., 1]) / F, -np.ones(uv.shape[:-1])], -1) @ _RC.T
    return CAM + d * ((z - CAM[2]) / d[..., 2])[..., None]
