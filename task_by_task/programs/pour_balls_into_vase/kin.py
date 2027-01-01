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


def _solver(base):
    """Compiled forward and inverse kinematics (the same steps as fk and ik below, about a hundred times quicker); None without numba."""
    try:
        import numba
    except Exception:
        return None
    O, FR, AX = np.array([o for o, _, _ in _FIX]), np.array([f for _, f, _ in _FIX]), np.array([ax for _, _, ax in _FIX])
    R0 = rot(2, np.pi / 2)
    jit = numba.njit(cache=False)

    @jit
    def mul(A, B):
        C = np.zeros((3, 3))
        for i in range(3):
            for j in range(3):
                C[i, j] = A[i, 0] * B[0, j] + A[i, 1] * B[1, j] + A[i, 2] * B[2, j]
        return C

    @jit
    def fwd(b, q, P, A):
        p, R = b.copy(), R0.copy()
        for k in range(6):
            for i in range(3):
                p[i] += R[i, 0] * O[k, 0] + R[i, 1] * O[k, 1] + R[i, 2] * O[k, 2]
            R = mul(R, FR[k])
            ax = AX[k]
            for i in range(3):
                P[k, i], A[k, i] = p[i], R[i, ax]
            c, s = np.cos(q[k]), np.sin(q[k])
            u, v = (ax + 1) % 3, (ax + 2) % 3
            for i in range(3):
                x, y = R[i, u], R[i, v]
                R[i, u], R[i, v] = c * x + s * y, c * y - s * x
        t = np.empty(3)
        for i in range(3):
            t[i] = p[i] + TIP * R[i, 0]
        return t, R

    @jit
    def err(t, R, p, Q, e):
        D = np.zeros((3, 3))
        for i in range(3):
            e[i] = t[i] - p[i]
            for j in range(3):
                D[i, j] = R[i, 0] * Q[j, 0] + R[i, 1] * Q[j, 1] + R[i, 2] * Q[j, 2]
        w0, w1, w2 = (D[2, 1] - D[1, 2]) / 2, (D[0, 2] - D[2, 0]) / 2, (D[1, 0] - D[0, 1]) / 2
        s, c = np.sqrt(w0 * w0 + w1 * w1 + w2 * w2), (D[0, 0] + D[1, 1] + D[2, 2] - 1) / 2
        if s < 1e-8:
            if c > 0:
                e[3], e[4], e[5] = w0, w1, w2
            else:
                e[3], e[4], e[5] = np.pi, 0., 0.
        else:
            f = np.arctan2(s, c) / s
            e[3], e[4], e[5] = w0 * f, w1 * f, w2 * f
        return np.sqrt(e[0] ** 2 + e[1] ** 2 + e[2] ** 2), np.sqrt(e[3] ** 2 + e[4] ** 2 + e[5] ** 2)

    @jit
    def inv(b, t, R, q0, iters):
        q, P, A, e = q0.copy(), np.empty((6, 3)), np.empty((6, 3)), np.empty(6)
        J, L, x = np.empty((6, 6)), np.empty((6, 6)), np.empty(6)
        for _ in range(iters):
            p, Rq = fwd(b, q, P, A)
            ep, er = err(t, R, p, Rq, e)
            if ep < 2e-4 and er < 2e-3:
                break
            for k in range(6):
                d0, d1, d2 = p[0] - P[k, 0], p[1] - P[k, 1], p[2] - P[k, 2]
                J[0, k], J[1, k], J[2, k] = A[k, 1] * d2 - A[k, 2] * d1, A[k, 2] * d0 - A[k, 0] * d2, A[k, 0] * d1 - A[k, 1] * d0
                J[3, k], J[4, k], J[5, k] = .3 * A[k, 0], .3 * A[k, 1], .3 * A[k, 2]
            for i in range(6):                                     # Cholesky of J J' + 1e-5 I
                for j in range(i + 1):
                    v = 1e-5 if i == j else 0.
                    for k in range(6):
                        v += J[i, k] * J[j, k]
                    for k in range(j):
                        v -= L[i, k] * L[j, k]
                    L[i, j] = np.sqrt(v) if i == j else v / L[j, j]
            for i in range(6):
                v = e[i] * (1. if i < 3 else .3)
                for k in range(i):
                    v -= L[i, k] * x[k]
                x[i] = v / L[i, i]
            for i in range(5, -1, -1):
                v = x[i]
                for k in range(i + 1, 6):
                    v -= L[k, i] * x[k]
                x[i] = v / L[i, i]
            m, dq = 0., np.zeros(6)
            for k in range(6):
                for i in range(6):
                    dq[k] += J[i, k] * x[i]
                m = max(m, abs(dq[k]))
            f = min(1., .3 / (m + 1e-9))
            for k in range(6):
                q[k] += dq[k] * f
        p, Rq = fwd(b, q, P, A)
        ep, er = err(t, R, p, Rq, e)
        return q, ep, er
    return fwd, inv


try:
    _FAST = _solver(BASE)
except Exception:
    _FAST = None


def fk(arm, q, jac=False):
    """Fingertip-centre position and link6 rotation (columns: x = approach, y = finger opening direction)."""
    if _FAST:
        P, A = np.empty((6, 3)), np.empty((6, 3))
        t, R = _FAST[0](BASE[arm], np.array(q, float), P, A)
        if not jac:
            return t, R
        a, d = A.T, (t - P).T
        return t, R, np.vstack([a[1] * d[2] - a[2] * d[1], a[2] * d[0] - a[0] * d[2], a[0] * d[1] - a[1] * d[0], a])
    p, R, P, A = BASE[arm].copy(), rot(2, np.pi / 2), [], []
    for (o, F, ax), a in zip(_FIX, q):
        p = p + R @ o
        R = R @ F
        P.append(p), A.append(R[:, ax])
        R = R @ rot(ax, a)
    t = p + TIP * R[:, 0]
    if not jac:
        return t, R
    a, d = np.array(A).T, t[:, None] - np.array(P).T
    return t, R, np.vstack([a[1] * d[2] - a[2] * d[1], a[2] * d[0] - a[0] * d[2], a[0] * d[1] - a[1] * d[0], a])


def rotvec(R):
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2
    s, c = np.linalg.norm(w), (np.trace(R) - 1) / 2
    if s < 1e-8:
        return w if c > 0 else np.array([np.pi, 0, 0])
    return w / s * np.arctan2(s, c)


def ik(arm, t, R, q0, iters=40):
    """Damped least squares from q0. Returns (joints, position error m, rotation error rad)."""
    if _FAST:
        return _FAST[1](BASE[arm], np.array(t, float), np.array(R, float), np.array(q0, float), iters)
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


if _FAST:                                                         # compile now, before helper processes are started
    ik("left", *fk("left", np.zeros(6)), np.full(6, .1), 2)


def _rot_b(ax, a):
    c, s, o, i = np.cos(a), np.sin(a), np.zeros_like(a), np.ones_like(a)
    m = [[i, o, o, o, c, -s, o, s, c], [c, o, s, o, i, o, -s, o, c], [c, -s, o, s, c, o, o, o, i]][ax]
    return np.stack(m, -1).reshape(*a.shape, 3, 3)


def ik_batch(arm, T, R, Q, iters=40):
    """ik() for N problems at once: T Nx3, R Nx3x3, Q Nx6. Returns (Q, position errors, rotation errors)."""
    Q = np.array(Q, float)
    W = np.r_[np.ones(3), .3 * np.ones(3)]
    for it in range(iters + 1):
        n = len(Q)
        p, M, P, A = np.tile(BASE[arm], (n, 1)), np.tile(rot(2, np.pi / 2), (n, 1, 1)), [], []
        for j, (o, F, ax) in enumerate(_FIX):
            p = p + M @ o
            M = M @ F
            P.append(p), A.append(M[:, :, ax])
            M = M @ _rot_b(ax, Q[:, j])
        t = p + TIP * M[:, :, 0]
        D = R @ M.transpose(0, 2, 1)
        w = np.stack([D[:, 2, 1] - D[:, 1, 2], D[:, 0, 2] - D[:, 2, 0], D[:, 1, 0] - D[:, 0, 1]], -1) / 2
        sn = np.linalg.norm(w, axis=1)
        ang = np.arctan2(sn, (np.trace(D, axis1=1, axis2=2) - 1) / 2)
        e = np.concatenate([T - t, w * (ang / np.maximum(sn, 1e-9))[:, None]], 1)
        if it == iters:
            return Q, np.linalg.norm(e[:, :3], axis=1), ang
        J = np.concatenate([np.stack([np.cross(a, t - o) for a, o in zip(A, P)], -1), np.stack(A, -1)], 1) * W[:, None]
        dq = (J.transpose(0, 2, 1) @ np.linalg.solve(J @ J.transpose(0, 2, 1) + 1e-5 * np.eye(6), (e * W)[..., None]))[..., 0]
        Q = Q + dq * np.minimum(1, .3 / (np.abs(dq).max(1, keepdims=True) + 1e-9))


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
