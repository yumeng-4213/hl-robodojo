"""Planning one arm's motion as a chain of straight and joint moves, checked for reach and joint limits before it is queued."""
import numpy as np

from . import kin
from .base import HOME, SEEDS, expm

QMIN = np.array([-2.8, -.05, -.05, -1.8, -1.8, -3.1])   # the simulated arm has no tighter wrist stops than this
QMAX = np.array([2.8, 3.5, 3.2, 1.8, 1.8, 3.1])
SIDE_SEEDS = [np.array(s, float) for s in ((0, 1.4, .9, -.9, 0, 0), (0, 2., 1.4, -.8, 0, 0), (0, 1.8, 2., -.4, 0, 0), (0, 2.4, 2.2, -1.2, 0, 0), (0, 1.0, .6, -.6, 0, 0))]


def frame(a, o):
    """Hand direction matrix from approach direction a and opening direction o (made square to a)."""
    a = np.asarray(a, float) / np.linalg.norm(a)
    o = np.asarray(o, float) - a * (a @ np.asarray(o, float))
    o = o / np.linalg.norm(o)
    return np.stack([a, o, np.cross(a, o)], 1)


def reachable(arm, T, R, tol=.003):
    """Quick look, many poses at once: can the hand get there within its joint limits? T Nx3, R Nx3x3."""
    T, R = np.asarray(T, float).reshape(-1, 3), np.asarray(R, float).reshape(-1, 3, 3)
    ok = np.zeros(len(T), bool)
    if not len(T):
        return ok
    b = kin.BASE[arm]
    for s in [np.array(s, float) for s in (SEEDS[0], *SIDE_SEEDS[:3])]:
        Q = np.tile(s, (len(T), 1))
        Q[:, 0] = np.clip(np.arctan2(-(T[:, 0] - b[0]), T[:, 1] - b[1]), -2.4, 2.4)
        Q, ep, er = kin.ik_batch(arm, T, R, Q, 30)
        Q[:, 3:] = (Q[:, 3:] + np.pi) % (2 * np.pi) - np.pi
        ok |= (ep < tol) & (er < .03) & (Q > QMIN).all(1) & (Q < QMAX).all(1)
    return ok


def about(axis, ang):
    return expm(np.asarray(axis, float) / np.linalg.norm(axis) * ang)


class Path:
    quick = False                # True: take the best of the first few arm poses found instead of looking at all

    """Moves of one arm, starting from joints q and gripper command g. ok turns False when something cannot be reached."""

    def __init__(self, arm, q=HOME, g=1., tol=.003):
        self.arm, self.q, self.g, self.tol = arm, np.array(q, float), float(g), tol
        self.out, self.ok, self.why, self.slack = [], True, "", 9.

    def copy(self):
        c = Path(self.arm, self.q, self.g, self.tol)
        c.out, c.ok, c.why, c.slack, c.quick = list(self.out), self.ok, self.why, self.slack, self.quick
        return c

    def take(self, other):
        self.__dict__.update(other.__dict__)

    def tip(self):
        return kin.fk(self.arm, self.q)

    def _bad(self, why):
        if self.ok:
            self.ok, self.why = False, why

    def _add(self, q, g):
        n = max(1, int(np.ceil(np.abs(q - self.q).max() / .14)))
        if n > 6:
            self._bad("jump")
        for i in range(1, n + 1):
            self.out.append((self.q + (q - self.q) * i / n, self.g + (g - self.g) * i / n))
        self.q, self.g = np.array(q), float(g)
        self.slack = min(self.slack, (q - QMIN)[3:].min(), (QMAX - q)[3:].min())
        if (q < QMIN).any() or (q > QMAX).any():
            self._bad("limit %d" % np.argmax(np.maximum(QMIN - q, q - QMAX)))

    def joints(self, q, g=None, vmax=.12):
        """Smooth joint move."""
        q, g, q0, g0 = np.array(q, float), self.g if g is None else g, self.q, self.g
        n = max(2, int(np.ceil(1.5 * np.abs(q - q0).max() / vmax)))
        for i in range(1, n + 1):
            s = i / n
            s = s * s * (3 - 2 * s)
            self._add(q0 + s * (q - q0), g0 + s * (g - g0))
        return self

    def reach(self, p, M, seeds=()):
        """Joints for a pose: of all solutions the one nearest to the present joints."""
        best, n = None, 0
        for s in [self.q, *seeds, *SEEDS, *SIDE_SEEDS]:
            s = np.array(s, float)
            if s is not self.q and abs(s[0]) < 1e-9:
                b = kin.BASE[self.arm]
                s[0] = np.clip(np.arctan2(-(p[0] - b[0]), p[1] - b[1]), -2.4, 2.4)
            q, ep, er = kin.ik(self.arm, np.asarray(p, float), M, s, 80)
            q[5] = (q[5] + np.pi) % (2 * np.pi) - np.pi
            q[3:5] = (q[3:5] + np.pi) % (2 * np.pi) - np.pi
            if ep < self.tol and er < .03 and (q > QMIN).all() and (q < QMAX).all():
                c = np.abs(q - self.q).max() + .2 * np.abs(q[3:]).max()
                if best is None or c < best[0]:
                    best = (c, q)
                n += 1
                if self.quick and (n >= 3 or c < 1.):
                    break
        return None if best is None else best[1]

    def go(self, p, M, g=None, vmax=.12, seeds=()):
        """Joint move to a pose."""
        q = self.reach(p, M, seeds)
        if q is None:
            self._bad("go %s" % np.round(p, 2))
            return self
        return self.joints(q, g, vmax)

    def line(self, p, M=None, g=None, v=.012, w=.09):
        """Straight fingertip move, v metres and w radians per step at most, hand turning evenly to M."""
        if not self.ok:
            return self
        p0, R0 = self.tip()
        p, M, g, g0 = np.asarray(p, float), R0 if M is None else M, self.g if g is None else g, self.g
        r = kin.rotvec(M @ R0.T)
        n = max(1, int(np.ceil(max(np.linalg.norm(p - p0) / v, np.linalg.norm(r) / w))))
        for i in range(1, n + 1):
            if not self.ok:
                break
            s = i / n
            self.pose(p0 + s * (p - p0), expm(r * s) @ R0, g0 + s * (g - g0))
        return self

    def pose(self, p, M, g=None):
        """One step to a pose close by."""
        q, ep, er = kin.ik(self.arm, p, M, self.q)
        if ep > self.tol or er > .05:
            self._bad("ik %s" % np.round(p, 2))
        self._add(q, self.g if g is None else g)
        return self

    def hold(self, n, g=None):
        """Stay for n steps while the gripper command moves evenly to g."""
        g, g0 = self.g if g is None else g, self.g
        for i in range(1, n + 1):
            self.out.append((self.q.copy(), g0 + (g - g0) * i / n))
        self.g = float(g)
        return self

    def home(self, g=1., vmax=.12):
        return self.joints(HOME, g, vmax)

    def __len__(self):
        return len(self.out)


def queue(pol, *paths):
    """Queue the paths of one or two arms, side by side."""
    q, g = pol.last()
    q, g = dict(q), dict(g)
    for i in range(max((len(p) for p in paths), default=0)):
        for p in paths:
            if i < len(p.out):
                q[p.arm], g[p.arm] = p.out[i]
        pol.queue.append((dict(q), dict(g)))
