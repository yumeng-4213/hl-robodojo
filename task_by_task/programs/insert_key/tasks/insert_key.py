"""insert_key: the hand near the key takes it by the shaft and holds it upright, the other hand takes it by the bow from above, puts it into the keyhole and turns it."""
import itertools

import cv2
import numpy as np

from .. import kin, shape
from ..base import ARMS, TABLE, Base, grasp_R, grip, together
from ..plan import choose

KEY_Z = .7706                       # centre of the bow when the key lies flat
LIE = np.array([[1., 0, 0], [0, .06, -.998], [0, .998, .06]])   # the lying key at heading 0: its tip points along +y
SLOT_TOP = TABLE + .055
SHAFT = .0235                        # where the first hand holds the shaft, from the middle of the bow
BOW = .003                          # tips of the second hand below the middle of the bow
HOLE = np.array([-.002, 0.])        # middle of the round part of the keyhole, in the lock's frame
SEATED = SLOT_TOP + .0230           # height of the bow's middle with the key fully in
OPEN = .016


def _hole():
    a = np.deg2rad(np.arange(45, 316, 15))
    P = [(-.002 + .0044 * np.cos(t), .0044 * np.sin(t)) for t in a] + [(.012, -.003), (.012, .003)]
    V = np.array([(*p, 0.) for p in P])
    return V, np.array([[0, i, i + 1] for i in range(1, len(V) - 1)])


shape._Z["v_keyhole"], shape._Z["f_keyhole"] = _hole()
yaw_of = lambda R: float(np.arctan2(R[1, 0], R[0, 0]))


def find_key(m, x, y, yaws, cam=shape.Head, **k):
    return shape.fit(m, np.ones_like(m), "key", x, y, KEY_Z, yaws, R0=LIE, cam=cam, **k)


def see(rgb):
    """key (q, x, y, heading) and lock (q, x, y, yaw)."""
    a = rgb.astype(float)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    top, low = a.max(2), a.min(2)
    P = lambda box, z: cv2.fillConvexPoly(np.zeros(a.shape[:2], np.uint8), shape.Head.project(np.array([(*c, z) for c in box])).astype(np.int32), 1) > 0
    zone = P([(-.33, -.31), (.33, -.31), (.33, .0), (-.33, .0)], TABLE)
    m = zone & (low > .72 * top) & (top > 95)
    best = None
    for k, u, v, n in shape.blobs(cv2.dilate(m.astype(np.uint8), np.ones((3, 3))) > 0, 25)[:6]:
        yy, xx = np.nonzero(k & m)
        c = kin.unproject(np.array([(xx.min() + xx.max()) / 2, (yy.min() + yy.max()) / 2]), KEY_Z)
        for w in np.deg2rad(np.arange(-60, 61, 15)):
            f = find_key(k & m, c[0] + .02 * np.sin(w), c[1] - .02 * np.cos(w), [w], up=4, step=.004, keep=1)
            if best is None or f[0] > best[0]:
                best = f
    lock = None
    side = -1. if best and best[1] > 0 else 1.                # the lock stands on the other side
    ground = cv2.medianBlur(top.astype(np.uint8), 31).astype(float)
    face = P([(side * .06, -.27), (side * .28, -.27), (side * .28, -.08), (side * .06, -.08)], SLOT_TOP)
    spots = [k for f in (.45, .62) for k in shape.blobs(face & (top < np.maximum(f * ground, 30)), 12)[:8] if k[3] < 160]
    for k, u, v, n in spots:
        c = kin.unproject(np.array([u, v]), SLOT_TOP)
        for w in np.deg2rad(np.arange(-60, 61, 15)):
            f = shape.fit(k, np.ones_like(k), "keyhole", c[0] - .003 * np.cos(w), c[1] - .003 * np.sin(w), SLOT_TOP, [w], up=6, step=.002, keep=1)
            if lock is None or f[0] > lock[0]:
                lock = f
    return best, lock


class Policy(Base):
    stage = 0

    def decide(self, obs):
        self.obs = obs
        [self.start, self.pick, self.put, self.check][self.stage]()

    def start(self):
        self.snap(self.obs, "see")
        key, lock = see(np.asarray(self.obs["vision"]["cam_head"]["color"]).astype(np.uint8))
        self.log(event="see", key=key, lock=lock)
        if key is None or lock is None:
            self.done = True
            return
        self.key, self.lock = np.array(key[1:4]), np.array(lock[1:4])
        if not self.plan():
            self.done = True
            return
        (_, K, qk, _), (_, S, qs, _) = self.way
        together(self, lambda: self.joints(K, qk[0], grip(OPEN), .10), K, lambda: self.joints(S, qs[0], grip(.03), .10), S)
        self.hold(K, grip(OPEN), 3)
        self.stage = 1

    def poses(self, K, H, psi, f, h):
        """Hand poses. f: which finger is where at the first hand, h: at the second."""
        x, y, w = self.key
        R = kin.rot(2, w) @ LIE                                   # the lying key
        o = np.array([x, y, KEY_Z])
        g = o - R[:, 2] * SHAFT
        M = np.stack([-R[:, 1], f * R[:, 0], np.cross(-R[:, 1], f * R[:, 0])], 1)
        M = grasp_R(f * np.array([np.cos(w), np.sin(w), 0]))
        g = np.array([*g[:2], TABLE + .0022])
        inkey = R.T @ M, R.T @ (g - o)
        U = kin.rot(2, psi)                                       # the upright key
        A = [(g + [0, 0, .06], M), (g, M), (g + [0, 0, .08], M), (H + U @ inkey[1], U @ inkey[0])]
        hold = lambda c, a: (np.asarray(c) - [0, 0, BOW], grasp_R(h * np.array([-np.sin(a), np.cos(a), 0])))
        th = self.lock[2]
        c = np.r_[self.lock[:2] + kin.rot(2, th)[:2, :2] @ HOLE, 0]
        look = hold(c + [0, 0, SLOT_TOP + .055], th - np.pi / 6)
        hH = hold(H, psi)
        B = [look, (hH[0] + [0, 0, .048], hH[1]), hH, hold(c + [0, 0, SEATED + .045], th), hold(c + [0, 0, SEATED], th), hold(c + [0, 0, SEATED], th - np.pi / 3)]
        return A, B

    def plan(self):
        K = "right" if self.key[0] > self.lock[0] else "left"
        S = "left" if K == "right" else "right"
        start, best = self.last()[0], None
        for x, y, z in itertools.product((0, .07, -.07), (-.19, -.25, -.14), (.872, .885)):
            H = np.array([x, y, z])
            A, B = [], []
            for psi in np.deg2rad(np.arange(0, 360, 30)):
                for f in (1, -1):
                    P = self.poses(K, H, psi, f, 1)[0]
                    A.append((.8 * (P[3][1][2, 2] < 0), K, P, psi))          # the camera box of the lying hand belongs on the upper side
                for h in (1, -1):
                    B.append((0., S, self.poses(K, H, psi, 1, h)[1], psi))
            a = choose(A, start, 2.8, many=12, key=3)
            b = a and choose(B, start, 2.8, many=12)
            for i, j in itertools.product(a or [], b or []):
                if i[3] == j[3]:
                    # the arms should come from their own sides
                    c = i[0] + j[0]
                    if best is None or c < best[0]:
                        best = c, i, j, H
            if best and best[0] < 1.1:
                break
        self.log(event="plan", cost=best and best[0], mid=best and best[3], psi=best and best[1][3], first=K)
        if best is None:
            return False
        self.way, self.mid = best[1:3], best[3]
        return True

    def pick(self):
        (_, K, qk, psi), (_, S, qs, _) = self.way
        old = self.key.copy(), self.lock.copy()
        near = (self.obs, K), (self.obs, S)
        self.snap(self.obs, "near")
        self.look_key(K)
        self.look_lock(S)
        self.log(event="closer", key=[old[0], self.key], lock=[old[1], self.lock])
        a0, _ = self.match(K, qk, 0)
        b0, _ = self.match(S, qs, 1)
        A, B = a0, b0
        op = grip(OPEN)

        def first():
            self.line(K, A[1][0] + [0, 0, .015], A[1][1], op, .010)
            self.line(K, *A[1], op, .005)
            self.hold(K, op, 1)
            for f in np.linspace(op, 0, 6)[1:]:
                self.hold(K, float(f), 1)
            self.hold(K, 0., 4)
            self.line(K, *A[2], 0., .010)
            self.reach(K, *A[3], 0., .016, qk[3])
            self.hold(K, 0., 2)

        first()
        self.reach(S, *B[1], op, .016, qs[1])
        self.line(S, *B[2], op, .010)
        self.hold(S, op, 2)
        for f in np.linspace(op, 0, 5)[1:]:
            self.hold(S, float(f), 1)
        self.hold(S, 0., 4)
        self.hold(K, grip(.010), 4)
        R = self.fk(K)
        self.line(K, R[0] - .07 * R[1][:, 0], R[1], grip(.010), .012)

        def on():
            self.hold(S, 0., 1)
            self.reach(S, B[3][0], B[3][1], 0., .014, qs[3])
            self.hold(S, 0., 4)
        together(self, on, S, lambda: self.home(K), K)
        self.B, self.S, self.tries = B, S, 0
        self.stage = 2
        self.down(np.zeros(2))

    def fk(self, arm):
        return kin.fk(arm, self.last()[0][arm])

    def match(self, arm, q, i):
        """Poses of the chosen way, for the corrected places."""
        psi = self.way[0][3]
        best = None
        for f, h in itertools.product((1, -1), (1, -1)):
            P = self.poses(arm, self.mid, psi, f, h)[i]
            c = sum(np.linalg.norm(kin.rotvec(m @ kin.fk(arm, qq)[1].T)) for (_, m), qq in zip(P, q))
            if best is None or c < best[0]:
                best = c, P
        return best[1], best[0]

    # ---------- insertion ----------
    def down(self, off):
        p, M = self.B[4]
        p = p + np.r_[off, 0]
        self.line(self.S, p + [0, 0, .034], M, 0., .010)
        self.line(self.S, p + [0, 0, .012], M, 0., .004)
        self.hold(self.S, 0., 2)
        self.off = off
        self.goal = p + [0, 0, .012]

    def put(self):
        """The tip should now be 18 mm deep; if the hand could not go down, try a little beside."""
        S = self.S
        t = kin.fk(S, np.asarray(self.obs["state"][f"{S}_arm_joint_state"], float))[0]
        gap = t[2] - self.goal[2]
        self.log(event="depth", gap=gap, tries=self.tries, off=self.off)
        ring = [(np.cos(a), np.sin(a)) for a in np.deg2rad(np.arange(0, 360, 60))]
        if gap > .004 and self.tries < 9:
            r = .0012 if self.tries < 6 else .0022
            self.line(S, self.goal + [0, 0, .012], self.B[4][1], 0., .008)
            self.down(r * np.array(ring[self.tries * (1 if self.tries < 6 else 2) % 6]))
            self.tries += 1
            return
        p, M = self.B[4]
        p = p + np.r_[self.off, 0]
        self.line(S, p, M, 0., .004)
        self.hold(S, 0., 2)
        self.line(S, p, self.B[5][1], 0., .010)
        self.hold(S, 0., 8)
        self.stage = 3

    def check(self):
        S = self.S
        p, M = self.B[4][0] + np.r_[self.off, 0], self.B[5][1]
        self.hold(S, grip(.012), 5)
        self.line(S, p + [0, 0, .06], M, grip(.012), .010)
        self.home(S)
        self.done = True

    # ---------- wrist pictures ----------
    def view(self, arm):
        rgb = np.asarray(self.obs["vision"][f"cam_{arm}_wrist"]["color"]).astype(np.uint8)
        return rgb, shape.Wrist(arm, np.asarray(self.obs["state"][f"{arm}_arm_joint_state"], float))

    def look_key(self, arm):
        rgb, cam = self.view(arm)
        a = rgb.astype(float)
        x, y, w = self.key
        V, F = shape.shape("key")
        near = cv2.dilate(shape.draw(V @ (kin.rot(2, w) @ LIE).T + [x, y, KEY_Z], F, cam), np.ones((41, 41))) > 0
        m = near & (a.min(2) > .72 * a.max(2)) & (a.max(2) > 80)
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3))) > 0
        B = shape.blobs(m, 300)
        got = B and find_key(B[0][0], x, y, w + np.deg2rad([-8, 0, 8]), cam=cam, up=1, step=.003, dstep=np.deg2rad(4), keep=2, end=.00005)
        self.log(event="wrist_key", new=got or None)
        if got and got[0] > .7 and np.hypot(got[1] - x, got[2] - y) < .012:
            self.key = np.array(got[1:4])

    def look_lock(self, arm):
        rgb, cam = self.view(arm)
        a = rgb.astype(float)
        x, y, w = self.lock
        V, F = shape.shape("keyhole")
        near = cv2.dilate(shape.draw(V @ kin.rot(2, w).T + [x, y, SLOT_TOP], F, cam), np.ones((61, 61))) > 0
        lit = np.median(a.max(2)[near])
        m = near & (a.max(2) < .45 * lit)
        B = shape.blobs(cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5))) > 0, 200)
        got = B and shape.fit(B[0][0], np.ones_like(m), "keyhole", x, y, SLOT_TOP, w + np.deg2rad([-15, 0, 15]), cam=cam, up=1, step=.003, dstep=np.deg2rad(5), keep=2, end=.00005)
        self.log(event="wrist_lock", new=got or None)
        if got and got[0] > .7 and np.hypot(got[1] - x, got[2] - y) < .012:
            self.lock = np.array(got[1:4])
