"""Pick and place of objects of any known shape: grips found from the surface points, then arm, tilt and way chosen by reach."""
import itertools
import traceback

import numpy as np

from . import body, kin
from .base import ARMS, Base, expm, grasp_R, grip, park, solve, together

TABLE = .765
FT, FW = .011, .012      # finger half size along the opening direction and across it


def grips(P, zt, yaws=np.deg2rad(np.arange(0, 180, 15)), off=np.arange(-.03, .031, .006), wmax=.078, wmin=.0, reach=.035, centre=None, slope=1., far=6.):
    """Ways to pinch a thing given by surface points P (world, N x 3) with fingertips at height zt.
    Returns a list of (cost, centre xy, opening direction, width)."""
    Q = P[(P[:, 2] > zt - .002) & (P[:, 2] < zt + reach)]
    c0 = P[:, :2].mean(0) if centre is None else np.asarray(centre)[:2]
    out = []
    if len(Q) < 20:
        return out
    for w in yaws:
        o = np.array([np.cos(w), np.sin(w)])
        s = np.array([-o[1], o[0]])
        a, b = (Q[:, :2] - c0) @ o, (Q[:, :2] - c0) @ s
        for d in off:
            k = np.abs(b - d) < .009
            if k.sum() < 12:
                continue
            u, v = a[k], b[k] - d
            lo, hi = u.min(), u.max()
            if not wmin <= hi - lo <= wmax:
                continue
            sl = 0.
            L, H = v < -.002, v > .002
            if min(L.sum(), H.sum()) < 4:
                sl = 1.
            else:
                # how much the sides run apart or lean over the width of a finger, both sides
                e = np.array([u[L].min() - u[H].min(), u[L].max() - u[H].max()]) / .009
                sl = max(abs(e[0]), abs(e[1])) * .5 + .5 * abs(e[0] - e[1])
            cost = slope * min(sl, 1.5) + far * abs(d) + 1.5 * (hi - lo) + 40 * max(0, hi - lo - .070) + 2 * abs((lo + hi) / 2) * (far / 6)
            out.append((float(cost), c0 + o * (lo + hi) / 2 + s * d, o, float(hi - lo)))
    return sorted(out, key=lambda v: v[0])


def free(p, o, half, near, ft=FT, fw=FW, gap=.003):
    """Smallest room between the two open fingers at p (distance `half` from the middle to the inner finger face) and the points `near` (N x 2). Negative: touching."""
    if near is None or len(near) == 0:
        return .05
    s = np.array([-o[1], o[0]])
    d = near[:, :2] - p
    a, b = d @ o[:2], np.abs(d @ s) - fw
    r = [np.maximum(np.abs(a - e * (half + ft)) - ft, b).min() for e in (1, -1)]
    return float(min(min(r), .05)) - gap


class Hand(Base):
    MARGIN = .014     # extra opening on each side when approaching
    OUT = .012        # extra opening on each side when letting go
    DROP = .002
    SPEED = .015
    BACK = .07
    DOWN = .007
    HANDS = .16
    WAIT = 14
    LEAN = .15
    swing = None      # (x, y) of the middle of a heavy thing and the direction of the end that swings down
    HOLD = (2, 6, 1, 2, 5)     # before closing, closing, above the goal, before opening, opening
    REACH = .74
    LEAVE = 0.        # first way back after letting go that is slow
    RISE = 0.         # extra way straight up after letting go
    EXIT = True       # the hand lets go and leaves at the end of the motion
    ROOM = .005       # least distance between the arm and the walls
    TAKE = 0.         # the same around the grip and while lifting, if more
    CARRY = None      # the same for what the hand carries, where it is not close to them anyway at the start or the end
    FAR = .030        # the same for the arm on its long quick ways, where it lags behind and dips; none found: ROOM
    WAY = 0.          # wanted distance between the arm and the walls while something is carried; a tighter way costs THIN
    THIN = .5
    LAND = 0.         # least distance between the thing and the walls where it is let go
    BRUSH = .004      # least distance between the hand and the thing itself on the way to it and away from it
    why = {}
    FAST = 1.         # factor on the speed of free motions
    EMPTY = 1.        # another one while nothing is held
    BRISK = False
    EASE = False      # straight ways of a closed hand start and stop softly: what hangs in it swings about the fingertips otherwise
    CAM = True        # reckon with the camera on the wrist
    start = None      # joints of the arms before the motion ({} or None: at home)
    walls = None      # boxes (low corner, high corner) the arm and what it carries must not touch

    REST = {a: np.zeros(6) for a in ARMS}          # where a hand waits while the other one works

    def __init__(self, log=None):
        super().__init__(log)
        self.arm = None      # arm that worked last
        self.out = set()     # arms that are not at home
        self.wrong = 0       # errors so far

    def act(self, obs, n):
        """An error in the planning of one robot must not end the others' episodes: noted in the log, planned again, given up after a few."""
        while True:
            try:
                return super().act(obs, n)
            except Exception:
                self.wrong += 1
                self.log(event="error", text=traceback.format_exc()[-700:])
                print("[HLKitA_imitate_sorting_sequence_v2] error", self.wrong, traceback.format_exc()[-300:], flush=True)
                self.queue.clear()          # what was planned in this step is not complete
                if self.wrong > 3:
                    self.done = True
                    together(self, lambda: self.home("left"), "left", lambda: self.home("right"), "right")

    def plan(self, G, zt, t0, goals, up, tilts=(0, 15, 30, 45), arms=ARMS, near0=None, near1=None, prev=None, top=14, wrist=.1, park_cost=2., up0=None, via=None, thing=None, stops=(), own=None):
        """G: grips (cost, xy, o, width); zt fingertip height; t0: object origin (world). goals: list of (turn about z, new origin (3), cost).
        up: fingertip height while travelling (up0: height right after picking up, if different). near0/near1: points (x, y) of things beside the object / beside the goal.
        Returns the cheapest plan or None."""
        best = None
        self.own = own
        t0 = np.asarray(t0, float)
        for arm in arms:
            b, other = kin.BASE[arm][:2], park("right" if arm == "left" else "left")[:2]
            C, HH = [], []
            for cost, p, o, w in G[:top]:
                half = w / 2 + self.MARGIN
                r0 = free(p, o, half, near0)
                if r0 < 0:
                    half = w / 2 + .006
                    r0 = free(p, o, half, near0)
                    if r0 < 0:
                        continue
                if np.linalg.norm(p - b) > self.REACH:
                    continue
                fwd = (p - b) / np.linalg.norm(p - b)
                P0, H = np.r_[p, zt], []          # the ways to hold the hand at this grip, the same for all goals
                for sgn, tilt, sg in itertools.product((1, -1), np.deg2rad(tilts), (1, -1)):
                    if tilt == 0 and sg < 0:
                        continue
                    oo = np.r_[sgn * o, 0]
                    lean = sg * np.array([-oo[1], oo[0], 0])
                    M0 = grasp_R(oo, lean, tilt)
                    c = (self.LEAN + (.25 if zt < TABLE + .006 else 0.)) * tilt + (.3 * max(0, -lean[:2] @ fwd) if tilt else 0)
                    if self.swing:          # a hand leaning to that end holds it level only if it grips nearer to that end
                        x, d = (p - self.swing[0]) @ self.swing[1][:2], M0[:, 0] @ self.swing[1]
                        c += 100 * (max(0, .012 * d - x) if d > .1 else max(0, x - .006))
                    H.append((c, M0, len(HH)))
                    HH.append(1)
                for turn, t1, gc in goals:
                    Q = kin.rot(2, turn)
                    p1 = np.asarray(t1, float) + Q @ (P0 - t0)
                    if np.linalg.norm(p1[:2] - b) > self.REACH:
                        continue
                    r1 = free(p1[:2], Q[:2, :2] @ o, w / 2 + self.OUT, near1)
                    if r1 < 0:
                        continue
                    base = cost + gc + .15 * (prev is not None and prev != arm) + 5 * max(0, .008 - r0) + 5 * max(0, .006 - r1) + .05 * abs(turn) + np.linalg.norm(p1[:2] - p) * .5
                    if park_cost:
                        base += park_cost * (min(np.linalg.norm(p - other), np.linalg.norm(p1[:2] - other)) < self.HANDS)
                    C += [(base + c, P0, p1, M0, Q, w, half, turn, k) for c, M0, k in H]
            if not C:
                continue
            C.sort(key=lambda v: v[0])
            for part in (C[:120], C[120:500]) if self.walls is None else (C[:120], C[120:500], C[500:1200], C[1200:2200]):
                if not part or (best and best["cost"] < part[0][0]):
                    break
                A0, A1 = np.array([c[1] for c in part]), np.array([c[2] for c in part])
                M0 = np.array([c[3] for c in part])
                M1 = np.array([c[4] for c in part]) @ M0
                T = np.array([c[7] for c in part])[:, None] * np.eye(6)[5]
                lift = lambda A, up=up: np.c_[A[:, :2], np.maximum(A[:, 2], up)]
                _, i0, iv = np.unique([c[8] for c in part], return_index=True, return_inverse=True)          # the same grip for several goals: once is enough
                qa, ok = solve(arm, A0[i0], M0[i0])
                ql, o1 = solve(arm, lift(A0[i0], up0 or up), M0[i0], [qa])
                qa, ok, ql, o1 = qa[iv], ok[iv], ql[iv], o1[iv]
                qm, o2 = solve(arm, lift(A1), M1, [ql, ql + T, ql - T] if np.abs(T).max() > .5 else [ql])
                qb, o3 = solve(arm, A1 + [0, 0, self.DROP], M1, [qm])
                ok = ok & o1 & o2 & o3 & (np.abs(qm - ql)[:, :5].max(1) < 2.4)
                if via is not None:      # a point (offset from the goal, at travelling height) the way in goes through
                    qv, o4 = solve(arm, lift(A1) + via, M1, [qm])
                    ok = ok & o4
                tot = np.where(ok, np.array([c[0] for c in part]) + wrist * np.maximum(np.abs(qa[:, 5]), np.abs(qb[:, 5])), np.inf)
                if self.walls is None and thing is None:
                    i = int(tot.argmin())
                    if ok[i] and (best is None or tot[i] < best["cost"]):
                        best = dict(cost=float(tot[i]), arm=arm, p0=A0[i], p1=A1[i], M0=M0[i], M1=M1[i], q=qa[i], w=part[i][5], half=part[i][6], turn=part[i][7], up=up, up0=up0 or up, ql=ql[i], qm=qm[i])
                    continue
                I = [i for i in np.argsort(tot)[:120] if ok[i]]
                if thing is not None:
                    n = len(I)
                    I = [i for i in I if body.bump(thing, A0[i], M0[i], part[i][6]) <= .003]
                    self.count("reach", n), self.count("room", len(I))
                if I and self.walls is not None:
                    hw = np.array([part[i][5] / 2 for i in I])
                    hh = np.array([part[i][6] for i in I])
                    r = np.min([body.gap_arm(arm, q[I], h, self.walls) - more for q, h, more in ((qa, hh, max(0, self.TAKE - self.ROOM)), (ql, hw, 0), (qm, hw, 0), (qb, hw, 0))], axis=0)
                    I = [i for i, v in zip(I, r) if v > self.ROOM]
                    self.count("ends", len(I))
                U, J = set(), []                      # the best of each kind of motion only: checking is slow
                for i in I:
                    u = tuple(np.round(M1[i][:, 0] * 2).astype(int)) + tuple(np.round(M1[i][:, 1] * 2).astype(int)) + (round(part[i][7], 1),)
                    if u not in U:
                        U.add(u)
                        J.append(i)
                for i in J[:14]:
                    if (best and tot[i] >= best["cost"]):
                        break
                    g = dict(cost=float(tot[i]), arm=arm, p0=A0[i], p1=A1[i], M0=M0[i], M1=M1[i], q=qa[i], w=part[i][5], half=part[i][6], turn=part[i][7], up=up, up0=up0 or up, ql=ql[i], qm=qm[i])
                    if self.check(g, thing, t0, stops):
                        if g.get("thin"):          # a roomier one may be among the next
                            g["cost"] += self.THIN
                            if best is None or g["cost"] < best["cost"]:
                                best = g
                            continue
                        best = g
                        break
        return best

    def joints(self, arm, q, g, vmax=.09):
        if self.BRISK and g > .05 and vmax * self.FAST * self.EMPTY > .115 and np.abs(q - self.last()[0][arm]).max() > .9:          # soon at the top speed of the joints and there until just before the end
            q0, g0 = self.last()[0][arm], self.last()[1][arm]
            D, r = np.abs(q - q0).max(), 4
            n = max(2, int(np.ceil(D / .118 + r))) if D > .118 * r else max(2, int(np.ceil(2 * (D * r / .118) ** .5)))
            v = np.convolve(np.ones(n - min(r, n // 2) + 1), np.ones(min(r, n // 2)))
            for s in np.cumsum(v) / v.sum():
                self.push(arm, q0 + s * (q - q0), g0 + s * (g - g0))
            return
        super().joints(arm, q, g, vmax * self.FAST * (self.EMPTY if g > .05 else 1.))

    def line(self, arm, p1, M, g1, v):
        a, b = self.last()
        p0, R0 = kin.fk(arm, a[arm])
        w = kin.rotvec(M @ R0.T)
        ang = np.linalg.norm(w)
        n = max(1, int(np.ceil(max(np.linalg.norm(p1 - p0) / v, ang / .09)))) + 3
        if not self.EASE or g1 > .05 or b[arm] > .05 or n < 9:
            return super().line(arm, p1, M, g1, v)
        g0, q = b[arm], a[arm]
        s = np.convolve(np.ones(n - 3), np.ones(4))
        for x in np.cumsum(s) / s.sum():
            q, ep, _ = kin.ik(arm, p0 + (p1 - p0) * x, expm(w * x) @ R0 if ang > .02 else M, q)
            if ep > .01:
                self.miss += 1
                self.log(event="ik_miss", arm=arm, err=ep)
            self.push(arm, q, g0 + (g1 - g0) * x)

    def count(self, k, n=1):
        self.why[k] = self.why.get(k, 0) + n

    def check(self, g, thing, t0, stops):
        """Is there room for the hand around the thing, and for arm and thing along the whole way? Finds the way over one of the stops if the straight one is blocked."""
        arm, M0, M1 = g["arm"], g["M0"], g["M1"]
        if self.walls is None:
            return True
        W, z = self.walls, self.REST[arm]
        s = np.asarray((self.start or {}).get(arm, z), float)          # where the arm is now
        t = np.linspace(0, 1, 6)[:, None]
        pre = self.before(arm, g["p0"], M0, g["q"])[0]
        if body.gap_arm(arm, np.vstack([g["q"], pre, g["q"] + (g["ql"] - g["q"]) * [[.25], [.5], [.75]]]), g["half"], W).min() < max(self.ROOM, self.TAKE) or self.over(g, "in", arm, s, pre, g["p0"] - M0[:, 0] * self.BACK, M0, g["half"], W) is None:
            self.count("c1")
            return False
        out = kin.ik(arm, g["p1"] - M1[:, 0] * self.BACK, M1, g["qm"])[0]
        qb = kin.ik(arm, g["p1"] + [0, 0, self.DROP], M1, g["qm"])[0]
        lift = lambda p, u: np.r_[p[:2], max(p[2], u)]
        a, b = lift(g["p0"], g["up0"]), lift(g["p1"], g["up"])
        if not (self.steady(arm, pre, g["p0"], M0, g["q"]) and self.steady(arm, g["q"], a, M0, g["ql"]) and self.steady(arm, g["qm"], g["p1"] + [0, 0, self.DROP], M1, qb) and (not self.EXIT or self.steady(arm, qb, g["p1"] - M1[:, 0] * self.BACK, M1, out))):
            self.count("c9")
            return False
        if body.gap_arm(arm, np.vstack([g["ql"], g["qm"], (g["qm"] + qb) / 2]), g["w"] / 2, W).min() < self.ROOM:
            self.count("c2")
            return False
        if self.EXIT and body.gap_arm(arm, np.vstack([qb, out]), g["w"] / 2 + self.OUT, W).min() < self.ROOM or self.over(g, "away", arm, z, out, g["p1"] - M1[:, 0] * self.BACK, M1, g["w"] / 2 + self.OUT, W) is None and self.EXIT:
            self.count("c3")
            return False
        if self.own and not self.clear(g, thing, t0, pre, out):
            self.count("c8")
            return False
        P = None if thing is None else thing[::4] - g["p0"]

        def way(p, q, w0, w1, j0, j1, wide):
            room = max(self.ROOM, min(self.WAY, .8 * body.gap_arm(arm, np.vstack([j0, j1]), g["w"] / 2, W).min())) if wide else self.ROOM
            far = abs(w1 - w0) > 1.2 or np.abs(j1 - j0)[:5].max() > 1.2          # done as a joint move: the hand does not go straight then
            if not far:          # the arm is looked at where it really goes: the joint move between the same ends passes centimetres beside the line
                T = self.track(arm, j0, q, kin.rot(2, w1) @ M0, j1)
                if T is None:
                    self.count("c9")
                    return False
            if self.blocked(arm, j0, j1, g["w"] / 2, W, room) if far else body.gap_arm(arm, T, g["w"] / 2, W).min() < room:
                self.count("c4")
                return False
            if P is None:
                return True
            e = .8 if abs(w1 - w0) > .05 else .4          # straight in: along the walls most of the way
            S = np.linspace(0, 1, 9 if self.CARRY is None else 17)
            if far:
                T = [kin.fk(arm, j0 + (j1 - j0) * s) for s in S]
                if min((P @ (H @ M0.T).T)[:, 2].min() + c[2] for c, H in T) < P[:, 2].min() + min(p[2], q[2]) - .015:          # the hand dips on such a way: the thing would touch the table
                    self.count("c10")
                    return False
                D = [body.gap(P @ (H @ M0.T).T + c, W) for c, H in T]
            else:
                D = [body.gap(P @ kin.rot(2, w0 + (w1 - w0) * s).T + p + (q - p) * s, W) for s in S]
            for s, d in zip(S, D):
                if d < (self.ROOM if self.CARRY is None else max(self.ROOM, min(self.CARRY, D[0] - .001 if s < .3 else 9., D[-1] - .001 if s > e else 9.))):
                    self.count("c5")
                    return False
            return True
        if P is not None and body.gap(P @ kin.rot(2, g["turn"]).T + g["p1"] + [0, 0, .003], W) < self.LAND:
            self.count("c6")
            return False
        for wide in (True, False) if self.WAY > self.ROOM else (False,):
            g["thin"] = not wide and self.WAY > self.ROOM
            if way(a, b, 0., g["turn"], g["ql"], g["qm"], wide):
                return True
            for s in stops:
                c = np.r_[s, b[2]]
                qs, e, _ = kin.ik(arm, c, M1, g["qm"])
                if e < .003 and np.abs(qs).max() < 3.1 and way(a, c, 0., g["turn"], g["ql"], qs, wide) and way(c, b, g["turn"], g["turn"], qs, g["qm"], wide):
                    g["stop"], g["qs"] = c, qs
                    return True
        self.count("c7")
        return False

    def steady(self, arm, q0, p1, M1, q1):
        """Does the straight hand motion from joints q0 to the pose p1, M1 end near joints q1 without a jump? Near its own foot the arm would turn right round."""
        return self.track(arm, q0, p1, M1, q1) is not None

    def track(self, arm, q0, p1, M1, q1):
        """The joints along that straight hand motion, or None."""
        p0, R0 = kin.fk(arm, q0)
        w = kin.rotvec(M1 @ R0.T)
        n = max(1, int(np.ceil(max(np.linalg.norm(p1 - p0) / .015, np.linalg.norm(w) / .12))))
        q = np.asarray(q0, float)
        i = np.arange(1, n + 1)[:, None] / n          # all at once, each from its place on the joint move; one after the other only if that jumps
        a = np.linalg.norm(w)
        k = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]]) / max(a, 1e-9)
        S = np.eye(3) + np.sin(a * i)[..., None] * k + (1 - np.cos(a * i))[..., None] * (k @ k)
        Q, e, _ = kin.ik_batch(arm, p0 + (p1 - p0) * i, S @ R0, q + (np.asarray(q1, float) - q) * i, 25)
        Q = np.vstack([q, Q])
        if (e < .004).all() and np.abs(np.diff(Q, axis=0))[:, :5].max() < .5:
            return Q if Q[1:, 3].min() >= body.STOP4 and np.abs(Q[-1] - q1)[:5].max() < .4 else None
        if e.max() > .03:          # out of reach on the way
            return None
        path = [q]
        for i in range(1, n + 1):
            c, e, _ = kin.ik(arm, p0 + (p1 - p0) * i / n, expm(w * i / n) @ R0, q)
            if e > .01 or np.abs(c - q)[:5].max() > .5 or c[3] < body.STOP4:
                return None
            q = c
            path.append(q)
        return np.array(path) if np.abs(q - q1)[:5].max() < .4 else None

    def wide(self, g, thing, t0, W):
        """Let go with the hand opened as far as there is room: g["open"]."""
        arm, M1, old = g["arm"], g["M1"], g["w"] / 2 + self.OUT
        out = kin.ik(arm, g["p1"] - M1[:, 0] * self.BACK, M1, g["qm"])[0]
        qb = kin.ik(arm, g["p1"] + [0, 0, self.DROP], M1, g["qm"])[0]
        for h in (.043, .038, .033):
            if h > old and body.gap_arm(arm, np.vstack([qb, (qb + out) / 2, out]), h, W).min() > max(self.ROOM, .004) and not any(self.blocked(arm, a, b, h, W) for a, b in zip([out, *g.get("away", ())], [*g.get("away", ()), self.REST[arm]])):
                g["open"] = h
                return

    def over(self, g, key, arm, a, b, p, M, half, W):
        """Way from joints a to b (hand at p, M): straight, or by way of a point above b if something is in the way. Kept in g[key]; None if blocked."""
        ends = body.gap_arm(arm, np.vstack([a, b]), half, W).min()
        cand = [[]]
        for d in ((0, 0, .07), (0, 0, .13), (0, 0, .19), (0, -.12, .05), (0, -.2, .05)):
            q, e, _ = kin.ik(arm, p + np.array(d), M, b)
            if e < .004 and np.abs(q).max() < 3.1:
                cand.append([q])
        if np.abs(a).max() > .05:          # by way of home
            cand.append([np.zeros(6)])
        for room in (max(self.ROOM, min(self.FAR, .7 * ends)), self.ROOM):
            for c in cand:
                r = [a, *c, b]
                if not any(self.blocked(arm, r[i], r[i + 1], half, W, room) for i in range(len(r) - 1)):
                    g[key] = c
                    return c
        return None

    def blocked(self, arm, a, b, half, W, room=None):
        """Does the arm touch something on the straight joint motion from a to b? Looked at in steps of about 2 cm of the hand."""
        n = max(3, int(np.abs(b - a)[:4].max() / .06))
        t = (np.arange(1, n + 1) / n)[:, None]
        return body.gap_arm(arm, a + (b - a) * t, half, W).min() < (self.ROOM if room is None else room)

    def clear(self, g, thing, t0, pre, out):
        """Can the hand come to the thing and leave it again without brushing against it?"""
        arm, M0, M1 = g["arm"], g["M0"], g["M1"]
        s0 = np.asarray((self.start or {}).get(arm, self.REST[arm]), float)
        for M, p, q, half, a in ((M0, g["p0"], pre, g["half"], 0.), (M1, g["p1"], out, g["w"] / 2 + self.OUT, g["turn"])):
            c = t0 + (0 if not a and p is g["p0"] else kin.rot(2, a) @ (t0 - g["p0"]) + p - t0)
            P = (thing - t0) @ kin.rot(2, a).T + c
            for b in (.03, .06):
                if body.bump(P, p - M[:, 0] * b, M, half) > .002:
                    return False
            n, _, _, w = self.own[:4]
            r = [s0, *g.get("in", ()), q] if p is g["p0"] else [0 * q, *g.get("away", ()), q]
            box = [(n, c[0], c[1], w + a, c[2] - self.own[4])]
            if any(self.blocked(arm, r[i], r[i + 1], half, box, self.BRUSH) for i in range(len(r) - 1)):
                return False
        return True

    def do(self, g, squeeze=0., **k):
        """Queue the planned motion. If the other arm worked last, it goes home at the same time."""
        arm = g["arm"]
        self.log(event="move", arm=arm, src=g["p0"], to=g["p1"], hand=g["M0"][:, 0], open_dir=g["M0"][:, 1], width=g["w"], turn=g["turn"], cost=g["cost"])
        go = lambda: self._do(g, squeeze, **k)
        old = "left" if arm == "right" else "right"
        if old in self.out:

            def late():
                self.hold(arm, self.last()[1][arm], self.WAIT)
                go()
            together(self, lambda: self.home(old), old, late, arm)
        else:
            go()
        self.arm, self.out = arm, {arm}

    def both(self, g, h):
        """Two planned motions at the same time, one for each arm."""
        for v in (g, h):
            self.log(event="move", arm=v["arm"], src=v["p0"], to=v["p1"], hand=v["M0"][:, 0], open_dir=v["M0"][:, 1], width=v["w"], turn=v["turn"], cost=v["cost"])
        together(self, lambda: self._do(g), g["arm"], lambda: self._do(h), h["arm"])
        self.arm, self.out = None, {"left", "right"}

    def before(self, arm, p0, M0, q):
        """Joints a little back from a grip, or as far back or up as the arm can: going straight to the grip would sweep the thing away."""
        for d in [-M0[:, 0] * self.BACK, *(-M0[:, 0] * v for v in (.065, .05) if v < self.BACK), np.array([0, 0, .07]), np.array([0, 0, .05]), -M0[:, 0] * .035]:
            pre, ep, _ = kin.ik(arm, p0 + d, M0, q)
            if ep < .004 and pre[3] > body.STOP4:
                break
        return pre, ep

    def take(self, g, squeeze=0.):
        """Go to the grip, close and lift."""
        arm, M0, p0 = g["arm"], g["M0"], g["p0"]
        og = grip(g["half"])
        pre, ep = self.before(arm, p0, M0, g["q"])
        for q in g.get("in", ()):
            self.joints(arm, q, og)
            self.hold(arm, og, 3)          # round this corner, not across it: the arm lags behind
        self.joints(arm, pre if ep < .004 else g["q"], og)
        self.hold(arm, og, 4)          # the arm lags behind: let it arrive, or a finger comes down beside its line
        self.line(arm, p0, M0, og, .009)
        self.hold(arm, og, self.HOLD[0])
        self.hold(arm, squeeze, self.HOLD[1])
        self.line(arm, np.r_[p0[:2], max(p0[2], g["up0"])], M0, squeeze, .012)

    def _do(self, g, squeeze=0., back=None):
        arm, M0, M1, p1 = g["arm"], g["M0"], g["M1"], g["p1"] + [0, 0, self.DROP]
        self.take(g, squeeze)
        a, b = self.last()[0][arm], g["qm"]
        top = np.r_[p1[:2], max(p1[2], g["up"])]
        slow = (.05 if g.get("heavy") else .07) if self.SPEED > .01 else .04
        if "stop" in g:
            if abs(g["turn"]) > 1.2 or np.abs(g["qs"] - a)[:5].max() > 1.2:
                self.joints(arm, g["qs"], squeeze, slow)
            else:
                self.line(arm, g["stop"], M1, squeeze, self.SPEED)
            if self.SPEED < .01:          # a tall thing swings where the way bends
                self.hold(arm, squeeze, 3)
            a = self.last()[0][arm]
        if ("stop" not in g and abs(g["turn"]) > 1.2) or np.abs(b - a)[:5].max() > 1.2:
            self.joints(arm, b, squeeze, slow)
        else:
            self.line(arm, top, M1, squeeze, self.SPEED)
        self.hold(arm, squeeze, self.HOLD[2])
        self.line(arm, p1, M1, squeeze, self.DOWN)
        self.hold(arm, squeeze, self.HOLD[3])
        og = grip(g.get("open", g["w"] / 2 + self.OUT))
        if self.SPEED < .01:          # a tall thing may hang askew: let it come to stand on its foot slowly
            s = grip(max(.001, g["w"] / 2 - .008))
            for i in range(12):
                self.hold(arm, s + (og - s) * i / 12, 1)
        self.hold(arm, og, self.HOLD[4])
        if self.LEAVE:
            self.line(arm, p1 - M1[:, 0] * self.LEAVE, M1, og, .006)
        self.line(arm, p1 - M1[:, 0] * (back or self.BACK), M1, og, .014)
        if self.RISE:
            self.line(arm, p1 - M1[:, 0] * (back or self.BACK) + [0, 0, self.RISE], M1, og, .018)
        for q in g.get("away", ()):
            self.joints(arm, q, og)

    def finish(self):
        """Bring home whatever is not there yet."""
        o = sorted(self.out)
        if len(o) == 2:
            together(self, lambda: self.home(o[0]), o[0], lambda: self.home(o[1]), o[1])
        elif o:
            self.home(o[0])
        self.arm, self.out = None, set()


FINGER_DEEP = .062       # room between the fingers above their tips


def pinches(P, zt, yaws=np.deg2rad(np.arange(0, 180, 15)), wmax=.076, com=None, res=.003, far=5., deep=None):
    """Like grips() but for any shape: also walls, handles and rims. Everything above zt is seen from above; a pinch is a run of
    material with room for a finger on both sides."""
    Q = P[P[:, 2] > zt - .003]
    com = P.mean(0) if com is None else com
    out = []
    if len(Q) < 12:
        return out
    n = int(np.ceil((np.hypot(*(Q[:, :2] - com[:2]).T).max() + .045) / res))
    room = int(np.ceil(.026 / res))
    for w in yaws:
        o = np.array([np.cos(w), np.sin(w)])
        s = np.array([-o[1], o[0]])
        a, b = (Q[:, :2] - com[:2]) @ o, (Q[:, :2] - com[:2]) @ s
        i, j = np.round(a / res).astype(int) + n, np.round(b / res).astype(int) + n
        H = np.full((2 * n + 1, 2 * n + 1), -1.)
        np.maximum.at(H, (j, i), Q[:, 2])
        # low: material the fingertips themselves can press on
        Z = np.zeros(H.shape, bool)
        q = Q[:, 2] < zt + .014
        Z[j[q], i[q]] = True
        W = np.stack([np.roll(H, d, 0) for d in range(-4, 5)]).max(0)      # over the width of a finger
        T = np.stack([np.roll(Z, d, 0) for d in range(-2, 3)]).sum(0)
        for r in range(5, 2 * n - 4, 2):
            u = np.nonzero(W[r] > 0)[0]
            if len(u) == 0:
                continue
            cut = np.nonzero(np.diff(u) > room)[0]
            for g in np.split(u, cut + 1):
                lo, hi = (g[0] - n) * res, (g[-1] - n) * res
                if hi - lo > wmax or W[r, g].max() > zt + (deep or FINGER_DEEP):
                    continue
                k = np.nonzero(T[r, g[0]:g[-1] + 1])[0]
                if len(k) == 0:
                    continue
                e0, e1 = k[0] * res, (hi - lo) - k[-1] * res        # overhang: the tips reach the material only after closing further
                m, d = (lo + hi) / 2, (r - n) * res
                # slanted sides
                v = [np.nonzero(W[min(max(r + t, 0), 2 * n)] > 0)[0] for t in (-3, 3)]
                sl = 0.
                for x in v:
                    x = x[(x >= g[0] - 6) & (x <= g[-1] + 6)]
                    sl = max(sl, 1. if len(x) == 0 else min(1.5, (abs(x[0] - g[0]) + abs(x[-1] - g[-1])) / 6))
                out.append((float(.35 * sl + far * np.hypot(m, d) + 1.8 * (hi - lo) + 6 * (e0 + e1)), com[:2] + o * m + s * d, o, float(hi - lo + res)))
    return sorted(out, key=lambda v: v[0])


def solid(G, skin, zt, keep=40, top=200, need=.93):
    """Reorder grips by what the finger pads really touch: the outermost surface on both sides should face the pads squarely
    (a dome or a slanted side squeezes the thing out), at the same height, over some length. skin: (points, directions) in the world."""
    P, N = skin
    k = (P[:, 2] > zt - .001) & (P[:, 2] < zt + .034)
    P, N = P[k], N[k]
    out = []
    for g in G[:top]:
        cost, p, o, w = g[:4]
        s = np.array([-o[1], o[0]])
        a, b = (P[:, :2] - p) @ o, (P[:, :2] - p) @ s
        i = np.abs(b) < .007
        if w:
            i &= np.abs(a) < w / 2 + .008
        if i.sum() < 6:
            continue
        a, z, n = a[i], P[i, 2], np.abs(N[i, :2] @ o)
        up = N[i, 2] * np.sign(N[i, :2] @ o) * np.sign(a - (a.max() + a.min()) / 2)      # facing up where it is touched
        c, h, m = [], [], []
        for e in (1, -1):
            t = e * a > (e * a).max() - .0012
            c.append(n[t].mean() - .3 * max(0, up[t].mean()))
            h.append(z[t].mean())
            m.append(t.sum())
        q = min(c)
        cost = cost + 2.5 * max(0, need - q) + 5 * max(0, abs(h[0] - h[1]) - .004) + .25 * (min(m) < 5)
        u = (a.max() + a.min()) / 2
        out.append((float(cost), p + o * u, o, float(a.max() - a.min()), float(q)))
    out.sort(key=lambda v: v[0])
    return out[:keep]


def planned(a):
    keep, arg, kw = a
    p = Hand()
    p.__dict__.update(keep)
    body.CAM = keep["CAM"]
    try:
        return p.plan(*arg, **kw)
    finally:
        body.CAM = True


def snap(self):
    """What a helper process has to know of this policy to plan in its place."""
    return {k: getattr(self, k) for k in ("MARGIN", "OUT", "BACK", "HANDS", "LEAN", "REACH", "ROOM", "CARRY", "FAR", "WAY", "THIN", "LAND", "BRUSH", "DROP", "walls", "start", "CAM")}


def best_of(self, jobs):
    """Cheapest of several plans, each worked out in a helper process. jobs: (positional, keyword) arguments of plan()."""
    return best_each([(snap(self), jobs)])[0]


def best_each(groups):
    """The same for several groups (snap, jobs) at once: the cheapest plan of each or None."""
    from .things import spread
    D = iter(spread(planned, [(keep, a, k) for keep, jobs in groups for a, k in jobs]))
    out = []
    for _, jobs in groups:
        D1 = [g for g in [next(D) for _ in jobs] if g]
        out.append(min(D1, key=lambda g: g["cost"]) if D1 else None)
    return out


def own(f):
    """The thing itself for plan(own=...): mesh name, place, turn, height of its origin above its lowest point at rest."""
    from . import things
    R0, h = things.rests(f["name"])[f.get("k", 0)]
    Q = f["R"] @ R0.T
    return "%s#%d" % (f["name"], f.get("k", 0)), f["t"][0], f["t"][1], float(np.arctan2(Q[1, 0], Q[0, 0])), h
