"""sweep_blocks: every cube is carried into the dustpan by hand; if needed the brush is then moved to the right of the dustpan."""
import cv2
import numpy as np

from .. import kin
from .. import shapes as S
from ..base import HOME, Base, grip
from ..hand import Hold, clash, pick_place
from ..path import Path, queue

PAN, BROOM, CUBE = "broom_shovel_0", "broom_0", "cube19"
g = np.linspace(-.0095, .0095, 11)
X, Y = [c.ravel() for c in np.meshgrid(g, g)]
S._D[CUBE] = np.concatenate([np.stack([np.full(X.size, .0095) * k if i == j else (X if j == (i + 1) % 3 else Y) for j in range(3)], 1) for i in range(3) for k in (-1, 1)])
PAN0 = np.eye(3)
BROOM0 = np.array([[0, 0, 1.], [-.11, -.994, 0], [.994, -.11, 0]])       # yaw 0: bristles towards +x
PAN_Z, CUBE_Z = .789, S.TABLE + .0095
SLOTS = [(-.045, -.060), (0., -.060), (.045, -.060), (-.026, -.010), (.026, -.010)]


class Policy(Base):
    rounds = 0

    def decide(self, obs):
        rgb = np.asarray(obs["vision"]["cam_head"]["color"]).astype(np.uint8)
        pan, broom, cubes = self.look(rgb)
        self.log(event="see", pan=pan, broom=broom, cubes=cubes)
        Q = kin.rot(2, pan[2])
        o = np.array([*pan[:2], PAN_Z])
        inside = lambda c: np.linalg.norm(((np.array([c[0], c[1], 0]) - o) @ Q)[:2] - (0, -.053)) < .085
        todo = [c for c in cubes if not inside(c)]
        if self.rounds == 0:
            self.used = 0
        self.rounds += 1
        need = broom[0] - pan[0] < .125
        if self.rounds > 4 or (not todo and not need) or self.now > 850:
            self.done = True
            return
        P = {"left": Path("left"), "right": Path("right")}
        P["left"].quick = P["right"].quick = True
        pan_pts, broom_pts = S.points(PAN) @ Q.T + o, S.points(BROOM) @ (kin.rot(2, broom[2]) @ BROOM0).T + [*broom[:2], .779]
        spots = [np.array(s) for s in SLOTS[len(cubes) - len(todo):]]
        for c in sorted(todo, key=lambda c: c[0]):                         # nearest to the pan first
            rest = [d for d in todo if d is not c]
            clouds = np.concatenate([pan_pts, broom_pts] + [S.points(CUBE) @ kin.rot(2, d[2]).T + [d[0], d[1], CUBE_Z] for d in rest])
            r = None
            for slot in (spots or [np.array([0, -.03])]) + [np.array([0., -.085])]:       # the first place in the pan that can be reached
                r = self.carry(P, c, o + Q @ [*slot, -.021 + .0095], pan[2], clouds)
                if r is not None:
                    spots = [s for s in spots if s is not slot]
                    break
            if r is None:
                self.log(event="no_plan", cube=c)
                continue
            P = r
            todo = rest
        if need:
            for skew in np.deg2rad((0, 15, -15, 28, -28)):              # hand not quite square to the handle when it lies far away
                r = self.move_broom(P, pan, broom, pan_pts, todo, skew)
                if r is not None:
                    break
            if r is None:
                self.log(event="no_plan_broom")
            else:
                P = r
        for p in P.values():
            if len(p):
                p.home()
        self.log(event="plan", steps=[len(p) for p in P.values()])
        if not any(len(p) for p in P.values()):
            self.done = True
        queue(self, *P.values())

    def carry(self, P, c, goal, yaw, clouds):
        """Right hand, left hand, or right then left with a stop on the table in between."""
        cube = Hold(np.array([c[0], c[1], CUBE_Z]), c[2], .0095, sides=4, tip=.0025)
        best = None
        for arm in ("right", "left"):
            r = pick_place(P[arm], P["left" if arm == "right" else "right"], cube, goal, yaw, clouds, free=True)
            if r is not None and (best is None or r[0] < best[0]):
                best = (r[0], {arm: r[1], "left" if arm == "right" else "right": r[2]})
        if best is not None:
            return best[1]
        for spot in ((.03, -.16), (.0, -.12), (.06, -.18), (.0, -.2), (.03, -.08), (.08, -.12), (-.05, -.18), (.04, .0), (.12, -.08), (.12, -.16), (.12, .0), (.09, .05), (.09, -.2)):
            if np.abs(clouds[:, :2] - spot).max(1).min() < .055:
                continue
            r = pick_place(P["right"], P["left"], cube, np.array([*spot, CUBE_Z]), np.pi / 4, clouds)
            if r is None:
                continue
            q = pick_place(r[2], r[1], Hold(np.array([*spot, CUBE_Z]), np.pi / 4, .0095, sides=4, tip=.0025), goal, yaw, clouds, free=True)
            if q is not None:
                return {"left": q[1], "right": q[2]}
        return None

    def move_broom(self, P, pan, broom, pan_pts, todo, skew=0.):
        B = kin.rot(2, broom[2])
        at = np.array([*broom[:2], .7775]) + B @ [-.012, -.005, 0]
        thing = Hold(at, broom[2] + skew, .014 + .008 * abs(skew), sides=2, tip=-.004)
        best = None
        for x in (.20, .25, .16, .30):
            if x - pan[0] < .15:
                continue
            for y in (-.08, -.15, 0.):
                for turn in np.deg2rad((0, 30, -30, 60, -60, 90, -90)):
                    w = broom[2] + turn
                    goal = np.array([x, y, .7785]) + kin.rot(2, w) @ [-.012, -.005, 0]
                    pts = S.points(BROOM)[::9] @ (kin.rot(2, w) @ BROOM0).T + [x, y, .779]
                    if any(np.abs(pts[:, :2] - c[:2]).max(1).min() < .03 for c in todo) or pts[:, 0].max() > .42:
                        continue
                    d = np.linalg.norm(pts[:, None, :2] - pan_pts[::40, None, :2].transpose(1, 0, 2), axis=2).min()
                    if d < .015:
                        continue
                    for arm in ("left", "right"):
                        r = pick_place(P[arm], P["left" if arm == "right" else "right"], thing, goal, w + skew, pan_pts, only=0, lift=.09)
                        if r is not None and (best is None or r[0] < best[0]):
                            best = (r[0], {arm: r[1], "left" if arm == "right" else "right": r[2]})
                    if best is not None:
                        return best[1]
        return None

    def look(self, rgb):
        fg = S.foreground(rgb) & S.SEEN
        fg[:75] = False
        fg = cv2.morphologyEx(np.uint8(fg), cv2.MORPH_CLOSE, np.ones((3, 3))) > 0
        h, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
        pale = soft = fg & (h > 20) & (h < 34) & (s < 165) & (s > 35)
        pale = cv2.morphologyEx(np.uint8(pale), cv2.MORPH_CLOSE, np.ones((7, 7))) > 0
        big = S.blobs(pale, 300)
        best = max((S.find(m, PAN, PAN0, yaws=np.deg2rad(np.arange(40, 141, 14)), z=PAN_Z, uv=uv, dyaw=np.deg2rad(7)) for a, uv, m in big[:2]), key=lambda f: f[3])
        pan = S.fit(pale, PAN, PAN0, best[:2], best[2], z=PAN_Z, step=.004, dyaw=np.deg2rad(2))
        left = pale & ~self.drawn(PAN, PAN0, pan, PAN_Z, 1)
        C = []
        for a, uv, m in S.blobs(left, 90)[:4]:                            # it may be partly behind a hand: try it shifted along its length too
            for w in np.deg2rad(np.arange(0, 360, 20)):
                R = kin.rot(2, w) @ BROOM0
                xy = S.place(BROOM, R, .779, uv)
                for d in (0, .035, -.035, .07, -.07, .10, -.10):
                    x, y = xy + d * np.array([np.cos(w), np.sin(w)])
                    if -.37 < x < .30 and -.26 < y < .16:
                        C.append((S.score(left, S.SEEN, BROOM, R, np.array([x, y, .779])), x, y, w))
        C.sort(reverse=True)
        broom = max((S.fit(left, BROOM, BROOM0, c[1:3], c[3], z=.779, step=.012, dyaw=np.deg2rad(8)) for c in C[:8]), key=lambda f: f[3])
        rest = fg & ~self.drawn(PAN, PAN0, pan, PAN_Z, 2) & ~self.drawn(BROOM, BROOM0, broom, .779, 3)
        inside = cv2.morphologyEx(np.uint8(fg & self.drawn(PAN, PAN0, pan, PAN_Z, 0) & ~(cv2.dilate(np.uint8((h > 20) & (h < 34) & (s < 165) & (s > 35)), np.ones((3, 3))) > 0)), cv2.MORPH_OPEN, np.ones((3, 3))) > 0
        rest |= inside
        cubes = []
        for _ in range(14):
            B = S.blobs(rest, 24)
            if not B or len(cubes) == 5:
                break
            if (B[0][2] & soft).sum() > .5 * B[0][0]:                    # a leftover of the pan or the brush
                rest &= ~B[0][2]
                continue
            f = S.find(B[0][2], CUBE, np.eye(3), yaws=np.deg2rad((0, 22, 45, 67)), z=CUBE_Z, uv=B[0][1], dyaw=np.deg2rad(11))
            if f is None:
                break
            if f[3] > (.35 if self.rounds == 0 else .6) and (.02 if self.rounds == 0 else -.4) < f[0] < .45 and -.27 < f[1] < .2:
                cubes.append(f)
            rest &= ~self.drawn(CUBE, np.eye(3), f, CUBE_Z, 2) & ~(B[0][2] if B[0][0] < 130 else np.zeros_like(rest))
        return pan, broom, cubes

    def drawn(self, name, R0, f, z, grow):
        m = np.zeros((480, 640), np.uint8)
        k, (c0, r0, c1, r1) = S.silhouette(name, kin.rot(2, f[2]) @ R0, np.array([f[0], f[1], z]))
        m[r0:r1, c0:c1] = k
        return cv2.dilate(m, np.ones((2 * grow + 1,) * 2)) > 0
