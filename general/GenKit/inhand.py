"""How does a thing sit in the hand? Fingers that close on a wall turn it. So before its opening is led over something, it is held up with the opening towards the eye:
what can be seen through it looks as it did before, and is shut in all round by the thing itself."""
import cv2
import numpy as np

from . import kin
from .base import ARMS, solve

Z = np.array([0, 0, 1.])


def opening(now, before, uv, k, fits=lambda c: True):
    """The place in the picture where one sees through a thing: (its middle, its width, its area) or None. uv: where it should be, k: pixels to the metre there.
    Where it should be first; then further away, as the thing may have turned in the hand; then with an eye for small differences, as the thing may look much like what is behind it. fits: can it be at this place at all? Asked from the second look on."""
    for n, (reach, light, tint) in enumerate(((.045, 30, 8), (.10, 30, 8), (.045, 16, 5), (.10, 16, 5), (.10, 9, 3.5))):
        o = opening_(now, before, uv, k, reach, light, tint, fits if n else lambda c: True)
        if o is not None:
            return o
    return None


def opening_(now, before, uv, k, reach, light, tint, fits):
    a = [cv2.GaussianBlur(cv2.cvtColor(p, cv2.COLOR_RGB2LAB).astype(np.float32), (0, 0), .8) for p in (now, before)]
    d = np.abs(a[0] - a[1])
    same = (d[..., 0] < light) & (np.maximum(d[..., 1], d[..., 2]) < tint)
    w = int((reach + .03) * k)
    x0, y0 = max(int(uv[0]) - w, 0), max(int(uv[1]) - w, 0)
    m = same[y0:y0 + 2 * w, x0:x0 + 2 * w].astype(np.uint8)
    if min(m.shape) < 20:
        return None
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, connectivity=4)
    best = None
    for i in range(1, n):
        x, y, a_, b_, area = st[i]
        if x == 0 or y == 0 or x + a_ >= m.shape[1] or y + b_ >= m.shape[0] or area < (.009 * k) ** 2 or area > (.055 * k) ** 2:
            continue
        one = cv2.copyMakeBorder((lab == i).astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT)
        r = float(cv2.distanceTransform(one, cv2.DIST_L2, 5).max()) / k
        c = cen[i] + (x0, y0)
        off = float(np.linalg.norm(c - uv)) / k
        if r < .004 or off > reach or not fits(c):
            continue
        v = off - 2. * min(r, .012)
        if best is None or v < best[0]:
            best = v, c, 2 * r, area / k ** 2
    return best and best[1:]


class InHand:
    def show_pose(self, arm, e, ax, starts, down, most=1.35):
        """A pose of the hand from which the head camera looks through the opening. e: the opening seen from the fingertips, ax: its axis (both in the hand's axes), down: in the same axes, the ways that were downward so far."""
        C = kin.HEAD.pos
        side = np.sign(kin.BASE[arm][0])
        S = [np.array([x, y, z]) for x in side * np.array([.0, .10, .20, .30]) for y in (-.28, -.20, -.12, -.04, .04) for z in (.90, .97, 1.04, 1.11)]
        P, M, X = [], [], []
        for s in S:
            v = C - s
            n = np.linalg.norm(v)
            uv = kin.HEAD.project(s[None])[0]
            if not .25 < n < .62 or not (60 < uv[0] < 580 and 60 < uv[1] < 400):
                continue
            v = v / n
            for sg in (1, -1):
                a = sg * ax                                         # this goes to v, then any turn about it
                b = np.cross(a, Z if abs(a[2]) < .9 else np.array([1., 0, 0]))
                b /= np.linalg.norm(b)
                A = np.stack([a, b, np.cross(a, b)], 1)
                u = np.cross(v, Z)
                u /= np.linalg.norm(u)
                for t in np.arange(0, 2 * np.pi, np.pi / 12):
                    w = u * np.cos(t) + np.cross(v, u) * np.sin(t)
                    R = np.stack([v, w, np.cross(v, w)], 1) @ A.T
                    P.append(s - R @ e)
                    M.append(R)
                    X.append(s)
        P, M, X = np.array(P), np.array(M), np.array(X)
        tilt = np.max([np.arccos(np.clip(-(M @ d)[:, 2], -1, 1)) for d in down], 0)
        i = np.flatnonzero((tilt < most) & (P[:, 2] > .86))
        if not len(i):
            return None
        P, M, X, tilt = P[i], M[i], X[i], tilt[i]
        q, ok = solve(arm, P, M, starts)
        ok = np.asarray(ok) & (np.abs(q).max(1) < 3.1)
        i = np.flatnonzero(ok)
        if not len(i):
            return None
        P, M, X, tilt, q = P[i], M[i], X[i], tilt[i], q[i]
        J, w, tip, R = kin.chains(arm, q)
        J = np.concatenate([J] + [(tip - R[:, :, 0] * b)[:, None] for b in (0., .03, .06)], 1)
        w = np.r_[w, np.full(3, .02)]
        l = C - X                                                  # nothing of the arm in the line of sight
        t = np.clip(((J - X[:, None]) * l[:, None]).sum(2) / (l ** 2).sum(1)[:, None], .0, 1)
        sight = (np.linalg.norm(J - X[:, None] - t[..., None] * l[:, None], axis=2) - w).min(1)
        room = self.clear_of(arm, q, 0., None)
        near = np.linalg.norm(J - C, axis=2).min(1)
        cost = .6 * np.abs(q - starts[0]).max(1) + .6 * np.abs(q - starts[1]).max(1) + .8 * tilt + 30 * np.clip(.035 - sight, 0, None) + 20 * np.clip(.05 - room, 0, None) + 8 * np.clip(.22 - near, 0, None) + 1.2 * np.linalg.norm(l, axis=1)
        cost = np.where((sight > .012) & (room > .015) & (near > .12), cost, np.inf)
        j = int(cost.argmin())
        self.log(event="show", arm=arm, ways=len(i), cost=float(cost[j]), at=X[j], sight=float(sight[j]), room=float(room[j]), tilt=float(np.rad2deg(tilt[j])), far=float(np.linalg.norm(l[j])))
        return (q[j], P[j], M[j], X[j]) if np.isfinite(cost[j]) else None

    def regard(self, g):
        """Hold it up, see where its opening is in the hand, and lead it over the arm accordingly. "gone": the hand is empty, "unseen": no opening where one should be."""
        arm, m, M1 = g["arm"], g["thing"], g["M1"]
        self.line(arm, g["p0"] + [0, 0, g["up"]], g["M0"], 0., .016)
        e0 = M1.T @ (g["on"] - g["way"][2])                                         # the opening as the plan has it, seen from the fingertips
        e = e0 + M1.T @ g["R1"] @ np.array([g["sag"], 0, 0])
        ax = M1.T @ g["R1"][:, 1]
        loose = g["half"] >= .02                                                     # round its body with the fingers nearly wide open: not far over, and slowly
        s = self.show_pose(arm, e, ax, [g["ql"], g["q"][0]], [g["M0"].T @ -Z, M1.T @ -Z], .85 if loose else 1.35)
        if s is None:
            return
        held = (g["M0"].T @ (np.r_[m["xy"], .765 + .5 * m["h"]] - g["p0"]), max(m["r"], .5 * m["h"]))
        self.route(arm, s[0], 0., held, .08 if loose else .11)
        self.hold(arm, 0., 4)
        yield
        g["shown"] = True
        self.keep_look(arm, "show")
        if not self.still_held(g):
            return "gone"
        q = np.asarray(self.obs["state"][f"{arm}_arm_joint_state"], float)
        p, M, *_ = kin.fk(arm, q)
        X = p + M @ e
        now = self.picture()
        cam = kin.HEAD
        uv = cam.project(X[None])[0]
        k = float(np.linalg.norm(cam.project((X + np.cross(M @ ax, Z) / max(np.linalg.norm(np.cross(M @ ax, Z)), 1e-6) * .02)[None])[0] - uv)) / .02
        a, far = M @ ax, cam.pos

        def there(c):
            """Where a place in the picture is, seen from the fingertips, if it is on the plane of the handle."""
            ray = np.asarray(cam.unproject(np.asarray(c, float)[None], .765)[0]) - far
            return M.T @ (far + ray * float((X - far) @ a) / float(ray @ a) - p)

        flat = abs(ax[1]) > .8                                                         # the fingers close along the axis of the opening
        on_ = [0, 2] if flat else [0, 1, 2]

        def turns(c):
            """Between two fingers it can only turn about the line from one to the other: the opening stays as far from that as it was."""
            return -.024 < np.linalg.norm(there(c)[on_]) - np.linalg.norm(e[on_]) < .010 and (flat or np.linalg.norm(there(c) - e) < .045)
        o = opening(now, self.clean_, uv, k, turns)
        if o is None:
            self.log(event="no_opening", at=uv, scale=k)
            return "unseen"
        c, wide, area = o
        v = there(c) - e
        t = float(np.arctan2(e[0], e[2]) - np.arctan2((e + v)[0], (e + v)[2]))                          # so far it has turned about the line between the fingers
        t = float((t + np.pi) % (2 * np.pi) - np.pi) if flat and np.linalg.norm(v) > .02 else 0.
        self.log(event="opening", expected=uv, seen=c, off=v, wide=wide, area=area, turned=np.rad2deg(t))
        for w in (t, 0.) if t else (0.,):                                                # the hand turned back by as much, or if it cannot, the thing aslant
            N = M1 @ kin.rot(1, w)
            new = [x + M1 @ e0 - N @ (e + v) for x in g["way"]]
            q, prev = [], g["q"][0]
            for x in new:
                r, ok = solve(arm, [x], [N], [prev])
                if not ok[0] or np.abs(r[0] - prev).max() > ((1.6 if w else .8) if not q else 1.2):
                    break
                q.append(r[0])
                prev = r[0]
            if len(q) == len(new) and (not w or self.clear_of(arm, np.array(q), 0., None).min() > -.004):
                g["way"], g["q"], g["M1"] = new, q, N
                return
        self.log(event="not_there", at=new[0])
        if np.linalg.norm(v) > .02:
            return "unseen"

    def keep_look(self, arm, what):
        if self.dump:
            np.savez_compressed(f"{self.dump}_t{self.t}_{arm}_{what}.npz", rgb=self.picture(f"cam_{arm}_wrist"), head=self.picture(), q=np.asarray(self.obs["state"][f"{arm}_arm_joint_state"], float))
