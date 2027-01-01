"""Board games in which the players put pieces on the cells of a grid by turns: read the board, choose a cell by the rules, put a piece there, wait for the other side."""
import itertools

import cv2
import numpy as np

from . import kin
from .base import ARMS, TABLE
from .hands import Solid
from .poles import prism

# name of the game -> cells along each side, how many in a row win
GAMES = {"tictactoe": (3, 3), "noughts": (3, 3), "gomoku": (15, 5)}
CELL = .001                      # metres per point of the picture from above
X0, X1, Y0, Y1 = -.34, .34, -.34, .26


def from_above(rgb, z=TABLE, cam=kin.HEAD):
    """What lies at height z, seen straight from above, 1 mm per point; row 0 is the near side."""
    x, y = np.meshgrid(np.arange(X0, X1, CELL), np.arange(Y0, Y1, CELL))
    uv = cam.project(np.stack([x, y, np.full(x.shape, z)], -1)).astype(np.float32)
    return cv2.remap(rgb, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR)


def find_grid(rgb, n=3, z=TABLE):
    """The lines that divide a board into n x n cells: (score, centre, cell size, yaw)."""
    top = cv2.GaussianBlur(from_above(rgb, z), (0, 0), 1.2)
    lab = cv2.cvtColor(top.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    thin = np.zeros(lab.shape[:2], np.float32)
    for c in range(3):                                             # narrow marks that differ from both sides
        thin = np.maximum(thin, np.maximum(cv2.morphologyEx(lab[..., c], cv2.MORPH_TOPHAT, k), cv2.morphologyEx(lab[..., c], cv2.MORPH_BLACKHAT, k)))
    thin = np.minimum(thin, 40.)
    h, w = thin.shape
    small = cv2.resize(thin, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)

    def search(img, yaws, sizes, step, box=None):
        best = (0., None)
        hh, ww = img.shape
        for yaw in yaws:
            R = cv2.getRotationMatrix2D((ww / 2, hh / 2), np.rad2deg(yaw), 1.)
            r = cv2.warpAffine(img, R, (ww, hh))
            for s in sizes:
                c = s / CELL / step
                L = int(round(n * c * .94))
                V, H = cv2.blur(r, (max(1, round(4 / step)), L)), cv2.blur(r, (L, max(1, round(4 / step))))
                off = [(i - n / 2) * c for i in range(1, n)]
                move = lambda a, dx, dy: cv2.warpAffine(a, np.float32([[1, 0, -dx], [0, 1, -dy]]), (ww, hh))
                lines = np.min([move(V, o, 0) for o in off] + [move(H, 0, o) for o in off], 0)
                inside = cv2.blur(r, (L, L))                         # a pattern all over is no board
                q = lines - 1.5 * inside
                if box is not None:
                    q = np.where(cv2.warpAffine(box, R, (ww, hh)) > 0, q, -9)
                j, i = np.unravel_index(int(q.argmax()), q.shape)
                if q[j, i] > best[0]:
                    back = cv2.invertAffineTransform(R) @ [i, j, 1.]
                    best = (float(q[j, i]), np.array([X0 + (back[0] + .5) * step * CELL, Y0 + (back[1] + .5) * step * CELL]), s, yaw)
        return best
    a = search(small, np.deg2rad(np.arange(-44, 46, 4)), np.arange(.03, .10, .003), 2)
    if a[1] is None:
        return None
    box = np.zeros((h, w), np.uint8)
    i, j = ((a[1] - [X0, Y0]) / CELL).astype(int)
    box[max(j - 12, 0):j + 13, max(i - 12, 0):i + 13] = 1
    b = search(thin, a[3] + np.deg2rad(np.arange(-4, 4.1, 1)), a[2] + np.arange(-.003, .0031, .0005), 1, box)
    return b if b[1] is not None else a


def cells(grid, n):
    """Centres of the cells, n x n x 2: first index from the near to the far side, second from left to right."""
    _, c, s, yaw = grid
    e, f = np.array([np.cos(yaw), np.sin(yaw)]), np.array([-np.sin(yaw), np.cos(yaw)])
    return np.array([[c + (i - (n - 1) / 2) * s * e + (j - (n - 1) / 2) * s * f for i in range(n)] for j in range(n)])


def choose(state, n, k):
    """state: n x n, 1 mine, -1 theirs, 0 free. Win if possible, else stop the other side, else the cell in the most open lines, the middle first."""
    free = [tuple(c) for c in np.argwhere(state == 0)]
    lines = []
    for j, i in itertools.product(range(n), range(n)):
        for dj, di in ((0, 1), (1, 0), (1, 1), (1, -1)):
            L = [(j + dj * m, i + di * m) for m in range(k)]
            if all(0 <= a < n and 0 <= b < n for a, b in L):
                lines.append(L)

    def worth(c):
        v = 0.
        for L in lines:
            if c in L:
                mine, theirs = sum(state[q] == 1 for q in L), sum(state[q] == -1 for q in L)
                if not theirs:
                    v += 1000. if mine == k - 1 else 4. ** mine
                elif not mine:
                    v += 200. if theirs == k - 1 else .9 * 4. ** theirs
        return v - .01 * np.hypot(c[0] - (n - 1) / 2, c[1] - (n - 1) / 2)
    return max(free, key=worth) if free else None


def won(state, k):
    """Whether one side has k in a row."""
    n = len(state)
    return any(all(0 <= j + dj * m < n and 0 <= i + di * m < n and state[j + dj * m, i + di * m] == w for m in range(k))
               for w in (1, -1) for j in range(n) for i in range(n) for dj, di in ((0, 1), (1, 0), (1, 1), (1, -1)))


TAKEN = .15                             # share of changed points that makes a cell taken


class Player:
    def board_height(self, grid, n):
        """How high the board's face is: the height at which the lines in a close picture lie where the head camera shows them."""
        _, c, s, yaw = grid
        w = self.watch(c, z=.02, need=.27)
        if w is None:
            return None
        arm = w[1]
        self.lower(arm, w[2], 1.)
        self.hold(arm, 1., 5)
        yield
        rgb, cam = self.picture(f"cam_{arm}_wrist"), kin.wrist(arm, np.asarray(self.obs["state"][f"{arm}_arm_joint_state"], float))
        if self.dump:
            np.savez_compressed(f"{self.dump}_t{self.t}_{arm}_board.npz", rgb=rgb, q=np.asarray(self.obs["state"][f"{arm}_arm_joint_state"], float))
        return sweep_height(self.whole_first, rgb, cam, c, n * s, arm)

    def taken_cells(self, bare, now, C, s, z):
        """Which cells show something that was not there on the empty board: n x n shares of changed points."""
        a, b = (cv2.cvtColor(cv2.GaussianBlur(from_above(p, TABLE + z), (0, 0), 1.5).astype(np.float32) / 255, cv2.COLOR_RGB2LAB) for p in (bare, now))
        d = np.linalg.norm(a - b, axis=2) > 12
        r = int(.38 * s / CELL)
        out = np.zeros(C.shape[:2])
        for j, i in np.ndindex(*out.shape):
            u, v = ((C[j, i] - [X0, Y0]) / CELL).astype(int)
            out[j, i] = d[max(v - r, 0):v + r + 1, max(u - r, 0):u + r + 1].mean()
        return out

    def stillness(self, longest=8):
        """Waits until two pictures in a row are the same."""
        last = None
        for _ in range(longest):
            p = cv2.GaussianBlur(cv2.resize(self.picture(), None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA), (3, 3), 0).astype(np.float32)
            if last is not None and (np.abs(p - last).max(2) > 14).sum() < 12:
                return
            last = p
            yield

    def their_turn(self, bare, C, s, z, before, longest=260):
        """Hands still until a new piece lies on the board and nothing moves any more. Returns the shares of changed points in the cells, or None."""
        t0, last, quiet, moved = self.t, None, 0, False
        while self.t - t0 < longest:
            yield
            p = cv2.GaussianBlur(cv2.resize(self.picture(), None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA), (3, 3), 0).astype(np.float32)
            still = last is not None and (np.abs(p - last).max(2) > 14).sum() < 12
            if self.dump and (self.t - t0) % 60 == 0:
                np.savez_compressed(f"{self.dump}_t{self.t}_wait.npz", rgb=self.picture(), seen=self.taken_cells(bare, self.picture(), C, s, z), moving=0 if last is None else (np.abs(p - last).max(2) > 14).sum())
            last, quiet = p, quiet + 1 if still else 0
            moved = moved or last is not None and not still and self.t - t0 > 12
            if quiet >= 2:
                q = self.taken_cells(bare, self.picture(), C, s, z)
                if ((q > TAKEN) & (before <= TAKEN)).any():
                    return q
            if quiet > 14 and not moved:                             # the other side does not begin: something is not as it should be
                return None
        return None

    def do_play(self, a, T, acts):
        n, k = GAMES[a.game]
        self.brisk = True                                           # flat things over a short way
        self.whole_first = bare = self.picture().copy()
        grid = find_grid(bare, n)
        self.log(event="board", grid=grid and [grid[0], *grid[1], grid[2], grid[3]])
        if grid is None or grid[0] < 6:
            self.log(event="cannot", do="play")
            return
        z = yield from self.board_height(grid, n)
        z = .01 if z is None else z
        grid = find_grid(bare, n, TABLE + z)
        s, C = grid[2], cells(grid, n)
        self.log(event="board", height=z, grid=[grid[0], *grid[1], grid[2], grid[3]])
        T = yield from self.scene()
        half = n * s / 2
        me = np.array([np.sin(grid[3]), -np.cos(grid[3])])                # from the board towards this side of the table
        mine = [t for t in self.loose(T) if (t.xy - grid[1]) @ me > half * .95 and max(t.axes[:2]) < 1.1 * s and t.area > 1e-4]
        size = np.median([t.area for t in mine]) if mine else 0
        mine = [t for t in mine if .4 * size < t.area < 2.5 * size]
        thick = .01                                                  # flat counters: held as low as the fingers go
        S = flat_alike(mine, thick)
        self.log(event="pieces", mine=[v.xy for v in S], size=[v.size for v in S], high=[v.height for v in S])
        self.home()
        yield
        state, seen = np.zeros((n, n), int), self.taken_cells(bare, self.picture(), C, s, z)
        if a.second:
            seen = (yield from self.their_turn(bare, C, s, z, seen))
        fails = 0
        while S and fails < 6:
            seen = self.taken_cells(bare, self.picture(), C, s, z) if seen is None else seen
            state[(state == 0) & (seen > TAKEN)] = -1
            c = choose(state, n, k)
            self.log(event="turn", state=state, seen=seen, cell=c)
            if c is None:
                break
            to = C[c]
            S.sort(key=lambda v: np.linalg.norm(v.xy - to))
            piece = next((v for v in S if self.move(v, to, 0., z1=z, near=[o for o in S if o is not v], near1=[], free_turn=True)), None)
            if piece is None:
                self.log(event="left_out", at=to)
                break
            self.trying = None                                          # whether it worked shows on the board
            self.home()
            yield
            yield from self.stillness()
            now = self.taken_cells(bare, self.picture(), C, s, z)
            self.log(event="placed", cell=c, seen=now)
            if now[c] <= TAKEN:                                            # not there: look at the pieces again
                fails += 1
                seen = now
                T = yield from self.scene()
                left = [t for t in self.loose(T) if (t.xy - grid[1]) @ me > half * .95 and .4 * size < t.area < 2.5 * size]
                S = flat_alike(left, thick) or S
                self.home()
                yield
                continue
            S = [v for v in S if v is not piece]
            state[c] = 1
            if not (state == 0).any() or won(state, k) and not a.full:
                break
            seen = yield from self.their_turn(bare, C, s, z, (state != 0) * 1.)
            if seen is None:
                self.log(event="no_answer")


def flat_alike(things, h):
    """Counters of one kind lie flat and are all alike: the shape and size most of them show holds for all, each around its own middle."""
    h, out = float(np.clip(h, .006, .02)), []
    P = [prism(t.mask, h) for t in things]
    if not P:
        return []
    ref = P[int(np.argsort([len(p) for p in P])[len(P) // 2])]
    ref = ref - ref.mean(0)
    for p in P:
        n = Solid(p.mean(0), ref, h)
        _, sz, w = cv2.minAreaRect(np.float32(ref * 1000))
        n.size, n.yaw, n.fit = (max(sz) / 1000, min(sz) / 1000), np.deg2rad(w), .9
        out.append(n)
    return out


def sweep_height(head, close, cam, c, width, arm):
    """Plane sweep: the height at which both pictures show the same marks around c."""
    from .mind import FINGERS
    own = cv2.dilate((FINGERS[..., ARMS.index(arm)] > 0).astype(np.uint8), np.ones((9, 9), np.uint8)) * 255
    best = []
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))

    def marks(p):
        g = cv2.cvtColor(cv2.GaussianBlur(p, (0, 0), 1.2).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
        t = np.max([np.maximum(cv2.morphologyEx(g[..., i], cv2.MORPH_TOPHAT, k), cv2.morphologyEx(g[..., i], cv2.MORPH_BLACKHAT, k)) for i in range(3)], 0)
        return cv2.GaussianBlur(np.minimum(t, 40), (0, 0), 1.5)
    yy, xx = np.mgrid[Y0:Y1:CELL, X0:X1:CELL]
    h, w = from_above(head).shape[:2]
    yy, xx = yy[:h, :w], xx[:h, :w]
    near = np.hypot(xx - c[0], yy - c[1]) < .6 * width
    for z in np.arange(0, .0605, .0025):

        P = np.stack([xx, yy, np.full(xx.shape, TABLE + z)], -1)
        uv = cam.project(P)
        ok = near & (cam.depth(P) > .05) & (uv[..., 0] > 8) & (uv[..., 0] < 631) & (uv[..., 1] > 8) & (uv[..., 1] < 471)
        ok &= from_above(cv2.merge([own] * 3), TABLE + z, cam)[..., 0] == 0
        if ok.sum() < 4000:
            continue
        a, b = marks(from_above(head, TABLE + z))[ok], marks(from_above(close, TABLE + z, cam))[ok]
        best.append((float(np.corrcoef(a, b)[0, 1]), z))
    if not best:
        return None
    i = int(np.argmax([b[0] for b in best]))
    sweep_height.log = best
    if best[i][0] < .35:
        return None
    if 0 < i < len(best) - 1:
        l, m, r = (best[i + d][0] for d in (-1, 0, 1))
        return float(best[i][1] + .0025 * .5 * (l - r) / min(l - 2 * m + r, -1e-6))
    return float(best[i][1])
