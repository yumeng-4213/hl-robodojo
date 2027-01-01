"""push_T: slide the T-shaped block along the table onto the gray T, gripped across its stem and never lifted."""
import numpy as np

from .. import shape
from ..base import ARMS, TABLE
from .swap_T import Policy as SwapT


def colours(rgb, more=0):
    a = rgb.astype(float)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    red = (r > 120) & (b > .75 * g) & (r > 1.6 * g)
    grey = (a.max(2) - a.min(2) < (45, 60, 75)[more]) & (a.max(2) > 60) & (r < (1.35, 1.6, 1.9)[more] * b)
    return red, grey


def find(mask, see, name, z):
    """(x, y, yaw, score) of the best matching piece of the mask."""
    best = None
    for m, u, v, n in shape.blobs(mask & see, 60)[:6]:
        p = shape.Head.unproject(np.array([u, v]), z)[:2]
        if not (abs(p[0]) < .5 and -.33 < p[1] < 0):
            continue
        f = shape.fit(mask, see, name, *p, z, np.deg2rad(np.arange(0, 360, 15)))
        if best is None or f[0] > best[3]:
            best = f[1], f[2], f[3], f[0]
    return best


class Policy(SwapT):
    TIP, DROP, CARRY, BACK, MARGIN = .010, 0., .001, .045, .014
    HOLD = (3, 7, 3, 3, 6)
    look, tries, SPEED = False, 0, .012

    def decide(self, obs):
        if not self.look:
            self.look = True
            self.aside()
            return
        rgb = np.asarray(obs["vision"]["cam_head"]["color"]).astype(np.uint8)
        fg, see = shape.foreground(rgb, True, 20)
        red, grey = colours(rgb)
        t = find(red & fg, see, "t", TABLE + .0075)
        if self.tries == 0:
            self.pad = find(grey & fg & ~red, see, "t_pad", TABLE)
            for more in (1,):                                                  # near the edge of the table the pad looks browner
                if self.pad is None or self.pad[3] < .75:
                    p = find(colours(rgb, more)[1] & shape.foreground(rgb, True, (20, 14, 10)[more])[0] & ~red, see, "t_pad", TABLE)
                    if p and (self.pad is None or p[3] > self.pad[3]):
                        self.pad = p
        self.log(event="see", t=t, pad=self.pad)
        if t is None or self.pad is None or self.tries >= 3:
            self.finish()
            return
        g = self.pad
        off = np.hypot(t[0] - g[0], t[1] - g[1]), abs((t[2] - g[2] + np.pi) % (2 * np.pi) - np.pi)
        if self.tries and off[0] < .0045 and off[1] < np.deg2rad(4.5):
            self.finish()
            return
        self.tries += 1
        a, b = (np.array(t[:2]), t[2]), (np.array(g[:2]), g[2])
        self.arm = None
        keep = list(self.queue)
        if self.shift(*a, *b, (), ()) is None:
            best = None
            S = [(np.linalg.norm(np.array(s) - a[0]) + np.linalg.norm(np.array(s) - b[0]) + .1 * abs(e), s, e) for s in ((0, -.15), (0, -.22), (.08, -.17), (-.08, -.17), (0, -.1)) for e in np.deg2rad([0, 45, -45, 90, -90, 135, -135, 180])]
            for n, (c, s, e) in enumerate(sorted(S, key=lambda v: v[0])):
                self.queue, self.arm = list(keep), None
                if self.shift(*a, np.array(s), a[1] + e, (), ()) and self.shift(np.array(s), a[1] + e, *b, (), ()):
                    if best is None or len(self.queue) < len(best[0]):
                        best = self.queue, self.arm, s, e
                if best and n > 12:
                    break
            if best is None:
                self.log(event="no_plan")
                self.queue = keep
                self.finish()
                return
            self.queue, self.arm = best[:2]
            self.log(event="via", spot=best[2], extra=np.rad2deg(best[3]))
        self.log(event="plan", arm=self.arm, steps=len(self.queue))
        self.aside(self.arm)

    def finish(self):
        self.home(*ARMS)
        self.done = True
