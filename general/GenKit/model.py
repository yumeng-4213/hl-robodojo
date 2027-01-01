"""XPolicyLab adapter: one general policy object per simulated env. It is given pictures, joint positions and the short instruction, nothing else."""
import multiprocessing
import os
import pickle
import time
import traceback
from pathlib import Path

import cv2
import numpy as np

from XPolicyLab.model_template import ModelTemplate

from .mind import Policy

LOG = Path(os.environ.get("HL_LOG", "/tmp/genkit"))
CHUNK = 5
_A = cv2.imread(os.path.join(os.path.dirname(__file__), "robot_mask.png"), cv2.IMREAD_UNCHANGED)     # where the parked arms hide the table, and their white shells
SEE, SHELL, CLEAR = _A[..., 0] > 0, _A[..., 1] > 0, _A[..., 2] > 0


def think(pipe, name, e):
    """One env's policy, in a process of its own: they all think at the same time."""
    import cv2
    cv2.setNumThreads(2)                                    # one of many at work side by side
    p = Policy(open(LOG / f"log_{name}.jsonl", "a", buffering=1), SEE, SHELL, CLEAR)
    p.dump = str(LOG / f"wrist_{name}")
    while True:
        try:
            o = pipe.recv()
        except EOFError:
            return
        if o is None:
            return
        began = time.time()
        try:
            out = p.act(o, CHUNK)
        except Exception as x:                  # a failed idea must not stop the other envs: go home
            traceback.print_exc()
            p.log(event="error", what=repr(x))
            p.queue, p.gen, p.trying, p.grasp, p.mend = [], iter(()), None, None, None
            p.home()
            out = p.act(o, CHUNK)
        if time.time() - began > 10:
            p.log(event="thought", seconds=round(time.time() - began, 1))
        pipe.send((out, p.finished))


class Mind:
    def __init__(self, name, e):
        c = multiprocessing.get_context("fork")
        self.pipe, far = c.Pipe()
        self.proc = c.Process(target=think, args=(far, name, e), daemon=True)
        self.proc.start()
        far.close()
        self.finished = False

    def close(self):
        try:
            self.pipe.send(None)
        except OSError:
            pass
        self.proc.join(5)
        if self.proc.is_alive():
            self.proc.kill()


class Model(ModelTemplate):
    def __init__(self, cfg):
        super().__init__()
        LOG.mkdir(parents=True, exist_ok=True)
        self.batch, self.pol, self.obs = -1, {}, {}

    def reset(self):
        self.batch += bool(self.pol) or self.batch < 0
        for p in self.pol.values():
            p.close()
        self.pol, self.obs = {}, {}

    def update_obs_batch(self, obs_list):
        self.obs = {}
        for i, o in enumerate(obs_list):
            e = int(o.get("env_idx", i))
            self.obs[e] = {"vision": o["vision"], "state": o["state"], "instruction": o["instruction"]}
            if e not in self.pol:
                self.pol[e] = Mind(f"b{self.batch:02d}_e{e}", e)
                with open(LOG / f"first_b{self.batch:02d}_e{e}.pkl", "wb") as f:
                    pickle.dump({"rgb": {k: np.asarray(v["color"]) for k, v in o["vision"].items()}, "state": {k: np.asarray(v, float) for k, v in o["state"].items()}, "text": {"instruction": o["instruction"]}}, f)

    def get_action_batch(self, env_idx_list=None):
        if all(self.pol[e].finished for e in self.obs):
            return []
        out = []
        for e, o in self.obs.items():
            self.pol[e].pipe.send(o)
        for e in self.obs:
            a, self.pol[e].finished = self.pol[e].pipe.recv()
            out.append(a)
        return out

    def update_obs(self, obs):
        self.update_obs_batch([obs])

    def get_action(self):
        return self.get_action_batch()[0]
