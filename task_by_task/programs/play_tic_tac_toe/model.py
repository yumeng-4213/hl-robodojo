"""XPolicyLab adapter: one independent hand-written policy object per simulated env. No neural network."""
import importlib
import os
import pickle
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from XPolicyLab.model_template import ModelTemplate

LOG = Path(os.environ.get("HL_LOG", "/tmp/hl_robodojo"))
PROBE = os.environ.get("HL_PROBE") == "1"
CHUNK = 5


class Model(ModelTemplate):
    def __init__(self, cfg):
        super().__init__()
        LOG.mkdir(parents=True, exist_ok=True)
        self.batch = -1
        self.pol, self.obs, self.first = {}, {}, {}
        os.environ.setdefault("HL_PROCS", "20")
        from . import things
        if os.environ.get("HL_TASK"):
            importlib.import_module(f".tasks.{os.environ['HL_TASK']}", __package__)
        things.spread(abs, [1, 2])          # start the helper processes before there are threads
        self.threads = ThreadPoolExecutor(3)          # a few robots plan at the same time

    def reset(self):
        self.batch += bool(self.first) or self.batch < 0  # reset may be called twice per batch
        self.pol, self.obs, self.first = {}, {}, {}

    def update_obs_batch(self, obs_list):
        self.obs = {}
        for i, o in enumerate(obs_list):
            e = int(o.get("env_idx", i))
            self.obs[e] = o
            if e not in self.first:
                self.first[e] = True
                with open(LOG / f"first_b{self.batch:02d}_e{e}.pkl", "wb") as f:
                    pickle.dump({"rgb": {k: np.asarray(v["color"]) for k, v in o["vision"].items()},
                                 "state": {k: np.asarray(v, float) for k, v in o["state"].items()}, "keys": sorted(o), "text": {k: v for k, v in o.items() if isinstance(v, (str, list, tuple))}}, f)

    def get_action_batch(self, env_idx_list=None):
        if PROBE:
            return []
        Policy = importlib.import_module(f".tasks.{'look' if os.environ.get('HL_PROBE') == '2' else os.environ['HL_TASK']}", __package__).Policy
        for e in self.obs:
            if e not in self.pol:
                self.pol[e] = Policy(log=open(LOG / f"log_b{self.batch:02d}_e{e}.jsonl", "a", buffering=1))
        if (not env_idx_list or 0 in list(env_idx_list)) and all(self.pol[e].finished for e in self.obs):
            return []  # every remaining episode is done: stop early
        which = list(range(len(self.obs))) if env_idx_list is None else [int(i) for i in env_idx_list]          # places in the last list of observations
        keys = list(self.obs)
        if 0 in which:
            self.save()
            self.jobs = {k: self.threads.submit(self.pol[k].act, self.obs[k], CHUNK) for k in keys}
        return [self.jobs[keys[i]].result() for i in which]

    def save(self):
        """HL_SAVE=n: keep a head picture every n calls (for looking at practice runs)."""
        n = int(os.environ.get("HL_SAVE", 0))
        self.calls = getattr(self, "calls", -1) + 1 if getattr(self, "saved", None) == self.batch else 0
        self.saved = self.batch
        if n and self.calls % n == 0:
            import cv2
            (LOG / "pic").mkdir(exist_ok=True)
            for e, o in self.obs.items():
                cv2.imwrite(str(LOG / "pic" / f"b{self.batch:02d}_e{e}_{self.calls * CHUNK:04d}.png"), np.asarray(o["vision"]["cam_head"]["color"]).astype(np.uint8)[..., ::-1])

    def update_obs(self, obs):
        self.update_obs_batch([obs])

    def get_action(self):
        return self.get_action_batch()[0]
