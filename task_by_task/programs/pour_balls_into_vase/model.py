"""XPolicyLab adapter: one independent hand-written policy object per simulated env. No neural network."""
import ctypes
import importlib
import multiprocessing
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from XPolicyLab.model_template import ModelTemplate

LOG = Path(os.environ.get("HL_LOG", "/tmp/hl_robodojo"))
PROBE = os.environ.get("HL_PROBE") == "1"
CHUNK = 5
WORKERS = 10


def end_with_parent():
    ctypes.CDLL("libc.so.6").prctl(1, 9)  # helper processes stop when the server stops


def think(pol, obs):
    pol.prepare(obs)
    return pol


class Model(ModelTemplate):
    pool = None

    def __init__(self, cfg):
        super().__init__()
        LOG.mkdir(parents=True, exist_ok=True)
        self.batch = -1
        self.pol, self.obs, self.first = {}, {}, {}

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
        if all(self.pol[e].finished for e in self.obs):
            return []  # every remaining episode is done: stop early
        busy = [e for e in self.obs if not self.pol[e].queue and not self.pol[e].done]
        if len(busy) > 1:  # think about several episodes at once
            if self.pool is None:
                self.pool = ProcessPoolExecutor(WORKERS, mp_context=multiprocessing.get_context("fork"), initializer=end_with_parent)
            jobs = {e: self.pool.submit(think, self.pol[e], self.obs[e]) for e in busy}
            for e, j in jobs.items():
                old, new = self.pol[e], j.result()
                for line in new.lines:
                    old.log_f.write(line)
                new.log_f, new.lines = old.log_f, None
                self.pol[e] = new
        return [self.pol[e].act(o, CHUNK) for e, o in self.obs.items()]

    def update_obs(self, obs):
        self.update_obs_batch([obs])

    def get_action(self):
        return self.get_action_batch()[0]
