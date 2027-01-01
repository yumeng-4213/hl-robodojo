"""XPolicyLab adapter: one independent hand-written policy object per simulated env. No neural network."""
import importlib
import multiprocessing
import os
import pickle
import time
import traceback
from pathlib import Path

import numpy as np

from XPolicyLab.model_template import ModelTemplate

LOG = Path(os.environ.get("HL_LOG", "/tmp/hl_robodojo"))
PROBE = os.environ.get("HL_PROBE") == "1"
CHUNK = 5


def work(pipe, Policy, path, parent):
    """One simulated env: its policy lives in its own process, so that long planning in several envs runs side by side."""
    try:
        pol, still = Policy(log=open(path, "a", buffering=1)), None
        while True:
            while not pipe.poll(5):
                if os.getppid() != parent:
                    os._exit(0)
            o = pipe.recv()
            if o is None:
                break
            if still is None:
                try:
                    a = pol.act(o, CHUNK)
                    last, over = a[-1], bool(pol.finished)
                except Exception:
                    pol.log(event="crash", text=traceback.format_exc())      # this arm stands still from now on, the other envs go on
                    print(traceback.format_exc(), flush=True)
                    still = [last] * CHUNK
            pipe.send((a, over) if still is None else (still, True))
    except (EOFError, BrokenPipeError):
        pass
    except Exception:
        pipe.send((traceback.format_exc(), None))
    os._exit(0)


class Model(ModelTemplate):
    def __init__(self, cfg):
        super().__init__()
        LOG.mkdir(parents=True, exist_ok=True)
        self.batch = -1
        if not PROBE:
            importlib.import_module(f".tasks.{os.environ.get('HL_TASK', 'look')}", __package__)   # load everything now: later edits must not reach a running test
        self.pol, self.obs, self.first, self.over = {}, {}, {}, {}

    def reset(self):
        self.batch += bool(self.first) or self.batch < 0  # reset may be called twice per batch
        for pipe, p in self.pol.values():
            try:
                pipe.send(None)
            except OSError:
                pass
            p.join(5)
            if p.is_alive():
                p.terminate()
            pipe.close()
        self.pol, self.obs, self.first, self.over = {}, {}, {}, {}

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
        Policy = importlib.import_module(f".tasks.{dict([('2', 'look'), ('3', 'wlook')]).get(os.environ.get('HL_PROBE'), os.environ['HL_TASK'])}", __package__).Policy
        for e in self.obs:
            if e not in self.pol:
                fork = multiprocessing.get_context("fork")
                pipe, end = fork.Pipe()
                p = fork.Process(target=work, args=(end, Policy, LOG / f"log_b{self.batch:02d}_e{e}.jsonl", os.getpid()), daemon=True)
                p.start()
                end.close()
                self.pol[e] = pipe, p
        if all(self.over.get(e) for e in self.obs):
            return []  # every remaining episode is done: stop early
        for e, o in self.obs.items():
            self.pol[e][0].send(o)
        out = []
        for e in self.obs:
            a, self.over[e] = self.pol[e][0].recv()
            if isinstance(a, str):
                raise RuntimeError(f"env {e}: {a}")
            out.append(a)
        return out

    def update_obs(self, obs):
        self.update_obs_batch([obs])

    def get_action(self):
        return self.get_action_batch()[0]
