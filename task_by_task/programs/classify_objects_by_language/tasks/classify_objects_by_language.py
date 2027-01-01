"""classify_objects_by_language: read which kind goes into which basket, recognise the things by their meshes, sort them."""
import re

from ..base import ASIDE
from ..sorter import Sorter, group, region  # noqa: F401

KINDS = {"watch": ["watch"], "car": ["car"], "wooden_toy": ["wooden"], "pepper": ["pepper"], "chocolate_bar": ["chocolate"]}
NAMES = [f"watch_{i}" for i in range(4, 8)] + [f"car_{i}" for i in range(10, 16)] + [f"wooden_toy_{i}" for i in range(5)] + [f"pepper_{i}" for i in range(3)] + [f"chocolate_bar_{i}" for i in range(5)]


def parse(text):
    """{kind: basket number} from the words before 'left basket', 'middle basket', 'right basket'."""
    t, out, at = text.lower().replace("_", " "), {}, 0
    for i, w in sorted(((i, w) for i, w in enumerate(("left", "middle", "right"))), key=lambda v: t.find(v[1] + " basket")):
        e = t.find(w + " basket")
        if e < 0:
            continue
        part = t[at:e]
        at = e + len(w) + 7
        for k, keys in KINDS.items():
            if any(q in part for q in keys):
                out[k] = i
    return out


class Policy(Sorter):
    REST = ASIDE          # in front of the table a waiting arm is in the way of the other one
    where = None

    def assign(self, F, obs):
        return [self.where.get(group(f["name"])) for f in F]

    def names(self):
        return [n for n in NAMES if group(n) in self.where] or NAMES

    def decide(self, obs):
        if self.where is None:
            s = obs.get("instruction", "")
            self.where = parse(s if isinstance(s, str) else str(s))
            self.log(event="words", text=str(s), where=self.where)
        super().decide(obs)
