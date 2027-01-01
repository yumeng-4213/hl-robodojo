"""Installs every program into a temporary folder and imports it with its data files. Needs no simulator.

python tests/check_imports.py [part/parts]      e.g. 1/4 checks every fourth program, to run four at the same time
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from install import PROGRAMS, install  # noqa: E402

names = ["general"] + sorted(p.name for p in PROGRAMS.iterdir())
k, n = map(int, (sys.argv[1] if len(sys.argv) > 1 else "1/1").split("/"))
bad = 0
for w in names[k - 1::n]:
    with tempfile.TemporaryDirectory() as d:
        pkg = install(d, w)
        (Path(d) / "XPolicyLab").mkdir()                       # stands in for the real XPolicyLab
        (Path(d) / "XPolicyLab/__init__.py").touch()
        (Path(d) / "XPolicyLab/model_template.py").write_text("class ModelTemplate:\n    def __init__(self):\n        self.model = None\n")
        part = "mind" if w == "general" else f"tasks.{w}" if (pkg / "tasks").exists() else "policy"
        code = f"import importlib as i; i.import_module('{pkg.name}.model'); i.import_module('{pkg.name}.deploy').eval_one_episode_batch; i.import_module('{pkg.name}.{part}')"
        r = subprocess.run([sys.executable, "-c", code], cwd=d, capture_output=True, text=True, env=os.environ | {"HL_LOG": d + "/log", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
        bad += r.returncode != 0
        print("ok  " if r.returncode == 0 else "FAIL", w, "" if r.returncode == 0 else r.stderr.strip().splitlines()[-1], flush=True)
sys.exit(bad > 0)
