"""Put a program into a RoboDojo checkout as an XPolicyLab policy.

python scripts/install.py <policy folder> general          -> <policy folder>/GenKit
python scripts/install.py <policy folder> <task>|all       -> <policy folder>/HL_<task>
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROGRAMS, DATA = ROOT / "task_by_task/programs", ROOT / "task_by_task/data"


def install(target, what):
    out = Path(target) / ("GenKit" if what == "general" else f"HL_{what}")
    if out.exists():
        raise SystemExit(f"{out} exists already; remove it first")
    shutil.copytree(ROOT / "general/GenKit" if what == "general" else PROGRAMS / what, out, ignore=shutil.ignore_patterns("__pycache__"))
    if what != "general":
        for f in json.loads((DATA / "needed.json").read_text())[what]:          # files that several programs share
            (out / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(DATA / f, out / f)
    yml = out / "deploy.yml"
    yml.write_text("\n".join(f"policy_name: {out.name}" if l.startswith("policy_name:") else l for l in yml.read_text().splitlines()) + "\n")
    return out


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    for w in sorted(p.name for p in PROGRAMS.iterdir()) if sys.argv[2] == "all" else [sys.argv[2]]:
        print(install(sys.argv[1], w))
