"""Run every case in selftest/ and compare with its closed-form answer.

    uv run --project <skill dir> python <skill dir>/scripts/selftest.py

Run this after installing the environment or changing a script. The fixtures are
real SolidCraft exports (STEP, URDF + STL), so it also covers the import paths.
Exit code 0 only when every case passes.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CASES = sorted((HERE.parent / "selftest").glob("*/sim_spec.json"))


def main() -> int:
    bad = 0
    for spec in CASES:
        p = subprocess.run([sys.executable, str(HERE / "run.py"), str(spec), "--no-render"],
                           capture_output=True, text=True)
        name = spec.parent.name
        if p.returncode == 2 or not p.stdout.strip().startswith("{"):
            bad += 1
            print(f"FAIL {name}: {p.stderr.strip().splitlines()[-1] if p.stderr.strip() else 'no output'}")
            continue
        out = json.loads(p.stdout)
        bad += 0 if out["ok"] else 1
        print(f"{'ok  ' if out['ok'] else 'FAIL'} {name}  ({out['seconds']} s)")
        for c in out["checks"]:
            print(f"       {c['quantity']}: {c['simulated']:.6g} vs analytic {c['analytic']:.6g} "
                  f"({100 * c['rel_error']:.2f} %)")
        for f in out["failed"]:
            if "name" in f:
                print(f"       failed: {f['name']} = {f['value']} (need {f['criterion']})")
    print(f"{len(CASES) - bad}/{len(CASES)} cases passed")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
