#!/usr/bin/env python3
"""`python -m tools.place_sweep --grasp side`, restricted to ONE origin cell.

The CLI sweeps every ordered pair (72 per object; ~110 s per pair here, so
144 pairs for two objects is ~45 min at 6 processes).  This calls the CLI's own
`sweep_one` / `report` / `reachable_cells` unchanged for origin -> every other
reachable cell only.

    sweep_from.py --origin r2c2 --objects part221_a,part220_a --out R.md --json R.json --sha SHA [--procs N]
"""
import argparse
import json
import multiprocessing as mp
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
import tools.place_sweep  # noqa: E402,F401  (adds src/, native_mujoco/, tests/unit)
from tools.place_sweep.__main__ import SCENE, _job, report, reachable_cells  # noqa: E402


def main():
    from reachy_ai.scene.awareness import SceneModel
    p = argparse.ArgumentParser()
    p.add_argument("--origin", required=True)
    p.add_argument("--objects", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--json", required=True)
    p.add_argument("--sha", default="")
    p.add_argument("--procs", type=int, default=4)
    a = p.parse_args()
    cells = reachable_cells(SceneModel.from_yaml(SCENE))
    origin = f"cell_{a.origin}"
    jobs = [(o, origin, d, "side") for o in a.objects.split(",") for d in cells if d != origin]
    rows = []
    with mp.Pool(a.procs) as pool:
        for r in pool.imap(_job, jobs):
            rows.append(r)
            print(f"{r['object']} {r['from']}->{r['to']}: "
                  f"{('FEASIBLE ' + str(r.get('used'))) if r['feasible'] else r['at'] + ' ' + r['stage'] + ': ' + r['reason']}"
                  f" ({r['seconds']} s)", flush=True)
    pathlib.Path(a.out).write_text(report(rows, a.sha, len(cells)))
    pathlib.Path(a.json).write_text(json.dumps(rows, indent=1, default=str))


if __name__ == "__main__":
    main()
