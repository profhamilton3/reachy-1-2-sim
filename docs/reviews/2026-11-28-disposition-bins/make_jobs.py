#!/usr/bin/env python3
"""Job lists for docs/reviews/2026-10-19-side-on-grasp-180/fly_batch.py (unchanged).

    make_jobs.py OBJECT_ID ORIGIN|all > jobs.json

Every row is one `tools.place_sweep.fly.fly` call, grasp="side", yaw 0, empty board.
"""
import json
import sys

CELLS = [f"r{r}c{c}" for r in (1, 2, 3) for c in (1, 2, 3)]
oid, origin = sys.argv[1], sys.argv[2]
origins = CELLS if origin == "all" else [origin]
jobs = [dict(oid=oid, origin=o, dest=d, grasp="side") for o in origins for d in CELLS if d != o]
print(json.dumps(jobs, indent=1))
