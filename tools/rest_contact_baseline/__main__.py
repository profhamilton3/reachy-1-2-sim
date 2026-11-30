"""python -m tools.rest_contact_baseline [--write] [--out PATH]

Measures the settled-at-REST normal force of every arm/support contact in the
offline world and prints it; with --write, stores it as the versioned data file
the REST re-seat flight loads (default `src/reachy_ai/tasks/recovery/
rest_contact_baseline.json`).  Offline only: no server, no robot.
"""

import argparse
import json
import pathlib

from . import measure as M


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--out", default=str(M.OUT))
    ap.add_argument("--settle", type=float, default=M.SETTLE_S)
    ap.add_argument("--sample", type=float, default=M.SAMPLE_S)
    ap.add_argument("--reached-by", default=M.REACHED_LOWER_TO_REST,
                    choices=(M.REACHED_LOWER_TO_REST, M.REACHED_COMMANDED))
    args = ap.parse_args()
    data = M.measure(args.settle, args.sample, args.reached_by)
    out = pathlib.Path(args.out)
    if args.write and out.exists():
        # keep every earlier measurement, for comparison
        old = json.loads(out.read_text())
        history = list(old.pop("history", []))
        old.setdefault("reached_by", M.REACHED_COMMANDED)
        history.append(old)
        data["history"] = history
        data["notes"] = ("REST as normally reached (LOWER_TO_REST flown from PRESENT), "
                         "owner decision 2026-11-29; `history` holds the earlier "
                         "measurements (REST commanded straight from the home keyframe)")
    text = json.dumps(data, indent=1, sort_keys=True) + "\n"
    print(text)
    if args.write:
        pathlib.Path(args.out).write_text(text)
        print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
