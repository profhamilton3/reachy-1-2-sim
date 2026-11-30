"""Re-measures the REST contact baseline (#213, design note §2.5, decision 2026-11-29).

The arm settled at REST rests its forearm and the thumb frame's boxes on the
board.  The REST re-seat flight (`reachy_ai.tasks.recovery.flight`) may let those
two contacts stand IN FLIGHT as long as each one's normal force stays within
`RESEAT_CONTACT_FORCE_FACTOR` x its settled-at-REST force.  This tool measures
that force in the offline world and writes `rest_contact_baseline.json` next to
the recovery modules.

Run: ``python -m tools.rest_contact_baseline [--write] [--out PATH]``
"""

import pathlib as _pathlib
import sys as _sys

_REPO = _pathlib.Path(__file__).resolve().parents[2]
for _p in (_REPO / "src", _REPO / "native_mujoco"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
