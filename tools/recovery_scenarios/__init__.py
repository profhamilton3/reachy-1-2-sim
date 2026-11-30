"""The seeded recovery scenarios A1-A3 of the design note's section 8 (#213 stage B).

Drives the RUNNING stack through its own front doors: the command panel's HTTP
endpoints (`/tasks`, `/recovery...`) and the simulator's websocket (object state,
`place_object`), and puts the arm at each scenario's start through the Reachy v1
SDK inside the container (`container_seed.py`).  It plans and flies nothing itself:
the recovery under test is the panel's.  Nothing here touches the robot, changes a
threshold or imports the panel.

Run: ``python3 -m tools.recovery_scenarios --help``.  The pure parts (starts, the
A3 construction, the record assembly) have unit tests that need no stack
(`tests/unit/test_recovery_scenarios.py`).  Python 3.8 compatible.
"""

import pathlib as _pathlib
import sys as _sys

_REPO = _pathlib.Path(__file__).resolve().parents[2]
for _p in (_REPO / "src", _REPO / "native_mujoco", _REPO / "tests" / "unit"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
