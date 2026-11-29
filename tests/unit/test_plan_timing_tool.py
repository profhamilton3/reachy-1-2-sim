"""#233: `tools.plan_timing` times the live planner's phases by wrapping
functions by name.  If one is renamed, its bucket silently disappears from
every later timing; this keeps the list equal to the code.  Nothing is
wrapped here (that would leak into the other tests of the process)."""

import importlib
import os
import sys

import pytest

_HERE = os.path.dirname(__file__)
_REPO = os.path.abspath(os.path.join(_HERE, "..", ".."))
for _p in (_REPO, os.path.join(_REPO, "src"), os.path.join(_REPO, "native_mujoco"), _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

pytest.importorskip("scipy")


def test_every_timed_function_exists():
    M = importlib.import_module("tools.plan_timing.__main__")
    missing = []
    for _bucket, mod, attr in M.TIMED:
        m = importlib.import_module(mod)
        if "." in attr:
            cls, meth = attr.split(".")
            if meth not in getattr(getattr(m, cls, None), "__dict__", {}):
                missing.append(f"{mod}.{attr}")
        elif not callable(getattr(m, attr, None)):
            missing.append(f"{mod}.{attr}")
    assert missing == []
