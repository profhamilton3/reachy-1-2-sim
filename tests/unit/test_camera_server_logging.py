"""#233: the panel's log records must reach the container log.

`camera_server.main()` is the panel's process entry point; before #233 it set
up no logging, so the root logger had no handler and the INFO/WARNING lines of
`reachy12.panel.*` (the ability phases, the disposition outcome) were dropped.
"""

import io
import logging
import os
import re
import sys

_HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(_HERE, "../../web"))

import camera_server  # noqa: E402


def _cleanup(root, before_handlers, before_level):
    root.handlers[:] = before_handlers
    root.setLevel(before_level)


def test_panel_info_lines_are_emitted_with_utc_millisecond_stamps():
    root = logging.getLogger()
    saved = (list(root.handlers), root.level)
    try:
        root.handlers[:] = [h for h in root.handlers if not getattr(h, "_reachy_panel", False)]
        buf = io.StringIO()
        camera_server.configure_logging("INFO", stream=buf)
        logging.getLogger("reachy12.panel.executor").info("ability phase: %s", "lift: x")
        line = buf.getvalue().strip()
        assert re.match(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z INFO "
                        r"reachy12\.panel\.executor: ability phase: lift: x$", line), line
    finally:
        _cleanup(root, *saved)


def test_configure_logging_is_idempotent_and_honours_the_level():
    root = logging.getLogger()
    saved = (list(root.handlers), root.level)
    try:
        root.handlers[:] = [h for h in root.handlers if not getattr(h, "_reachy_panel", False)]
        buf = io.StringIO()
        camera_server.configure_logging("WARNING", stream=buf)
        camera_server.configure_logging("WARNING", stream=buf)
        assert sum(getattr(h, "_reachy_panel", False) for h in root.handlers) == 1
        logging.getLogger("panel.planner").info("not shown")
        logging.getLogger("panel.planner").warning("shown")
        assert buf.getvalue().count("\n") == 1 and "shown" in buf.getvalue()
    finally:
        _cleanup(root, *saved)


def test_unknown_level_falls_back_to_info():
    root = logging.getLogger()
    saved = (list(root.handlers), root.level)
    try:
        camera_server.configure_logging("NOT_A_LEVEL", stream=io.StringIO())
        assert root.level == logging.INFO
    finally:
        _cleanup(root, *saved)
