"""#213, owner decision 2026-11-30: bound (b) of the robot-shadow exemption, the board
read.  An exempt point above the board needs a FRESH read (taken since the last arm
motion, not older than `LOOK_BOARD_READ_MAX_AGE_S`) showing every cell under it empty
or a known object.  Python 3.8 compatible; no SDK, no simulator.
"""

import os
import sys

import numpy as np
import pytest

_HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(_HERE, "../../src"))

from reachy_ai.tasks import recovery_defaults as D  # noqa: E402
from reachy_ai.tasks.recovery import board_bound as BB  # noqa: E402

# A 3 x 3 board of 12 cm squares with 3 cm gaps, centre at (0.35, 0), surface z 0.74.
HALF = 0.06
SURFACE = 0.74


def cells(occupants=None):
    out = {}
    for r in (1, 2, 3):
        for c in (1, 2, 3):
            out["r%dc%d" % (r, c)] = {"x": 0.20 + 0.15 * (r - 1), "y": 0.15 * (2 - c),
                                      "half_extent": HALF, "top_z": SURFACE,
                                      "occupant": (occupants or {}).get("r%dc%d" % (r, c))}
    return out


def read(epoch=3, taken=100.0, live=True, occupants=None, unreported=0):
    return BB.board_read_from_cells(cells(occupants), read_id="rd1", live=live, sim_step=500,
                                    scene_revision="rev", motion_epoch=epoch, taken_at=taken,
                                    unreported_objects=unreported)


def over(cell_xy, dz=0.10):
    return np.array([[cell_xy[0], cell_xy[1], SURFACE + dz]])


R2C2 = (0.35, 0.0)
R1C1 = (0.20, 0.15)


def check(points, rd, epoch=3, now=110.0, **kw):
    return BB.check_board_bound(points, rd, motion_epoch_now=epoch, now=now, **kw)


class TestFreshness:
    def test_a_fresh_read_of_an_empty_cell_holds(self):
        b = check(over(R2C2), read())
        assert b.ok and b.cells_needed == ("r2c2",) and b.cell_verdicts == {"r2c2": "empty"}
        assert b.read_id == "rd1" and b.sim_step == 500 and b.fresh

    def test_a_read_from_before_the_last_arm_motion_is_stale(self):
        b = check(over(R2C2), read(epoch=2), epoch=3)
        assert not b.ok and b.refused_by == "bound_b" and not b.fresh
        assert "stale" in b.reason and "moved" in b.reason

    def test_a_read_older_than_its_limit_is_stale(self):
        b = check(over(R2C2), read(taken=0.0), now=D.LOOK_BOARD_READ_MAX_AGE_S + 1.0)
        assert not b.ok and b.refused_by == "bound_b" and "old" in b.reason

    def test_a_read_just_inside_its_age_limit_holds(self):
        b = check(over(R2C2), read(taken=0.0), now=D.LOOK_BOARD_READ_MAX_AGE_S - 1.0)
        assert b.ok

    def test_no_read_at_all_refuses(self):
        b = check(over(R2C2), None)
        assert not b.ok and b.refused_by == "bound_b" and "no board read" in b.reason

    def test_the_age_limit_is_read_when_called(self, monkeypatch):
        monkeypatch.setattr(D, "LOOK_BOARD_READ_MAX_AGE_S", 5.0)
        assert not check(over(R2C2), read(taken=100.0), now=110.0).ok


class TestCellVerdicts:
    def test_an_unread_cell_fails(self):
        b = check(over(R2C2), read(live=False))
        assert not b.ok and b.failing_cells == ("r2c2",) and "not live" in b.reason
        assert "unread" in b.reason

    def test_a_read_that_says_it_is_not_live_fails_whatever_its_cells_say(self):
        rd = read()
        dead = BB.BoardRead(rd.read_id, rd.source, rd.cells, live=False, sim_step=1,
                            motion_epoch=3, taken_at=100.0)
        assert set(dead.verdicts().values()) == {"empty"}
        b = check(over(R2C2), dead)
        assert not b.ok and "not live" in b.reason

    def test_an_unknown_cell_fails(self):
        """An object the snapshot did not report could be standing in any empty cell."""
        b = check(over(R2C2), read(unreported=1))
        assert not b.ok and b.failing_cells == ("r2c2",) and b.cell_verdicts == {"r2c2": "unknown"}
        assert "unknown" in b.reason

    def test_a_known_object_in_the_cell_holds(self):
        b = check(over(R2C2), read(occupants={"r2c2": "red_cube"}))
        assert b.ok and b.cell_verdicts == {"r2c2": "known"}

    def test_an_occupied_cell_of_an_unreported_object_still_reads_known(self):
        b = check(over(R2C2), read(occupants={"r2c2": "red_cube"}, unreported=1))
        assert b.ok

    def test_one_bad_cell_among_several_fails_the_bound_and_names_it(self):
        pts = np.vstack([over(R2C2), over(R1C1)])
        rd = BB.board_read_from_perceived(
            {"cells": [{"name": n, "state": "empty", "object_index": None}
                       for n in cells() if n != "r1c1"]
             + [{"name": "r1c1", "state": "unknown", "object_index": None}]},
            cells(), read_id="p1", expected_kind={}, motion_epoch=3, taken_at=100.0)
        b = check(pts, rd)
        assert not b.ok and b.failing_cells == ("r1c1",) and set(b.cells_needed) == {"r1c1", "r2c2"}

    def test_a_perceived_object_the_scene_model_does_not_expect_is_unknown(self):
        doc = {"cells": [{"name": "r2c2", "state": "cube", "object_index": 0}]}
        rd = BB.board_read_from_perceived(doc, {"r2c2": cells()["r2c2"]}, read_id="p",
                                          expected_kind={"r2c2": "cylinder"},
                                          motion_epoch=3, taken_at=100.0)
        assert rd.verdicts() == {"r2c2": "unknown"} and rd.input_source == "perceived"
        known = BB.board_read_from_perceived(doc, {"r2c2": cells()["r2c2"]}, read_id="p",
                                             expected_kind={"r2c2": "cube"},
                                             motion_epoch=3, taken_at=100.0)
        assert known.verdicts() == {"r2c2": "known"}

    def test_a_cell_the_perceived_document_lacks_is_unread(self):
        rd = BB.board_read_from_perceived({"cells": []}, {"r2c2": cells()["r2c2"]},
                                          read_id="p", expected_kind={}, motion_epoch=3,
                                          taken_at=100.0)
        assert rd.verdicts() == {"r2c2": "unread"}

    def test_the_panel_read_is_labelled_simulator_truth(self):
        assert read().source == "sim_truth" == read().input_source


class TestAboveTheBoard:
    def test_an_off_board_point_needs_no_cell_and_no_fresh_read(self):
        b = check(np.array([[0.20, -0.45, 1.0]]), read(epoch=0), epoch=3)
        assert b.ok and b.off_board == 1 and b.on_board == 0 and b.cells_needed == ()
        assert "model check" in b.reason

    def test_a_point_at_or_below_the_surface_is_guarded_by_the_model_check(self):
        for z in (SURFACE, SURFACE - 0.01):
            b = check(np.array([[R2C2[0], R2C2[1], z]]), read(epoch=0), epoch=3)
            assert b.ok and b.off_board == 1

    def test_an_on_board_point_is_counted_and_mapped(self):
        b = check(np.vstack([over(R2C2), np.array([[0.2, -0.5, 1.0]])]), read())
        assert b.on_board == 1 and b.off_board == 1 and b.cells_needed == ("r2c2",)

    def test_a_point_above_a_gap_maps_to_the_cells_within_the_margin(self):
        gap = (0.275, 0.0)               # between r1/r2 rows: 1.5 cm from each cell edge
        b = check(over(gap), read())
        assert set(b.cells_needed) == {"r1c2", "r2c2"}

    def test_a_point_in_a_gap_wider_than_the_margin_maps_to_the_nearest_cell(self):
        b = check(over((0.275, 0.0)), read(), margin_m=0.0)
        assert len(b.cells_needed) == 1

    def test_no_exempt_point_means_nothing_to_cover(self):
        b = check(np.zeros((0, 3)), None)
        assert b.ok and b.cells_needed == ()

    def test_the_record_carries_the_read_and_the_verdicts(self):
        d = check(over(R2C2), read()).to_dict()
        for key in ("board_read_id", "board_read_source", "sim_step", "cell_verdicts",
                    "cells_needed", "fresh", "age_s", "motion_epoch_read", "motion_epoch_now",
                    "exempt_on_board", "exempt_off_board", "refused_by", "reason"):
            assert key in d
        assert d["board_read_source"] == "sim_truth" and d["age_s"] == 10.0

    def test_the_cell_margin_is_read_when_called(self, monkeypatch):
        monkeypatch.setattr(D, "LOOK_BOARD_CELL_MARGIN_M", 0.0)
        b = check(over((0.275, 0.0)), read())
        assert len(b.cells_needed) == 1
