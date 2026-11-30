"""N3: normal mode's commanded joint streams are today's (design note §8).

The golden is `tests/fixtures/normal_mode_baseline/baseline_59940e7.json`,
recorded from `main` at 59940e7 by `normal_mode_recorder.py` (see the README
beside it).  This test records the same streams from the code under test, with
head follow off and no recovery path reachable, and compares them.  The
recording is offline: a stub SDK, no simulator, no robot.  Python 3.8
compatible.
"""

import json
import os
import sys

import pytest

_HERE = os.path.dirname(__file__)
sys.path.insert(0, _HERE)
np = pytest.importorskip("numpy")
pytest.importorskip("scipy")                      # the pointing run's host IK
pytest.importorskip("yaml")

import normal_mode_recorder as REC  # noqa: E402

GOLDEN = os.path.join(_HERE, "..", "fixtures", "normal_mode_baseline",
                      "baseline_59940e7.json")


@pytest.fixture(scope="module")
def golden():
    with open(GOLDEN) as f:
        return json.load(f)


@pytest.fixture(scope="module")
def recorded():
    saved = {k: os.environ.get(k) for k in ("REACHY_PANEL_HEAD_FOLLOW",
                                            "REACHY_SIM_BACKEND")}
    try:
        return json.loads(json.dumps(REC.record_all()))
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def first_difference(want, got):
    """A short sentence naming where two recorded abilities first differ."""
    for i, (a, b) in enumerate(zip(want["calls"], got["calls"])):
        if a != b:
            return "call %d: baseline %s, now %s" % (i, a, b)
    if len(want["calls"]) != len(got["calls"]):
        return "%d calls in the baseline, %d now" % (len(want["calls"]),
                                                     len(got["calls"]))
    for key in ("result", "detail", "phases", "final_posture", "final_pose"):
        if want.get(key) != got.get(key):
            return "%s: baseline %r, now %r" % (key, want.get(key), got.get(key))
    return ""


def test_the_golden_names_its_source_and_has_every_ability(golden):
    assert golden["schema"] == REC.SCHEMA and golden["head_follow"] == "off"
    assert set(golden["abilities"]) >= {
        "travel_rest_to_present (LIFT_TO_PRESENT)",
        "travel_present_to_rest (LOWER_TO_REST)",
        "wave_from_present",
        "ability_wave_from_present", "ability_wave_from_rest",
        "ability_rest_forearm_from_present", "ability_stow_arm_from_present",
        "ability_point_cell_r2c2_from_present",
        "ability_refusal_no_posture", "ability_refusal_no_measured_way",
        "travel_from_no_posture_refuses",
    }
    for name, rec in golden["abilities"].items():
        refusal = "refus" in name
        assert refusal == (not rec["calls"]), name       # a refusal moves nothing


def test_every_ability_is_recorded_and_no_extra_one_appears(golden, recorded):
    assert list(recorded["abilities"]) == list(golden["abilities"])


@pytest.mark.parametrize("name", [
    "travel_rest_to_present (LIFT_TO_PRESENT)",
    "travel_rest_to_present_lagging",
    "travel_present_to_rest (LOWER_TO_REST)",
    "travel_present_to_rest_lagging",
    "wave_from_present",
    "ability_wave_from_present",
    "ability_wave_from_rest",
    "ability_rest_forearm_from_present",
    "ability_stow_arm_from_present",
    "ability_point_cell_r2c2_from_present",
])
def test_the_commanded_stream_is_the_baselines(name, golden, recorded):
    want, got = golden["abilities"][name], recorded["abilities"][name]
    assert got["calls"] == want["calls"], first_difference(want, got)
    assert got == want, first_difference(want, got)


@pytest.mark.parametrize("name", [
    "travel_from_no_posture_refuses",
    "ability_refusal_no_posture",
    "ability_refusal_no_measured_way",
])
def test_the_refusals_are_the_baselines_and_move_nothing(name, golden, recorded):
    want, got = golden["abilities"][name], recorded["abilities"][name]
    assert got["calls"] == [] and want["calls"] == []
    assert got == want, first_difference(want, got)


def test_a_difference_is_reported_where_it_first_occurs():
    a = {"calls": [{"op": "goto", "seconds": 1.0}, {"op": "goto", "seconds": 2.0}]}
    b = {"calls": [{"op": "goto", "seconds": 1.0}, {"op": "goto", "seconds": 2.5}]}
    assert first_difference(a, b).startswith("call 1:")
    c = {"calls": a["calls"][:1]}
    assert "2 calls in the baseline, 1 now" in first_difference(a, c)


def test_the_recording_leaves_the_real_sdk_and_the_clock_alone(recorded):
    import time
    assert time.sleep.__name__ == "sleep"
    sdk = sys.modules.get("reachy_sdk")
    assert sdk is None or not hasattr(sdk, "trajectory") or \
        getattr(sdk.trajectory, "goto", None).__module__ != REC.__name__
