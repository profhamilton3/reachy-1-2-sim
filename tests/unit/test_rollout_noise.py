"""#248b (owner decision D3a): the resting-contact noise probe's arithmetic.

The requests are valid rollouts and cover 2.0 s in 0.1 s windows; the spread is of a
start contact's values window by window; a failed request is recorded.  No simulator.
Python 3.8 compatible."""

import os
import sys
import types

import pytest

_HERE = os.path.dirname(__file__)
for _p in ("../../src", "../../native_mujoco", "../..", "."):
    _abs = os.path.join(_HERE, _p)
    if _abs not in sys.path:
        sys.path.insert(0, _abs)

pytest.importorskip("numpy")

import protocol as P  # noqa: E402
from tools.recovery_scenarios import noise as N  # noqa: E402

GROSS = ["r_shoulder_pitch", "r_shoulder_roll", "r_arm_yaw", "r_elbow_pitch"]


def w(*pairs):
    return {"pairs": [{"body1": a, "body2": b, "deepest_m": d, "max_force_n": f}
                      for a, b, d, f in pairs]}


class TestRequests:
    def test_both_are_valid_rollouts_that_command_nothing(self):
        for req in N.hold_requests(GROSS):
            P.validate_rollout(dict(req, request_id="x"))
            for c in req["candidates"]:
                assert all(leg == {"hold": True, "seconds": 0.08} for leg in c["legs"])
                assert all(leg["seconds"] == 0.08 for leg in c["legs"])

    def test_they_cover_two_seconds_in_tenth_second_windows(self):
        a, b = N.hold_requests(GROSS)
        assert a["hold_s"] == 0.1 and len(a["candidates"][0]["legs"]) == 16
        # the first covers 0.0-1.7 s: the start window and 16 legs of 0.1 s
        assert 0.1 + 16 * 0.1 == pytest.approx(1.7)
        # the second starts after a 1.0 s hold: its legs 7, 8, 9 are 1.7-2.0 s
        assert b["hold_s"] == 1.0 and N.SECOND_LEGS == [7, 8, 9]
        assert 1.0 + 7 * 0.1 == pytest.approx(1.7) and 1.0 + 10 * 0.1 == pytest.approx(2.0)
        assert 1 + 16 + 3 == N.TOTAL_WINDOWS

    def test_the_windows_are_assembled_in_time_order(self):
        a = {"candidates": [{"start": {"t": 0}, "legs": [{"t": i + 1} for i in range(16)]}]}
        b = {"candidates": [{"start": {"t": 99}, "legs": [{"t": 100 + i} for i in range(10)]}]}
        got = N.windows_of([a, b])
        assert len(got) == 20
        assert [x["t"] for x in got[:17]] == list(range(17))
        assert [x["t"] for x in got[17:]] == [107, 108, 109]


class TestSpread:
    def test_a_steady_contact_has_no_spread(self):
        wins = [w(("r_forearm", "table_top", 0.0001, 5.0))] * 20
        s = N.spread(wins)["pairs"]["r_forearm|table_top"]
        for m in ("deepest_m", "max_force_n"):
            assert s[m]["exceed"] == {"median": 0.0, "p95": 0.0, "max": 0.0, "n": 19}
            assert s[m]["step"]["max"] == 0.0
        assert s["present_in_windows"] == 20

    def test_exceed_is_what_rule_1_sees_and_step_is_window_to_window(self):
        forces = [5.0, 5.2, 4.9, 5.6, 5.0] + [5.0] * 15
        wins = [w(("r_forearm", "table_top", 0.0001, f)) for f in forces]
        s = N.spread(wins)["pairs"]["r_forearm|table_top"]["max_force_n"]
        assert s["start"] == 5.0 and s["max_value"] == 5.6 and s["min"] == 4.9
        assert s["exceed"]["max"] == pytest.approx(0.6)
        assert s["exceed"]["median"] == 0.0
        assert s["step"]["max"] == pytest.approx(0.7)       # 4.9 -> 5.6
        assert s["exceed"]["n"] == 19 and s["step"]["n"] == 19

    def test_only_start_contacts_are_reported_and_a_cleared_pair_counts_zero(self):
        wins = [w(("r_forearm", "table_top", 0.0002, 4.0)),
                w(("r_forearm", "table_top", 0.0002, 4.0), ("r_gripper_thumb", "red_cube", 0.1, 9.0)),
                w()]
        s = N.spread(wins)
        assert list(s["pairs"]) == ["r_forearm|table_top"]
        assert s["pairs"]["r_forearm|table_top"]["present_in_windows"] == 2
        assert s["pairs"]["r_forearm|table_top"]["max_force_n"]["values"] == [4.0, 4.0, 0.0]

    def test_the_pair_key_is_the_sorted_bodies(self):
        s = N.spread([w(("table_top", "r_forearm", 0.0001, 1.0))])
        assert list(s["pairs"]) == ["r_forearm|table_top"]

    def test_percentiles(self):
        assert N.percentile([], 95) == 0.0
        assert N.percentile([1.0], 95) == 1.0
        assert N.percentile([0, 1, 2, 3, 4], 50) == 2.0
        assert N.percentile(list(range(101)), 95) == pytest.approx(95.0)

    def test_no_windows(self):
        assert N.spread([]) == {"windows": 0, "pairs": {}}


class TestProbe:
    def sim(self, ok=True):
        legs = lambda n: [w(("r_forearm", "table_top", 0.0001, 5.0)) for _ in range(n)]

        def rollout(req, timeout_s):
            if not ok:
                return {"ok": False, "error": "busy"}
            c = req["candidates"][0]
            return {"ok": True, "state_sha256": "s", "sim_step": 1,
                    "candidates": [{"id": c["id"], "complete": True, "stop": None,
                                    "start": w(("r_forearm", "table_top", 0.0001, 5.0)),
                                    "legs": legs(len(c["legs"]))}]}
        return types.SimpleNamespace(rollout=rollout)

    def test_a_probe_returns_twenty_windows_and_their_spread(self):
        out = N.probe(self.sim(), GROSS)
        assert out["ok"] and len(out["windows"]) == 20
        assert out["spread"]["pairs"]["r_forearm|table_top"]["present_in_windows"] == 20
        assert out["input_source"] == "sim_truth"

    def test_a_failed_request_is_recorded_not_raised(self):
        out = N.probe(self.sim(ok=False), GROSS)
        assert out["ok"] is False and out["error"] == "busy"

    def test_the_runner_records_it_only_when_asked(self):
        from tools.recovery_scenarios.runner import Runner
        for flag in (False, True):
            r = Runner.__new__(Runner)
            r.noise_probe, r.sim = flag, self.sim()
            rec = {}
            r.probe_noise(rec)
            assert ("noise_probe" in rec) is flag
        r.sim = types.SimpleNamespace(rollout=lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x")))
        rec = {}
        r.probe_noise(rec)
        assert rec["noise_probe"]["ok"] is False and "RuntimeError" in rec["noise_probe"]["error"]
