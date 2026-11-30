"""#213 stage A: the #55 rule (design note §2.3), exhaustively.

`rule55` judges per-pair clearance series; every rule passes and fails here on
numbers small enough to read.  Python 3.8 compatible (the container suite runs
it).  Nothing moves.
"""

import os
import sys

import pytest

_ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, os.path.join(_ROOT, "src"))

from reachy_ai.tasks import recovery_defaults as D  # noqa: E402
from reachy_ai.tasks.recovery.rule55 import (RULE_NAMES, TableExemption,  # noqa: E402
                                             rule55)

FLOOR = 0.0005          # CraneLimits.separation_start_floor_m
A_LINK = 0.0            # WHOLE_ARM_MARGIN_M
A_PAD = 0.000494        # the largest prediction tolerance


def judge(series, allow=None, table=None, exempt=None, floor=FLOOR):
    allow = allow if allow is not None else {k: A_LINK for k in series}
    return rule55(series, allow, floor, table, exempt)


#: A stand-in for the model's declared REST depths (the real ones are computed
#: from `rig_routes.REST` and pinned in test_recovery_candidates.py).
DECLARED = {"forearm": -0.0004, "thumb_pad": -0.0168, "palm": -0.0072}


def ex(from_start=False, arrival_from=None, declared=None):
    return TableExemption(declared or DECLARED, from_start, arrival_from)


def failed(verdict):
    return {r for r, ok in verdict.rules.items() if not ok}


# -- the version --------------------------------------------------------------

def test_the_verdict_records_the_rule_version():
    v = judge({"forearm|a": [0.1, 0.2]})
    assert v.version == D.RETREAT_RULE_VERSION == 2
    assert v.to_dict()["retreat_rule_version"] == 2


# -- all clear ----------------------------------------------------------------

def test_a_path_that_starts_and_stays_clear_passes_with_an_empty_v():
    v = judge({"forearm|a": [0.05, 0.04, 0.03], "hand|a": [0.2, 0.2, 0.2]},
              table={"forearm": [0.1, 0.1, 0.1]})
    assert v.passed and v.v_pairs == () and failed(v) == set()
    assert v.min_clearance_m["forearm|a"] == pytest.approx(0.03)


# -- rule 1: no deep start ------------------------------------------------------

def test_a_start_deeper_than_the_floor_is_refused():
    v = judge({"thumb_pad|cube": [-0.0006, 0.0, 0.001, 0.002]},
              allow={"thumb_pad|cube": A_PAD})
    assert not v.passed and 1 in failed(v)
    f = [x for x in v.failures if x.rule == 1][0]
    assert f.pair == "thumb_pad|cube" and f.sample == 0
    assert f.value_m == pytest.approx(-0.0006)


def test_a_start_exactly_at_the_floor_is_not_deep():
    v = judge({"thumb_pad|cube": [-FLOOR, 0.0, 0.001]}, allow={"thumb_pad|cube": A_PAD})
    assert 1 not in failed(v)


def test_the_2026_10_07_case_passes_when_it_separates():
    """0.46 mm of finger clearance against a 0.494 mm allowance, backing off."""
    v = judge({"finger_pad|cube": [0.00046, 0.0007, 0.001, 0.003],
               "thumb_pad|cube": [0.0008, 0.001, 0.002, 0.004]},
              allow={"finger_pad|cube": A_PAD, "thumb_pad|cube": A_PAD})
    assert v.passed, [f.to_dict() for f in v.failures]
    assert v.v_pairs == ("finger_pad|cube",)


# -- rule 2: strictly separating ------------------------------------------------

def test_a_pair_in_v_that_does_not_increase_is_refused():
    v = judge({"finger_pad|cube": [0.0001, 0.0001, 0.0005, 0.001]},
              allow={"finger_pad|cube": A_PAD})
    assert failed(v) == {2}
    f = v.failures[0]
    assert f.sample == 1 and "does not increase" in f.detail


def test_a_non_monotone_separation_is_refused():
    v = judge({"finger_pad|cube": [0.0001, 0.0003, 0.0002, 0.001]},
              allow={"finger_pad|cube": A_PAD})
    assert failed(v) == {2} and v.failures[0].sample == 2


def test_a_pair_in_v_that_never_clears_is_refused():
    v = judge({"finger_pad|cube": [0.0001, 0.0002, 0.0003]},
              allow={"finger_pad|cube": A_PAD})
    assert failed(v) == {2}
    assert "ends with the pair still under" in v.failures[0].detail


def test_a_single_sample_in_v_is_refused():
    v = judge({"finger_pad|cube": [0.0001]}, allow={"finger_pad|cube": A_PAD})
    assert failed(v) == {2}


def test_a_pair_that_clears_and_falls_back_is_refused():
    v = judge({"finger_pad|cube": [0.0001, 0.0006, 0.0003, 0.001]},
              allow={"finger_pad|cube": A_PAD})
    assert failed(v) == {2}
    assert "fell back" in v.failures[0].detail and v.failures[0].sample == 2


def test_once_clear_the_clearance_may_vary_above_the_allowance():
    v = judge({"finger_pad|cube": [0.0001, 0.0006, 0.0005, 0.002, 0.0006]},
              allow={"finger_pad|cube": A_PAD})
    assert v.passed


def test_the_increase_must_be_strict():
    v = judge({"finger_pad|cube": [0.0001, 0.0003, 0.0003, 0.001]},
              allow={"finger_pad|cube": A_PAD})
    assert failed(v) == {2}


def test_a_link_in_v_against_the_arm_margin_is_judged_the_same_way():
    # a link at -0.3 mm against a margin of 0, backing out
    ok = judge({"forearm|can": [-0.0003, -0.0001, 0.0, 0.01]})
    assert ok.passed and ok.v_pairs == ("forearm|can",)
    # ... and one that is -0.3 mm and sinking is refused by rule 2
    bad = judge({"forearm|can": [-0.0003, -0.0004, 0.0, 0.01]})
    assert failed(bad) == {2}


# -- rule 3: nothing else gets worse -------------------------------------------

def test_a_pair_that_started_clear_may_not_dip_under_its_allowance():
    v = judge({"finger_pad|cube": [0.0001, 0.0006, 0.001],
               "forearm|can": [0.01, 0.003, -0.0001, 0.02]},
              allow={"finger_pad|cube": A_PAD, "forearm|can": A_LINK})
    assert failed(v) == {3}
    f = v.failures[0]
    assert f.pair == "forearm|can" and f.sample == 2


def test_a_non_v_pair_exactly_at_its_allowance_is_fine():
    v = judge({"hand|can": [0.0, 0.0, 0.0]})
    assert v.passed


def test_a_pad_that_starts_just_clear_may_not_drop_below_the_pad_allowance():
    v = judge({"thumb_pad|cube": [0.0006, 0.0004, 0.0007]},
              allow={"thumb_pad|cube": A_PAD})
    assert failed(v) == {3}


# -- rule 4: the table ---------------------------------------------------------

def test_an_arm_link_below_the_table_is_refused():
    v = judge({"forearm|can": [0.1, 0.1, 0.1]},
              table={"forearm": [0.05, 0.001, -0.0001], "upper_arm": [0.1, 0.1, 0.1]})
    assert failed(v) == {4}
    f = v.failures[0]
    assert f.pair == "table|forearm" and f.sample == 2


def test_a_link_exactly_on_the_table_is_not_below_it():
    assert judge({"x|y": [0.1, 0.1]}, table={"forearm": [0.0, 0.0]}).passed


def test_the_rest_contacts_are_exempt_at_the_end_of_a_path_that_arrives_at_rest():
    table = {"forearm": [0.05, 0.01, -0.0002, -0.0004],
             "thumb_pad": [0.05, 0.01, -0.02, -0.0168],
             "finger_pad": [0.05, 0.02, 0.01, 0.0]}
    v = judge({"x|y": [0.1] * 4}, table=table, exempt=ex(arrival_from=2))
    assert v.passed, [f.to_dict() for f in v.failures]
    # one sample later the exemption has not begun: refused at sample 2
    v = judge({"x|y": [0.1] * 4}, table=table, exempt=ex(arrival_from=3))
    assert failed(v) == {4} and v.failures[0].sample == 2


def test_arriving_deeper_than_the_declared_rest_depth_is_refused():
    table = {"thumb_pad": [0.05, 0.01, -0.0169], "forearm": [0.05, 0.0, -0.0004]}
    v = judge({"x|y": [0.1] * 3}, table=table, exempt=ex(arrival_from=2))
    assert failed(v) == {4}
    f = v.failures[0]
    assert f.pair == "table|thumb_pad" and f.sample == 2
    assert "deeper than its declared REST depth" in f.detail
    # exactly the declared depth is not deeper
    table["thumb_pad"][2] = DECLARED["thumb_pad"]
    assert judge({"x|y": [0.1] * 3}, table=table, exempt=ex(arrival_from=2)).passed


def test_the_arrival_phase_is_not_judged_sample_by_sample_only_its_end():
    table = {"thumb_pad": [0.05, -0.04, -0.03, -0.0168]}
    assert judge({"x|y": [0.1] * 4}, table=table, exempt=ex(arrival_from=1)).passed


def test_without_arriving_at_rest_there_is_no_end_exemption():
    table = {"forearm": [0.05, -0.0002]}
    v = judge({"x|y": [0.1] * 2}, table=table, exempt=ex(arrival_from=None))
    assert failed(v) == {4}
    assert failed(judge({"x|y": [0.1] * 2}, table=table, exempt=None)) == {4}


def test_the_start_exemption_needs_the_start_to_be_within_the_radius():
    table = {"thumb_pad": [-0.03, -0.02, -0.01, 0.0, 0.01]}
    assert judge({"x|y": [0.1] * 5}, table=table, exempt=ex(from_start=True)).passed
    v = judge({"x|y": [0.1] * 5}, table=table, exempt=ex(from_start=False))
    assert failed(v) == {4} and v.failures[0].sample == 0


def test_an_exempt_pair_deeper_than_its_bound_at_any_sample_is_refused():
    # the bound is max(start depth, declared REST depth): here the start, 10 mm
    table = {"palm": [-0.010, -0.009, -0.0101, -0.005, 0.0, 0.01]}
    v = judge({"x|y": [0.1] * 6}, table=table, exempt=ex(from_start=True))
    assert failed(v) == {4}
    f = v.failures[0]
    assert f.pair == "table|palm" and f.sample == 2
    assert "deeper than max(its start depth 10.000 mm" in f.detail
    # at exactly the bound, and rising and dipping back to it, is not deeper
    table = {"palm": [-0.010, -0.002, 0.01, -0.0100, -0.0099]}
    assert judge({"x|y": [0.1] * 5}, table=table, exempt=ex(from_start=True)).passed


def test_the_bound_is_the_declared_rest_depth_when_the_start_is_shallower_or_above():
    # starts 2 mm below: the bound is REST's 7.2 mm (the palm may go to it)
    assert judge({"x|y": [0.1] * 3}, table={"palm": [-0.002, -0.0072, 0.0]},
                 exempt=ex(from_start=True)).passed
    v = judge({"x|y": [0.1] * 3}, table={"palm": [-0.002, -0.0073, 0.0]},
              exempt=ex(from_start=True))
    assert failed(v) == {4} and v.failures[0].sample == 1
    # starts ABOVE the table: depth negative, still bounded by REST's depth
    assert judge({"x|y": [0.1] * 3}, table={"palm": [0.02, -0.0072, 0.01]},
                 exempt=ex(from_start=True)).passed
    assert failed(judge({"x|y": [0.1] * 3}, table={"palm": [0.02, -0.0073, 0.01]},
                        exempt=ex(from_start=True))) == {4}


def test_the_bound_applies_at_every_sample_after_the_pair_has_cleared_too():
    table = {"forearm": [-0.01, 0.0, 0.02, -0.001, 0.02]}
    assert judge({"x|y": [0.1] * 5}, table=table, exempt=ex(from_start=True)).passed
    table = {"forearm": [-0.0004, 0.02, -0.0005, 0.02]}       # bound -0.4 mm (REST's)
    v = judge({"x|y": [0.1] * 4}, table=table, exempt=ex(from_start=True))
    assert failed(v) == {4} and v.failures[0].sample == 2


def test_arrival_deeper_than_the_declared_depth_is_refused_even_if_the_start_was_deeper():
    table = {"thumb_pad": [-0.03, -0.02, -0.025]}      # bound -30 mm: every sample fine
    v = judge({"x|y": [0.1] * 3}, table=table, exempt=ex(from_start=True, arrival_from=1))
    assert failed(v) == {4} and v.failures[0].sample == 2
    assert "declared REST depth" in v.failures[0].detail
    table = {"thumb_pad": [-0.03, -0.02, -0.0168]}
    assert judge({"x|y": [0.1] * 3}, table=table,
                 exempt=ex(from_start=True, arrival_from=1)).passed


def test_the_finger_pad_is_never_exempt():
    table = {"finger_pad": [-0.001, 0.0, 0.01], "thumb_pad": [-0.01, -0.005, 0.0]}
    v = judge({"x|y": [0.1] * 3}, table=table,
              exempt=ex(from_start=True, arrival_from=2))
    assert failed(v) == {4}
    assert v.failures[0].pair == "table|finger_pad" and v.failures[0].sample == 0


def test_the_upper_arm_is_never_exempt():
    table = {"upper_arm": [-0.001, 0.0, 0.01]}
    assert failed(judge({"x|y": [0.1] * 3}, table=table, exempt=ex(from_start=True))) == {4}


def test_another_object_is_never_exempt():
    """The exemption is a table-series rule: the same depths against an
    obstacle are rules 1-3 exactly as before."""
    v = judge({"forearm|red_cube": [-0.01, -0.012, 0.0, 0.02]},
              table={"forearm": [-0.01, 0.0, 0.0, 0.0]},
              exempt=ex(from_start=True))
    assert failed(v) == {1, 2}


def test_the_verdict_records_which_pairs_were_used_why_their_bound_and_profile():
    import json
    table = {"thumb_pad": [-0.03, -0.02, -0.01, 0.0, 0.05, -0.0168],
             "forearm": [0.05, 0.04, 0.03, 0.02, 0.01, -0.0004],
             "palm": [0.05] * 6}
    v = judge({"x|y": [0.1] * 6}, table=table, exempt=ex(from_start=True, arrival_from=5))
    assert v.passed, [f.to_dict() for f in v.failures]
    json.dumps(v.to_dict())
    used = {e["link"]: e for e in v.to_dict()["table_exemptions"]}
    assert set(used) == {"thumb_pad", "forearm"}          # palm stayed clear: unused
    t = used["thumb_pad"]
    assert t["reasons"] == ["start within the reseat radius of REST", "end at REST"]
    assert t["declared_rest_clearance_mm"] == -16.8
    assert t["profile_mm"] == {"start": -30.0, "min": -30.0, "max": 50.0,
                               "end": -16.8, "samples": 6}
    assert t["max_depth_mm"] == 30.0
    assert t["bound_clearance_mm"] == -30.0 and t["bound_depth_mm"] == 30.0
    assert t["bound_is"] == "start depth"
    assert t["cleared_at_sample"] == 3 and t["arrived_at_sample"] == 5
    f = used["forearm"]
    assert f["bound_is"] == "declared REST depth" and f["bound_clearance_mm"] == -0.4
    assert f["cleared_at_sample"] is None and f["max_depth_mm"] == 0.4


def test_an_end_only_exemption_records_no_bound():
    v = judge({"x|y": [0.1] * 3}, table={"thumb_pad": [0.05, 0.01, -0.0168]},
              exempt=ex(arrival_from=2))
    (e,) = v.table_exemptions
    assert e["reasons"] == ["end at REST"] and "bound_clearance_mm" not in e


def test_a_path_that_uses_no_exemption_records_none():
    v = judge({"x|y": [0.1] * 3}, table={"forearm": [0.05, 0.04, 0.03]},
              exempt=ex(from_start=True, arrival_from=2))
    assert v.passed and v.table_exemptions == ()


# -- the numbers and the shape -------------------------------------------------

def test_each_rule_has_a_name_and_the_dict_serialises():
    import json
    v = judge({"forearm|a": [-0.001, -0.002, -0.003]})
    d = v.to_dict()
    json.dumps(d)
    assert set(d["rules"]) == {"1", "2", "3", "4"}
    assert d["rules"]["1"]["name"] == RULE_NAMES[1]
    assert not d["passed"]


def test_min_after_v_counts_a_pair_in_v_only_from_where_it_cleared():
    v = judge({"finger_pad|cube": [0.0001, 0.0006, 0.0009, 0.003],
               "forearm|can": [0.05, 0.04, 0.03, 0.02]},
              allow={"finger_pad|cube": A_PAD, "forearm|can": A_LINK})
    assert v.passed
    # the pad's 0.1 mm start does not count; its 0.6 mm after clearing does
    assert v.min_after_v_m == pytest.approx(0.0006)


def test_a_missing_allowance_or_an_empty_series_raises_rather_than_passing():
    with pytest.raises(ValueError):
        rule55({"a|b": [0.1]}, {}, FLOOR)
    with pytest.raises(ValueError):
        rule55({"a|b": []}, {"a|b": 0.0}, FLOOR)


def test_an_empty_input_passes_trivially_and_says_so():
    v = rule55({}, {}, FLOOR)
    assert v.passed and v.min_after_v_m is None


# -- rule 4, version 2: a RETREAT's start exemption is strictly separating ----------
# (owner decision 2026-11-30, #213 follow-up).  Each test below FAILS when the
# separating mode is switched off (``start_separating=False``: the re-seat's bound,
# max(start depth, declared REST depth), would pass it, or vice versa).

def rex(arrival_from=None, declared=None):
    return TableExemption(declared or DECLARED, True, arrival_from, start_separating=True)


def test_a_retreat_may_start_on_the_table_if_it_strictly_lifts_off_until_clear():
    v = judge({"forearm|a": [0.1, 0.1, 0.1]},
              table={"forearm": [-0.0003, -0.0002, -0.0001, 0.0, 0.002]}, exempt=rex())
    assert v.passed, v.failures
    (used,) = v.table_exemptions
    assert used["link"] == "forearm"
    assert used["reasons"] == ["retreat start: strictly separating"]
    assert used["start_exemption"] == "separating" and used["start_depth_mm"] == 0.3
    assert used["cleared_at_sample"] == 3 and used["separating_samples"] == 3
    assert "bound_clearance_mm" not in used                # no bound: separating


def test_a_retreat_whose_start_depth_holds_is_refused():
    """Within the re-seat's bound, so the old rule passed it."""
    table = {"forearm": [-0.0003, -0.0003, -0.0001, 0.001]}
    assert judge({"forearm|a": [0.1]}, table=table, exempt=ex(from_start=True)).passed
    v = judge({"forearm|a": [0.1]}, table=table, exempt=rex())
    assert not v.passed and failed(v) == {4}
    f = v.failures[0]
    assert f.pair == "table|forearm" and f.sample == 1
    assert "strictly decreases" in f.detail


def test_a_retreat_that_presses_deeper_than_its_start_is_refused():
    """Deeper than the start but within the declared REST depth: the old bound
    (max of the two) passed it; the separating rule never lets it exceed the start."""
    table = {"thumb_pad": [-0.010, -0.012, -0.005, 0.001]}
    assert judge({"x|a": [0.1]}, table=table, exempt=ex(from_start=True)).passed
    v = judge({"x|a": [0.1]}, table=table, exempt=rex())
    assert not v.passed and v.failures[0].pair == "table|thumb_pad"
    assert v.failures[0].sample == 1


def test_once_clear_a_retreat_is_held_to_the_surface():
    table = {"palm": [-0.002, -0.001, 0.0005, -0.0004, 0.002]}
    assert judge({"x|a": [0.1]}, table=table, exempt=ex(from_start=True)).passed
    v = judge({"x|a": [0.1]}, table=table, exempt=rex())
    assert not v.passed and v.failures[0].sample == 3
    assert "cleared the table at sample 2" in v.failures[0].detail


def test_a_retreat_pair_that_starts_above_the_table_gets_no_start_exemption():
    table = {"forearm": [0.001, -0.0002, 0.002]}
    assert judge({"x|a": [0.1]}, table=table, exempt=ex(from_start=True)).passed
    v = judge({"x|a": [0.1]}, table=table, exempt=rex())
    assert not v.passed and "no start exemption" in v.failures[0].detail
    assert v.table_exemptions == ()


def test_a_retreat_pair_that_never_clears_and_does_not_arrive_at_rest_is_refused():
    v = judge({"x|a": [0.1]}, table={"forearm": [-0.0004, -0.0003, -0.0002]},
              exempt=rex())
    assert not v.passed and "still" in v.failures[0].detail


def test_a_retreat_that_arrives_at_rest_keeps_the_end_exemption():
    """Lifted clear, then lowered onto REST: the arrival phase is exempt as
    before, with the end no deeper than the declared REST depth."""
    table = {"forearm": [-0.0003, -0.0001, 0.003, 0.002, -0.0002, -0.0004]}
    v = judge({"x|a": [0.1]}, table=table, exempt=rex(arrival_from=4))
    assert v.passed, v.failures
    (used,) = v.table_exemptions
    assert used["reasons"] == ["retreat start: strictly separating", "end at REST"]
    deeper = dict(table, forearm=table["forearm"][:-1] + [-0.0005])
    v = judge({"x|a": [0.1]}, table=deeper, exempt=rex(arrival_from=4))
    assert not v.passed and "declared REST depth" in v.failures[0].detail


def test_the_retreat_exemption_needs_the_start_within_the_radius():
    """``from_start`` False (outside the radius): nothing below the table."""
    v = judge({"x|a": [0.1]}, table={"forearm": [-0.0003, -0.0002, 0.001]},
              exempt=TableExemption(DECLARED, False, None, start_separating=True))
    assert not v.passed and v.failures[0].sample == 0


def test_the_finger_pad_is_never_exempt_for_a_retreat_either():
    v = judge({"x|a": [0.1]}, table={"finger_pad": [-0.0003, -0.0002, 0.001]},
              exempt=rex())
    assert not v.passed and v.failures[0].pair == "table|finger_pad"


def test_a_retreat_records_every_pair_that_used_the_start_exemption():
    table = {"forearm": [-0.0003, -0.0001, 0.001], "thumb_pad": [-0.01, -0.004, 0.0],
             "palm": [0.002, 0.003, 0.004]}
    v = judge({"x|a": [0.1]}, table=table, exempt=rex())
    assert v.passed
    assert sorted(u["link"] for u in v.table_exemptions) == ["forearm", "thumb_pad"]
    assert all(u["start_exemption"] == "separating" for u in v.table_exemptions)
    assert v.to_dict()["table_exemptions"] == [dict(u) for u in v.table_exemptions]
