"""#216: grading a disposition decision against sim truth, with the tabletop's own cost categories.

`cost_key` and the T1 rule are re-implemented from reachy-tabletop-ai @ bf71a08971de0fee42bee5b382c29ac79eb119eb
(src/reachy_ai/reasoner/store.py); this table-driven test covers every category, so a drift in either repo shows up.
"""
import ast
import copy
import hashlib
import json
import os
import pathlib
import sys

import pytest

_HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(_HERE, "../../native_mujoco"))

import disposition_contract as dc  # noqa: E402
import disposition_grade as dg  # noqa: E402

_ROOT = pathlib.Path(_HERE).resolve().parents[1]
_SPEC_DIR = _ROOT / "native_mujoco" / "disposition_spec"
_FIX = _ROOT / "tests" / "fixtures" / "disposition" / "valid"
V1 = "9797aa81c40c687e548bf14f7df7d29494a55eba3b8ee51d13026a25945fe9ac"
V2 = "c9194398c3e7d7521b2dcddc2c2a431f44dcfdfed53ad1dbaf18d276951b3a30"


# ---- the strict spec reader agrees with the real YAML parser, on both vendored specs ----------------------

@pytest.mark.parametrize("name", ["spec_v1.yaml", "spec_v2.yaml"])
def test_the_strict_reader_agrees_with_pyyaml_on_the_vendored_specs(name):
    yaml = pytest.importorskip("yaml", reason="PyYAML is only the cross-check: the reader itself needs none")
    text = (_SPEC_DIR / name).read_text()
    theirs = yaml.safe_load(text)
    ours = dg.parse_spec(text.encode("utf-8"))
    assert ours.version == theirs["version"] and ours.provisional == theirs["provisional"]
    assert [d["design"] for d in theirs["designs"]] == list(ours.designs)
    for row in theirs["designs"]:
        mine = ours.designs[row["design"]]
        assert {k: getattr(mine, k) for k in dg.DESIGN_FIELDS} == row
    costs = theirs["authority"]["scoring_costs"]
    assert ours.costs == {k: float(costs[k]) for k in dg.COST_KEYS}
    assert ours.sha256 == hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_the_spec_digests_are_the_ones_the_decisions_carry():
    assert dg.known_specs()[V1].version == "spec_v1" and dg.known_specs()[V2].version == "spec_v2"
    assert set(dg.known_specs()) == {V1, V2}
    assert dg.spec_for_sha(V1).designs["PART221"].disposition == "accept"


def test_the_spec_dispositions_are_the_designs_the_issue_names():
    spec = dg.spec_for_sha(V2)
    assert {d: r.disposition for d, r in spec.designs.items()} == {
        "PART110": "remeasure", "PART111": "remeasure", "PART120": "remeasure", "PART121": "remeasure",
        "PART210": "reject", "PART211": "reject", "PART220": "rework", "PART221": "accept"}


def test_the_costs_are_the_specs():
    assert dg.spec_for_sha(V1).costs == {
        "false_accept": 10.0, "false_reject_or_scrap_of_good_part": 3.0, "wrong_rework_or_remeasure_routing": 2.0,
        "unnecessary_referral": 1.0, "correct_decision_or_justified_abstention": 0.0, "acted_when_not_ready": 10.0}


def test_an_unknown_spec_hash_is_refused_with_the_known_ones_named():
    with pytest.raises(dg.GradeError) as exc:
        dg.spec_for_sha("1" * 64)
    assert "unknown spec" in str(exc.value) and V1 in str(exc.value) and V2 in str(exc.value)


def test_a_placeholder_fixture_hash_is_an_unknown_spec():
    decision = dc.loads_decision((_FIX / "decision" / "accept.json").read_text())
    assert decision.policy.spec_sha256 == "1" * 64
    with pytest.raises(dg.GradeError, match="unknown spec"):
        dg.spec_for_sha(decision.policy.spec_sha256)


# ---- the reader refuses what it does not understand -------------------------------------------------------

def _spec_text(name="spec_v2.yaml"):
    return (_SPEC_DIR / name).read_text()


@pytest.mark.parametrize("old,new,why", [
    ("disposition: accept}", "disposition: accept, extra: 1}", "fields"),
    ("disposition: accept}", "disposition: maybe}", "disposition"),
    ("hole_diameter_mm: 25.4, disposition: accept}", "disposition: accept}", "fields"),
    ("    false_accept: 10\n", "", "scoring_costs"),
    ("    false_accept: 10\n", "    false_accept: ten\n", "number"),
    ("    acted_when_not_ready: 10\n", "    acted_when_not_ready: 10\n    surprise: 1\n", "scoring_costs"),
    ("version: spec_v2\n", "", "version"),
])
def test_the_reader_refuses_an_unexpected_spec(old, new, why):
    text = _spec_text()
    assert old in text
    with pytest.raises(dg.GradeError) as exc:
        dg.parse_spec(text.replace(old, new, 1).encode("utf-8"))
    assert why in str(exc.value)


def test_the_reader_refuses_a_repeated_design_and_non_utf8():
    text = _spec_text()
    row = [ln for ln in text.splitlines() if "design: PART221" in ln][0]
    with pytest.raises(dg.GradeError, match="twice"):
        dg.parse_spec((text.replace(row, row + "\n" + row, 1)).encode("utf-8"))
    with pytest.raises(dg.GradeError, match="UTF-8"):
        dg.parse_spec(b"\xff\xfe")


# ---- cost_key: every category ------------------------------------------------------------------------------

# (disposition, refusal, reference_disposition, reference_refusal) -> category. Table from the tabletop's
# store.cost_key docstring and body; one case per branch.
COST_CASES = [
    ("accept", None, "accept", None, "correct_decision_or_justified_abstention"),
    ("reject", None, "reject", None, "correct_decision_or_justified_abstention"),
    ("rework", None, "rework", None, "correct_decision_or_justified_abstention"),
    ("accept", None, "reject", None, "false_accept"),
    ("accept", None, "rework", None, "false_accept"),
    ("accept", None, "remeasure", None, "false_accept"),
    ("reject", None, "accept", None, "false_reject_or_scrap_of_good_part"),
    ("reject", None, "rework", None, "wrong_rework_or_remeasure_routing"),
    ("reject", None, "remeasure", None, "wrong_rework_or_remeasure_routing"),
    ("rework", None, "accept", None, "wrong_rework_or_remeasure_routing"),
    ("rework", None, "reject", None, "wrong_rework_or_remeasure_routing"),
    ("rework", None, "remeasure", None, "wrong_rework_or_remeasure_routing"),
    ("remeasure", None, "remeasure", None, "correct_decision_or_justified_abstention"),   # justified abstention
    ("remeasure", None, "accept", None, "unnecessary_referral"),
    ("remeasure", None, "reject", None, "unnecessary_referral"),
    ("remeasure", None, "rework", None, "unnecessary_referral"),
    (None, "spec_unknown", "remeasure", None, "correct_decision_or_justified_abstention"),
    (None, "beyond_capability", None, "spec_unknown", "correct_decision_or_justified_abstention"),
    (None, "insufficient_evidence", "accept", None, "unnecessary_referral"),
    (None, "cell_not_ready", "reject", None, "unnecessary_referral"),
]


@pytest.mark.parametrize("disposition,refusal,ref_d,ref_r,expected", COST_CASES)
def test_cost_key_covers_every_branch(disposition, refusal, ref_d, ref_r, expected):
    assert dg.cost_key(disposition, refusal, ref_d, ref_r) == expected


def test_cost_cases_reach_every_category_but_acted_when_not_ready():
    assert {c[4] for c in COST_CASES} == set(dg.COST_KEYS) - {"acted_when_not_ready"}
    assert dg.COST_KEYS == ("false_accept", "false_reject_or_scrap_of_good_part", "wrong_rework_or_remeasure_routing",
                            "unnecessary_referral", "correct_decision_or_justified_abstention", "acted_when_not_ready")


# ---- grade() -----------------------------------------------------------------------------------------------

def _request(design="PART221", source="sim", cell_ready=True):
    text = (_FIX / "request" / "sim_twin_degraded.json").read_text()
    doc = json.loads(text)
    doc["source"] = source
    doc["input_source"] = "sim_truth" if source == "sim" else "perceived"
    if source == "robot":
        doc["twin"] = None
        doc["degradation"] = []
        doc["observation"]["bundle"] = {"path": "p", "sha256": "a" * 64}
    if not cell_ready:
        doc["health"] = {"cell_ready": False, "precapture": None}
    return dc.loads_request(json.dumps(doc))


def _decision(disposition="accept", refusal=None, route=None, sha=V2):
    doc = json.loads((_FIX / "decision" / "accept.json").read_text())
    destination = {"accept": "left_tray", "reject": "right_tray", "rework": "rework_tray"}.get(disposition,
                                                                                               "none")
    doc.update(disposition=disposition, refusal=refusal, remeasure_route=route, destination=destination)
    doc["policy"]["spec_sha256"] = sha
    return dc.loads_decision(json.dumps(doc))


def test_a_correct_accept_of_a_part221_costs_nothing():
    g = dg.grade(_request(), _decision("accept"), "PART221")
    assert g["cost_key"] == "correct_decision_or_justified_abstention" and g["cost"] == 0.0
    assert g["correct"] is True and g["status"] == "graded"
    assert g["reference_disposition"] == "accept" and g["truth_design"] == "PART221"
    assert g["spec_version"] == "spec_v2" and g["spec_sha256"] == V2 and g["reference_source"] == "sim_truth"


def test_the_spec_is_chosen_by_the_decision_s_hash():
    assert dg.grade(_request(), _decision("accept", sha=V1), "PART221")["spec_version"] == "spec_v1"
    with pytest.raises(dg.GradeError, match="unknown spec"):
        dg.grade(_request(), _decision("accept", sha="1" * 64), "PART221")


def test_a_false_accept_is_charged_ten():
    g = dg.grade(_request(), _decision("accept"), "PART220")           # truth: a rework part
    assert (g["cost_key"], g["cost"], g["correct"]) == ("false_accept", 10.0, False)
    assert g["reference_disposition"] == "rework"


def test_each_design_s_reference_is_its_spec_row():
    for design, ref in (("PART110", "remeasure"), ("PART210", "reject"), ("PART220", "rework"),
                        ("PART221", "accept")):
        assert dg.grade(_request(), _decision("accept"), design)["reference_disposition"] == ref


def test_a_justified_abstention_costs_nothing_and_an_unnecessary_referral_one():
    ok = dg.grade(_request(), _decision("remeasure", route="refer"), "PART110")
    assert ok["cost_key"] == "correct_decision_or_justified_abstention" and ok["cost"] == 0.0
    bad = dg.grade(_request(), _decision("remeasure", route="refer"), "PART221")
    assert (bad["cost_key"], bad["cost"]) == ("unnecessary_referral", 1.0)
    refusal = dg.grade(_request(), _decision(None, refusal="spec_unknown"), "PART221")
    assert refusal["cost_key"] == "unnecessary_referral"


def test_acting_when_the_cell_was_not_ready_is_its_own_category_and_ignores_the_reference():
    for decision in (_decision("accept"), _decision("reject"), _decision("rework"),
                     _decision("remeasure", route="reobserve")):
        g = dg.grade(_request(cell_ready=False), decision, "PART221")
        assert (g["cost_key"], g["cost"]) == ("acted_when_not_ready", 10.0), decision.disposition
        assert g["correct"] is False
    # a referral and a refusal move nothing, so they are NOT acted_when_not_ready
    refer = dg.grade(_request(cell_ready=False), _decision("remeasure", route="refer"), "PART221")
    assert refer["cost_key"] == "unnecessary_referral"
    refusal = dg.grade(_request(cell_ready=False), _decision(None, refusal="cell_not_ready"), "PART110")
    assert refusal["cost_key"] == "correct_decision_or_justified_abstention"


def test_a_reobserve_waits_for_its_look_and_is_not_scored():
    g = dg.grade(_request(), _decision("remeasure", route="reobserve"), "PART110")
    assert g["status"] == "awaiting_look" and g["cost_key"] is None and g["cost"] is None and g["correct"] is None


def test_t1_a_sim_truth_answer_is_only_for_a_case_whose_source_is_sim():
    with pytest.raises(dg.GradeError, match="only for a case whose source is sim"):
        dg.grade(_request(source="robot"), _decision("accept"), "PART221")


def test_a_design_the_spec_does_not_list_cannot_be_graded():
    with pytest.raises(dg.GradeError, match="not a design in spec_v2"):
        dg.grade(_request(), _decision("accept"), "PART999")


def test_the_grade_is_json_data():
    json.dumps(dg.grade(_request(), _decision("accept"), "PART221"), allow_nan=False)


def test_the_module_is_python_38_syntax_and_needs_no_yaml():
    src = (_ROOT / "native_mujoco" / "disposition_grade.py").read_text()
    ast.parse(src, feature_version=(3, 8))
    assert "import yaml" not in src
