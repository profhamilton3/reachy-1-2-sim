"""#216 O2: ONE machine-readable table says which PART designs the arm can pick, and it agrees with its evidence.

The table (src/reachy_ai/tasks/part_capability.json) is derived from docs/reviews/2026-11-27-part-grasps/results/.
When #227 flies a design to completion and updates the evidence and the table, the consumer switches by itself:
`test_every_row_agrees_with_its_evidence_file` is the test that fails if one is updated without the other.
"""
import ast
import copy
import json
import os
import pathlib
import sys

import pytest

_HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(_HERE, "../../src"))

from reachy_ai.tasks import part_capability as pc  # noqa: E402

_ROOT = pathlib.Path(_HERE).resolve().parents[1]
_DESIGNS = pc.DESIGNS


def _evidence(design):
    return json.loads((_ROOT / pc.evidence_path_for(design)).read_text())


def _table_text():
    return pathlib.Path(pc.TABLE_FILE).read_text()


def test_the_table_has_one_row_per_design_in_the_part_set():
    table = pc.load_table()
    assert tuple(sorted(table)) == _DESIGNS == ("PART110", "PART111", "PART120", "PART121",
                                                "PART210", "PART211", "PART220", "PART221")


@pytest.mark.parametrize("design", _DESIGNS)
def test_every_row_agrees_with_its_evidence_file(design):
    row = pc.load_table()[design]
    path = _ROOT / row.evidence
    assert path.is_file(), "the row's evidence file is missing: %s" % row.evidence
    derived = pc.derive_row(design, json.loads(path.read_text()), row.evidence, pc.load_sweep_rows(str(_ROOT)))
    data = json.loads(_table_text())
    committed = next(r for r in data["designs"] if r["design"] == design)
    assert committed == derived, "the table row and its evidence disagree: run part_capability.py --write"


def test_the_whole_file_is_what_the_evidence_derives():
    assert _table_text() == pc.dumps(pc.derive_table(str(_ROOT)))


def test_only_part221_is_pickable_today_and_part220_is_not():
    table = pc.load_table()
    assert [d for d in _DESIGNS if table[d].arm_pickable] == ["PART221"]
    assert pc.arm_pickable("PART221") is True
    assert pc.arm_pickable("PART220") is False
    assert "clean_withdrawal" in table["PART220"].reason and "0.5 N" in table["PART220"].reason
    assert table["PART221"].grasp == "side" and table["PART110"].grasp == "crane"


def _pairs(entries):
    return {(e.origin, e.dest) for e in entries}


def test_the_flown_and_refused_pairs_are_the_evidence_s():
    table = pc.load_table()
    sweep, grasps = "flights_part22", "results/part"
    p221 = table["PART221"]
    assert _pairs(p221.cell_pairs_flown) == {("r2c2", d) for d in ("r1c1", "r1c2", "r1c3", "r2c1")}
    assert _pairs(p221.cell_pairs_refused) == {("r2c2", d) for d in ("r2c3", "r3c1", "r3c2", "r3c3")}
    p220 = table["PART220"]
    assert _pairs(p220.cell_pairs_flown) == {("r2c2", d) for d in ("r1c2", "r2c1", "r2c3")}
    assert ("r2c2", "r1c1") in _pairs(p220.cell_pairs_refused)       # placed, then the withdrawal was refused
    assert table["PART110"].cell_pairs_flown == () and len(table["PART110"].cell_pairs_refused) == 7
    assert _pairs(table["PART210"].cell_pairs_refused) == {("r2c2", "r1c1")}
    # every pair records an evidence file that exists, and every refusal says why
    for row in table.values():
        for e in row.cell_pairs_flown + row.cell_pairs_refused:
            assert (_ROOT / e.evidence).is_file(), e
        assert all(e.reason for e in row.cell_pairs_refused) and not any(e.reason for e in row.cell_pairs_flown)
    assert all(sweep in e.evidence for e in p221.cell_pairs_flown)
    assert "results/part210.json" in table["PART210"].cell_pairs_refused[0].evidence


def test_each_pair_agrees_with_its_evidence_line():
    """Re-read every pair's own evidence and apply the six criteria again."""
    for row in pc.load_table().values():
        for kind, entries in (("flown", row.cell_pairs_flown), ("refused", row.cell_pairs_refused)):
            for e in entries:
                path = _ROOT / e.evidence
                if path.suffix == ".jsonl":
                    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
                    hit = [r for r in rows if r["job"]["oid"] == row.design.lower() + "_a"
                           and (r["job"]["origin"], r["job"]["dest"]) == (e.origin, e.dest) and not r["job"].get("others")]
                    assert len(hit) == 1, (row.design, e)
                    crit = hit[0].get("criteria")
                    ok = (isinstance(crit, dict) and all(v is True for v in crit.values()) and not hit[0].get("halt")
                          and not hit[0].get("aborted") and not hit[0].get("refusal") and not hit[0].get("refused"))
                    assert ok == (kind == "flown"), (row.design, e)


def test_the_bin_sweeps_other_parts_rows_are_not_counted():
    rows = [("x.jsonl", {"job": {"oid": "part221_a", "origin": "r2c2", "dest": "r1c1", "others": {"part220_b": "r2c1"}},
                         "criteria": {"a": True}, "halt": None, "aborted": None, "refusal": None})]
    assert pc.sweep_pairs("PART221", rows) == []


def test_the_bin_sweep_applies_the_six_criteria_to_a_row():
    ok = {"a": True, "b": True}
    rows = [("s.jsonl", {"job": {"oid": "part221_a", "origin": "r2c2", "dest": d}, **extra}) for d, extra in [
        ("r1c1", {"criteria": ok, "halt": None, "aborted": None, "refusal": None}),
        ("r1c2", {"criteria": {"a": True, "b": False}, "halt": "grip stuck", "aborted": None, "refusal": None}),
        ("r1c3", {"criteria": ok, "halt": None, "aborted": "not carried", "refusal": None}),
        ("r2c1", {"refused": "destination: no pose", "detail": {}}),
        ("r2c3", {"criteria": {}, "halt": None, "aborted": None, "refusal": None})]]
    rows.append(("s.jsonl", {"job": {"oid": "part220_a", "origin": "r2c2", "dest": "r1c1"}, "criteria": ok}))
    by = {p["dest"]: p for p in pc.sweep_pairs("PART221", rows)}
    assert "reason" not in by["r1c1"] and by["r1c1"]["evidence"] == "s.jsonl"
    assert by["r1c2"]["reason"] == "failed b; grip stuck"
    assert by["r1c3"]["reason"] == "not carried"
    assert by["r2c1"]["reason"] == "refused before the flight: destination: no pose"
    assert by["r2c3"]["reason"] == "no criteria were recorded"
    assert len(by) == 5                                           # the PART220 row is another design's


def test_agreeing_sources_keep_the_later_and_a_refusal_wins_a_disagreement():
    flown_a = {"origin": "r2c2", "dest": "r1c1", "evidence": "a"}
    flown_b = {"origin": "r2c2", "dest": "r1c1", "evidence": "b"}
    refused_b = {"origin": "r2c2", "dest": "r1c1", "evidence": "b", "reason": "withdrawal refused"}
    assert pc._merge([flown_a, flown_b]) == ([flown_b], [])
    assert pc._merge([flown_a, refused_b]) == ([], [refused_b])
    flown, refused = pc._merge([refused_b, flown_a])
    assert flown == [] and "conflicting evidence" in refused[0]["reason"] and "withdrawal refused" in refused[0]["reason"]


def test_part220_has_flown_pairs_but_is_still_not_pickable():
    """The owner requires five seeded repeat runs (#216) first: the bin sweep's flights must not flip it."""
    row = pc.load_table()["PART220"]
    assert len(row.cell_pairs_flown) >= 3 and {"r1c2", "r2c1", "r2c3"} <= {e.dest for e in row.cell_pairs_flown}
    assert row.arm_pickable is False and pc.arm_pickable("PART220") is False
    assert "clean_withdrawal" in row.reason                       # from the per-design result, not the sweep


def test_pair_evidence_never_changes_arm_pickable():
    ev = _evidence("PART220")
    sweep = pc.load_sweep_rows(str(_ROOT))
    with_sweep = pc.derive_row("PART220", ev, "x", sweep)
    without = pc.derive_row("PART220", ev, "x", [])
    assert with_sweep["arm_pickable"] is without["arm_pickable"] is False and with_sweep["reason"] == without["reason"]
    assert len(with_sweep["cell_pairs_flown"]) > len(without["cell_pairs_flown"])


# ---- the derivation rule ----------------------------------------------------------------------------------

def _flown(**over):
    base = {"origin": "r1c1", "dest": "r1c2", "grasp": "side-on", "final": "PRESENT",
            "criteria": {"placed_on_target": True, "clean_withdrawal": True},
            "refusal_in_flight": None, "halt": None, "aborted": None}
    base.update(over)
    return {"planner": "side", "refused_pairs": [], "flown": base}


def test_all_criteria_met_makes_a_design_pickable():
    assert pc.derive_row("PART221", _flown(), "x")["arm_pickable"] is True


@pytest.mark.parametrize("over", [
    {"criteria": {"placed_on_target": True, "clean_withdrawal": False}},   # one criterion false
    {"criteria": {}},                                                      # no criteria recorded
    {"criteria": None},                                                    # the crane stopped before them
    {"halt": "the grip did not let go"},
    {"refusal_in_flight": "palm_route: -6 mm"},
    {"aborted": "carried back"},
])
def test_anything_short_of_every_criterion_is_not_pickable(over):
    assert pc.derive_row("PART220", _flown(**over), "x")["arm_pickable"] is False


def test_an_unflown_design_is_not_pickable():
    row = pc.derive_row("PART110", {"planner": "crane", "flown": None,
                                    "refused_pairs": [{"origin": "r1c1", "dest": "r1c2", "why": "no pose"}]}, "x")
    assert row["arm_pickable"] is False and row["cell_pairs_flown"] == [] and "no pose" in row["reason"]


def test_a_consumer_switches_when_the_evidence_changes():
    """The point of O2: update the evidence, regenerate, and the same code answers differently."""
    ev = _evidence("PART220")
    ev["flown"]["criteria"] = {k: True for k in ev["flown"]["criteria"]}
    ev["flown"]["halt"] = None
    row = pc.derive_row("PART220", ev, pc.evidence_path_for("PART220"))
    assert row["arm_pickable"] is True
    table = pc.parse_table(json.dumps(dict(json.loads(_table_text()), designs=[
        row if r["design"] == "PART220" else r for r in json.loads(_table_text())["designs"]])))
    assert pc.arm_pickable("PART220", table) is True
    assert pc.arm_pickable("PART220") is False        # the committed table is untouched


# ---- the table is read strictly ---------------------------------------------------------------------------

def _data():
    return json.loads(_table_text())


def test_a_table_with_an_unknown_or_missing_field_is_refused():
    data = _data()
    data["designs"][0]["extra"] = 1
    with pytest.raises(pc.CapabilityError, match="exactly the fields"):
        pc.parse_table(json.dumps(data))
    data = _data()
    del data["designs"][0]["reason"]
    with pytest.raises(pc.CapabilityError, match="exactly the fields"):
        pc.parse_table(json.dumps(data))


def test_a_table_missing_a_design_or_repeating_one_is_refused():
    data = _data()
    data["designs"].pop()
    with pytest.raises(pc.CapabilityError, match="exactly"):
        pc.parse_table(json.dumps(data))
    data = _data()
    data["designs"].append(copy.deepcopy(data["designs"][0]))
    with pytest.raises(pc.CapabilityError, match="twice"):
        pc.parse_table(json.dumps(data))


@pytest.mark.parametrize("field,value", [
    ("arm_pickable", "yes"), ("grasp", "top-down"), ("evidence", "/etc/passwd"), ("evidence", "../x.json"),
    ("cell_pairs_flown", [["r1c1"]]), ("cell_pairs_refused", [["r9c9", "r1c1"]]), ("reason", ""),
])
def test_a_bad_value_is_refused(field, value):
    data = _data()
    data["designs"][0][field] = value
    with pytest.raises(pc.CapabilityError):
        pc.parse_table(json.dumps(data))


def test_an_unknown_design_is_an_error_not_a_default():
    with pytest.raises(pc.CapabilityError, match="not a PART design"):
        pc.arm_pickable("PART999")


# ---- per-pair evidence ------------------------------------------------------------------------------------

def test_path_evidence_says_feasible_infeasible_or_unknown():
    ev = pc.PathEvidence()
    for dest in ("r1c1", "r1c2", "r2c1"):                                       # the three bins, from r2c2
        ok, source = ev.pair("PART221", "r2c2", dest)
        assert ok is True and "2026-11-28-disposition-bins/raw/flights_part221_a_from_r2c2.jsonl" in source
    assert ev.pair("PART210", "r2c2", "r1c1")[0] is False                       # planning refused it
    bad, why = ev.pair("PART221", "r2c2", "r3c3")
    assert bad is False and "grip did not let go" in why
    assert ev.pair("PART220", "r2c2", "r1c1")[0] is False                       # placed, withdrawal refused
    unknown, why = ev.pair("PART221", "r3c3", "r1c1")
    assert unknown is None and why.startswith("no_evidence")                    # never tried: NOT false


# ---- no design name is hard-coded as pickable in code -----------------------------------------------------

def test_no_code_names_a_design_as_pickable():
    """O2: the one table is the only place that says so. Scan the new consumer code for design literals."""
    import re
    files = [_ROOT / "web" / "panel_disposition.py", _ROOT / "native_mujoco" / "disposition_twin.py",
             _ROOT / "native_mujoco" / "disposition_grade.py"]
    for path in files:
        if not path.exists():
            continue
        for lineno, line in enumerate(path.read_text().splitlines(), 1):
            code = line.split("#", 1)[0]
            if re.search(r"['\"]PART[12][12][01]['\"]", code):
                pytest.fail("%s:%d names a design in code: %s" % (path.name, lineno, line.strip()))


def test_the_module_is_python_38_syntax():
    src = pathlib.Path(pc.__file__).read_text()
    ast.parse(src, feature_version=(3, 8))
