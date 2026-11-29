"""#216: the twin block of a request (null vs real, torso frame), the destination -> bin-cell map, and the strict
`disposition_twin_outcome.v1` document the twin returns."""
import ast
import copy
import json
import math
import os
import pathlib
import re
import sys

import pytest

_HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(_HERE, "../../native_mujoco"))
sys.path.insert(0, os.path.join(_HERE, "../../src"))

import disposition_contract as dc  # noqa: E402
import disposition_grade as dg  # noqa: E402
import disposition_twin as dt  # noqa: E402
import truth_export as te  # noqa: E402
from scene_io import load_scene  # noqa: E402
from reachy_ai.scene import awareness  # noqa: E402
from reachy_ai.tasks import part_capability as pc  # noqa: E402

_ROOT = pathlib.Path(_HERE).resolve().parents[1]
V2 = "c9194398c3e7d7521b2dcddc2c2a431f44dcfdfed53ad1dbaf18d276951b3a30"


@pytest.fixture(scope="module")
def scene():
    return load_scene(_ROOT / "scenes" / "FWDCenterLabSivaPool.yaml")


def _cell_xyz(scene, cell):
    from placement import cells_from_scene
    c = cells_from_scene(scene)[cell]
    return c.x, c.y, c.top_z


def make_truth(scene, placements, step=100, revision="rev-9"):
    """A real truth.v1 document: `placements` is {object_id: (cell or (x, y, z), quat)}."""
    objects = []
    for oid, (where, quat) in placements.items():
        if isinstance(where, str):
            x, y, top = _cell_xyz(scene, where)
            obj = next(o for o in scene["objects"] if o["id"] == oid)
            half = float(dict(obj["pose"])["position"][2])      # the scene's own resting height above its floor
            where = (x, y, top + half - 0.0)
        objects.append({"object_id": oid, "pos_xyz": list(where), "quat_wxyz": list(quat)})
    state = {"type": "state", "sim_step": step, "sim_time_s": step * 0.002, "scene_revision": revision,
             "objects": objects}
    return te.build_truth(state, scene)


IDENT = (1.0, 0.0, 0.0, 0.0)


# ---- the destination -> bin cell map ----------------------------------------------------------------------

def test_every_place_destination_has_a_distinct_valid_bin_cell():
    assert set(dt.BIN_CELLS) == set(dc.PLACE_DESTINATIONS)
    assert all(re.match(r"^r[1-3]c[1-3]$", c) for c in dt.BIN_CELLS.values())
    assert len(set(dt.BIN_CELLS.values())) == 3


def test_the_bin_cells_cite_the_bin_sweep_and_are_no_longer_pending():
    src = (_ROOT / "native_mujoco" / "disposition_twin.py").read_text()
    assert "PENDING" not in src
    assert "docs/reviews/2026-11-28-disposition-bins/README.md" in src


def test_bin_cell_for_names_the_cell_and_refuses_a_non_bin():
    assert dt.bin_cell_for("left_tray") == dt.BIN_CELLS["left_tray"]
    for bad in ("point_only", "none", "elsewhere"):
        with pytest.raises(dt.TwinError):
            dt.bin_cell_for(bad)


def test_the_bin_cells_are_the_bin_sweeps_choice():
    assert dt.BIN_CELLS == {"left_tray": "r1c1", "right_tray": "r1c2", "rework_tray": "r2c1"}


def test_the_map_is_in_one_place_only():
    """No other module may restate the destination -> cell map."""
    for path in (_ROOT / "web").glob("panel_*.py"):
        text = path.read_text()
        assert not re.search(r"left_tray['\"]\s*:\s*['\"]r\dc\d", text), path.name


# ---- design identity ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("oid,design", [("part221_a", "PART221"), ("part110_b", "PART110"), ("part211_a", "PART211")])
def test_design_comes_from_the_scene_object_id(oid, design):
    assert dt.design_of_object(oid) == design


@pytest.mark.parametrize("oid", ["red_cube", "part221", "part999_a", "part221_ab", "PART221_A", "xpart221_a"])
def test_an_object_that_is_not_a_part_has_no_design(oid):
    assert dt.design_of_object(oid) is None


@pytest.mark.parametrize("instance,oid", [("PART221-A", "part221_a"), ("PART110-B", "part110_b")])
def test_an_instance_id_names_its_scene_object(instance, oid):
    assert dt.object_id_of_instance(instance) == oid


@pytest.mark.parametrize("instance", ["PART221", "part221-a", "PART221-AA", "PART9-A", "", "red_cube"])
def test_an_instance_id_that_is_not_one_is_refused(instance):
    with pytest.raises(dt.TwinError, match="instance"):
        dt.object_id_of_instance(instance)


# ---- the frame: scene (world) -> torso ---------------------------------------------------------------------

def test_the_arm_base_is_the_sims_own_constant():
    assert tuple(te.ARM_BASE_IN_WORLD) == tuple(awareness.ARM_BASE_IN_WORLD) == (0.206, 0.0, 1.15)


def test_part_pose_is_the_truth_in_the_torso_frame(scene):
    truth = make_truth(scene, {"part221_a": ((1.0, 0.25, 0.95), (0.9238795325, 0.0, 0.0, 0.3826834324))})
    pose = dt.part_pose_from_truth(truth, "part221_a")
    assert isinstance(pose, dc.PartPose)
    base = awareness.ARM_BASE_IN_WORLD
    # torso = scene - arm_base_in_world, no rotation (ADR-0010; scripts/perception_grade.py subtracts the same base)
    assert pose.position_m == pytest.approx((1.0 - base[0], 0.25 - base[1], 0.95 - base[2]), abs=1e-12)
    assert pose.position_m == pytest.approx((0.794, 0.25, -0.2), abs=1e-12)
    assert pose.quat_wxyz == pytest.approx((0.9238795325, 0.0, 0.0, 0.3826834324), abs=1e-9)   # wxyz, unrotated


def test_the_conversion_uses_the_base_the_truth_document_records(scene):
    truth = make_truth(scene, {"part221_a": ((1.0, 0.0, 1.0), IDENT)})
    truth = dict(truth, arm_base_in_world=[0.5, 0.0, 0.0])           # a different mount, recorded in the document
    assert dt.part_pose_from_truth(truth, "part221_a").position_m == pytest.approx((0.5, 0.0, 1.0))


def test_a_truth_quaternion_that_is_only_close_to_unit_is_normalised(scene):
    truth = make_truth(scene, {"part221_a": ((1.0, 0.0, 1.0), (1.0004, 0.0, 0.0, 0.0))})   # truth tolerates 1e-3
    pose = dt.part_pose_from_truth(truth, "part221_a")
    assert math.sqrt(sum(c * c for c in pose.quat_wxyz)) == pytest.approx(1.0, abs=1e-12)


def test_a_part_on_the_board_is_below_the_shoulder_in_the_torso_frame(scene):
    truth = make_truth(scene, {"part221_a": ("r2c2", IDENT)})
    pose = dt.part_pose_from_truth(truth, "part221_a")
    assert pose.position_m[2] < 0 and 0.2 < pose.position_m[0] < 0.9        # in front of and below the torso
    assert next(o for o in truth["objects"] if o["id"] == "part221_a")["cell"] == "r2c2"


def test_a_missing_object_is_an_error(scene):
    truth = make_truth(scene, {"part221_a": ("r2c2", IDENT)})
    with pytest.raises(dt.TwinError, match="not in the truth"):
        dt.part_pose_from_truth(truth, "part220_a")


# ---- the twin block: null vs real --------------------------------------------------------------------------

class FakeEvidence:
    """PathEvidence stand-in: a fixed answer per (origin, dest)."""
    def __init__(self, answers):
        self.answers = answers

    def pair(self, design, origin, dest):
        if (origin, dest) in self.answers:
            return self.answers[(origin, dest)], "fake:%s->%s" % (origin, dest)
        return None, "no_evidence:%s->%s" % (origin, dest)


ALL_REACHABLE = {"r%dc%d" % (r, c): True for r in (1, 2, 3) for c in (1, 2, 3)}


def test_a_design_the_arm_cannot_pick_gets_a_null_twin(scene):
    truth = make_truth(scene, {"part220_a": ("r2c2", IDENT)})
    build = dt.build_twin(truth, "part220_a", reachable=ALL_REACHABLE)       # uses the committed table
    assert build.arm_pickable is False and build.twin is None and build.design == "PART220"
    assert build.feasibility == {}
    assert "withdrawal" in build.capability_reason or "clean_withdrawal" in build.capability_reason


def test_the_pickable_set_comes_from_the_table_not_from_code(scene):
    """Same code, a different table: the design the table calls pickable is the one that gets a real twin."""
    truth = make_truth(scene, {"part220_a": ("r2c2", IDENT)})
    table = pc.load_table()
    row = table["PART220"]
    flipped = dict(table, PART220=pc.DesignCapability(**dict(vars(row), arm_pickable=True)))
    real = dt.build_twin(truth, "part220_a", table=flipped, reachable=ALL_REACHABLE)
    assert real.arm_pickable is True and real.twin is not None
    assert dt.build_twin(truth, "part220_a", reachable=ALL_REACHABLE).twin is None


def test_a_design_the_arm_can_pick_gets_a_real_twin(scene):
    truth = make_truth(scene, {"part221_a": ("r2c2", IDENT)})
    answers = {("r2c2", "r1c1"): True, ("r2c2", "r1c2"): False}
    build = dt.build_twin(truth, "part221_a", evidence=FakeEvidence(answers), reachable=ALL_REACHABLE)
    assert build.arm_pickable is True and build.grasp == "side" and build.origin_cell == "r2c2"
    twin = build.twin
    assert isinstance(twin, dc.Twin) and isinstance(twin.part_pose, dc.PartPose)
    assert dict(twin.path_feasibility) == {"left_tray": True, "right_tray": False}       # rework_tray: unknown, omitted
    assert build.sources["left_tray"] == "fake:r2c2->r1c1"
    assert build.sources["rework_tray"].startswith("no_evidence")
    assert build.feasibility == {"left_tray": True, "right_tray": False, "rework_tray": None}
    # the block is exactly what the contract accepts on a sim request
    request = json.loads((_ROOT / "tests/fixtures/disposition/valid/request/sim_twin_degraded.json").read_text())
    request["twin"] = twin.to_dict()
    assert dc.loads_request(json.dumps(request)).twin == twin


def test_the_real_twin_uses_the_bin_sweeps_flights_for_all_three_bins(scene):
    """PART221 from r2c2 completes at r1c1, r1c2 and r2c1 in the bin sweep: all three bins are feasible."""
    truth = make_truth(scene, {"part221_a": ("r2c2", IDENT)})
    build = dt.build_twin(truth, "part221_a", reachable=ALL_REACHABLE)
    assert build.feasibility == {"left_tray": True, "right_tray": True, "rework_tray": True}
    assert dict(build.twin.path_feasibility) == {"left_tray": True, "right_tray": True, "rework_tray": True}
    for destination, cell in dt.BIN_CELLS.items():
        assert build.sources[destination] == (
            "part_capability:docs/reviews/2026-11-28-disposition-bins/raw/flights_part221_a_from_r2c2.jsonl"
            ":flown r2c2->%s" % cell)


def test_a_pickable_part_from_a_cell_the_sweep_did_not_start_from_has_unknown_bins(scene):
    truth = make_truth(scene, {"part221_a": ("r3c3", IDENT)})
    build = dt.build_twin(truth, "part221_a", reachable=ALL_REACHABLE)
    assert build.feasibility == {"left_tray": None, "right_tray": None, "rework_tray": None}
    assert dict(build.twin.path_feasibility) == {} and build.twin.part_pose is not None


def test_a_preflight_provider_overrides_the_evidence_table_and_names_itself(scene):
    truth = make_truth(scene, {"part221_a": ("r2c2", IDENT)})
    calls = []

    def preflight(design, grasp, object_id, origin, dest):
        calls.append((design, grasp, object_id, origin, dest))
        return (dest != "r1c2"), "preflight:place_sweep"

    build = dt.build_twin(truth, "part221_a", preflight=preflight, reachable=ALL_REACHABLE)
    assert build.feasibility == {"left_tray": True, "right_tray": False, "rework_tray": True}
    assert set(build.sources.values()) == {"preflight:place_sweep"}
    assert ("PART221", "side", "part221_a", "r2c2", "r1c1") in calls


def test_an_unreachable_origin_or_bin_cell_is_infeasible_with_the_reason(scene):
    truth = make_truth(scene, {"part221_a": ("r2c2", IDENT)})
    reach = dict(ALL_REACHABLE, r1c2=False)
    build = dt.build_twin(truth, "part221_a", evidence=FakeEvidence({("r2c2", "r1c1"): True}), reachable=reach)
    assert build.feasibility["right_tray"] is False and "r1c2" in build.sources["right_tray"]
    assert "reach" in build.sources["right_tray"]
    build = dt.build_twin(truth, "part221_a", evidence=FakeEvidence({}), reachable=dict(ALL_REACHABLE, r2c2=False))
    assert set(build.feasibility.values()) == {False}


def test_a_part_off_the_grid_cannot_be_picked_so_every_bin_is_infeasible(scene):
    truth = make_truth(scene, {"part221_a": ((1.35, -1.15, 0.0349), IDENT)})           # parked in the pool
    build = dt.build_twin(truth, "part221_a", reachable=ALL_REACHABLE)
    assert build.origin_cell is None and build.arm_pickable is True
    assert dict(build.twin.path_feasibility) == {"left_tray": False, "right_tray": False, "rework_tray": False}
    assert set(build.sources.values()) == {"part_not_on_a_grid_cell"}


def test_a_part_already_in_the_bin_cell_has_no_pair_to_judge(scene):
    truth = make_truth(scene, {"part221_a": (dt.BIN_CELLS["left_tray"], IDENT)})
    build = dt.build_twin(truth, "part221_a", evidence=FakeEvidence({}), reachable=ALL_REACHABLE)
    assert build.feasibility["left_tray"] is None and build.sources["left_tray"] == "origin_is_the_bin_cell"


def test_an_object_that_is_not_a_part_cannot_have_a_twin(scene):
    truth = make_truth(scene, {"red_cube": ("r2c2", IDENT)})
    with pytest.raises(dt.TwinError, match="not a PART design"):
        dt.build_twin(truth, "red_cube", reachable=ALL_REACHABLE)


# ---- contacts ----------------------------------------------------------------------------------------------

def test_contacts_are_summarised_from_the_accumulator_records():
    drained = [{"arm_geom": "r_thumb_col", "object_id": "part221_a", "steps": 4, "max_normal_force_n": 12.5,
                "min_dist_m": -0.0001, "first_sim_step": 1, "last_sim_step": 4, "pos_at_max_force": [0, 0, 0]},
               {"arm_geom": "r_finger_col", "object_id": "part221_a", "steps": 2, "max_normal_force_n": 30.0,
                "min_dist_m": 0.0, "first_sim_step": 1, "last_sim_step": 2, "pos_at_max_force": [0, 0, 0]},
               {"arm_geom": "r_thumb_col", "object_id": "part221_a", "steps": 1, "max_normal_force_n": 3.0,
                "min_dist_m": 0.0, "first_sim_step": 9, "last_sim_step": 9, "pos_at_max_force": [0, 0, 0]}]
    s = dt.summarise_contacts(drained)
    assert s == {"source": "state_stream", "pairs": ["r_finger_col|part221_a", "r_thumb_col|part221_a"],
                 "max_force_n": 30.0}


def test_contacts_not_recorded_are_not_reported_as_none():
    assert dt.summarise_contacts(None) == {"source": "not_recorded", "pairs": [], "max_force_n": None}
    assert dt.summarise_contacts([]) == {"source": "state_stream", "pairs": [], "max_force_n": None}
    assert dt.operator_move_contacts() == {"source": "none_operator_move", "pairs": [], "max_force_n": None}
    # the accumulator's -1 sentinel is "no force", not a force
    s = dt.summarise_contacts([{"arm_geom": "a", "object_id": "b", "max_normal_force_n": -1.0}])
    assert s["max_force_n"] is None and s["pairs"] == ["a|b"]


# ---- the outcome document ----------------------------------------------------------------------------------

def _decision(disposition="accept", refusal=None, route=None):
    doc = json.loads((_ROOT / "tests/fixtures/disposition/valid/decision/accept.json").read_text())
    dest = {"accept": "left_tray", "reject": "right_tray", "rework": "rework_tray"}.get(disposition, "none")
    doc.update(disposition=disposition, refusal=refusal, remeasure_route=route, destination=dest)
    doc["policy"]["spec_sha256"] = V2
    return dc.loads_decision(json.dumps(doc))


def _request():
    return dc.loads_request((_ROOT / "tests/fixtures/disposition/valid/request/sim_twin_degraded.json").read_text())


def _outcome(**over):
    request, decision = _request(), _decision("accept")
    fields = dict(
        request=request, decision=decision, object_id="part221_a", truth_design="PART221", bin_cell="r1c1",
        twin_block=dc.Twin(part_pose=dc.PartPose((0.8, 0.0, -0.4), IDENT), path_feasibility=(("left_tray", True),)),
        capability={"arm_pickable": True, "grasp": "side", "evidence": "docs/reviews/x.json"},
        arm_feasible=True, feasibility_sources={"left_tray": "fake", "right_tray": "x", "rework_tray": "x"},
        placed_by="arm", placed=True, arm_attempt={"status": "completed", "detail": "ok"}, operator_move_offered=False,
        final_pose={"position_m": [0.9, 0.1, -0.4], "quat_wxyz": [1.0, 0.0, 0.0, 0.0], "cell": "r1c1"},
        contacts={"source": "state_stream", "pairs": ["r_thumb_col|part221_a"], "max_force_n": 40.0},
        grade=dg.grade(request, decision, "PART221"),
        sim={"sim_step": 500, "sim_time_s": 1.0, "scene_revision": "rev-9"}, recorded_utc="2026-11-28T10:00:00Z")
    fields.update(over)
    return dt.make_outcome(**fields)


def test_an_arm_outcome_validates_and_round_trips_canonically():
    doc = _outcome()
    assert doc["schema_version"] == dt.OUTCOME_SCHEMA == "disposition_twin_outcome.v1"
    text = dt.dumps_outcome(doc)
    assert text.endswith("\n") and text == json.dumps(json.loads(text), sort_keys=True, indent=2) + "\n"
    again = dt.loads_outcome(text)
    assert again == doc and dt.dumps_outcome(again) == text
    assert doc["input_source"] == "sim_truth"
    assert doc["decision"]["policy"]["spec_sha256"] == V2 and doc["decision"]["configuration"] == "E"
    assert doc["twin_block"]["part_pose"]["quat_wxyz"] == [1.0, 0.0, 0.0, 0.0]
    assert doc["grade"]["cost_key"] == "correct_decision_or_justified_abstention"


def test_an_operator_move_outcome_has_no_contacts_and_a_null_twin():
    doc = _outcome(twin_block=None, capability={"arm_pickable": False, "grasp": "side", "evidence": "e"},
                   arm_feasible=False, placed_by="operator_sim", arm_attempt=None,
                   contacts=dt.operator_move_contacts())
    assert doc["placed_by"] == "operator_sim" and doc["arm_feasible"] is False and doc["twin_block"] is None
    assert dt.loads_outcome(dt.dumps_outcome(doc)) == doc


def test_a_no_motion_outcome_places_nothing():
    request, decision = _request(), _decision("remeasure", route="refer")
    doc = _outcome(decision=decision, bin_cell=None, twin_block=None, arm_feasible=None, placed_by=None,
                   placed=False, arm_attempt=None, final_pose=None, contacts=dt.operator_move_contacts(),
                   capability={"arm_pickable": False, "grasp": "side", "evidence": "e"},
                   grade=dg.grade(request, decision, "PART221"))
    assert doc["placed"] is False and doc["placed_by"] is None and doc["arm_feasible"] is None
    assert doc["bin_cell"] is None


def test_an_arm_refusal_is_reported_truthfully_with_the_operator_move_offered():
    doc = _outcome(placed_by=None, placed=False, arm_attempt={"status": "failed", "detail": "withdrawal refused"},
                   operator_move_offered=True)
    assert doc["arm_feasible"] is True and doc["placed"] is False and doc["operator_move_offered"] is True


@pytest.mark.parametrize("mutate,why", [
    (lambda d: d.update(extra=1), "fields"),
    (lambda d: d.pop("grade"), "fields"),
    (lambda d: d.update(schema_version="disposition_twin_outcome.v2"), "schema_version"),
    (lambda d: d.update(placed_by="robot"), "placed_by"),
    (lambda d: d.update(placed="yes"), "placed"),
    (lambda d: d.update(arm_feasible="maybe"), "arm_feasible"),
    (lambda d: d.update(input_source="perceived"), "input_source"),
    (lambda d: d.update(recorded_utc="yesterday"), "recorded_utc"),
    (lambda d: d["sim"].update(sim_step=-1), "sim_step"),
    (lambda d: d["sim"].update(sim_time_s=float("nan")), "sim_time_s"),
    (lambda d: d["sim"].update(extra=1), "sim"),
    (lambda d: d["contacts"].update(source="guess"), "contacts.source"),
    (lambda d: d["contacts"].update(max_force_n=-3.0), "max_force_n"),
    (lambda d: d["final_pose"].update(position_m=[0, 0]), "position_m"),
    (lambda d: d["decision"].update(destination="mars"), "destination"),
    (lambda d: d["decision"]["policy"].update(spec_sha256="abc"), "spec_sha256"),
    (lambda d: d["case"].update(extra=1), "case"),
    (lambda d: d["capability"].update(arm_pickable=1), "arm_pickable"),
    (lambda d: d["feasibility_sources"].update(mars="x"), "feasibility_sources"),
    (lambda d: d["grade"].update(extra=1), "grade"),
    (lambda d: d["arm_attempt"].update(status="maybe"), "arm_attempt.status"),
    (lambda d: d["twin_block"].update(extra=1), "twin_block"),
])
def test_validation_refuses_a_malformed_document(mutate, why):
    doc = copy.deepcopy(_outcome())
    mutate(doc)
    with pytest.raises(dt.TwinError) as exc:
        dt.validate_outcome(doc)
    assert why in str(exc.value)


@pytest.mark.parametrize("over,why", [
    (dict(placed_by="arm", placed=False), "placed_by"),                              # a mover with nothing placed
    (dict(placed_by=None, placed=True, bin_cell="r1c1", arm_attempt=None), None),    # already in the bin: allowed
    (dict(placed_by="operator_sim", arm_attempt=None), "contacts"),                  # an operator move has no contacts
    (dict(capability={"arm_pickable": False, "grasp": "side", "evidence": "e"}), "arm_feasible"),  # arm needs pickable
    (dict(arm_feasible=False), "arm_feasible"),                                      # the arm placed it, yet infeasible
    (dict(arm_attempt=None), "arm_attempt"),
    (dict(bin_cell=None), "bin_cell"),                                               # an accept goes to a bin cell
])
def test_the_fields_must_agree_with_each_other(over, why):
    if why is None:
        assert _outcome(**over)["placed"] is True
        return
    with pytest.raises(dt.TwinError) as exc:
        _outcome(**over)
    assert why in str(exc.value)


def test_loads_refuses_duplicate_keys_nan_and_non_objects():
    text = dt.dumps_outcome(_outcome())
    with pytest.raises(dt.TwinError, match="duplicate"):
        dt.loads_outcome(text.replace('"placed": true', '"placed": true, "placed": true', 1))
    with pytest.raises(dt.TwinError, match="NaN"):
        dt.loads_outcome(text.replace('"sim_time_s": 1.0', '"sim_time_s": NaN'))
    with pytest.raises(dt.TwinError):
        dt.loads_outcome("[]")
    with pytest.raises(dt.TwinError, match="JSON"):
        dt.loads_outcome("{")


def test_the_outcome_maps_onto_the_tabletops_twin_result():
    """The tabletop's store.TwinResult is (feasible, placed, contacts as names): the projection is lossless for those."""
    doc = _outcome()
    assert dt.to_twin_result(doc) == {"feasible": True, "placed": True, "contacts": ["r_thumb_col|part221_a"]}
    nothing = _outcome(contacts=dt.summarise_contacts(None), placed_by=None, placed=False, arm_attempt=None)
    assert dt.to_twin_result(nothing)["contacts"] is None             # not measured is not "none seen"


def test_the_docstring_says_where_feasible_placed_contacts_go():
    doc = dt.__doc__
    assert "(feasible, placed, contacts)" in doc and "v2" in doc and "tabletop proposal" in doc


def test_the_modules_are_python_38_syntax():
    for name in ("disposition_twin.py", "disposition_grade.py"):
        ast.parse((_ROOT / "native_mujoco" / name).read_text(), feature_version=(3, 8))
