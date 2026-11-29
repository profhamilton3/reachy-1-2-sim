"""#216: the panel's disposition consumer, against fakes. Nothing here starts a simulator, the SDK, Docker or a panel.

The world is a small fake: object placements the fake executor and the fake operator mover change, read back through
REAL `truth.v1` documents built from the real scene file, so frames, cells and grading are the production code's.
"""
import ast
import json
import os
import pathlib
import sys
import threading
import types

import pytest

_HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(_HERE, "../../web"))
sys.path.insert(0, os.path.join(_HERE, "../../native_mujoco"))
sys.path.insert(0, os.path.join(_HERE, "../../src"))

import disposition_contract as dc  # noqa: E402
import disposition_grade as dg  # noqa: E402
import disposition_twin as dt  # noqa: E402
import panel_disposition as pd  # noqa: E402
import truth_export as te  # noqa: E402
from panel_executor import ExecutionResult  # noqa: E402
from panel_routes import PanelRoutes  # noqa: E402
from panel_scene import apply_snapshot, scene_view_from_doc  # noqa: E402
from panel_sim_link import SimSnapshot  # noqa: E402
from placement import cells_from_scene, pool_ids  # noqa: E402
from scene_io import load_scene  # noqa: E402
from tasks import PlannerOutcome, Proposal  # noqa: E402

_ROOT = pathlib.Path(_HERE).resolve().parents[1]
V2 = "c9194398c3e7d7521b2dcddc2c2a431f44dcfdfed53ad1dbaf18d276951b3a30"
V1 = "9797aa81c40c687e548bf14f7df7d29494a55eba3b8ee51d13026a25945fe9ac"
SESSION = "sess-1"
IDENT = [1.0, 0.0, 0.0, 0.0]


@pytest.fixture(scope="module")
def scene_doc():
    return load_scene(_ROOT / "scenes" / "FWDCenterLabSivaPool.yaml")


# ---------------------------------------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------------------------------------

class World:
    """Where the parts are. `truth()` is a real truth.v1 document of it; every read is a newer sim step."""

    def __init__(self, scene_doc, placements):
        self.scene = scene_doc
        self.where = dict(placements)          # object id -> cell name or (x, y, z)
        self.step = 1000
        self.cells = cells_from_scene(scene_doc)
        self.live = True

    def _xyz(self, oid, where):
        if isinstance(where, str):
            c = self.cells[where]
            obj = next(o for o in self.scene["objects"] if o["id"] == oid)
            return (c.x, c.y, c.top_z + dict(obj["pose"])["position"][2])
        return where

    def truth(self):
        if not self.live:
            return None
        self.step += 7
        state = {"type": "state", "sim_step": self.step, "sim_time_s": self.step * 0.002,
                 "scene_revision": "rev-1",
                 "objects": [{"object_id": oid, "pos_xyz": list(self._xyz(oid, w)), "quat_wxyz": IDENT}
                             for oid, w in sorted(self.where.items())]}
        return te.build_truth(state, self.scene)


class Link:
    def __init__(self, live=True):
        self.status = {"state": "connected", "live": live}

    def stop(self):
        pass


class FakeExecutor:
    def __init__(self, world, status="completed", detail="moved it", available=(True, ""), lands=True,
                 evidence=None):
        self.world, self.status, self.detail, self._available = world, status, detail, available
        self.lands, self.evidence = lands, evidence or {}
        self.executed = []
        self.checked = []

    def available(self, proposal=None):
        self.checked.append(proposal)
        return self._available

    def execute(self, proposal, *, should_cancel=None, on_phase=None):
        self.executed.append(proposal)
        if on_phase:
            on_phase("lifting")
        if self.status == "completed" and self.lands:
            self.world.where[proposal.object_id] = proposal.cell
        return ExecutionResult(status=self.status, detail=self.detail, evidence=dict(self.evidence))


class FakeMover:
    def __init__(self, world, accepted=True, error="", lands=True):
        self.world, self.accepted, self.error, self.lands = world, accepted, error, lands
        self.calls = []

    def place(self, object_id, cell, *, allow_unreachable=False):
        self.calls.append((object_id, cell, allow_unreachable))
        if self.accepted and self.lands:
            self.world.where[object_id] = cell
        return pd.PlaceResult(self.accepted, self.error, self.world.step + 3)


class FakePlanner:
    def __init__(self, refusal=None, wrong=False):
        self.requests, self.refusal, self.wrong = [], refusal, wrong

    def __call__(self, request):
        self.requests.append(request.text)
        if self.refusal:
            return PlannerOutcome(kind="clarification", message=self.refusal)
        words = request.text.split()
        oid, cell = words[1], words[3]
        return PlannerOutcome(kind="proposal", proposal=Proposal(
            plan_id="p1", plan_version=0, task_type="place_on_cell" if not self.wrong else "wave", object_id=oid,
            cell=cell, route="CRANE_PLACE", target_id=oid, destination="cell:" + cell, destination_kind="cell"))


class Validator:
    def __init__(self, ok=True, why=""):
        self.ok, self.why, self.seen = ok, why, []

    def __call__(self, proposal):
        self.seen.append(proposal)
        return self.ok, self.why


def make_service(scene_doc, tmp_path, placements, *, live=True, executor_kw=None, mover_kw=None, planner=None,
                 validator=None, table=None, evidence=None, contacts=None, **kw):
    world = World(scene_doc, placements)
    world.live = live
    cells = cells_from_scene(scene_doc)
    view = scene_view_from_doc(scene_doc, cells, placeable=pool_ids(scene_doc))
    parts = types.SimpleNamespace(world=world, executor=FakeExecutor(world, **(executor_kw or {})),
                                  mover=FakeMover(world, **(mover_kw or {})), planner=planner or FakePlanner(),
                                  validator=validator or Validator(), view=view)
    clock = iter(range(10 ** 6))
    parts.service = pd.DispositionService(
        link=Link(live), scene_provider=lambda: view, truth_provider=world.truth, planner=parts.planner,
        validator=parts.validator, executor=parts.executor, mover=parts.mover, artifact_dir=str(tmp_path),
        table=table, evidence=evidence, contacts_provider=contacts, utc_now=lambda: "2026-11-28T10:00:00Z",
        monotonic=lambda: next(clock) / 100.0, sleep=lambda s: None, spawn=lambda fn: fn(), **kw)
    return parts


def request_doc(instance="PART221-A", source="sim", twin=None, request_id="req-1", cell_ready=True):
    doc = json.loads((_ROOT / "tests/fixtures/disposition/valid/request/sim_twin_degraded.json").read_text())
    doc.update(request_id=request_id, twin=twin, source=source)
    doc["case"].update(instance_id=instance, expected_design_id=instance.split("-")[0])
    if source == "robot":
        doc.update(input_source="perceived", degradation=[], twin=None)
        doc["observation"]["bundle"] = {"path": "p", "sha256": "a" * 64}
    if not cell_ready:
        doc["health"] = {"cell_ready": False, "precapture": None}
    return doc


def decision_doc(disposition="accept", refusal=None, route=None, request_id="req-1", sha=V2):
    doc = json.loads((_ROOT / "tests/fixtures/disposition/valid/decision/accept.json").read_text())
    dest = {"accept": "left_tray", "reject": "right_tray", "rework": "rework_tray"}.get(disposition, "none")
    doc.update(request_id=request_id, disposition=disposition, refusal=refusal, remeasure_route=route,
               destination=dest)
    doc["policy"]["spec_sha256"] = sha
    return doc


def written(tmp_path):
    return sorted(p for p in tmp_path.iterdir() if p.name.startswith("disposition_outcome_"))


def outcome_from(path):
    return dt.loads_outcome(pathlib.Path(path).read_text())


# ---------------------------------------------------------------------------------------------------------
# The twin endpoint
# ---------------------------------------------------------------------------------------------------------

def test_the_twin_for_a_pickable_design_is_real_and_in_the_torso_frame(scene_doc, tmp_path):
    p = make_service(scene_doc, tmp_path, {"part221_a": "r2c2"})
    out = p.service.twin_for("PART221-A")
    assert out["arm_pickable"] is True and out["design"] == "PART221" and out["origin_cell"] == "r2c2"
    twin = dc.Twin.from_dict(out["twin"])
    truth = p.world.truth()
    world_pos = next(o for o in truth["objects"] if o["id"] == "part221_a")["pos_xyz"]
    assert twin.part_pose.position_m == pytest.approx(
        [w - b for w, b in zip(world_pos, (0.206, 0.0, 1.15))], abs=1e-9)
    assert dict(twin.path_feasibility) == {"left_tray": True, "right_tray": True, "rework_tray": True}   # bin sweep
    assert out["bin_cells"] == dt.BIN_CELLS and out["feasibility_sources"]["left_tray"].startswith("part_capability")
    assert not p.executor.executed and not p.mover.calls            # a read: nothing moved


def test_the_twin_for_a_design_the_arm_cannot_pick_is_null(scene_doc, tmp_path):
    p = make_service(scene_doc, tmp_path, {"part220_a": "r2c2"})
    out = p.service.twin_for("PART220-A")
    assert out["twin"] is None and out["arm_pickable"] is False and "clean_withdrawal" in out["capability_reason"]


@pytest.mark.parametrize("instance,code", [("PART221", "bad_instance"), ("red_cube", "bad_instance"),
                                           ("PART221-B", "not_in_scene")])
def test_the_twin_refuses_what_is_not_a_part_in_the_scene(scene_doc, tmp_path, instance, code):
    p = make_service(scene_doc, tmp_path, {"part221_a": "r2c2"})
    with pytest.raises(pd.DispositionError) as exc:
        p.service.twin_for(instance)
    assert exc.value.code == code


def test_no_twin_without_the_live_simulator(scene_doc, tmp_path):
    p = make_service(scene_doc, tmp_path, {"part221_a": "r2c2"}, live=False)
    with pytest.raises(pd.DispositionError) as exc:
        p.service.twin_for("PART221-A")
    assert exc.value.code == "backend_not_simulator" and exc.value.status == 409


# ---------------------------------------------------------------------------------------------------------
# Refusals at plan time: nothing moves, nothing is written
# ---------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("what,mutate,code", [
    ("bad request", lambda r, d: r.update(extra=1), "invalid_request"),
    ("bad decision", lambda r, d: d.update(extra=1), "invalid_decision"),
    ("decision for another request", lambda r, d: d.update(request_id="other"), "request_mismatch"),
    ("a robot request", lambda r, d: r.update(source="robot", input_source="perceived", degradation=[], twin=None,
                                              observation=dict(r["observation"], bundle={"path": "p", "sha256": "a" * 64})),
     "not_a_sim_request"),
    ("an unknown spec hash", lambda r, d: d["policy"].update(spec_sha256="1" * 64), "cannot_grade"),
    ("a part not in the scene", lambda r, d: r["case"].update(instance_id="PART221-B"), "not_in_scene"),
    ("not a part instance", lambda r, d: r["case"].update(instance_id="red_cube"), "bad_instance"),
])
def test_plan_refuses_and_touches_nothing(scene_doc, tmp_path, what, mutate, code):
    p = make_service(scene_doc, tmp_path, {"part221_a": "r2c2"})
    req, dec = request_doc(), decision_doc()
    mutate(req, dec)
    with pytest.raises(pd.DispositionError) as exc:
        p.service.plan(SESSION, req, dec)
    assert exc.value.code == code, what
    assert not p.executor.executed and not p.mover.calls and not p.planner.requests and not written(tmp_path)


def test_plan_refuses_when_the_backend_is_not_the_simulator(scene_doc, tmp_path):
    p = make_service(scene_doc, tmp_path, {"part221_a": "r2c2"}, live=False)
    with pytest.raises(pd.DispositionError) as exc:
        p.service.plan(SESSION, request_doc(), decision_doc())
    assert exc.value.code == "backend_not_simulator"
    assert not p.executor.executed and not p.mover.calls and not written(tmp_path)


def test_a_json_string_is_validated_byte_for_byte_and_a_duplicate_key_is_refused(scene_doc, tmp_path):
    p = make_service(scene_doc, tmp_path, {"part221_a": "r2c2"})
    text = json.dumps(request_doc()).replace('"request_id": "req-1"', '"request_id": "req-1", "request_id": "x"')
    with pytest.raises(pd.DispositionError) as exc:
        p.service.plan(SESSION, text, decision_doc())
    assert exc.value.code == "invalid_request" and "duplicate" in exc.value.message
    ok = p.service.plan(SESSION, json.dumps(request_doc()), json.dumps(decision_doc()))
    assert ok["mode"] == "arm"


def test_a_part_that_is_not_a_design_in_the_spec_is_not_graded_or_moved(scene_doc, tmp_path):
    p = make_service(scene_doc, tmp_path, {"red_cube": "r2c2"})
    req = request_doc()
    req["case"]["instance_id"] = "PART221-A"
    with pytest.raises(pd.DispositionError) as exc:
        p.service.plan(SESSION, req, decision_doc())
    assert exc.value.code == "not_in_scene"            # the instance names part221_a, and that is not on the board


# ---------------------------------------------------------------------------------------------------------
# No motion: remeasure, refusal, already in the bin
# ---------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("decision", [
    decision_doc("remeasure", route="refer"), decision_doc("remeasure", route="reobserve"),
    decision_doc(None, refusal="spec_unknown"), decision_doc(None, refusal="beyond_capability")])
def test_a_remeasure_or_a_refusal_places_nothing(scene_doc, tmp_path, decision):
    p = make_service(scene_doc, tmp_path, {"part221_a": "r2c2"})
    card = p.service.plan(SESSION, request_doc(), decision)
    assert card["mode"] == "none" and card["state"] == "done" and card["bin_cell"] is None
    assert not p.executor.executed and not p.mover.calls and not p.planner.requests
    assert p.world.where["part221_a"] == "r2c2"
    (path,) = written(tmp_path)
    doc = outcome_from(path)
    assert doc["placed"] is False and doc["placed_by"] is None and doc["arm_feasible"] is None
    assert doc["bin_cell"] is None and doc["contacts"]["pairs"] == []
    assert doc["final_pose"]["cell"] == "r2c2"                     # it stayed where it was
    assert card["outcomes"][0] == doc
    with pytest.raises(pd.DispositionError) as exc:
        p.service.confirm(SESSION, card["plan_id"], "operator_sim")      # there is nothing to confirm
    assert exc.value.code == "plan_finished"


def test_a_part_already_on_its_bin_cell_is_not_moved(scene_doc, tmp_path):
    p = make_service(scene_doc, tmp_path, {"part221_a": dt.BIN_CELLS["left_tray"]})
    card = p.service.plan(SESSION, request_doc(), decision_doc())
    assert card["mode"] == "none" and not p.executor.executed and not p.mover.calls
    doc = outcome_from(written(tmp_path)[0])
    assert doc["placed"] is True and doc["placed_by"] is None and doc["final_pose"]["cell"] == "r1c1"


# ---------------------------------------------------------------------------------------------------------
# The arm path
# ---------------------------------------------------------------------------------------------------------

def test_an_arm_pickable_part_with_a_feasible_bin_is_planned_for_the_arm_and_nothing_moves_yet(scene_doc, tmp_path):
    p = make_service(scene_doc, tmp_path, {"part221_a": "r2c2"})
    card = p.service.plan(SESSION, request_doc(), decision_doc("accept"))
    assert card["mode"] == "arm" and card["state"] == "planned" and card["bin_cell"] == "r1c1"
    assert p.planner.requests == ["move part221_a to r1c1"]            # the existing ability, by its own sentence
    assert card["arm_available"] == {"ok": True, "why": ""} and card["can_confirm"] == ["arm"]
    assert card["twin"] is not None and card["grade"]["cost_key"] == "correct_decision_or_justified_abstention"
    assert not p.executor.executed and not p.mover.calls and not written(tmp_path)
    assert p.world.where["part221_a"] == "r2c2"


def test_confirming_the_arm_flies_the_existing_executor_and_proves_the_placement_from_truth(scene_doc, tmp_path):
    p = make_service(scene_doc, tmp_path, {"part221_a": "r2c2"})
    twin = p.service.twin_for("PART221-A")["twin"]
    card = p.service.plan(SESSION, request_doc(twin=twin), decision_doc("accept"))
    status, done = p.service.confirm(SESSION, card["plan_id"], "arm")
    assert status == 200 and done["state"] == "done"
    assert len(p.executor.executed) == 1 and p.executor.executed[0].task_type == "place_on_cell"
    assert p.validator.seen == p.executor.executed                       # revalidated first
    assert not p.mover.calls                                             # no operator move
    (path,) = written(tmp_path)
    assert path.name == "disposition_outcome_req-1_arm.json"
    doc = outcome_from(path)
    assert (doc["placed"], doc["placed_by"], doc["arm_feasible"]) == (True, "arm", True)
    assert doc["arm_attempt"]["status"] == "completed" and doc["operator_move_offered"] is False
    assert doc["twin_block"] == twin and doc["capability"]["arm_pickable"] is True
    assert doc["final_pose"]["cell"] == "r1c1" and doc["bin_cell"] == "r1c1"
    assert doc["input_source"] == "sim_truth" and doc["grade"]["correct"] is True
    assert doc["decision"]["policy"]["spec_sha256"] == V2 and doc["decision"]["configuration"] == "E"
    assert doc["contacts"] == {"source": "not_recorded", "pairs": [], "max_force_n": None}
    assert doc["sim"]["scene_revision"] == "rev-1" and doc["recorded_utc"] == "2026-11-28T10:00:00Z"
    assert dt.to_twin_result(doc) == {"feasible": True, "placed": True, "contacts": None}


def test_contacts_from_the_executor_evidence_are_summarised(scene_doc, tmp_path):
    drained = [{"arm_geom": "r_thumb_col", "object_id": "part221_a", "max_normal_force_n": 21.0}]
    p = make_service(scene_doc, tmp_path, {"part221_a": "r2c2"}, executor_kw={"evidence": {"contacts": drained}})
    card = p.service.plan(SESSION, request_doc(), decision_doc())
    p.service.confirm(SESSION, card["plan_id"], "arm")
    doc = outcome_from(written(tmp_path)[0])
    assert doc["contacts"] == {"source": "state_stream", "pairs": ["r_thumb_col|part221_a"], "max_force_n": 21.0}


def test_an_arm_flight_that_fails_is_reported_and_the_operator_move_is_only_offered(scene_doc, tmp_path):
    p = make_service(scene_doc, tmp_path, {"part221_a": "r2c2"},
                     executor_kw={"status": "failed", "detail": "withdrawal refused: 0.537 N"})
    card = p.service.plan(SESSION, request_doc(), decision_doc())
    status, failed = p.service.confirm(SESSION, card["plan_id"], "arm")
    assert failed["state"] == "arm_failed" and failed["operator_move_available"] is True
    assert failed["can_confirm"] == ["operator_sim"]
    assert not p.mover.calls                                             # NO silent fallback
    assert p.world.where["part221_a"] == "r2c2"
    doc = outcome_from(written(tmp_path)[0])
    assert (doc["placed"], doc["placed_by"], doc["arm_feasible"]) == (False, None, True)
    assert doc["arm_attempt"] == {"status": "failed", "detail": "withdrawal refused: 0.537 N"}
    assert doc["operator_move_offered"] is True and doc["final_pose"]["cell"] == "r2c2"
    # the operator's separate confirmation
    status, moved = p.service.confirm(SESSION, card["plan_id"], "operator_sim")
    assert status == 200 and moved["state"] == "done" and p.mover.calls == [("part221_a", "r1c1", False)]
    first, second = (outcome_from(w) for w in written(tmp_path))
    by = {d["placed_by"]: d for d in (first, second)}
    assert by["operator_sim"]["placed"] is True and by["operator_sim"]["arm_feasible"] is True
    assert by["operator_sim"]["arm_attempt"]["status"] == "failed"       # the arm's failure stays on the record
    assert by["operator_sim"]["contacts"] == dt.operator_move_contacts()


def test_an_arm_the_executor_cannot_offer_is_a_failure_not_a_fallback(scene_doc, tmp_path):
    p = make_service(scene_doc, tmp_path, {"part221_a": "r2c2"},
                     executor_kw={"available": (False, "live execution is switched off on this server")})
    card = p.service.plan(SESSION, request_doc(), decision_doc())
    assert card["mode"] == "arm" and card["arm_available"]["ok"] is False
    p.service.confirm(SESSION, card["plan_id"], "arm")
    assert not p.executor.executed and not p.mover.calls
    doc = outcome_from(written(tmp_path)[0])
    assert doc["placed"] is False and "switched off" in doc["arm_attempt"]["detail"]
    assert doc["operator_move_offered"] is True


def test_a_plan_that_no_longer_matches_the_board_is_not_flown(scene_doc, tmp_path):
    p = make_service(scene_doc, tmp_path, {"part221_a": "r2c2"}, validator=Validator(False, "r1c1 now holds a cube"))
    card = p.service.plan(SESSION, request_doc(), decision_doc())
    p.service.confirm(SESSION, card["plan_id"], "arm")
    assert not p.executor.executed and not p.mover.calls
    assert "r1c1 now holds a cube" in outcome_from(written(tmp_path)[0])["arm_attempt"]["detail"]


def test_an_executor_that_says_completed_is_not_believed_without_the_truth(scene_doc, tmp_path):
    p = make_service(scene_doc, tmp_path, {"part221_a": "r2c2"}, executor_kw={"lands": False})
    card = p.service.plan(SESSION, request_doc(), decision_doc())
    p.service.confirm(SESSION, card["plan_id"], "arm")
    doc = outcome_from(written(tmp_path)[0])
    assert doc["placed"] is False and doc["placed_by"] is None
    assert doc["arm_attempt"]["status"] == "completed" and "truth does not show" in doc["arm_attempt"]["detail"]


def test_an_executor_that_raises_leaves_a_failed_plan_not_an_executing_one(scene_doc, tmp_path):
    p = make_service(scene_doc, tmp_path, {"part221_a": "r2c2"})
    p.executor.execute = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("worker wedged"))
    card = p.service.plan(SESSION, request_doc(), decision_doc())
    p.service.confirm(SESSION, card["plan_id"], "arm")
    assert p.service.get(SESSION, card["plan_id"])["state"] == "arm_failed"
    assert "worker wedged" in outcome_from(written(tmp_path)[0])["arm_attempt"]["detail"]


def test_a_cancelled_flight_is_reported_as_cancelled(scene_doc, tmp_path):
    p = make_service(scene_doc, tmp_path, {"part221_a": "r2c2"}, executor_kw={"status": "cancelled", "detail": "stopped"})
    card = p.service.plan(SESSION, request_doc(), decision_doc())
    p.service.confirm(SESSION, card["plan_id"], "arm")
    doc = outcome_from(written(tmp_path)[0])
    assert doc["arm_attempt"]["status"] == "cancelled" and doc["placed"] is False


def test_the_planner_refusing_blocks_the_arm_and_offers_the_operator_move_separately(scene_doc, tmp_path):
    p = make_service(scene_doc, tmp_path, {"part221_a": "r2c2"},
                     planner=FakePlanner(refusal="r1c1 is already occupied by foam_block."))
    card = p.service.plan(SESSION, request_doc(), decision_doc())
    assert card["mode"] == "arm_blocked" and "occupied" in card["arm_blocked"]
    assert card["can_confirm"] == ["operator_sim"] and card["operator_move_available"] is True
    with pytest.raises(pd.DispositionError) as exc:
        p.service.confirm(SESSION, card["plan_id"], "arm")
    assert exc.value.code == "mode_mismatch" and not p.executor.executed
    p.service.confirm(SESSION, card["plan_id"], "operator_sim")
    doc = outcome_from(written(tmp_path)[0])
    assert doc["placed_by"] == "operator_sim" and doc["arm_attempt"]["detail"].startswith("not attempted")


def test_a_planner_that_proposes_something_else_blocks_the_arm(scene_doc, tmp_path):
    p = make_service(scene_doc, tmp_path, {"part221_a": "r2c2"}, planner=FakePlanner(wrong=True))
    assert p.service.plan(SESSION, request_doc(), decision_doc())["mode"] == "arm_blocked"


def test_a_part_off_the_grid_cannot_be_flown_so_the_plan_is_an_operator_move(scene_doc, tmp_path):
    p = make_service(scene_doc, tmp_path, {"part221_a": (1.35, -1.15, 0.0349)})
    card = p.service.plan(SESSION, request_doc(), decision_doc())
    assert card["mode"] == "operator_sim" and card["origin_cell"] is None
    assert set(card["feasibility"].values()) == {False} and not p.planner.requests


def test_a_bin_with_no_flown_evidence_is_an_operator_move_with_arm_feasible_false(scene_doc, tmp_path):
    p = make_service(scene_doc, tmp_path, {"part221_a": "r3c3"})             # the sweep flew from r2c2 only
    card = p.service.plan(SESSION, request_doc(), decision_doc("reject"))
    assert card["mode"] == "operator_sim" and card["feasibility"]["right_tray"] is None
    p.service.confirm(SESSION, card["plan_id"], "operator_sim")
    doc = outcome_from(written(tmp_path)[0])
    assert doc["arm_feasible"] is False and doc["placed_by"] == "operator_sim"
    assert doc["feasibility_sources"]["right_tray"].startswith("no_evidence")
    assert doc["grade"]["cost_key"] == "false_reject_or_scrap_of_good_part" and doc["grade"]["cost"] == 3.0


# ---------------------------------------------------------------------------------------------------------
# The operator path (a design the arm cannot pick yet)
# ---------------------------------------------------------------------------------------------------------

def test_a_design_the_arm_cannot_pick_is_placed_by_an_operator_move(scene_doc, tmp_path):
    p = make_service(scene_doc, tmp_path, {"part220_a": "r2c2"})
    card = p.service.plan(SESSION, request_doc("PART220-A"), decision_doc("rework"))
    assert card["mode"] == "operator_sim" and card["twin"] is None and card["bin_cell"] == "r2c1"
    assert "PART220" in card["summary"] and card["can_confirm"] == ["operator_sim"]
    assert not p.mover.calls and not written(tmp_path)                      # nothing before the confirmation
    status, done = p.service.confirm(SESSION, card["plan_id"], "operator_sim")
    assert status == 200 and done["state"] == "done"
    assert p.mover.calls == [("part220_a", "r2c1", False)] and not p.executor.executed
    doc = outcome_from(written(tmp_path)[0])
    assert (doc["placed"], doc["placed_by"], doc["arm_feasible"]) == (True, "operator_sim", False)
    assert doc["twin_block"] is None and doc["capability"]["arm_pickable"] is False
    assert doc["contacts"] == dt.operator_move_contacts() and doc["arm_attempt"] is None
    assert doc["final_pose"]["cell"] == "r2c1" and doc["bin_cell"] == "r2c1"
    assert doc["grade"]["reference_disposition"] == "rework" and doc["grade"]["correct"] is True


def test_the_pickable_set_is_the_tables_not_the_codes(scene_doc, tmp_path):
    """Flip PART220 to pickable in the table and the SAME code plans it for the arm."""
    from reachy_ai.tasks import part_capability as pc
    table = pc.load_table()
    flipped = dict(table, PART220=pc.DesignCapability(**dict(vars(table["PART220"]), arm_pickable=True)))
    answers = {("r2c2", "r2c1"): True}

    class Ev:
        def pair(self, design, origin, dest):
            return answers.get((origin, dest)), "test_evidence"

    p = make_service(scene_doc, tmp_path, {"part220_a": "r2c2"}, table=flipped, evidence=Ev())
    assert p.service.plan(SESSION, request_doc("PART220-A"), decision_doc("rework"))["mode"] == "arm"
    p2 = make_service(scene_doc, tmp_path, {"part220_a": "r2c2"})
    assert p2.service.plan(SESSION, request_doc("PART220-A"), decision_doc("rework"))["mode"] == "operator_sim"


def test_an_operator_move_the_simulator_refuses_is_reported_and_can_be_confirmed_again(scene_doc, tmp_path):
    p = make_service(scene_doc, tmp_path, {"part220_a": "r2c2"},
                     mover_kw={"accepted": False, "error": "r2c1 is occupied by foam_block"})
    card = p.service.plan(SESSION, request_doc("PART220-A"), decision_doc("rework"))
    status, after = p.service.confirm(SESSION, card["plan_id"], "operator_sim")
    assert after["state"] == "planned" and after["can_confirm"] == ["operator_sim"]
    doc = outcome_from(written(tmp_path)[0])
    assert (doc["placed"], doc["placed_by"]) == (False, None) and doc["final_pose"]["cell"] == "r2c2"
    assert "occupied" in after["phase"]


def test_an_unreachable_bin_cell_is_placed_with_the_explicit_override_the_page_uses(scene_doc, tmp_path):
    p = make_service(scene_doc, tmp_path, {"part220_a": "r2c2"})
    p.view.cells["r2c1"].reachable = False
    card = p.service.plan(SESSION, request_doc("PART220-A"), decision_doc("rework"))
    p.service.confirm(SESSION, card["plan_id"], "operator_sim")
    assert p.mover.calls == [("part220_a", "r2c1", True)]


def test_an_accepted_move_that_the_truth_does_not_show_is_not_a_placement(scene_doc, tmp_path):
    p = make_service(scene_doc, tmp_path, {"part220_a": "r2c2"}, mover_kw={"lands": False})
    card = p.service.plan(SESSION, request_doc("PART220-A"), decision_doc("rework"))
    p.service.confirm(SESSION, card["plan_id"], "operator_sim")
    assert outcome_from(written(tmp_path)[0])["placed"] is False


# ---------------------------------------------------------------------------------------------------------
# Confirmation rules
# ---------------------------------------------------------------------------------------------------------

def test_a_confirmation_names_its_mode_and_is_spent_once(scene_doc, tmp_path):
    p = make_service(scene_doc, tmp_path, {"part221_a": "r2c2"})
    card = p.service.plan(SESSION, request_doc(), decision_doc())
    with pytest.raises(pd.DispositionError) as exc:
        p.service.confirm(SESSION, card["plan_id"], "")
    assert exc.value.code == "bad_mode"
    with pytest.raises(pd.DispositionError) as exc:                     # an arm plan has no operator step yet
        p.service.confirm(SESSION, card["plan_id"], "operator_sim")
    assert exc.value.code == "mode_mismatch" and not p.mover.calls
    p.service.confirm(SESSION, card["plan_id"], "arm")
    with pytest.raises(pd.DispositionError) as exc:
        p.service.confirm(SESSION, card["plan_id"], "arm")
    assert exc.value.code in ("already_confirmed", "plan_finished") and len(p.executor.executed) == 1


def test_an_operator_plan_refuses_an_arm_confirmation(scene_doc, tmp_path):
    p = make_service(scene_doc, tmp_path, {"part220_a": "r2c2"})
    card = p.service.plan(SESSION, request_doc("PART220-A"), decision_doc("rework"))
    with pytest.raises(pd.DispositionError) as exc:
        p.service.confirm(SESSION, card["plan_id"], "arm")
    assert exc.value.code == "mode_mismatch" and not p.executor.executed


def test_another_session_cannot_see_or_confirm_a_plan(scene_doc, tmp_path):
    p = make_service(scene_doc, tmp_path, {"part221_a": "r2c2"})
    card = p.service.plan(SESSION, request_doc(), decision_doc())
    for call in (lambda: p.service.get("other", card["plan_id"]),
                 lambda: p.service.confirm("other", card["plan_id"], "arm"),
                 lambda: p.service.cancel("other", card["plan_id"]),
                 lambda: p.service.get(SESSION, "nope")):
        with pytest.raises(pd.DispositionError) as exc:
            call()
        assert exc.value.status == 404
    assert not p.executor.executed


def test_plans_are_bounded_and_expire(scene_doc, tmp_path):
    p = make_service(scene_doc, tmp_path, {"part220_a": "r2c2"})
    ids = [p.service.plan(SESSION, request_doc("PART220-A", request_id="r%d" % i),
                          decision_doc("rework", request_id="r%d" % i))["plan_id"] for i in range(pd.MAX_PLANS + 4)]
    assert len(p.service._plans) == pd.MAX_PLANS
    with pytest.raises(pd.DispositionError):
        p.service.get(SESSION, ids[0])                                  # the oldest was dropped
    p.service.get(SESSION, ids[-1])
    p.service._monotonic = lambda: 10 ** 9
    with pytest.raises(pd.DispositionError):
        p.service.get(SESSION, ids[-1])                                 # and the rest expire


def test_a_real_thread_flies_the_arm_and_the_page_polls(scene_doc, tmp_path):
    p = make_service(scene_doc, tmp_path, {"part221_a": "r2c2"})
    p.service._spawn = p.service._spawn_thread                        # the production spawn
    gate, entered = threading.Event(), threading.Event()
    inner = p.executor.execute

    def slow(proposal, **kw):
        entered.set()
        assert gate.wait(5)
        return inner(proposal, **kw)

    p.executor.execute = slow
    card = p.service.plan(SESSION, request_doc(), decision_doc())
    status, running = p.service.confirm(SESSION, card["plan_id"], "arm")
    assert status == 202 and running["state"] == "executing"
    assert entered.wait(5)
    with pytest.raises(pd.DispositionError) as exc:
        p.service.confirm(SESSION, card["plan_id"], "arm")
    assert exc.value.code in ("already_confirmed", "busy")
    assert p.service.cancel(SESSION, card["plan_id"])["state"] == "executing"
    gate.set()
    p.service.wait_idle()
    assert p.service.get(SESSION, card["plan_id"])["state"] == "done"
    assert len(written(tmp_path)) == 1


# ---------------------------------------------------------------------------------------------------------
# The real planner, and truth from the panel link's snapshot
# ---------------------------------------------------------------------------------------------------------

def _snapshot(scene_doc, where):
    w = World(scene_doc, where)
    objects = {oid: tuple(w._xyz(oid, cell)) for oid, cell in where.items()}
    return SimSnapshot(sim_step=42, sim_time_s=0.084, scene_revision="rev-live", seq=3, objects=objects,
                       quats={oid: (1.0, 0.0, 0.0, 0.0) for oid in objects})


def test_truth_from_a_link_snapshot_is_real_truth_v1(scene_doc):
    snap = _snapshot(scene_doc, {"part221_a": "r2c2"})
    doc = pd.truth_from_snapshot(snap, scene_doc, scene_file="FWDCenterLabSivaPool.yaml")
    te.validate_truth(doc)
    assert (doc["sim_step"], doc["scene_revision"]) == (42, "rev-live")
    assert [(o["id"], o["cell"]) for o in doc["objects"]] == [("part221_a", "r2c2")]
    assert pd.truth_from_snapshot(None, scene_doc) is None


def test_truth_leaves_out_what_the_scene_does_not_know_or_has_no_orientation(scene_doc):
    snap = _snapshot(scene_doc, {"part221_a": "r2c2"})
    snap = SimSnapshot(sim_step=1, sim_time_s=0.0, scene_revision="r", objects=dict(snap.objects, ghost=(0, 0, 0),
                                                                                        part220_a=(1, 1, 1)),
                       quats=dict(snap.quats, ghost=(1, 0, 0, 0)))
    assert [o["id"] for o in pd.truth_from_snapshot(snap, scene_doc)["objects"]] == ["part221_a"]


def test_the_real_planner_turns_the_bin_sentence_into_a_place_on_cell_proposal(scene_doc):
    from panel_planner import DeterministicPlanner
    cells = cells_from_scene(scene_doc)
    view = scene_view_from_doc(scene_doc, cells, placeable=pool_ids(scene_doc))
    apply_snapshot(view, _snapshot(scene_doc, {"part221_a": "r2c2"}))
    out = DeterministicPlanner(lambda: view, recipes=None, language=None)(
        __import__("tasks").PlannerRequest(text="move part221_a to r1c1", history=[]))
    assert out.kind == "proposal", out.message
    prop = out.proposal
    assert (prop.task_type, prop.object_id, prop.cell, prop.route) == ("place_on_cell", "part221_a", "r1c1", "CRANE_PLACE")


# ---------------------------------------------------------------------------------------------------------
# The operator move's socket client
# ---------------------------------------------------------------------------------------------------------

class FakeWS:
    def __init__(self, incoming):
        self.incoming, self.sent = list(incoming), []

    async def send(self, text):
        self.sent.append(json.loads(text))

    async def recv(self):
        if not self.incoming:
            import asyncio
            await asyncio.sleep(10)
        return json.dumps(self.incoming.pop(0))


def _run(coro):
    import asyncio
    return asyncio.run(coro)


MSG = {"type": "place_object", "object_id": "part220_a", "cell": "r3c3", "request_id": "rid"}


def test_the_place_client_sends_only_hello_place_and_heartbeat_acks():
    ws = FakeWS([{"type": "hello_ack", "protocol_version": 1}, {"type": "state"}, {"type": "heartbeat", "sent_ns": 5},
                 {"type": "place_ack", "request_id": "other", "accepted": False},
                 {"type": "place_ack", "request_id": "rid", "accepted": True, "sim_step": 77,
                  "placement": {"cell": "r3c3"}}])
    result = _run(pd.place_over(ws, MSG, timeout_s=2))
    assert result.accepted is True and result.sim_step == 77 and result.placement == {"cell": "r3c3"}
    assert [m["type"] for m in ws.sent] == ["hello", "place_object", "heartbeat_ack"]
    assert ws.sent[1] == MSG and ws.sent[2]["echo_ns"] == 5
    assert {m["type"] for m in ws.sent} <= pd.ALLOWED_SEND_TYPES
    assert not {"joint_command", "reset", "scene_load", "acquire_control"} & pd.ALLOWED_SEND_TYPES


def test_the_place_client_reports_a_refusal_a_bad_hello_and_a_silent_server():
    refused = FakeWS([{"type": "hello_ack", "protocol_version": 1},
                      {"type": "place_ack", "request_id": "rid", "accepted": False, "error": "lease held"}])
    out = _run(pd.place_over(refused, MSG, timeout_s=2))
    assert out.accepted is False and out.error == "lease held"
    assert _run(pd.place_over(FakeWS([{"type": "error"}]), MSG, timeout_s=2)).accepted is False
    assert _run(pd.place_over(FakeWS([{"type": "hello_ack", "protocol_version": 9}]), MSG, timeout_s=2)).accepted is False
    silent = _run(pd.place_over(FakeWS([{"type": "hello_ack", "protocol_version": 1}]), MSG, timeout_s=0.1))
    assert silent.accepted is False and "no place_ack" in silent.error


def test_the_place_client_fails_closed_when_there_is_no_server():
    out = pd.SimPlaceClient("ws://127.0.0.1:9").place("part220_a", "r3c3")
    assert out.accepted is False and out.error


# ---------------------------------------------------------------------------------------------------------
# Artifacts
# ---------------------------------------------------------------------------------------------------------

def test_artifacts_are_never_overwritten_and_stay_in_their_directory(scene_doc, tmp_path):
    p = make_service(scene_doc, tmp_path, {"part221_a": "r2c2"})
    p.service.plan(SESSION, request_doc(request_id="../../etc/evil"), decision_doc(request_id="../../etc/evil",
                                                                                  disposition="remeasure", route="refer"))
    p.service.plan(SESSION, request_doc(request_id="../../etc/evil"), decision_doc(request_id="../../etc/evil",
                                                                                  disposition="remeasure", route="refer"))
    names = sorted(x.name for x in tmp_path.iterdir())
    assert len(names) == 2 and all("/" not in n and n.startswith("disposition_outcome_") for n in names)
    assert not (tmp_path.parent / "etc").exists()


def test_default_artifact_directory_follows_the_environment(monkeypatch):
    monkeypatch.setenv("REACHY_PANEL_ARTIFACT_DIR", "/somewhere")
    assert pd.default_artifact_dir() == "/somewhere"


# ---------------------------------------------------------------------------------------------------------
# HTTP routes
# ---------------------------------------------------------------------------------------------------------

def _routes(scene_doc, tmp_path, placements, **kw):
    p = make_service(scene_doc, tmp_path, placements, **kw)
    routes = PanelRoutes(lambda: p.view, link=p.service._link, executor=p.executor, recipes=None, language=None,
                         disposition=p.service)
    return p, routes


def test_the_routes_serve_twin_plan_confirm_and_get(scene_doc, tmp_path):
    p, routes = _routes(scene_doc, tmp_path, {"part221_a": "r2c2"})
    status, body = routes.handle_post("/disposition/twin", SESSION, {"instance_id": "PART221-A"})
    assert status == 200 and body["twin"] is not None
    status, card = routes.handle_post("/disposition/plan", SESSION, {"request": request_doc(twin=body["twin"]),
                                                                    "decision": decision_doc()})
    assert status == 200 and card["mode"] == "arm"
    pid = card["plan_id"]
    status, err = routes.handle_post("/disposition/%s/confirm" % pid, SESSION, {"plan_id": "x", "mode": "arm"})
    assert status == 409 and err["code"] == "plan_mismatch" and not p.executor.executed
    status, done = routes.handle_post("/disposition/%s/confirm" % pid, SESSION, {"plan_id": pid, "mode": "arm"})
    assert status == 200 and done["state"] == "done"
    status, got = routes.handle_get("/disposition/%s" % pid, SESSION)
    assert status == 200 and got["outcomes"][0]["placed_by"] == "arm"
    assert routes.handle_get("/disposition/twin", SESSION) is None
    assert routes.handle_get("/disposition/%s" % pid, "other")[0] == 404
    routes.shutdown()


def test_the_routes_turn_refusals_into_status_and_code(scene_doc, tmp_path):
    p, routes = _routes(scene_doc, tmp_path, {"part221_a": "r2c2"}, live=False)
    status, body = routes.handle_post("/disposition/plan", SESSION, {"request": request_doc(), "decision": decision_doc()})
    assert (status, body["code"]) == (409, "backend_not_simulator")
    assert routes.handle_post("/disposition/plan", SESSION, {"request": {}})[0] == 400
    assert routes.handle_post("/disposition/nowhere", SESSION, {}) is None
    routes.shutdown()
    p, routes = _routes(scene_doc, tmp_path, {"part221_a": "r2c2"})
    status, body = routes.handle_post("/disposition/twin", SESSION, {"instance_id": 5})
    assert status == 400 and body["code"] == "bad_instance"
    routes.shutdown()


def test_a_panel_without_a_consumer_says_so(scene_doc, tmp_path):
    p = make_service(scene_doc, tmp_path, {})
    routes = PanelRoutes(lambda: p.view, link=None, executor=None, recipes=None, language=None)
    assert routes.handle_post("/disposition/plan", SESSION, {})[1]["code"] == "not_installed"
    assert routes.handle_get("/disposition/abc", SESSION)[1]["code"] == "not_installed"
    routes.shutdown()


def test_the_panel_routes_still_serve_the_task_routes(scene_doc, tmp_path):
    p, routes = _routes(scene_doc, tmp_path, {})
    status, body = routes.handle_get("/capabilities", SESSION)
    assert status == 200 and "capabilities" in body
    routes.shutdown()


# ---------------------------------------------------------------------------------------------------------
# Static guards
# ---------------------------------------------------------------------------------------------------------

def test_the_new_panel_code_is_python_38_syntax():
    for rel in ("web/panel_disposition.py", "web/panel_routes.py", "web/camera_server.py",
                "native_mujoco/disposition_twin.py", "native_mujoco/disposition_grade.py",
                "native_mujoco/disposition_contract.py", "native_mujoco/truth_export.py",
                "src/reachy_ai/tasks/part_capability.py"):
        ast.parse((_ROOT / rel).read_text(), feature_version=(3, 8))


def test_only_the_operator_mover_sends_place_object():
    """The panel link and the executor never teleport scene state; this module's one client is the only exception."""
    for rel in ("web/panel_sim_link.py", "web/panel_executor.py"):
        text = (_ROOT / rel).read_text()
        assert '"type": "place_object"' not in text, rel
    text = (_ROOT / "web/panel_disposition.py").read_text()
    assert text.count('"type": "place_object"') == 1


def test_the_dockerfile_ships_what_the_consumer_imports():
    text = (_ROOT / "Dockerfile").read_text()
    for name in ("disposition_contract.py", "disposition_grade.py", "disposition_twin.py", "truth_export.py"):
        assert "COPY native_mujoco/%s /opt/%s" % (name, name) in text
    assert "COPY native_mujoco/disposition_spec/ /opt/disposition_spec/" in text
    assert "COPY src/ /opt/src/" in text            # carries part_capability.py and its json
