"""The twin's side of disposition_decision.v1 (#216): the request's twin block, and the outcome the twin returns.

WHAT THIS MODULE IS
-------------------
Pure data and arithmetic: no MuJoCo, no SDK, no socket, no motion. It turns one `truth.v1` document (the simulator's
own object poses, read-only; native_mujoco/truth_export.py) into

* the request's `twin` block (`build_twin`): null for a design the arm cannot pick, a real `Twin` (part pose in the
  TORSO frame, and per-bin path feasibility) for one it can;
* the destination -> bin-cell map (`BIN_CELLS`), the one place that says which grid cell each bin is;
* the strictly validated `disposition_twin_outcome.v1` document (`make_outcome`, `validate_outcome`, `dumps_outcome`,
  `loads_outcome`): what the twin DID with a decision, and how that grades against truth.

WHERE "(feasible, placed, contacts)" GOES
-----------------------------------------
The issue (#216) asks the twin to return "(feasible, placed, contacts)". The disposition_decision.v1 `Twin` block has
only `part_pose` and `path_feasibility`: it has no field for "placed" or "contacts", and the vendored
native_mujoco/disposition_contract.py must not be edited. So this sim-owned outcome document is where they go:
`arm_feasible`, `placed` and `contacts` here (and `placed_by`, which says whether the ARM or an OPERATOR MOVE put the
part there, so the capability gap is measured and not hidden). `to_twin_result()` projects them onto the tabletop's
own `TwinResult(feasible, placed, contacts)` for its store. A v2 contract field for them is a tabletop proposal; this
document is the sim's side until the two repos agree.

FRAMES
------
truth.v1 poses are in the scene frame (`pedestal`, metres, quaternion [w, x, y, z]). The request's `part_pose` is in
the URDF TORSO frame: torso = scene - `arm_base_in_world`, no rotation (ADR-0010). The base is read from the truth
document itself (which records the sim's own `ARM_BASE_IN_WORLD`), never guessed.

PATH FEASIBILITY, AND WHERE EACH ANSWER CAME FROM
-------------------------------------------------
For each bin (left_tray / right_tray / rework_tray), "can the arm pick this part from where it is and place it in
that bin cell". No true preflight can run without the offline planner (tools/place_sweep, which needs the host IK
mirror, not available in the panel container), so, in this order, and recorded per bin in `sources`:
  1. a `preflight` provider, if one was given (e.g. the place_sweep planner on a host);
  2. reachability from the scene: an origin or bin cell the right arm cannot reach is infeasible;
  3. the recorded flights and refusals of the capability table (`part_capability.PathEvidence`).
A pair with no evidence is UNKNOWN and is left OUT of `path_feasibility` (the tabletop reads a missing destination as
`insufficient_evidence`, not as "infeasible"); it is never guessed false or true.

PYTHON 3.8 (the panel container imports this): typing.Optional / Tuple / Dict only, no "X | Y", no builtin generics.
"""
import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import disposition_contract as dc

OUTCOME_SCHEMA = "disposition_twin_outcome.v1"
INPUT_SOURCE = "sim_truth"

#: Destination -> the grid cell that is that bin. ONE place; nothing else restates it.
#: Chosen from the bin sweep, docs/reviews/2026-11-28-disposition-bins/README.md (offline flights from r2c2): PART221
#: places completely at r1c1, r1c2 and r2c1, and PART220 (the rework part) at r1c2 and r2c1 but not r1c1, so
#: accept = r1c1, reject = r1c2, rework = r2c1.
BIN_CELLS = {"left_tray": "r1c1", "right_tray": "r1c2", "rework_tray": "r2c1"}  # type: Dict[str, str]

PLACED_BY = ("arm", "operator_sim")
ARM_STATUSES = ("completed", "failed", "cancelled")
CONTACT_SOURCES = ("state_stream", "not_recorded", "none_operator_move")
#: Dispositions that put a part in a bin. A remeasure or a refusal asks for no motion.
PLACING_DISPOSITIONS = ("accept", "reject", "rework")

_PART_OBJECT = re.compile(r"^part([12][12][01])_([a-z])$")
_INSTANCE = re.compile(r"^PART([12][12][01])-([A-Z])$")
_CELL = re.compile(r"^r[1-3]c[1-3]$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_UTC = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?Z$")


class TwinError(ValueError):
    """The truth, the request or an outcome document is not usable; the message says why."""


# ---------------------------------------------------------------- bins and design identity

def bin_cell_for(destination: str) -> str:
    """The grid cell of a bin. Only the three place destinations are bins."""
    if destination not in BIN_CELLS:
        raise TwinError("%r is not a bin destination (%s)" % (destination, ", ".join(sorted(BIN_CELLS))))
    return BIN_CELLS[destination]


def design_of_object(object_id: str) -> Optional[str]:
    """`part221_a` -> `PART221`; anything that is not a PART-set scene object -> None."""
    m = _PART_OBJECT.match(object_id or "")
    return "PART" + m.group(1) if m else None


def object_id_of_instance(instance_id: str) -> str:
    """The request's `case.instance_id` (`PART221-A`) -> the scene's object id (`part221_a`)."""
    m = _INSTANCE.match(instance_id or "")
    if not m:
        raise TwinError("instance %r is not like PART221-A" % (instance_id,))
    return "part%s_%s" % (m.group(1), m.group(2).lower())


# ---------------------------------------------------------------- truth -> torso frame

def _truth_object(truth: Mapping[str, Any], object_id: str) -> Mapping[str, Any]:
    for o in truth.get("objects") or []:
        if o.get("id") == object_id:
            return o
    raise TwinError("%s is not in the truth document" % object_id)


def pose_in_torso(truth: Mapping[str, Any], object_id: str) -> Dict[str, Any]:
    """{position_m, quat_wxyz, cell} of one truth object in the torso frame (scene minus the recorded base)."""
    o = _truth_object(truth, object_id)
    base = truth.get("arm_base_in_world")
    if not isinstance(base, (list, tuple)) or len(base) != 3:
        raise TwinError("the truth document has no arm_base_in_world")
    position = [float(p) - float(b) for p, b in zip(o["pos_xyz"], base)]
    quat = [float(q) for q in o["quat_wxyz"]]
    norm = math.sqrt(sum(q * q for q in quat))
    if norm == 0.0:
        raise TwinError("%s has a zero quaternion" % object_id)
    return {"position_m": position, "quat_wxyz": [q / norm for q in quat], "cell": o.get("cell")}


def part_pose_from_truth(truth: Mapping[str, Any], object_id: str) -> dc.PartPose:
    """The request's `part_pose`: torso frame, metres, quaternion [w, x, y, z]."""
    pose = pose_in_torso(truth, object_id)
    return dc.PartPose(position_m=tuple(pose["position_m"]), quat_wxyz=tuple(pose["quat_wxyz"]))


# ---------------------------------------------------------------- the twin block

#: preflight(design, grasp, object_id, origin_cell, dest_cell) -> (feasible, source)
Preflight = Callable[[str, str, str, str, str], Tuple[bool, str]]


@dataclass
class TwinBuild:
    design: str
    object_id: str
    arm_pickable: bool
    grasp: str
    capability_reason: str
    capability_evidence: str
    origin_cell: Optional[str]
    #: None for a design the arm cannot pick (the request's twin stays null, as on the robot).
    twin: Optional[dc.Twin]
    #: destination -> True, False or None (unknown); empty when there is no twin.
    feasibility: Dict[str, Optional[bool]] = field(default_factory=dict)
    #: destination -> where that answer came from.
    sources: Dict[str, str] = field(default_factory=dict)


def build_twin(truth: Mapping[str, Any], object_id: str, *, table: Any = None, evidence: Any = None,
               reachable: Optional[Mapping[str, bool]] = None, preflight: Optional[Preflight] = None,
               bin_cells: Optional[Mapping[str, str]] = None) -> TwinBuild:
    """The request's twin block for one part (#216 O3), from the sim's truth.

    A design the capability table does not call arm-pickable gets NO twin (null), exactly as on the robot, so the
    tabletop skips its twin check and records that it skipped. A pickable design gets the part's torso-frame pose and
    one feasibility answer per bin it has evidence for."""
    from reachy_ai.tasks import part_capability as pc
    design = design_of_object(object_id)
    if design is None:
        raise TwinError("%s is not a PART design object (part<SHD>_<a|b>)" % object_id)
    row = pc.row_for(design, table)
    origin = _truth_object(truth, object_id).get("cell")
    base = dict(design=design, object_id=object_id, grasp=row.grasp, capability_reason=row.reason,
                capability_evidence=row.evidence, origin_cell=origin)
    if not row.arm_pickable:
        return TwinBuild(arm_pickable=False, twin=None, **base)

    bins = BIN_CELLS if bin_cells is None else bin_cells
    path = evidence if evidence is not None else pc.PathEvidence(table)
    feasibility = {}  # type: Dict[str, Optional[bool]]
    sources = {}  # type: Dict[str, str]
    for destination in dc.PLACE_DESTINATIONS:
        cell = bins[destination]
        if origin is None:
            answer, source = False, "part_not_on_a_grid_cell"
        elif origin == cell:
            answer, source = None, "origin_is_the_bin_cell"
        elif reachable is not None and reachable.get(origin) is not True:
            answer, source = False, "scene_reachability: %s is out of the arm's reach or not a cell" % origin
        elif reachable is not None and reachable.get(cell) is not True:
            answer, source = False, "scene_reachability: %s is out of the arm's reach or not a cell" % cell
        elif preflight is not None:
            answer, source = preflight(design, row.grasp, object_id, origin, cell)
        else:
            answer, source = path.pair(design, origin, cell)
        feasibility[destination] = answer
        sources[destination] = source
    known = {d: v for d, v in feasibility.items() if v is not None}
    twin = dc.Twin(part_pose=part_pose_from_truth(truth, object_id), path_feasibility=tuple(sorted(known.items())))
    return TwinBuild(arm_pickable=True, twin=twin, feasibility=feasibility, sources=sources, **base)


# ---------------------------------------------------------------- contacts

def summarise_contacts(records: Optional[List[Mapping[str, Any]]]) -> Dict[str, Any]:
    """Pairs and the largest normal force from ContactAccumulator.drain() records (state.contacts entries).

    None means the simulator did not record contacts (`--record` off): that is "not_recorded", never "none seen"."""
    if records is None:
        return {"source": "not_recorded", "pairs": [], "max_force_n": None}
    pairs = sorted({"%s|%s" % (r["arm_geom"], r["object_id"]) for r in records})
    forces = [float(r["max_normal_force_n"]) for r in records
              if isinstance(r.get("max_normal_force_n"), (int, float)) and r["max_normal_force_n"] >= 0.0]
    return {"source": "state_stream", "pairs": pairs, "max_force_n": max(forces) if forces else None}


def operator_move_contacts() -> Dict[str, Any]:
    """An operator move teleports the part: no arm touched it, so there is nothing to report (and nothing is hidden)."""
    return {"source": "none_operator_move", "pairs": [], "max_force_n": None}


# ---------------------------------------------------------------- the outcome document: validation

_TOP = ("schema_version", "request_id", "case", "decision", "object_id", "truth_design", "destination", "bin_cell",
        "twin_block", "capability", "arm_feasible", "feasibility_sources", "placed_by", "placed", "arm_attempt",
        "operator_move_offered", "final_pose", "contacts", "grade", "input_source", "sim", "recorded_utc")
_CASE = ("case_id", "instance_id", "expected_design_id")
_DECISION = ("configuration", "disposition", "refusal", "remeasure_route", "destination", "code_sha", "policy")
_POLICY = ("spec_sha256", "rules_sha256", "prompt_sha256", "split_sha256")
_CAPABILITY = ("arm_pickable", "grasp", "evidence")
_ARM_ATTEMPT = ("status", "detail")
_FINAL = ("position_m", "quat_wxyz", "cell", "frame")
_CONTACTS = ("source", "pairs", "max_force_n")
_SIM = ("sim_step", "sim_time_s", "scene_revision")
_GRADE = ("reference_source", "spec_version", "spec_sha256", "truth_design", "reference_disposition", "decision",
          "status", "cost_key", "cost", "correct")
FINAL_FRAME = "torso: scene minus arm_base_in_world, metres, quaternion [w, x, y, z]"


def _fail(where: str, why: str) -> None:
    raise TwinError("%s: %s" % (where, why))


def _exact(where: str, data: Any, keys: Tuple[str, ...]) -> Mapping[str, Any]:
    if not isinstance(data, dict):
        _fail(where, "expected an object, got %s" % type(data).__name__)
    if set(data) != set(keys):
        extra, missing = sorted(set(data) - set(keys)), sorted(set(keys) - set(data))
        _fail(where, "fields differ from %s (unknown: %s; missing: %s)"
              % (OUTCOME_SCHEMA, ", ".join(extra) or "none", ", ".join(missing) or "none"))
    return data


def _str(where: str, v: Any, nullable: bool = False) -> None:
    if v is None and nullable:
        return
    if not isinstance(v, str) or not v:
        _fail(where, "expected a non-empty string, got %r" % (v,))


def _bool(where: str, v: Any, nullable: bool = False) -> None:
    if v is None and nullable:
        return
    if not isinstance(v, bool):
        _fail(where, "expected true or false, got %r" % (v,))


def _finite(where: str, v: Any) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or math.isnan(v) or math.isinf(v):
        _fail(where, "expected a finite number, got %r" % (v,))
    return float(v)


def _vec(where: str, v: Any, n: int) -> None:
    if not isinstance(v, (list, tuple)) or len(v) != n:
        _fail(where, "expected %d numbers, got %r" % (n, v))
    for i, item in enumerate(v):
        _finite("%s[%d]" % (where, i), item)


def validate_outcome(doc: Any) -> Dict[str, Any]:
    """Strictly check a `disposition_twin_outcome.v1` document (unknown or missing fields fail); returns it."""
    _exact("outcome", doc, _TOP)
    if doc["schema_version"] != OUTCOME_SCHEMA:
        _fail("schema_version", "%r is not %s" % (doc["schema_version"], OUTCOME_SCHEMA))
    _str("request_id", doc["request_id"])
    case = _exact("case", doc["case"], _CASE)
    _str("case.case_id", case["case_id"])
    _str("case.instance_id", case["instance_id"])
    _str("case.expected_design_id", case["expected_design_id"], nullable=True)

    dec = _exact("decision", doc["decision"], _DECISION)
    if dec["configuration"] not in dc.CONFIGURATIONS:
        _fail("decision.configuration", "%r is not one of %s" % (dec["configuration"], ", ".join(dc.CONFIGURATIONS)))
    for name, choices in (("disposition", dc.DISPOSITIONS), ("refusal", dc.REFUSALS),
                          ("remeasure_route", dc.REMEASURE_ROUTES)):
        if dec[name] is not None and dec[name] not in choices:
            _fail("decision." + name, "%r is not one of %s" % (dec[name], ", ".join(choices)))
    if (dec["disposition"] is None) == (dec["refusal"] is None):
        _fail("decision", "exactly one of disposition and refusal must be set")
    if dec["destination"] not in dc.DESTINATIONS:
        _fail("decision.destination", "%r is not one of %s" % (dec["destination"], ", ".join(dc.DESTINATIONS)))
    if not isinstance(dec["code_sha"], str) or not re.match(r"^[0-9a-f]{7,40}$", dec["code_sha"]):
        _fail("decision.code_sha", "expected 7 to 40 lowercase hex digits")
    policy = _exact("decision.policy", dec["policy"], _POLICY)
    for name in _POLICY:
        if policy[name] is None and name == "prompt_sha256":
            continue
        if not isinstance(policy[name], str) or not _SHA256.match(policy[name]):
            _fail("decision.policy." + name, "expected 64 lowercase hex digits, got %r" % (policy[name],))

    _str("object_id", doc["object_id"])
    _str("truth_design", doc["truth_design"])
    if doc["destination"] != dec["destination"]:
        _fail("destination", "differs from decision.destination")
    if doc["bin_cell"] is not None and not (isinstance(doc["bin_cell"], str) and _CELL.match(doc["bin_cell"])):
        _fail("bin_cell", "expected a grid cell like r1c1 or null, got %r" % (doc["bin_cell"],))
    placing = dec["disposition"] in PLACING_DISPOSITIONS
    if placing != (doc["bin_cell"] is not None):
        _fail("bin_cell", "a %s decision %s a bin cell" % (dec["disposition"] or "refusal",
                                                          "needs" if placing else "has no"))

    cap = _exact("capability", doc["capability"], _CAPABILITY)
    _bool("capability.arm_pickable", cap["arm_pickable"])
    _str("capability.grasp", cap["grasp"], nullable=True)
    _str("capability.evidence", cap["evidence"])
    if doc["twin_block"] is not None:
        try:
            dc.Twin.from_dict(doc["twin_block"])
        except dc.DispositionContractError as exc:
            _fail("twin_block", str(exc))

    _bool("arm_feasible", doc["arm_feasible"], nullable=True)
    if placing != (doc["arm_feasible"] is not None):
        _fail("arm_feasible", "is true or false for a placing decision and null otherwise")
    sources = doc["feasibility_sources"]
    if not isinstance(sources, dict) or not set(sources) <= set(dc.PLACE_DESTINATIONS):
        _fail("feasibility_sources", "expected an object keyed by bin destination")
    for k, v in sources.items():
        _str("feasibility_sources." + k, v)

    if doc["placed_by"] is not None and doc["placed_by"] not in PLACED_BY:
        _fail("placed_by", "%r is not arm, operator_sim or null" % (doc["placed_by"],))
    _bool("placed", doc["placed"])
    if doc["placed_by"] is not None and not doc["placed"]:
        _fail("placed_by", "%s is named but nothing was placed" % doc["placed_by"])
    if doc["placed"] and not placing:
        _fail("placed", "a %s decision places nothing" % (dec["disposition"] or "refusal"))
    attempt = doc["arm_attempt"]
    if attempt is not None:
        _exact("arm_attempt", attempt, _ARM_ATTEMPT)
        if attempt["status"] not in ARM_STATUSES:
            _fail("arm_attempt.status", "%r is not one of %s" % (attempt["status"], ", ".join(ARM_STATUSES)))
        if not isinstance(attempt["detail"], str):
            _fail("arm_attempt.detail", "expected a string")
    _bool("operator_move_offered", doc["operator_move_offered"])

    contacts = _exact("contacts", doc["contacts"], _CONTACTS)
    if contacts["source"] not in CONTACT_SOURCES:
        _fail("contacts.source", "%r is not one of %s" % (contacts["source"], ", ".join(CONTACT_SOURCES)))
    if not isinstance(contacts["pairs"], list) or not all(isinstance(p, str) and p for p in contacts["pairs"]):
        _fail("contacts.pairs", "expected a list of pair names")
    if contacts["max_force_n"] is not None and _finite("contacts.max_force_n", contacts["max_force_n"]) < 0.0:
        _fail("contacts.max_force_n", "is negative")

    if doc["placed_by"] == "arm":
        if not cap["arm_pickable"] or doc["arm_feasible"] is not True:
            _fail("arm_feasible", "the arm placed it, so the design must be arm_pickable and arm_feasible true")
        if attempt is None or attempt["status"] != "completed":
            _fail("arm_attempt", "placed_by arm needs a completed arm attempt")
    if doc["placed_by"] == "operator_sim":
        if contacts != operator_move_contacts():
            _fail("contacts", "an operator move touches nothing: expected source none_operator_move, no pairs")
    if doc["operator_move_offered"] and doc["placed_by"] is not None:
        _fail("operator_move_offered", "an operator move is offered only while nothing is placed")

    fin = doc["final_pose"]
    if fin is not None:
        _exact("final_pose", fin, _FINAL)
        _vec("final_pose.position_m", fin["position_m"], 3)
        _vec("final_pose.quat_wxyz", fin["quat_wxyz"], 4)
        if fin["cell"] is not None and not (isinstance(fin["cell"], str) and _CELL.match(fin["cell"])):
            _fail("final_pose.cell", "expected a grid cell or null")
        if fin["frame"] != FINAL_FRAME:
            _fail("final_pose.frame", "must be %r" % FINAL_FRAME)

    grade = _exact("grade", doc["grade"], _GRADE)
    if grade["truth_design"] != doc["truth_design"]:
        _fail("grade.truth_design", "differs from truth_design")
    if grade["reference_source"] != INPUT_SOURCE:
        _fail("grade.reference_source", "must be %s" % INPUT_SOURCE)
    if doc["input_source"] != INPUT_SOURCE:
        _fail("input_source", "must be %s: the twin reads the simulator's truth" % INPUT_SOURCE)

    sim = _exact("sim", doc["sim"], _SIM)
    if isinstance(sim["sim_step"], bool) or not isinstance(sim["sim_step"], int) or sim["sim_step"] < 0:
        _fail("sim.sim_step", "expected a non-negative integer")
    _finite("sim.sim_time_s", sim["sim_time_s"])
    _str("sim.scene_revision", sim["scene_revision"])
    if not isinstance(doc["recorded_utc"], str) or not _UTC.match(doc["recorded_utc"]):
        _fail("recorded_utc", "expected a UTC time like 2026-11-28T10:00:00Z, got %r" % (doc["recorded_utc"],))
    return doc


def make_outcome(*, request: dc.Request, decision: dc.Decision, object_id: str, truth_design: str,
                 bin_cell: Optional[str], twin_block: Optional[dc.Twin], capability: Dict[str, Any],
                 arm_feasible: Optional[bool], feasibility_sources: Dict[str, str], placed_by: Optional[str],
                 placed: bool, arm_attempt: Optional[Dict[str, str]], operator_move_offered: bool,
                 final_pose: Optional[Dict[str, Any]], contacts: Dict[str, Any], grade: Dict[str, Any],
                 sim: Dict[str, Any], recorded_utc: str) -> Dict[str, Any]:
    """Assemble and validate an outcome. `final_pose` is `pose_in_torso(...)` (its frame is added here)."""
    if final_pose is not None:
        final_pose = dict(final_pose, frame=FINAL_FRAME)
    doc = {
        "schema_version": OUTCOME_SCHEMA,
        "request_id": request.request_id,
        "case": {"case_id": request.case.case_id, "instance_id": request.case.instance_id,
                 "expected_design_id": request.case.expected_design_id},
        "decision": {"configuration": decision.configuration, "disposition": decision.disposition,
                     "refusal": decision.refusal, "remeasure_route": decision.remeasure_route,
                     "destination": decision.destination, "code_sha": decision.code_sha,
                     "policy": decision.policy.to_dict()},
        "object_id": object_id, "truth_design": truth_design, "destination": decision.destination,
        "bin_cell": bin_cell, "twin_block": None if twin_block is None else twin_block.to_dict(),
        "capability": dict(capability), "arm_feasible": arm_feasible,
        "feasibility_sources": dict(feasibility_sources), "placed_by": placed_by, "placed": placed,
        "arm_attempt": None if arm_attempt is None else dict(arm_attempt),
        "operator_move_offered": operator_move_offered, "final_pose": final_pose,
        "contacts": dict(contacts), "grade": dict(grade), "input_source": INPUT_SOURCE,
        "sim": dict(sim), "recorded_utc": recorded_utc}
    return validate_outcome(json.loads(json.dumps(doc)))


# ---------------------------------------------------------------- wire form

def dumps_outcome(doc: Mapping[str, Any]) -> str:
    """Canonical form (sorted keys, 2-space indent, trailing newline), validated first."""
    validate_outcome(doc)
    return json.dumps(doc, sort_keys=True, indent=2, allow_nan=False) + "\n"


def _reject_constant(name: str) -> None:
    raise TwinError("%s is not valid JSON: NaN and infinity are refused" % name)


def _no_duplicates(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out = {}  # type: Dict[str, Any]
    for key, value in pairs:
        if key in out:
            raise TwinError("duplicate key %r" % key)
        out[key] = value
    return out


def loads_outcome(text: str) -> Dict[str, Any]:
    try:
        doc = json.loads(text, parse_constant=_reject_constant, object_pairs_hook=_no_duplicates)
    except ValueError as exc:
        if isinstance(exc, TwinError):
            raise
        raise TwinError("not valid JSON: %s" % exc)
    return validate_outcome(doc)


def to_twin_result(doc: Mapping[str, Any]) -> Dict[str, Any]:
    """The tabletop's `TwinResult(feasible, placed, contacts)` as a dict, from an outcome.

    `contacts` is None when none were recorded (not measured), and a list of pair names (possibly empty) when they
    were or when an operator move touched nothing."""
    contacts = doc["contacts"]
    names = None if contacts["source"] == "not_recorded" else list(contacts["pairs"])
    return {"feasible": doc["arm_feasible"], "placed": doc["placed"], "contacts": names}
