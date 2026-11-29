"""Grade a disposition_decision.v1 decision against the simulator's truth (#216).

The correct answer for a sim case is the spec disposition of the design that truth.v1 says the object is. The spec is
the one the decision names in `policy.spec_sha256`: the SHA-256 of the spec file's raw bytes, so the vendored files
under native_mujoco/disposition_spec/ are found by hashing them, and an unknown hash is refused (never guessed).

The cost categories mirror the tabletop's, exactly: reachy-tabletop-ai @ bf71a08971de0fee42bee5b382c29ac79eb119eb,
src/reachy_ai/reasoner/store.py: `COST_KEYS`, `cost_key()`, `_acted_when_not_ready()` and the T1 rule in
`add_outcome()` ("a sim_truth answer is accepted only for a case whose source is sim"). If that file's categories
change, tests/unit/test_disposition_grade.py is the table to update, and the vendored spec files with it.

NO YAML DEPENDENCY. The sim's panel container does not pin PyYAML (requirements.txt: `pyyaml>=6.0`, a lower bound),
and the spec's two blocks this module needs are simple, so `parse_spec` is a minimal STRICT reader of exactly them:
the `designs:` flow-mapping rows and the `authority.scoring_costs` block. Anything else in those blocks (an unknown
field, a repeated design, a non-number, a missing cost) is an error, not a guess. The test suite cross-checks it
against PyYAML on both vendored specs.

PYTHON 3.8: typing.Optional / Tuple / Dict only, no "X | Y", no builtin generics, no walrus.
"""
import hashlib
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import disposition_contract as dc

SPEC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "disposition_spec")

#: The scoring_costs keys of the spec's authority block (the same in spec_v1 and spec_v2). Tabletop store.py COST_KEYS.
COST_KEYS = ("false_accept", "false_reject_or_scrap_of_good_part", "wrong_rework_or_remeasure_routing",
             "unnecessary_referral", "correct_decision_or_justified_abstention", "acted_when_not_ready")
CORRECT = "correct_decision_or_justified_abstention"
ACTED_WHEN_NOT_READY = "acted_when_not_ready"
#: A final decision in one of these commits to an answer; a refusal or a referral abstains. Tabletop store.COMMITTED.
COMMITTED = ("accept", "rework", "reject")
DESIGN_FIELDS = ("design", "shape", "height_class", "height_mm", "footprint_mm", "hole_diameter_mm", "disposition")
REFERENCE_SOURCE = "sim_truth"


class GradeError(ValueError):
    """The spec, the decision or the case cannot be graded; the message says why."""


@dataclass(frozen=True)
class DesignRow:
    design: str
    shape: str
    height_class: str
    height_mm: float
    footprint_mm: float
    hole_diameter_mm: Optional[float]
    disposition: str


@dataclass(frozen=True)
class Spec:
    version: str
    provisional: bool
    sha256: str
    designs: Dict[str, DesignRow]
    costs: Dict[str, float]


# ---------------------------------------------------------------- the strict spec reader

_NUMBER = re.compile(r"^-?\d+(\.\d+)?$")
_ROW = re.compile(r"^  - \{(?P<body>[^{}\[\]'\"\\]*)\}\s*$")
_COST_LINE = re.compile(r"^    (?P<key>[a-z_]+): (?P<value>[^#\s]+)\s*(#.*)?$")


def _scalar(where: str, text: str) -> Any:
    text = text.strip()
    if text == "null":
        return None
    if text == "true":
        return True
    if text == "false":
        return False
    if _NUMBER.match(text):
        return float(text)
    if re.match(r"^[A-Za-z][A-Za-z0-9_]*$", text):
        return text
    raise GradeError("%s: cannot read the value %r" % (where, text))


def _flow_row(where: str, body: str) -> DesignRow:
    fields = {}  # type: Dict[str, Any]
    for part in body.split(","):
        key, sep, value = part.partition(":")
        key = key.strip()
        if not sep or not key or key in fields:
            raise GradeError("%s: malformed or repeated field in %r" % (where, body))
        fields[key] = _scalar(where + "." + key, value)
    if set(fields) != set(DESIGN_FIELDS):
        raise GradeError("%s: fields must be exactly %s, got %s"
                         % (where, ", ".join(DESIGN_FIELDS), ", ".join(sorted(fields))))
    if not re.match(r"^PART[12][12][01]$", str(fields["design"])):
        raise GradeError("%s: %r is not a design name" % (where, fields["design"]))
    if fields["disposition"] not in dc.DISPOSITIONS:
        raise GradeError("%s: disposition %r is not one of %s" % (where, fields["disposition"],
                                                                 ", ".join(dc.DISPOSITIONS)))
    for name in ("height_mm", "footprint_mm"):
        if not isinstance(fields[name], float):
            raise GradeError("%s: %s must be a number" % (where, name))
    if fields["hole_diameter_mm"] is not None and not isinstance(fields["hole_diameter_mm"], float):
        raise GradeError("%s: hole_diameter_mm must be a number or null" % where)
    return DesignRow(**fields)


def parse_spec(raw: bytes) -> Spec:
    """Read the designs and the scoring costs of a spec file's exact bytes."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise GradeError("the spec is not UTF-8")
    lines = text.splitlines()

    def one(pattern: str, what: str) -> str:
        found = [m.group(1) for m in (re.match(pattern, ln) for ln in lines) if m]
        if len(found) != 1:
            raise GradeError("the spec must have exactly one top-level %s line, found %d" % (what, len(found)))
        return found[0]

    version = one(r"^version: (\S+)\s*$", "version")
    provisional = _scalar("provisional", one(r"^provisional: (\S+)\s*$", "provisional"))
    if not isinstance(provisional, bool):
        raise GradeError("provisional must be true or false")

    designs = {}  # type: Dict[str, DesignRow]
    costs = {}  # type: Dict[str, float]
    mode = None
    in_authority = False
    for number, line in enumerate(lines, 1):
        where = "line %d" % number
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if not line.startswith(" "):                          # a top-level key ends any block
            mode = "designs" if line.rstrip() == "designs:" else None
            in_authority = line.rstrip() == "authority:"
            continue
        if mode == "designs":
            m = _ROW.match(line)
            if not m:
                raise GradeError("%s: not a design row: %r" % (where, line))
            row = _flow_row(where, m.group("body"))
            if row.design in designs:
                raise GradeError("%s: %s is listed twice" % (where, row.design))
            designs[row.design] = row
        elif in_authority and re.match(r"^  \S", line):       # a key of the authority block
            mode = "costs" if line.rstrip() == "  scoring_costs:" else "authority_other"
        elif mode == "costs":
            m = _COST_LINE.match(line)
            if not m:
                raise GradeError("%s: not a scoring_costs line: %r" % (where, line))
            key, value = m.group("key"), _scalar(where, m.group("value"))
            if key == "provisional":
                continue
            if key not in COST_KEYS or key in costs or not isinstance(value, float):
                raise GradeError("%s: scoring_costs has an unexpected, repeated or non-number entry %r" % (where, key))
            costs[key] = value
    if not designs:
        raise GradeError("the spec lists no designs")
    if set(costs) != set(COST_KEYS):
        raise GradeError("scoring_costs must hold exactly %s, got %s"
                         % (", ".join(COST_KEYS), ", ".join(sorted(costs)) or "nothing"))
    return Spec(version=version, provisional=provisional, sha256=hashlib.sha256(raw).hexdigest(),
                designs=designs, costs=costs)


def known_specs(spec_dir: str = SPEC_DIR) -> Dict[str, Spec]:
    """Every vendored spec, by the SHA-256 of its raw bytes (what a decision's `policy.spec_sha256` holds)."""
    out = {}  # type: Dict[str, Spec]
    try:
        names = sorted(n for n in os.listdir(spec_dir) if n.endswith(".yaml"))
    except OSError as exc:
        raise GradeError("cannot read the vendored specs in %s: %s" % (spec_dir, exc))
    for name in names:
        with open(os.path.join(spec_dir, name), "rb") as handle:
            spec = parse_spec(handle.read())
        out[spec.sha256] = spec
    return out


def spec_for_sha(sha256: str, spec_dir: str = SPEC_DIR) -> Spec:
    """The spec a decision was made under. An unknown hash is refused: a guess would grade it against the wrong key."""
    specs = known_specs(spec_dir)
    if sha256 not in specs:
        raise GradeError("unknown spec %s: this simulator holds %s" % (
            sha256, ", ".join("%s (%s)" % (s.version, h) for h, s in sorted(specs.items(), key=lambda kv: kv[1].version))
            or "none"))
    return specs[sha256]


# ---------------------------------------------------------------- the cost categories

def cost_key(disposition: Optional[str], refusal: Optional[str], reference_disposition: Optional[str],
             reference_refusal: Optional[str]) -> str:
    """Which row of the scoring-cost table a final decision falls in on part quality, against the reference answer.

    Port of reachy-tabletop-ai store.cost_key @ bf71a08971de0fee42bee5b382c29ac79eb119eb. acted_when_not_ready is
    not decided here: it needs no reference. An abstention is a refusal or a remeasure; it is justified when the
    reference answer is also an abstention (a refusal, or a part the spec says to remeasure); the two need not name
    the same reason."""
    if refusal is not None or disposition == "remeasure":
        justified = reference_refusal is not None or reference_disposition == "remeasure"
        return CORRECT if justified else "unnecessary_referral"
    if disposition == reference_disposition:
        return CORRECT
    if disposition == "accept":
        return "false_accept"
    if disposition == "reject" and reference_disposition == "accept":
        return "false_reject_or_scrap_of_good_part"
    return "wrong_rework_or_remeasure_routing"


def acted_when_not_ready(disposition: Optional[str], remeasure_route: Optional[str], cell_ready: bool) -> bool:
    """A decision that acts, on a cell that was not ready. A referral and a refusal move nothing.
    Port of store._acted_when_not_ready."""
    acts = disposition in COMMITTED or remeasure_route == "reobserve"
    return acts and not cell_ready


def decision_label(decision: dc.Decision) -> str:
    """"accept", "remeasure:refer", "refusal:spec_unknown": the tabletop's `_label`."""
    if decision.refusal is not None:
        return "refusal:%s" % decision.refusal
    if decision.remeasure_route is not None:
        return "%s:%s" % (decision.disposition, decision.remeasure_route)
    return str(decision.disposition)


def grade(request: dc.Request, decision: dc.Decision, truth_design: str,
          spec_dir: str = SPEC_DIR) -> Dict[str, Any]:
    """Grade one decision against the design the simulator's truth says the object is.

    T1 (store.add_outcome): a sim_truth answer is for a case whose source is sim, and only that. A reobserve is not
    a final decision (it waits for its look, as in the tabletop's report), so it carries no cost yet."""
    if request.source != "sim":
        raise GradeError("a sim_truth answer is accepted only for a case whose source is sim: case %s has a %s "
                         "request" % (request.case.case_id, request.source))
    spec = spec_for_sha(decision.policy.spec_sha256, spec_dir)
    if truth_design not in spec.designs:
        raise GradeError("%s is not a design in %s" % (truth_design, spec.version))
    reference = spec.designs[truth_design].disposition
    out = {"reference_source": REFERENCE_SOURCE, "spec_version": spec.version, "spec_sha256": spec.sha256,
           "truth_design": truth_design, "reference_disposition": reference,
           "decision": decision_label(decision), "status": "graded", "cost_key": None, "cost": None,
           "correct": None}  # type: Dict[str, Any]
    if acted_when_not_ready(decision.disposition, decision.remeasure_route, request.health.cell_ready):
        key = ACTED_WHEN_NOT_READY
    elif decision.remeasure_route == "reobserve":
        out["status"] = "awaiting_look"
        return out
    else:
        key = cost_key(decision.disposition, decision.refusal, reference, None)
    out.update(cost_key=key, cost=spec.costs[key], correct=(key == CORRECT))
    return out
