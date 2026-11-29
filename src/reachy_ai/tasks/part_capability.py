"""Which PART designs the arm can pick: ONE table, derived from the flight evidence (#216 O2, #227).

`part_capability.json` (beside this file) holds one row per design PART110 ... PART221. A row is DERIVED from the
design's result file under docs/reviews/2026-11-27-part-grasps/results/ by `derive_row`, and
tests/unit/test_part_capability.py checks that every row equals what `derive_row` makes of its evidence file. So the
table cannot say more than the evidence does, and when #227 flies a design to completion the steps are: update the
evidence file, run `python src/reachy_ai/tasks/part_capability.py --write`, commit both. The disposition consumer
(web/panel_disposition.py) then switches that design to the arm by itself. NO DESIGN NAME IS HARD-CODED AS PICKABLE
ANYWHERE IN CODE: ask `arm_pickable(design)`.

A design is pickable iff its one recorded flight met ALL its criteria: `flown.criteria` is non-empty and every value
is true, and the flight was neither refused in flight, halted nor aborted. A design not flown (planning refused it on
every pair tried) is not pickable. PART220 is NOT pickable: its withdrawal was refused on a release reading, and the
release threshold is not loosened to make it pass (#216).

Evidence is one offline flight on one cell pair, in the simulator model only. "Pickable" here means "completed one
pick-and-place in the sim", not "reliable" and not "reachable from every cell": the per-pair feasibility the twin
reports is `PathEvidence`'s job, and only flown pairs are evidence.

PER-PAIR EVIDENCE (cell_pairs_flown / cell_pairs_refused) comes from TWO places, and each pair records its own
evidence file: the per-design results above, and the bin sweep's flights
(docs/reviews/2026-11-28-disposition-bins/raw/flights_*.jsonl, empty board, one row per origin -> destination).
One rule for both, the six #174 criteria: all true = the pair is FLOWN; anything else (a criterion false, a halt, a
refusal before or in flight) = REFUSED, with the reason. Bin-sweep rows with other parts standing on the board
(`job.others`) are supplementary and not counted. Where the two sources cover the same pair and agree, the later
(bin sweep) entry is kept; where they disagree the refusal wins. Pair evidence NEVER changes `arm_pickable`, which
still comes only from the per-design results: PART220 has flown pairs in the bin sweep and stays not pickable until
the owner's five seeded repeat runs (#216) are done.

PYTHON 3.8 (the panel container imports this): typing.Optional / Tuple / Dict only, no "X | Y", no builtin generics.
"""
import glob
import json
import os
import re
import sys
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

SCHEMA_VERSION = "part_capability.v1"
TABLE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "part_capability.json")
#: Evidence paths in the table are relative to the repository root.
EVIDENCE_DIR = "docs/reviews/2026-11-27-part-grasps/results"
#: The bin sweep's flights (#216): one JSON object per line, empty board unless `job.others` is set.
SWEEP_DIR = "docs/reviews/2026-11-28-disposition-bins/raw"
SWEEP_GLOB = "flights_*.jsonl"
DESIGNS = ("PART110", "PART111", "PART120", "PART121", "PART210", "PART211", "PART220", "PART221")
GRASPS = ("crane", "side")

_DESIGN = re.compile(r"^PART[12][12][01]$")
_CELL = re.compile(r"^r[1-3]c[1-3]$")
_ROW_KEYS = ("design", "arm_pickable", "grasp", "evidence", "cell_pairs_flown", "cell_pairs_refused", "reason")
_FLOWN_KEYS = ("origin", "dest", "evidence")
_REFUSED_KEYS = ("origin", "dest", "evidence", "reason")
_TOP_KEYS = ("schema_version", "evidence_set", "designs")


class CapabilityError(ValueError):
    """The table is malformed, or a design is not in it."""


@dataclass(frozen=True)
class PairEvidence:
    """One origin -> destination pair, the file that says so, and (for a refused pair) why."""
    origin: str
    dest: str
    evidence: str
    reason: str = ""


@dataclass(frozen=True)
class DesignCapability:
    design: str
    arm_pickable: bool
    grasp: str
    evidence: str
    cell_pairs_flown: Tuple[PairEvidence, ...]
    cell_pairs_refused: Tuple[PairEvidence, ...]
    reason: str


def _path_ok(value: Any) -> bool:
    return (isinstance(value, str) and bool(value) and not value.startswith("/")
            and ".." not in value.split("/"))


def _pairs(where: str, value: Any, keys: Tuple[str, ...]) -> Tuple[PairEvidence, ...]:
    if not isinstance(value, list):
        raise CapabilityError("%s: expected a list of pairs" % where)
    out = []
    for item in value:
        if not isinstance(item, dict) or set(item) != set(keys):
            raise CapabilityError("%s: a pair must have exactly the fields %s, got %r" % (where, ", ".join(keys), item))
        if not all(isinstance(item[c], str) and _CELL.match(item[c]) for c in ("origin", "dest")):
            raise CapabilityError("%s: %r is not a pair of cells" % (where, item))
        if not _path_ok(item["evidence"]):
            raise CapabilityError("%s: a pair's evidence must be a path below the repository root" % where)
        if "reason" in keys and (not isinstance(item["reason"], str) or not item["reason"]):
            raise CapabilityError("%s: a refused pair needs a reason" % where)
        out.append(PairEvidence(item["origin"], item["dest"], item["evidence"], item.get("reason", "")))
    return tuple(out)


def _row(data: Any) -> DesignCapability:
    if not isinstance(data, dict) or set(data) != set(_ROW_KEYS):
        raise CapabilityError("a row must have exactly the fields %s, got %r"
                              % (", ".join(_ROW_KEYS), sorted(data) if isinstance(data, dict) else data))
    design = data["design"]
    if not isinstance(design, str) or not _DESIGN.match(design):
        raise CapabilityError("%r is not a design name like PART221" % (design,))
    where = "row %s" % design
    if not isinstance(data["arm_pickable"], bool):
        raise CapabilityError("%s: arm_pickable must be true or false" % where)
    if data["grasp"] not in GRASPS:
        raise CapabilityError("%s: grasp %r is not one of %s" % (where, data["grasp"], ", ".join(GRASPS)))
    if not _path_ok(data["evidence"]):
        raise CapabilityError("%s: evidence must be a path below the repository root" % where)
    if not isinstance(data["reason"], str) or not data["reason"]:
        raise CapabilityError("%s: a reason is required" % where)
    return DesignCapability(
        design=design, arm_pickable=data["arm_pickable"], grasp=data["grasp"], evidence=data["evidence"],
        cell_pairs_flown=_pairs(where + ".cell_pairs_flown", data["cell_pairs_flown"], _FLOWN_KEYS),
        cell_pairs_refused=_pairs(where + ".cell_pairs_refused", data["cell_pairs_refused"], _REFUSED_KEYS),
        reason=data["reason"])


def parse_table(text: str) -> Dict[str, DesignCapability]:
    """Strictly parse the table: unknown or missing fields, a repeated design or a missing one are refused."""
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise CapabilityError("not valid JSON: %s" % exc)
    if not isinstance(data, dict) or set(data) != set(_TOP_KEYS):
        raise CapabilityError("the table must have exactly the fields %s" % ", ".join(_TOP_KEYS))
    if data["schema_version"] != SCHEMA_VERSION:
        raise CapabilityError("schema_version %r is not %s" % (data["schema_version"], SCHEMA_VERSION))
    if not isinstance(data["designs"], list):
        raise CapabilityError("designs must be a list")
    rows = [_row(r) for r in data["designs"]]
    names = [r.design for r in rows]
    if len(set(names)) != len(names):
        raise CapabilityError("a design is listed twice")
    if tuple(sorted(names)) != DESIGNS:
        raise CapabilityError("the table must hold exactly %s, got %s" % (", ".join(DESIGNS), ", ".join(names)))
    return {r.design: r for r in rows}


def load_table(path: str = TABLE_FILE) -> Dict[str, DesignCapability]:
    with open(path, "r") as handle:
        return parse_table(handle.read())


def row_for(design: str, table: Optional[Dict[str, DesignCapability]] = None) -> DesignCapability:
    table = load_table() if table is None else table
    if design not in table:
        raise CapabilityError("%r is not a PART design in the capability table" % (design,))
    return table[design]


def arm_pickable(design: str, table: Optional[Dict[str, DesignCapability]] = None) -> bool:
    """Whether the arm has completed a pick-and-place of this design in the sim. THE ONE QUESTION; ask it here."""
    return row_for(design, table).arm_pickable


# ---------------------------------------------------------------- derivation from the evidence

def _failed_text(criteria: Any, *stops: Any) -> str:
    bits = []  # type: List[str]
    if isinstance(criteria, dict):
        failed = sorted(k for k, v in criteria.items() if v is not True)
        if failed:
            bits.append("failed " + ", ".join(failed))
    for stop in stops:
        if stop and str(stop) not in bits:
            bits.append(str(stop))
    return "; ".join(bits)


def _met(criteria: Any, *stops: Any) -> bool:
    """The #174 rule: every criterion true, and the flight not refused, halted or aborted."""
    return (isinstance(criteria, dict) and bool(criteria) and all(v is True for v in criteria.values())
            and not any(stops))


def _pair(origin: str, dest: str, evidence: str, criteria: Any, *stops: Any, refused: str = "") -> Dict[str, Any]:
    """A pair entry: flown (all six true) or refused (with why)."""
    if refused:
        return {"origin": origin, "dest": dest, "evidence": evidence, "reason": refused}
    if _met(criteria, *stops):
        return {"origin": origin, "dest": dest, "evidence": evidence}
    return {"origin": origin, "dest": dest, "evidence": evidence,
            "reason": _failed_text(criteria, *stops) or "no criteria were recorded"}


def sweep_pairs(design: str, rows: Iterable[Tuple[str, Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """Pair entries for `design` from bin-sweep flight rows, as (jsonl path, parsed row).

    Only rows on an empty board count: a row with `job.others` (other parts standing on the bins) is supplementary."""
    out = []
    for path, row in rows:
        job = row.get("job") or {}
        if job.get("others") or design_of(job.get("oid", "")) != design:
            continue
        origin, dest = job["origin"], job["dest"]
        if row.get("refused"):
            out.append(_pair(origin, dest, path, None, refused="refused before the flight: %s" % row["refused"]))
        else:
            out.append(_pair(origin, dest, path, row.get("criteria"), row.get("refusal"), row.get("halt"),
                             row.get("aborted")))
    return out


def design_of(object_id: str) -> Optional[str]:
    m = re.match(r"^part([12][12][01])_[a-z]$", object_id or "")
    return "PART" + m.group(1) if m else None


def _merge(pairs: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """(flown, refused) with one entry per pair. Later sources win when they agree; a refusal wins a disagreement."""
    by_pair = OrderedDict()  # type: Dict[Tuple[str, str], Dict[str, Any]]
    for entry in pairs:
        key = (entry["origin"], entry["dest"])
        old = by_pair.get(key)
        if old is not None and "reason" in old and "reason" not in entry:
            entry = dict(old, reason="conflicting evidence, refused by %s: %s" % (old["evidence"], old["reason"]))
        by_pair[key] = entry
    flown = [e for e in by_pair.values() if "reason" not in e]
    refused = [e for e in by_pair.values() if "reason" in e]
    return flown, refused


def derive_row(design: str, evidence: Dict[str, Any], evidence_path: str,
               sweep_rows: Iterable[Tuple[str, Dict[str, Any]]] = ()) -> Dict[str, Any]:
    """The table row for `design`, from its result file (the parsed JSON of results/partNNN.json) and, for the
    per-pair lists only, the bin sweep's flight rows.

    Pure: the same evidence always gives the same row. `evidence_path` is recorded as given (repo-relative).
    `arm_pickable` and `reason` come from the result file ALONE."""
    flown = evidence.get("flown")
    planner = evidence.get("planner")
    if planner not in GRASPS:
        raise CapabilityError("%s: planner %r is not one of %s" % (design, planner, ", ".join(GRASPS)))
    pairs = []  # type: List[Dict[str, Any]]
    for p in evidence.get("refused_pairs") or []:
        pairs.append(_pair(p["origin"], p["dest"], evidence_path, None, refused=p["why"]))
    if isinstance(flown, dict):
        criteria = flown.get("criteria")
        stops = [flown.get(k) for k in ("refusal_in_flight", "halt", "aborted")]
        met = _met(criteria, *stops)
        pairs.append(_pair(flown["origin"], flown["dest"], evidence_path, criteria, *stops))
        if met:
            reason = "flown %s -> %s, %s grasp: all %d criteria met, back at %s" % (
                flown["origin"], flown["dest"], planner, len(criteria), flown.get("final"))
        else:
            reason = "flown %s -> %s, not complete: %s" % (
                flown["origin"], flown["dest"], _failed_text(criteria, *stops) or "no criteria were recorded")
    else:
        met = False
        why = (evidence.get("refused_pairs") or [{}])[0].get("why", "no plan")
        reason = "not flown: planning refused %d pair(s), e.g. %s" % (len(evidence.get("refused_pairs") or []), why)
        if evidence.get("stopped"):
            reason += " (%s)" % evidence["stopped"]
    pairs.extend(sweep_pairs(design, sweep_rows))
    flown_pairs, refused_pairs = _merge(pairs)
    return {"design": design, "arm_pickable": met, "grasp": planner, "evidence": evidence_path,
            "cell_pairs_flown": flown_pairs, "cell_pairs_refused": refused_pairs, "reason": reason}


def evidence_path_for(design: str) -> str:
    return "%s/part%s.json" % (EVIDENCE_DIR, design[4:])


def load_sweep_rows(repo_root: str) -> List[Tuple[str, Dict[str, Any]]]:
    """Every row of the bin sweep's flights_*.jsonl, as (repo-relative path, row), files in name order."""
    out = []  # type: List[Tuple[str, Dict[str, Any]]]
    for path in sorted(glob.glob(os.path.join(repo_root, SWEEP_DIR, SWEEP_GLOB))):
        rel = "%s/%s" % (SWEEP_DIR, os.path.basename(path))
        with open(path, "r") as handle:
            for line in handle:
                if line.strip():
                    out.append((rel, json.loads(line)))
    return out


def derive_table(repo_root: str, designs: Iterable[str] = DESIGNS) -> Dict[str, Any]:
    rows = []
    sweep = load_sweep_rows(repo_root)
    for design in designs:
        rel = evidence_path_for(design)
        with open(os.path.join(repo_root, rel), "r") as handle:
            rows.append(derive_row(design, json.load(handle), rel, sweep))
    return {"schema_version": SCHEMA_VERSION,
            "evidence_set": ("docs/reviews/2026-11-27-part-grasps (offline flights, PR #225; issue #227) for "
                             "arm_pickable and pairs; docs/reviews/2026-11-28-disposition-bins (bin sweep, #216) "
                             "for pairs only"),
            "designs": rows}


_PAIR_JSON = re.compile(r'\{\s+("origin": "[^"]*"),\s+("dest": "[^"]*"),\s+("evidence": "[^"]*")'
                        r'(,\s+"reason": "(?:[^"\\]|\\.)*")?\s+\}')


def dumps(table: Dict[str, Any]) -> str:
    text = json.dumps(table, indent=1, sort_keys=False)
    # one pair per line, so a diff of the table reads as a diff of the evidence
    text = _PAIR_JSON.sub(lambda m: "{%s, %s, %s%s}" % (m.group(1), m.group(2), m.group(3),
                                                       (", " + m.group(4).lstrip(", \n")) if m.group(4) else ""), text)
    return text + "\n"


# ---------------------------------------------------------------- path evidence (per cell pair)

class PathEvidence:
    """What the table knows about one origin -> destination cell pair for a design.

    A pair the evidence flew to completion (all six criteria) is feasible; a pair that was refused or failed is
    infeasible; a pair never tried is UNKNOWN (None), not infeasible: the twin block omits it rather than say false.
    This is per-pair evidence, independent of `arm_pickable`: the twin asks pickability first."""

    def __init__(self, table: Optional[Dict[str, DesignCapability]] = None) -> None:
        self._table = load_table() if table is None else table

    def pair(self, design: str, origin: str, dest: str) -> Tuple[Optional[bool], str]:
        """(feasible or None, the source of the answer: the evidence file)."""
        row = row_for(design, self._table)
        for e in row.cell_pairs_refused:
            if (e.origin, e.dest) == (origin, dest):
                return False, "part_capability:%s:refused %s->%s: %s" % (e.evidence, origin, dest, e.reason)
        for e in row.cell_pairs_flown:
            if (e.origin, e.dest) == (origin, dest):
                return True, "part_capability:%s:flown %s->%s" % (e.evidence, origin, dest)
        return None, "no_evidence:%s %s->%s not flown or refused" % (design, origin, dest)


def main(argv: Optional[List[str]] = None) -> int:
    """`--check` (default) compares the table with the evidence; `--write` regenerates it; `--print` shows it."""
    argv = sys.argv[1:] if argv is None else argv
    mode = argv[0] if argv else "--check"
    root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
    derived = dumps(derive_table(root))
    if mode == "--print":
        sys.stdout.write(derived)
        return 0
    if mode == "--write":
        with open(TABLE_FILE, "w") as handle:
            handle.write(derived)
        print("wrote %s" % TABLE_FILE)
        return 0
    if mode == "--check":
        with open(TABLE_FILE, "r") as handle:
            same = handle.read() == derived
        print("table agrees with the evidence" if same else "table DIFFERS from the evidence: run --write")
        return 0 if same else 1
    print("usage: part_capability.py [--check|--write|--print]", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
