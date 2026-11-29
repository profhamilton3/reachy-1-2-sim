"""#216: the vendored disposition_decision.v1 contract accepts and refuses the upstream golden fixtures, and the
vendored spec files are the pinned bytes.

native_mujoco/disposition_contract.py is a version-pinned copy of reachy-tabletop-ai's reasoner/contract.py (the same
pattern as perceived_scene.py), and the sim's panel container is Python 3.8: this file and the vendored one must stay
3.8-clean.
"""
import ast
import hashlib
import os
import pathlib
import re
import sys

import pytest

_HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(_HERE, "../../native_mujoco"))

import disposition_contract as dc  # noqa: E402

_ROOT = pathlib.Path(_HERE).resolve().parents[1]
_VENDORED = _ROOT / "native_mujoco" / "disposition_contract.py"
_FIX = _ROOT / "tests" / "fixtures" / "disposition"
_SPEC = _ROOT / "native_mujoco" / "disposition_spec"
_MARKER = "# ---- end vendor header; the upstream file follows byte for byte ----\n"

#: A decision's policy.spec_sha256 is the SHA-256 of the spec file's raw bytes (upstream reasoner/policy.py, _read).
SPEC_SHA256 = {
    "spec_v1.yaml": "9797aa81c40c687e548bf14f7df7d29494a55eba3b8ee51d13026a25945fe9ac",
    "spec_v2.yaml": "c9194398c3e7d7521b2dcddc2c2a431f44dcfdfed53ad1dbaf18d276951b3a30",
}

_LOADERS = {"request": dc.loads_request, "decision": dc.loads_decision}


def _fixtures(kind, which):
    return sorted((_FIX / which / kind).glob("*.json"))


VALID = [(k, p) for k in ("request", "decision") for p in _fixtures(k, "valid")]
INVALID = [(k, p) for k in ("request", "decision") for p in _fixtures(k, "invalid")]

# invalid fixture -> a phrase its refusal must contain: the same reasons as upstream's tests/test_disposition_contract.py
# (each fixture is refused for exactly one reason; see tests/fixtures/disposition/README.md).
REASONS = {
    ("request", "unknown_field"): "Request: unknown field(s): extra",
    ("request", "unknown_nested_field"): "Colour: unknown field(s): extra",
    ("request", "missing_field"): "Request: missing field(s): health",
    ("request", "missing_nullable_field"): "Case: missing field(s): expected_design_id",
    ("request", "wrong_schema_version"): "disposition_decision.v2' is not disposition_decision.v1",
    ("request", "bad_split"): "Case.split",
    ("request", "bad_kind"): "Observation.kind",
    ("request", "bad_colour_name"): "Colour.name",
    ("request", "bad_lab_lightness"): "L* 120.0 is outside [0, 100]",
    ("request", "bad_bundle_sha256"): "64 lowercase hex",
    ("request", "nan_value"): "NaN and infinity are refused",
    ("request", "infinite_bound"): "NaN and infinity are refused",
    ("request", "negative_bound"): "is negative",
    ("request", "negative_reobservation_count"): "below the minimum 0",
    ("request", "boolean_as_number"): "expected a number",
    ("request", "diameter_without_hole"): "diameter_mm is only for a present hole",
    ("request", "cell_ready_on_failed_report"): "cell_ready needs a passed pre-capture report",
    ("request", "perceived_without_bundle"): "perceived input needs a capture bundle",
    ("request", "robot_degradation"): "degradation flags are sim only",
    ("request", "robot_sim_truth"): "sim_truth input cannot come from the robot",
    ("request", "robot_with_twin"): "twin is null on the robot",
    ("request", "duplicate_key"): "duplicate key 'source'",
    ("request", "not_json"): "not valid JSON",
    ("decision", "unknown_field"): "Decision: unknown field(s): extra",
    ("decision", "adjudication_missing_field"): "Adjudication: missing field(s): human_adjudication_notes",
    ("decision", "accept_to_reject_bin"): "accept cannot go to right_tray",
    ("decision", "ai_without_prompt"): "needs a model_id and a prompt_sha256",
    ("decision", "deterministic_with_model"): "uses no model or prompt",
    ("decision", "bad_code_sha"): "Decision.code_sha",
    ("decision", "bad_refusal"): "Decision.refusal",
    ("decision", "confidence_above_one"): "is outside [0, 1]",
    ("decision", "disposition_and_refusal"): "exactly one of disposition and refusal",
    ("decision", "neither_disposition_nor_refusal"): "exactly one of disposition and refusal",
    ("decision", "no_reasons"): "at least one reason",
    ("decision", "not_an_object"): "expected an object",
    ("decision", "operator_rating_out_of_range"): "above the maximum 5",
    ("decision", "refusal_with_a_bin"): "refusal cannot go to left_tray",
    ("decision", "remeasure_without_route"): "Decision.remeasure_route",
    ("decision", "route_without_remeasure"): "only for a remeasure disposition",
}


def _split_header():
    text = _VENDORED.read_text()
    assert text.count(_MARKER) == 1, "the vendor header marker must appear exactly once"
    header, body = text.split(_MARKER)
    return header, body


def _sums(directory):
    sums = {}
    for line in (directory / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        sums[name] = digest
    return sums


def test_the_vendored_file_matches_the_sha256_in_its_header():
    header, body = _split_header()
    recorded = re.search(r"source SHA-256 \(of everything below the marker line\): ([0-9a-f]{64})", header)
    assert recorded, "the header must record the file's SHA-256"
    assert hashlib.sha256(body.encode("utf-8")).hexdigest() == recorded.group(1)


def test_the_header_names_the_source_repo_path_and_commit():
    header, _ = _split_header()
    assert "profhamilton3/reachy-tabletop-ai" in header
    assert "src/reachy_ai/reasoner/contract.py" in header
    assert re.search(r"source commit: [0-9a-f]{40}", header)
    assert "bf71a08971de0fee42bee5b382c29ac79eb119eb" in header
    assert "1c6ed69f21548f3587f11128f76233a6c23c2905" in header


def test_the_contract_is_the_disposition_decision_v1_schema():
    assert dc.SCHEMA_VERSION == "disposition_decision.v1"


@pytest.mark.parametrize("kind,path", VALID, ids=lambda v: v.stem if hasattr(v, "stem") else v)
def test_a_valid_fixture_is_accepted_and_round_trips_byte_for_byte(kind, path):
    text = path.read_text()
    document = _LOADERS[kind](text)
    assert dc.dumps(document) == text


@pytest.mark.parametrize("kind,path", INVALID, ids=lambda v: v.stem if hasattr(v, "stem") else v)
def test_an_invalid_fixture_is_refused_for_the_upstream_reason(kind, path):
    with pytest.raises(dc.DispositionContractError) as refused:
        _LOADERS[kind](path.read_text())
    assert REASONS[(kind, path.stem)] in str(refused.value)


def test_every_invalid_fixture_has_a_stated_reason():
    assert {(k, p.stem) for k, p in INVALID} == set(REASONS)
    assert len([1 for k, _ in VALID if k == "request"]) == 11
    assert len([1 for k, _ in VALID if k == "decision"]) == 7


def test_the_copied_fixtures_are_the_pinned_bytes():
    sums = _sums(_FIX)
    on_disk = {p.relative_to(_FIX).as_posix() for p in _FIX.rglob("*") if p.is_file()
               and p.name not in ("SHA256SUMS", "VENDORED.md")}
    assert set(sums) == on_disk
    for name, digest in sums.items():
        assert hashlib.sha256((_FIX / name).read_bytes()).hexdigest() == digest, name


def test_the_vendored_spec_files_are_the_pinned_bytes():
    sums = _sums(_SPEC)
    assert sums == SPEC_SHA256
    on_disk = {p.name for p in _SPEC.iterdir() if p.is_file() and p.suffix == ".yaml"}
    assert on_disk == set(SPEC_SHA256)
    for name, digest in SPEC_SHA256.items():
        # policy.spec_sha256 in a decision is the SHA-256 of these exact bytes
        assert hashlib.sha256((_SPEC / name).read_bytes()).hexdigest() == digest, name


def test_the_fixtures_and_specs_equal_upstream_when_a_tabletop_checkout_is_given():
    upstream = os.environ.get("TABLETOP_AI_REPO")
    if not upstream:
        pytest.skip("TABLETOP_AI_REPO is not set: only the pinned SHA256SUMS are compared (tabletop is not a "
                    "dependency of this repo's tests)")
    checkout = pathlib.Path(upstream)
    root = checkout / "tests" / "fixtures" / "disposition"
    for _, path in list(VALID) + list(INVALID):
        rel = path.relative_to(_FIX)
        assert (root / rel).read_bytes() == path.read_bytes(), str(rel)
    assert (root / "README.md").read_bytes() == (_FIX / "README.md").read_bytes()
    for name in SPEC_SHA256:
        assert (checkout / "config" / "disposition" / name).read_bytes() == (_SPEC / name).read_bytes(), name
    header, body = _split_header()
    source = checkout / "src" / "reachy_ai" / "reasoner" / "contract.py"
    assert source.read_text() == body


@pytest.mark.parametrize("path", [_VENDORED, pathlib.Path(__file__)], ids=["vendored", "this test"])
def test_python_3_8_syntax(path):
    tree = ast.parse(path.read_text(), feature_version=(3, 8))
    unions = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.BinOp) and isinstance(n.op, ast.BitOr)]
    generics = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name)
                and n.value.id in {"list", "dict", "tuple", "set", "frozenset", "type"}]
    assert not unions and not generics
