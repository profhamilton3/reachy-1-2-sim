"""#213: the settled-at-REST contact force baseline (design note §2.5, owner
decision 2026-11-29): the data file exists, names the scene and model it was
measured on and matches them, is loaded by the flight, and the tool that makes it
re-measures it.  Python 3.8 compatible.
"""

import hashlib
import json
import os
import sys

import pytest

_HERE = os.path.dirname(__file__)
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
for _p in ("src", "native_mujoco"):
    sys.path.insert(0, os.path.join(_ROOT, _p))
sys.path.insert(0, _ROOT)

from reachy_ai.tasks import recovery_defaults as D  # noqa: E402
from reachy_ai.tasks.recovery import allowance as AL  # noqa: E402
from reachy_ai.tasks.recovery import baseline as BL  # noqa: E402
from reachy_ai.tasks.recovery import check as CK  # noqa: E402
from reachy_ai.tasks.recovery import flight as FL  # noqa: E402

MODEL = os.path.join(_ROOT, "native_mujoco", "model", "reachy_1_2.xml")
SCENE = os.path.join(_ROOT, "scenes", "FWDCenterLabSivaPool.yaml")


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def test_the_file_exists_next_to_the_recovery_modules():
    assert os.path.isfile(BL.DEFAULT_PATH)
    assert os.path.dirname(BL.DEFAULT_PATH) == os.path.dirname(os.path.abspath(CK.__file__))


def test_it_names_the_scene_and_model_it_was_measured_on_and_they_match():
    b = BL.load_baseline()
    assert b.schema == 1 and b.scene == "FWDCenterLabSivaPool.yaml"
    assert b.model == "reachy_1_2.xml"
    assert b.model_sha256 == sha(MODEL), (
        "the model changed since the baseline was measured: re-measure with "
        "`python -m tools.rest_contact_baseline --write` and look at the new forces")
    assert b.scene_sha256 == sha(SCENE), (
        "the scene changed since the baseline was measured: re-measure")
    assert b.mujoco_version and b.settle_s >= 1.0 and b.sample_s > 0
    assert "mj_contactForce" in b.method and "PER ROBOT BODY" in b.method


def test_it_has_the_two_declared_pairs_with_the_forearm_pressing_and_the_thumb_frame_not():
    b = BL.load_baseline()
    assert set(b.pairs) >= {"r_forearm", "r_gripper_thumb"}
    assert set(AL.EXEMPT_BODIES) == {"r_forearm", "r_gripper_thumb"}
    # today's measurement (MuJoCo 3.11.0), REST as normally reached (LOWER_TO_REST
    # flown from PRESENT): the forearm carries the arm's weight on the board; the
    # thumb frame is not in contact with the support at REST
    assert b.reached_by == "lower_to_rest"
    assert b.mean_n("r_forearm") == pytest.approx(5.12, abs=0.1)
    assert b.pairs["r_forearm"]["min_n"] <= b.mean_n("r_forearm") <= b.pairs["r_forearm"]["max_n"]
    assert b.mean_n("r_gripper_thumb") == 0.0
    assert "no contact" in b.pairs["r_gripper_thumb"]["note"]


def test_the_earlier_measurement_is_kept_for_comparison():
    b = BL.load_baseline()
    assert len(b.history) >= 1
    old = b.history[0]
    assert old["reached_by"] == "commanded"
    assert old["pairs"]["r_forearm"]["mean_n"] == pytest.approx(10.929, abs=0.01)
    assert old["pairs"]["r_gripper_thumb"]["mean_n"] == 0.0
    # a history entry keeps the hash of the model it was measured on; the model has
    # changed since (r_tip hidden, #243), so it need not equal the current one
    assert len(old["model_sha256"]) == 64
    assert "LOWER_TO_REST" in b.method and "PRESENT_SHUT" in b.method


def test_the_cap_is_the_factor_times_the_mean_with_no_floor():
    b = BL.load_baseline()
    assert D.RESEAT_CONTACT_FORCE_FACTOR == 1.5
    assert b.cap_n("r_forearm") == pytest.approx(1.5 * b.mean_n("r_forearm"))
    assert b.cap_n("r_gripper_thumb") == 0.0
    assert b.cap_n("r_forearm", factor=2.0) == pytest.approx(2.0 * b.mean_n("r_forearm"))
    with pytest.raises(KeyError):
        b.cap_n("r_upper_arm")                 # an unmeasured pair has no cap


def test_the_factor_is_read_from_the_config_when_called(monkeypatch):
    b = BL.load_baseline()
    monkeypatch.setattr(D, "RESEAT_CONTACT_FORCE_FACTOR", 3.0)
    assert b.cap_n("r_forearm") == pytest.approx(3.0 * b.mean_n("r_forearm"))


def test_a_missing_or_wrong_file_is_refused_not_defaulted(tmp_path):
    with pytest.raises(OSError):
        BL.load_baseline(str(tmp_path / "nope.json"))
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"schema": 2}))
    with pytest.raises(ValueError):
        BL.load_baseline(str(bad))
    partial = json.load(open(BL.DEFAULT_PATH))
    del partial["pairs"]["r_gripper_thumb"]
    p = tmp_path / "partial.json"
    p.write_text(json.dumps(partial))
    with pytest.raises(ValueError):
        BL.load_baseline(str(p))


def test_the_flight_allowance_is_built_from_the_stored_file():
    """`check.reseat_allowance` (and so the flight) loads this file by default."""
    import inspect
    assert "load_baseline()" in inspect.getsource(CK.reseat_allowance)
    assert AL.ReseatAllowance.__dataclass_fields__["baseline"].type in (
        "RestContactBaseline", BL.RestContactBaseline)
    assert FL.AL is AL


def test_the_tool_remeasures_it():
    """Offline, native MuJoCo: the tool's measurement agrees with the stored
    file (the world is deterministic; a shorter settle and sample window keeps it
    quick).  Skips without mujoco, and says why."""
    pytest.importorskip("mujoco", reason="the re-measurement needs MuJoCo")
    pytest.importorskip("yaml")
    from tools.rest_contact_baseline import measure as M
    stored = BL.load_baseline()
    now = M.measure(settle_s=2.0, sample_s=0.2)          # LOWER_TO_REST, as stored
    assert now["reached_by"] == stored.reached_by == "lower_to_rest"
    assert [w["waypoint"] for w in now["route_flown"]["waypoints"]] == [
        "PRESENT_SHUT", "REST_OUT", "REST"]
    assert now["model_sha256"] == stored.model_sha256
    assert now["scene_sha256"] == stored.scene_sha256
    assert now["mujoco_version"] == stored.mujoco_version, (
        "MuJoCo changed since the baseline was measured")
    for body in ("r_forearm", "r_gripper_thumb"):
        assert now["pairs"][body]["mean_n"] == pytest.approx(
            stored.mean_n(body), rel=0.02, abs=1e-6), body
    assert now["pairs"]["r_forearm"]["steps_in_contact"] == now["pairs"]["r_forearm"]["steps"]
    for f in ("MUJOCO_LOG.TXT",):
        for d in (_ROOT, os.path.join(_ROOT, "native_mujoco")):
            try:
                os.remove(os.path.join(d, f))
            except OSError:
                pass
