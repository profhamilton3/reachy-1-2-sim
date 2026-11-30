"""Recovery records, context keys and the experience-store writer (design note
§5.1, §5.2, §6).

NORMAL MODE WRITES AN UNRATED RECORD.  Every re-seat or retreat attempt in
`normal` mode is written to the experience store as one `TrialRecord` with
`live_interactive=1`, ``mode: normal`` and NO rating, after the lease and the
motion lock are released, the way `web/panel_episodes.py` writes a panel episode.
The record is the audit trail and the evidence for the demotion check; it is
never counted toward promotion, never used for ranking, and creates no learned
edge.  This is structural, not a flag the caller sets: the builder takes no
rating and no mode (`guard.RECOVERY_MODE` is the mode), and a record whose
``override`` is true is refused while the mode is `normal`.

THE CONTEXT KEY is one canonical string, so "the same situation" means the same
thing in every query::

    <design id or kind>@<cell>|<orientation class>|<geometry scene>
    e.g.  PART210@r2c2|upright|FWDCenterLabSivaPool

The geometry scene is `rig_routes.geometry_scene(scene)`, so a scene that
differs only in colours shares the key (#212).  A recovery adds the trigger code
and the START-POSE CLUSTER: the nearest posture plus the gross-joint errors
rounded to `START_CLUSTER_BIN_DEG` bins.  A key match is necessary and not
sufficient: retrieval also needs every `IDENTITY_FIELDS` field to match.

Python 3.8 compatible.
"""

from __future__ import annotations

import json
import logging
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from reachy_ai.experience.models import (EpisodeConfig, EpisodeResult,
                                         EpisodeStatus, RecoveryTaskSpec)
from reachy_ai.motion import rig_routes as R
from reachy_ai.tasks import recovery_defaults as D
from reachy_ai.tasks.recovery import guard
from reachy_ai.tasks.recovery.reseat import nearest_posture

log = logging.getLogger("reachy_ai.tasks.recovery.records")

#: The study every recovery record belongs to (so these rows are separable from
#: the panel's and from a real study's).
RECOVERY_STUDY_ID = "recovery-live"

STRATEGIES = ("reseat", "reseat:lift_lower", "retreat:joint", "retreat:lift_traverse",
              "retreat:reverse", "override")

NECK_JOINTS = ("neck_roll", "neck_pitch", "neck_yaw")


# -- the context key ---------------------------------------------------------

def _bin(value: float) -> int:
    b = D.START_CLUSTER_BIN_DEG
    return int(math.floor(float(value) / b + 0.5) * b)


def start_cluster(present: Mapping[str, float]) -> str:
    """The start-pose cluster: the nearest posture and the gross-joint errors
    (present - posture, in `GROSS_JOINTS` order) rounded to
    `START_CLUSTER_BIN_DEG` bins, e.g. ``rest:+10/+0/-5/+0``."""
    name, _worst, errs = nearest_posture(dict(present))
    return "%s:%s" % (name, "/".join("%+d" % _bin(errs[n]) for n in R.GROSS_JOINTS))


def context_key(subject: str, cell: str, orientation_class: str, scene: str,
                *, trigger_code: Optional[str] = None,
                present: Optional[Mapping[str, float]] = None) -> str:
    """``<subject>@<cell>|<orientation class>|<geometry scene>``, and for a
    recovery (``trigger_code`` given) ``|<trigger code>|<start-pose cluster>``.

    ``subject`` is a design id or a kind (``arm`` for a recovery that is not
    about a part); ``cell`` and ``orientation_class`` are ``-`` when they do not
    apply.  ``scene`` goes through `rig_routes.geometry_scene`.
    """
    key = "%s@%s|%s|%s" % (subject or "arm", cell or "-", orientation_class or "-",
                           R.geometry_scene(scene))
    if trigger_code is not None:
        if present is None:
            raise ValueError("a recovery context key needs the start pose")
        key += "|%s|%s" % (trigger_code, start_cluster(present))
    return key


# -- the record -------------------------------------------------------------

def start_record(present: Mapping[str, float],
                 neck: Optional[Mapping[str, float]] = None) -> Dict[str, Any]:
    """The start: seven arm joints, the gripper, the three neck joints, the
    nearest posture and its error."""
    name, worst, errs = nearest_posture(dict(present))
    return {
        "arm_joints": {n: round(float(present[n]), 4) for n in R.ARM7},
        "gripper_deg": round(float(present["r_gripper"]), 4),
        "neck": {n: round(float((neck or {}).get(n, 0.0)), 4) for n in NECK_JOINTS}
                if neck is not None else None,
        "posture_of": R.posture_of(dict(present)),
        "nearest_posture": name,
        "nearest_worst_error_deg": round(worst, 4),
        "nearest_gross_errors_deg": {n: round(v, 4) for n, v in errs.items()},
    }


def outcome_of(flight: Mapping[str, Any]) -> Dict[str, Any]:
    """The outcome: the posture reached and each object's displacement, from a
    `FlightResult.to_dict()`."""
    disp = {k: float(v) for k, v in (flight.get("object_displacement_m") or {}).items()}
    return {
        "posture_reached": flight.get("final_posture"),
        "arrived": bool(flight.get("arrived")),
        "stopped": bool(flight.get("stopped")),
        "stop_reason": flight.get("stop_reason"),
        "object_displacement_m": {k: round(v, 6) for k, v in disp.items()},
        "over_drift_tolerance_m": {k: round(v, 6) for k, v in disp.items()
                                   if v > R.OBJECT_DRIFT_TOL},
    }


def build_recovery_spec(*, trigger_code: str, trigger_text: str,
                        present: Mapping[str, float],
                        neck: Optional[Mapping[str, float]] = None,
                        scene_name: str, scene_revision: str,
                        proposal: Mapping[str, Any],
                        look: Optional[Mapping[str, Any]] = None,
                        confirms: Sequence[Mapping[str, Any]] = (),
                        flight: Optional[Mapping[str, Any]] = None,
                        subject: str = "arm", cell: str = "-",
                        orientation_class: str = "-",
                        override: bool = False) -> RecoveryTaskSpec:
    """The `RecoveryTaskSpec` of one attempt.

    ``proposal``: the proposal-set entry that was flown (its ``strategy``,
    ``target``, ``path_summary`` and ``checks``).  There is no rating and no
    mode argument: the record is unrated and carries `guard.RECOVERY_MODE`.
    """
    if override and guard.RECOVERY_MODE != "learning":
        raise guard.RecoveryRefused(
            "an override record cannot be written while the mode is %r"
            % guard.RECOVERY_MODE)
    strategy = str(proposal.get("strategy", ""))
    if strategy not in STRATEGIES:
        raise ValueError("unknown recovery strategy %r" % strategy)
    checks = dict(proposal.get("checks") or {})
    verdict = checks.get("verdict") or {}
    flight = dict(flight or {})
    return RecoveryTaskSpec(
        task_id="recovery:%s" % strategy,
        task_type="recovery",
        scene_revision=scene_revision,
        arm_policy="right",
        success_definition=(
            "posture_of recognises %s after the flight and no object moved by "
            "more than %s m" % (proposal.get("target"), R.OBJECT_DRIFT_TOL)),
        forbidden_contact_policy="fail",
        randomization_profile="none",
        trigger_code=trigger_code, trigger_text=trigger_text,
        start=start_record(present, neck),
        target_posture=str(proposal.get("arrival_posture")
                           or proposal.get("target") or ""),
        strategy=strategy,
        parameters={"path_summary": dict(proposal.get("path_summary") or {}),
                    "parameters": dict(proposal.get("parameters") or {})},
        checks=checks,
        look=dict(look or proposal.get("look_plan") or {}),
        confirms=[dict(c) for c in confirms],
        flight=flight,
        outcome=outcome_of(flight) if flight else {},
        override=bool(override), rating=None, input_source="sim_truth",
        mode=guard.RECOVERY_MODE,
        context_key=context_key(subject, cell, orientation_class, scene_name,
                                trigger_code=trigger_code, present=present),
        retreat_rule_version=int(verdict.get("retreat_rule_version") or 0),
        values_in_force=D.values_in_force())


def write_recovery_record(store, spec: RecoveryTaskSpec, config: EpisodeConfig, *,
                          started_at: float = 0.0, ended_at: float = 0.0,
                          artifacts: Sequence[Tuple[str, str, str]] = (),
                          keep: Optional[int] = None,
                          scene_name: str = "") -> str:
    """Write ONE `TrialRecord` for the attempt and return its trial id.

    Call it after the execution lease and the motion lock are released.
    ``config`` carries the `SimulatorIdentity`; ``artifacts`` are
    ``(name, path, kind)`` files already written (the stereo pairs, each named
    with its sim_step).  ``keep``: prune live-interactive records to this many
    afterwards (the panel's own bound); None leaves pruning to the panel.

    The trial is `live_interactive=1`, tagged ``mode: normal`` in its metadata
    and in the spec, unrated, ``promotion_state`` "unpromoted".  Raises on a
    store error: use `record_recovery` for the never-raises form.
    """
    from reachy_ai.evaluation.base import ViolationKind

    flight = spec.flight or {}
    stopped_reason = flight.get("stop_reason")
    arrived = bool(flight.get("arrived"))
    if arrived:
        status = EpisodeStatus.SUCCEEDED
    elif stopped_reason == "abort":
        status = EpisodeStatus.CANCELLED
    else:
        status = EpisodeStatus.FAILED
    violations: List[str] = []
    if stopped_reason == "contact":
        violations.append(ViolationKind.FORBIDDEN_CONTACT.value)
    if not arrived and status is EpisodeStatus.FAILED:
        violations.append(ViolationKind.TASK_FAILURE.value)
    disp = dict((spec.outcome or {}).get("object_displacement_m") or {})
    over = dict((spec.outcome or {}).get("over_drift_tolerance_m") or {})

    route_json = json.dumps({"kind": "recovery", "strategy": spec.strategy,
                             "target": spec.target_posture,
                             "retreat_rule_version": spec.retreat_rule_version})
    metadata = {
        "live_interactive": True, "source": "recovery",
        "mode": spec.mode, "rating": None, "override": spec.override,
        "input_source": spec.input_source, "context_key": spec.context_key,
        "strategy": spec.strategy, "trigger_code": spec.trigger_code,
        "retreat_rule_version": spec.retreat_rule_version,
        "scene_name": scene_name,
        "values_in_force": dict(spec.values_in_force),
    }
    trial_id = store.create_trial(RECOVERY_STUDY_ID, spec, route_json, config,
                                  live_interactive=True,
                                  optimizer_metadata=metadata)
    store.start_trial(trial_id)
    episode = EpisodeResult(
        episode_id=trial_id, trial_id=trial_id, status=status,
        termination_reason=str(flight.get("detail") or ""),
        success=arrived,
        wall_duration_s=round(max(0.0, ended_at - started_at), 3),
        metrics={"legs_flown": float(flight.get("legs_flown") or 0),
                 "objects_displaced": float(len(over)),
                 "max_object_displacement_m": max(disp.values()) if disp else 0.0,
                 "max_pad_force_n": float(flight.get("max_pad_force_n") or 0.0)},
        hard_violations=violations,
        final_object_states={"drift_m": disp, "over_tolerance_m": over},
        final_joint_positions_deg={k: float(v) for k, v in
                                   (flight.get("final_joints") or {}).items()},
        warnings=[str(flight["detail"])] if flight.get("detail") else [],
    )
    if status is EpisodeStatus.CANCELLED:
        store.cancel_trial(trial_id, episode)
    else:
        store.complete_trial(trial_id, episode)
    for name, path, kind in artifacts:
        store.attach_artifact(trial_id, name, path, kind=kind)
    if keep is not None:
        store.prune_live_interactive(keep)
    return trial_id


def record_recovery(store, spec: RecoveryTaskSpec, config: EpisodeConfig,
                    **kw: Any) -> Optional[str]:
    """`write_recovery_record`, never raising: a store that cannot be written
    costs the operator a record, never a motion (the panel's own policy).
    Returns the trial id or None."""
    try:
        return write_recovery_record(store, spec, config, **kw)
    except Exception:                                      # noqa: BLE001
        log.exception("could not record the recovery attempt (%s)", spec.task_id)
        return None
