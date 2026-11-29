"""One durable record per ability the panel flies (issue #88).

WHAT THIS IS
------------
The panel measured everything an episode record needs and then dropped it.
`SimulatorExecutor._verify_posture()` reads the final posture, the waypoints
actually flown, and how far every object on the board moved; the coordinator
renders that onto the task, and the task is discarded when `MAX_TASKS` rolls
over.  Meanwhile `reachy_ai.experience` is a durable store shaped exactly for
it that no panel module had ever imported.  This is the adapter between them.

WHAT A RECORD IS AND IS NOT
---------------------------
A record of a wave is MEMORY.  It is not improvement, and writing one does not
mean Reachy waves better next time.  Improvement needs an explicit evaluation
and search process over these records — #91 for the evaluators, #90 for the
retrieval, and #89 for the compatibility rules that must exist before anything
retrieved is allowed to move the arm.  Reports written from this store have to
keep that distinction visible.

WHY THEY ARE MARKED LIVE-INTERACTIVE
------------------------------------
These are not offline deterministic trials.  There is no fixed seed, no
controlled reset, a person in the loop, and a scene that may have been edited
between one episode and the next.  `live_interactive=1` says so in the store,
and `query_compatible_trials()` excludes them by default, so an episode
observed here cannot quietly join a search population.

BOUNDS THIS ACCEPTS
-------------------
- It never raises.  A store that cannot be opened or written costs the
  operator a record, never a motion.
- It runs after the execution lease and the motion lock are both released, so
  a slow disk cannot hold the arm.
- It prunes itself.  A container that runs for months writes one record per
  confirmed movement, and unbounded is not a policy.
- It records no host, no port, no credential, and no path outside the repo.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import panel_provenance as _P

log = logging.getLogger("panel.episodes")

#: Where the episodes go, in the search CLI's own convention (`runs/`).
#:
#: RESOLVED AGAINST THE REPO, NOT THE PROCESS CWD.  supervisord starts the
#: panel with CWD "/", and a relative default there writes `/runs/...` — the
#: container's ephemeral layer, outside every mounted volume and outside the
#: `.gitignore` rule that is supposed to cover it.  Set
#: REACHY_PANEL_EPISODE_DB to put it on a volume.
DEFAULT_DB = ""

#: How many live-interactive episodes to keep.  Roughly a month of steady
#: demonstration use; old ones are dropped newest-first-kept.
DEFAULT_KEEP = 2000

#: The study every panel episode belongs to.  A name, not a search run: it
#: exists so these rows are trivially separable from a real study's.
STUDY_ID = "panel-live"

#: Where the live episode log lives.  Named so it can be compared with
#: `panel_recipes.DEFAULT_DB`, which must NOT be this file: every row here is
#: live-interactive, and retrieval excludes those by construction.
DEFAULT_DB = "panel_episodes.db"

#: Objects that moved less than this are the physics engine's own jitter, not
#: something the arm did.  The same number the executor judges drift by —
#: `panel_executor._verify_posture` — because two thresholds for one question
#: is how a record comes to disagree with what the operator was told.
#:
#: THE AUTHORITY IS `rig_routes.OBJECT_DRIFT_TOL`, and #91's evaluators read it
#: from there.  It is mirrored here rather than imported because this module is
#: imported by the executor at start-up and must not be able to fail there —
#: `test_panel_episodes.py` pins the two equal so the mirror cannot drift.
DRIFT_TOLERANCE_M = 0.02


#: One copy of each of these, in `panel_provenance`.  The recorder and the
#: recipe library must resolve the same model file and read the same board or
#: nothing either of them writes will ever match what the other asks for.
_robot_model = _P.robot_model
_repo_root = _P.repo_root
_ensure_paths = _P.ensure_paths
_relative = _P.relative


class EpisodeRecorder:
    """Writes one trial per executed ability.  Constructed once, reused."""

    def __init__(self, scene_file: str = "", *, db_path: str = "",
                 keep: int = DEFAULT_KEEP) -> None:
        self._scene_file = scene_file
        self._db_path = db_path or str(_repo_root() / "runs" / DEFAULT_DB)
        self._keep = keep
        #: Built from git and a file hash, so it is rebuilt only when the
        #: scene file changes rather than once per movement.
        self._identity = _P.IdentityCache(scene_file, label_paths=True)

    # -- the one public call ------------------------------------------------

    def record(self, proposal, result, *, phases: Sequence[Tuple[str, float]] = (),
               started_at: float = 0.0, ended_at: float = 0.0,
               scene_name: str = "", scene_revision: str = "",
               obstacles: Optional[Sequence[str]] = None) -> Optional[str]:
        """Record one episode.  Returns the trial id, or None if nothing was
        written — which is a log line and never an exception.

        Called with the locks released.  Everything it needs was captured
        while they were held.
        """
        try:
            return self._record(proposal, result, phases, started_at,
                                ended_at, scene_name, scene_revision,
                                obstacles)
        except Exception:
            # Deliberately broad.  The alternative to swallowing this is a
            # failed motion report for a movement that actually succeeded.
            log.exception("could not record the episode for plan %s",
                          getattr(proposal, "plan_id", "?"))
            return None

    # -- everything below may raise; `record` is the wall -------------------

    def _record(self, proposal, result, phases, started_at, ended_at,
                scene_name, scene_revision, obstacles=None) -> str:
        _ensure_paths()
        from reachy_ai.evaluation.base import ViolationKind
        from reachy_ai.experience.models import (EpisodeConfig, EpisodeResult,
                                                 EpisodeStatus, TaskSpec)
        from reachy_ai.experience.store import ExperienceStore

        # The executor's three words for an outcome, in the store's terms.
        # A status this does not know is FAILED rather than dropped: an
        # episode nobody can classify is still an episode that happened.
        _STATUS = {"completed": EpisodeStatus.SUCCEEDED,
                   "failed": EpisodeStatus.FAILED,
                   "cancelled": EpisodeStatus.CANCELLED}

        evidence = dict(getattr(result, "evidence", None) or {})
        status = getattr(result, "status", "failed")
        detail = getattr(result, "detail", "")
        drift = {k: float(v) for k, v in (evidence.get("object_drift") or {}).items()}
        # HOW FAR EVERYTHING MOVED, measured (#172).  `object_drift` is only
        # what moved past the tolerance, with the lift's own target excused,
        # so a record built from it said 0.0 for a cube put back 4 mm away.
        # Older evidence has no displacement; it falls back to the drift.
        moved = evidence.get("object_displacement_m")
        displacement = ({k: float(v) for k, v in moved.items()}
                        if isinstance(moved, dict) else dict(drift))
        flown = [str(w) for w in (evidence.get("waypoints_flown") or [])]
        identity = self._identity_for(scene_revision)

        spec = TaskSpec(
            task_id=f"panel:{proposal.task_type}",
            task_type=proposal.task_type,
            # The REVISION, which moves when the board is edited — not the
            # scene's name, which does not.  Two episodes either side of a
            # placement must not read as the same world.
            scene_revision=scene_revision,
            arm_policy=getattr(proposal, "arm", "") or "right",
            # The rule the executor actually applied, in the words it applied
            # it in.  A success definition invented here would describe a
            # judgement nobody made.
            success_definition=(
                f"reached {proposal.end_posture or 'the route endpoint'} and "
                f"moved no object by more than {DRIFT_TOLERANCE_M} m"
            ),
            forbidden_contact_policy="fail",
            randomization_profile="none",
        )

        config = EpisodeConfig(
            simulator_identity=identity,
            # Zero because there was no seed, not because the seed was zero.
            # `live_interactive` is what tells a reader to disregard it.
            seed=0,
            render_mode="off",
            record_trace=False,
            contact_sampling="none",
            state_sampling="none",
        )

        violations: List[str] = []
        if drift:
            violations.append(ViolationKind.FORBIDDEN_CONTACT.value)
        if status == "failed":
            violations.append(ViolationKind.TASK_FAILURE.value)

        with ExperienceStore.open(self._db_path) as store:
            trial_id = store.create_trial(
                STUDY_ID, spec, self._route_json(proposal), config,
                live_interactive=True,
                optimizer_metadata=self._metadata(proposal, phases, evidence,
                                                  scene_name, obstacles,
                                                  identity),
            )
            store.start_trial(trial_id)

            episode = EpisodeResult(
                episode_id=trial_id,
                trial_id=trial_id,
                status=_STATUS.get(status, EpisodeStatus.FAILED),
                termination_reason=detail,
                success=(status == "completed"),
                # The simulator's steps either side of the job (#172); 0 when
                # the board view had none, as it was for every record before.
                start_sim_step=_step(evidence.get("sim_step_start")),
                end_sim_step=_step(evidence.get("sim_step_end")),
                wall_duration_s=round(max(0.0, ended_at - started_at), 3),
                metrics={
                    "waypoints_flown": float(len(flown)),
                    "objects_disturbed": float(len(drift)),
                    "max_object_drift_m": (max(displacement.values())
                                           if displacement else 0.0),
                },
                hard_violations=violations,
                # `drift_m` is every object's measured displacement; the ones
                # past the tolerance are `over_tolerance_m` (and the violation).
                final_object_states={"drift_m": displacement,
                                     "over_tolerance_m": drift},
                # What the operator was shown, kept verbatim.  A record that
                # cannot reproduce the sentence the human read is a record of
                # a different event.
                warnings=[detail] if detail else [],
            )
            if status == "cancelled":
                store.cancel_trial(trial_id, episode)
            else:
                store.complete_trial(trial_id, episode)

            # The stereo pairs of the per-phase confirmations (#215), as
            # artifacts of this trial.  They are files already written beside
            # the other run artifacts; the store records path, size and sha256.
            self._attach_confirmation_images(store, trial_id, evidence)

            dropped = store.prune_live_interactive(self._keep)
        if dropped:
            log.info("pruned %d old panel episodes", dropped)
        return trial_id

    @staticmethod
    def _attach_confirmation_images(store, trial_id, evidence) -> None:
        confirmations = evidence.get("phase_confirmations") or {}
        for n, rec in enumerate(confirmations.get("phases") or []):
            for eye, image in sorted((rec.get("images") or {}).items()):
                if not image or not image.get("path"):
                    continue
                try:
                    store.attach_artifact(
                        trial_id, "head_follow_%02d_%s_%s" % (
                            n, str(rec.get("phase")).replace(" ", "-"), eye),
                        image["path"], kind="image/jpeg")
                except Exception:                     # noqa: BLE001 - never fail the record
                    log.exception("could not attach %s", image.get("path"))

    def _route_json(self, proposal) -> str:
        """What flew, in place of a recipe.

        NOT a TrajectoryRecipe.  The abilities are measured routes from the
        notebook, not parameterised recipes — those arrive with #91 — and
        writing an empty recipe here would claim a search artefact exists.
        `kind` is present so a reader that expects a recipe can tell.
        """
        return json.dumps({
            "kind": "ability_route",
            "route": getattr(proposal, "route", ""),
            "route_version": getattr(proposal, "route_version", 0),
            "arm": getattr(proposal, "arm", ""),
            "expected_start_posture": getattr(proposal, "expected_start_posture", ""),
            "end_posture": getattr(proposal, "end_posture", ""),
        })

    def _metadata(self, proposal, phases, evidence, scene_name,
                  obstacles, identity=None) -> Dict[str, Any]:
        return {
            **_run_fields(proposal, evidence, identity),
            "live_interactive": True,
            "source": "panel",
            "scene_name": scene_name or getattr(proposal, "scene_name", ""),
            # WHICH OBJECTS WERE ON THE BOARD, or null for "nobody looked".
            # The reuse gate (#89) rejects a candidate that never recorded
            # one, because a route certified over an unknown board is
            # certified over nothing — and an empty list written where nothing
            # was observed would claim an empty board instead.
            "obstacles": None if obstacles is None else sorted(obstacles),
            "plan_id": getattr(proposal, "plan_id", ""),
            "plan_version": getattr(proposal, "plan_version", 0),
            "requested_cell": getattr(proposal, "cell", None),
            "requested_object": getattr(proposal, "object_id", None),
            "expected_start_posture": getattr(proposal, "expected_start_posture", ""),
            "start_posture": evidence.get("start_posture", ""),
            "final_posture": evidence.get("final_posture", ""),
            "end_posture": getattr(proposal, "end_posture", ""),
            "waypoints_flown": [str(w) for w in (evidence.get("waypoints_flown") or [])],
            "phases": [{"name": str(n), "at_s": round(float(t), 3)}
                       for n, t in phases],
            # WHERE THE MOTION'S PARAMETERS CAME FROM, when they came from
            # anywhere but the registry (#90).  All four are empty for every
            # episode flown from an ability's own measured route, which is
            # every episode today; recorded all the same, because the first
            # one that is not empty is the one somebody will need to trace.
            "recipe_trial_id": getattr(proposal, "recipe_trial_id", ""),
            "recipe_id": getattr(proposal, "recipe_id", ""),
            "recipe_version": getattr(proposal, "recipe_version", 0),
            "recipe_policy_version": getattr(proposal, "recipe_policy_version", 0),
            # HEAD FOLLOW (#215): the switch's state and the values in force,
            # on every record (an episode flown with it off says so), and the
            # per-phase confirmations with their graded captures (sim truth,
            # labelled `input_source: sim_truth`).
            "head_follow": evidence.get("head_follow"),
            "phase_confirmations": evidence.get("phase_confirmations"),
            "recovery_needed": bool(evidence.get("recovery_needed", False)),
            "scene_changed": bool(evidence.get("scene_changed", False)),
        }

    def _identity_for(self, scene_revision: str):
        """The identity for this episode, cached on the scene file.

        HASHED WHERE THE FILE IS, RECORDED WHERE IT LIVES IN THE REPO.  Those
        are two different paths and conflating them cost the hash: passing the
        repo-relative path straight to `build_simulator_identity` makes it open
        that path relative to the PROCESS CWD, which under supervisord is "/".
        The read fails, `_sha256_path` returns "", and every record carries a
        scene_source_path with no scene_sha256 — the degenerate identity
        `assert_research_context` exists to refuse.
        """
        return self._identity.for_scene(scene_revision)


def _step(value) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


#: How each route's motion was chosen, for the record's `seed` (#172).  None
#: of them draws a random number, and the record says that rather than
#: leaving the field blank.
PLANNER_SEED = {
    "CRANE_LIFT": "deterministic: the crane planner's fixed IK start set "
                  "(crane_pick_live.GRASP_STARTS) and the side-on planner's "
                  "(side_grasp_live.TAUGHT_SEEDS, then GRASP_STARTS), approach "
                  "directions in a fixed order (#180); no random seed",
    "CRANE_PLACE": "deterministic: the crane planner's fixed IK start set "
                   "(crane_pick_live.GRASP_STARTS) at the place attitude "
                   "(crane_place_live.PLACE_GRASP) and the side-on planner's "
                   "(side_grasp_live.TAUGHT_SEEDS, then GRASP_STARTS), "
                   "approach directions and headings tried in a fixed order "
                   "(#180); no random seed",
}
MEASURED_SEED = "none: a measured route; nothing is sampled"


def _run_fields(proposal, evidence, identity) -> Dict[str, Any]:
    """The run-record fields #172 asks every panel episode to carry.

    `seed.reset` is None: a live-interactive episode starts from whatever
    the board was, with no seeded reset.  The hashes repeat the identity's
    so a reader of the metadata alone has them; `code` adds the source hash
    because `repository_git_sha` is "" inside the container.
    """
    route = getattr(proposal, "route", "") or ""
    out: Dict[str, Any] = {
        "route_version": getattr(proposal, "route_version", 0),
        "command_poll_fixed": evidence.get("command_poll_fixed"),
        "seed": {"reset": None,
                 "planner": PLANNER_SEED.get(route, MEASURED_SEED)},
        "scene_sha256": getattr(identity, "scene_sha256", "") if identity else "",
        "model_sha256": getattr(identity, "model_sha256", "") if identity else "",
        "code": {"git_sha": (getattr(identity, "repository_git_sha", "")
                             if identity else "") or None,
                 "working_tree_dirty": (bool(getattr(identity,
                                                     "working_tree_dirty", False))
                                        if identity else None),
                 "source_sha256": _P.code_sha256() or None},
        "sim_step_start": evidence.get("sim_step_start"),
        "sim_step_end": evidence.get("sim_step_end"),
    }
    if "contact_model" in evidence:
        out["contact_model"] = evidence.get("contact_model")
    crane = evidence.get("crane") or {}
    plan = crane.get("plan")
    if plan:
        # A planned route's integrity (#172, D7): preflight passed, hash.
        out["plan"] = plan
    replaced = crane.get("replaced") or {}
    if "release_drag_mm" in replaced:
        # Reported against a 5 mm target, never judged (#173).
        out["release_drag_mm"] = replaced.get("release_drag_mm")
        out["release_opening_deg"] = replaced.get("opening_deg")
    place = crane.get("place") or {}
    if place:
        # The placement (#174): where it was meant to go, how far from the
        # cell's centre it ended, its tilt, and whether it was aborted.
        out["placement"] = {"target_cell": place.get("target_cell"),
                            "at_destination": place.get("at_destination"),
                            "error_from_target_mm": place.get("error_from_target_mm"),
                            "tilt_deg": place.get("tilt_deg"),
                            "aborted": place.get("aborted"),
                            "release_retreat_mm": replaced.get("release_retreat_mm")}
    withdrawal = crane.get("withdrawal") or {}
    if withdrawal:
        out["withdrawal"] = {"completed": bool(withdrawal.get("clean")),
                             "way_out": withdrawal.get("way_out"),
                             "opened_wider": withdrawal.get("opened_wider")}
    return out


def build_recorder(scene_file: str = "") -> Optional[EpisodeRecorder]:
    """The recorder for this deployment, or None if it is switched off.

    On by default, unlike live execution: recording observes, it does not act,
    and the reason to have it is that the episodes it would have caught are
    the ones nobody can get back.  `REACHY_PANEL_EPISODES=0` turns it off;
    `REACHY_PANEL_EPISODE_DB` moves the file.
    """
    if os.environ.get("REACHY_PANEL_EPISODES", "1").lower() in ("0", "false", "no", "off"):
        return None
    keep = DEFAULT_KEEP
    raw = os.environ.get("REACHY_PANEL_EPISODE_KEEP", "")
    if raw.strip().isdigit():
        keep = int(raw.strip())
    return EpisodeRecorder(scene_file,
                           db_path=os.environ.get("REACHY_PANEL_EPISODE_DB", ""),
                           keep=keep)
