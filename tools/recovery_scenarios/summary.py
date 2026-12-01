"""The summary and the run manifest of a scenario set (design note section 8):
stuck runs, recoveries by kind, plans and durations, stops with forces, the look
coverage of the flown proposals (inside and outside the workspace, the shadow
fraction of the inside points), the direct re-seat's forearm refusal margin at the
two margin starts, and the seeds and hashes (the CLAUDE.md research hygiene).  Pure.

STUCK is the run record's own (`runner.Runner.finish`): a run is recovered only
when a flown proposal arrived AND the simulator reads REST or PRESENT at the end.
"""

import hashlib
import json
import re
import platform
import subprocess
import sys
from typing import Any, Dict, List, Optional


#: The two starts whose direct re-seat forearm refusal margin is evidence for #210.
MARGIN_START_IDS = ("r_arm_yaw -9", "r_arm_yaw -20")


def _stats(values: List[Optional[float]], digits: int = 2) -> Optional[Dict[str, float]]:
    v = sorted(float(x) for x in values if x is not None)
    if not v:
        return None
    return {"n": len(v), "min": round(v[0], digits), "median": round(v[len(v) // 2], digits),
            "max": round(v[-1], digits), "total": round(sum(v), digits)}


def _forearm_margins(run: Dict[str, Any]) -> List[Optional[float]]:
    return [c.get("margin_um") for p in (run.get("plans") or [])
            for c in ((p.get("reseat_refusal") or {}).get("checks") or [])
            if "forearm" in str(c.get("pair"))]


def _rollout_summary(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """#248: per scenario, the candidates the plans' rollouts refused (by rule),
    the proposals offered with a predicted flight stop, the before-flight rollouts
    (and the flights they refused before anything moved), and the times: each
    plan's whole rollout and each candidate's."""
    by_rule: Dict[str, int] = {}
    refused = 0
    offered = 0
    predicted_stop_offered = 0
    plan_walls: List[Optional[float]] = []
    cand_walls: List[Optional[float]] = []
    for r in runs:
        for p in r.get("plans") or []:
            ro = p.get("rollout") or {}
            run = ro.get("run") or {}
            plan_walls.append(run.get("wall_s"))
            cand_walls.extend(run.get("candidate_wall_s") or [])
            for x in ro.get("refused_by_rollout") or []:
                refused += 1
                for rule in set(x.get("rules") or []):
                    by_rule[rule] = by_rule.get(rule, 0) + 1
            for v in (ro.get("proposals") or {}).values():
                offered += 1
                if v and v.get("predicted_flight_stop"):
                    predicted_stop_offered += 1
    before = [a.get("rollout_before_flight") for r in runs for a in (r.get("attempts") or [])
              if a.get("rollout_before_flight")]
    return {"candidates_refused": refused, "refused_by_rule": by_rule,
            "proposals_offered": offered,
            "proposals_offered_with_a_predicted_flight_stop": predicted_stop_offered,
            "before_flight_rollouts": len(before),
            "before_flight_refusals": sum(1 for b in before if b.get("refused")),
            "plan_rollout_wall_s": _stats(plan_walls, 3),
            "candidate_rollout_wall_s": _stats(cand_walls, 3),
            "before_flight_wall_s": _stats([b.get("wall_s") for b in before], 3)}


def summarise(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for scen in sorted({r["scenario"] for r in records}):
        runs = [r for r in records if r["scenario"] == scen]
        by_kind: Dict[str, int] = {}
        stops: List[Dict[str, Any]] = []
        for r in runs:
            if r.get("recovered_by"):
                by_kind[r["recovered_by"]] = by_kind.get(r["recovered_by"], 0) + 1
            for a in r.get("attempts") or []:
                for s in a.get("stops") or []:
                    if s.get("stop_reason") or s.get("allowed") is False:
                        stops.append(dict(s, seed=r["seed"], proposal=a.get("proposal_id")))
        flown = [a for r in runs for a in (r.get("attempts") or [])]
        wsp = [a.get("workspace") or {} for a in flown]
        stuck_detail = [
            {"seed": r["seed"], "start": (r.get("start") or {}).get("start_id"),
             "final_posture": r.get("final_posture"), "note": r.get("note") or r.get("stuck_note"),
             "last_flight": r.get("last_flight")}
            for r in runs if r.get("stuck")]
        out[scen] = {
            "runs": len(runs), "seeds": [r["seed"] for r in runs],
            "stuck_runs": sum(1 for r in runs if r.get("stuck")),
            "stuck_detail": stuck_detail,
            "recovered_runs": sum(1 for r in runs if r.get("recovered")),
            "proposals_flown": len(flown),
            "look_coverage": {
                "inside_points": _stats([w.get("inside") for w in wsp], 0),
                "outside_points": _stats([w.get("outside") for w in wsp], 0),
                "shadow_fraction_of_inside": _stats([w.get("shadow_fraction") for w in wsp], 5)},
            "not_reproduced": sum(1 for r in runs if r.get("stuck") is None),
            # A3: a setup that was not verified plans nothing (#213 follow-up)
            "setup_not_verified": [
                {"seed": r["seed"], "failed": (r.get("setup_verification") or {}).get("failed"),
                 "aborted": (r.get("setup_verification") or {}).get("aborted")}
                for r in runs if r.get("setup_failed")],
            "retreat_start_exemptions": [
                {"seed": r["seed"], "proposal": a.get("proposal_id"),
                 "used": (a.get("retreat_start_exemption") or {}).get("used")}
                for r in runs for a in (r.get("attempts") or [])
                if (a.get("retreat_start_exemption") or {}).get("used")],
            "recoveries_by_kind": by_kind,
            "overrides_flown": sum(1 for a in flown if a.get("override")),
            "overrides": [{"seed": r["seed"], "candidate": a.get("proposal_id"),
                           "arrived": a.get("arrived"), "state": a.get("state"),
                           "consequences": a.get("consequences")}
                          for r in runs for a in (r.get("attempts") or [])
                          if a.get("override")],
            "ratings": [{"seed": r["seed"], "rating": (x or {}).get("rating")}
                        for r in runs for x in (r.get("ratings") or [])],
            # #248: how each recovered run got out, and what the rollout did
            "recovered_by_proposal": sum(1 for r in runs if r.get("recovered")
                                         and r.get("recovered_by") != "override"),
            "recovered_by_override": sum(1 for r in runs if r.get("recovered_by") == "override"),
            "rollout": _rollout_summary(runs),
            "modes": sorted({str(r.get("mode")) for r in runs}),
            "final_postures": [r.get("final_posture") for r in runs],
            "plans_per_run": [len(r.get("plans") or []) for r in runs],
            "plan_seconds": _stats([s for r in runs for s in (r.get("plan_seconds") or [])]),
            "flight_seconds": _stats([s for r in runs for s in (r.get("flight_seconds") or [])]),
            "total_recovery_seconds": _stats([r.get("total_recovery_seconds") for r in runs]),
            "stops_with_forces": stops,
            "forearm_refusal_margins_um": [
                {"seed": r["seed"], "start": (r.get("start") or {}).get("start_id"),
                 "margins": _forearm_margins(r)}
                for r in runs if any((p.get("reseat_refusal") for p in (r.get("plans") or [])))],
            "direct_reseat_forearm_margin_um_by_start": {
                sid: [m for r in runs if (r.get("start") or {}).get("start_id") == sid
                      for m in _forearm_margins(r)]
                for sid in MARGIN_START_IDS if any(
                    (r.get("start") or {}).get("start_id") == sid for r in runs)}}
    return out


#: A host home path: macOS ``/Users/<name>``, Linux ``/home/<name>``, Windows
#: ``C:\\Users\\<name>``.  Review artifacts are published; they carry ``<repo>``
#: and ``<home>`` instead (CLAUDE.md: no user paths in committed files).
HOME_PATH_RE = re.compile(r"(/Users/[A-Za-z0-9_.-]+|/home/[A-Za-z0-9_.-]+|"
                          r"[A-Za-z]:\\{1,2}Users\\{1,2}[A-Za-z0-9_.-]+)")


def scrub_paths(obj: Any, repo: str = "") -> Any:
    """``obj`` (a JSON-like value or a string) with the repository path replaced by
    ``<repo>`` and any other host home path by ``<home>``.  Applied to every
    artifact the scenario tool writes."""
    if isinstance(obj, str):
        out = obj.replace(repo.rstrip("/"), "<repo>") if repo else obj
        return HOME_PATH_RE.sub("<home>", out)
    if isinstance(obj, dict):
        return {scrub_paths(k, repo): scrub_paths(v, repo) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [scrub_paths(v, repo) for v in obj]
    return obj


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(*args: str, cwd: str) -> str:
    try:
        return subprocess.run(["git"] + list(args), cwd=cwd, capture_output=True,
                              text=True, timeout=20).stdout.strip()
    except Exception:                                   # noqa: BLE001
        return ""


def manifest(repo: str, scene_path: str, argv: List[str], settings: Dict[str, Any]
             ) -> Dict[str, Any]:
    return {"argv": list(argv), "settings": settings,
            "git_head": _git("rev-parse", "HEAD", cwd=repo),
            "git_dirty": bool(_git("status", "--short", cwd=repo)),
            "scene": scene_path.rsplit("/", 1)[-1], "scene_sha256": sha256_file(scene_path),
            "model_sha256": sha256_file(repo + "/native_mujoco/model/reachy_1_2.xml"),
            "python": sys.version.split()[0], "platform": platform.platform(),
            "load_average": _load(),
            "timing_note": ("plan and flight durations are those measured in this "
                            "run; the load average is the host's at the start"),
            "input_source": "sim_truth"}


def _load() -> Optional[List[float]]:
    try:
        import os
        return [round(v, 2) for v in os.getloadavg()]
    except (AttributeError, OSError):
        return None
