"""The summary and the run manifest of a scenario set (design note section 8):
stuck runs, recoveries by kind, plans and durations, stops with forces, and the
seeds and hashes (the CLAUDE.md research hygiene).  Pure."""

import hashlib
import json
import platform
import subprocess
import sys
from typing import Any, Dict, List, Optional


def _stats(values: List[Optional[float]]) -> Optional[Dict[str, float]]:
    v = sorted(float(x) for x in values if x is not None)
    if not v:
        return None
    return {"n": len(v), "min": round(v[0], 2), "median": round(v[len(v) // 2], 2),
            "max": round(v[-1], 2), "total": round(sum(v), 2)}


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
        out[scen] = {
            "runs": len(runs), "seeds": [r["seed"] for r in runs],
            "stuck_runs": sum(1 for r in runs if r.get("stuck")),
            "not_reproduced": sum(1 for r in runs if r.get("stuck") is None),
            "recoveries_by_kind": by_kind,
            "final_postures": [r.get("final_posture") for r in runs],
            "plans_per_run": [len(r.get("plans") or []) for r in runs],
            "plan_seconds": _stats([s for r in runs for s in (r.get("plan_seconds") or [])]),
            "flight_seconds": _stats([s for r in runs for s in (r.get("flight_seconds") or [])]),
            "total_recovery_seconds": _stats([r.get("total_recovery_seconds") for r in runs]),
            "stops_with_forces": stops,
            "forearm_refusal_margins_um": [
                {"seed": r["seed"], "start": (r.get("start") or {}).get("start_id"),
                 "margins": [c.get("margin_um") for p in (r.get("plans") or [])
                             for c in ((p.get("reseat_refusal") or {}).get("checks") or [])
                             if "forearm" in str(c.get("pair"))]}
                for r in runs if any((p.get("reseat_refusal") for p in (r.get("plans") or [])))]}
    return out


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
            "input_source": "sim_truth"}
