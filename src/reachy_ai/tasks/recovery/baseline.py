"""The settled-at-REST contact force baseline (design note §2.5, owner decision
2026-11-29).

While a REST re-seat is in flight, the two declared REST contacts (the forearm
and the thumb frame on the support) may stand as long as each one's normal force
stays within `RESEAT_CONTACT_FORCE_FACTOR` x its force with the arm settled at
REST in the same scene, where REST is REST AS NORMALLY REACHED (owner decision
2026-11-29): the arm settled after `LOWER_TO_REST` has been flown from PRESENT.
That force is MEASURED offline by `tools/rest_contact_baseline` (native MuJoCo,
FWDCenterLabSivaPool, motors on, `mj_contactForce` normal component summed per
robot body and averaged over the sampling window; the earlier measurement, REST
commanded from the home keyframe, is kept in the file's `history`) and stored in
`rest_contact_baseline.json` beside this module: a versioned data file naming the
scene, the model's sha256, the MuJoCo version, the method, the settle time and the
values.  The cap of a pair is ``factor x mean``; a pair with no contact at REST has
a baseline of 0 N and a cap of 0 N (any force stops the flight: the strict reading,
no floor is invented).

Pure: reads one JSON file.  Python 3.8 compatible.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple

from reachy_ai.tasks import recovery_defaults as D

DEFAULT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "rest_contact_baseline.json")
SCHEMA = 1


@dataclass(frozen=True)
class RestContactBaseline:
    schema: int
    scene: str
    scene_sha256: str
    model: str
    model_sha256: str
    mujoco_version: str
    settle_s: float
    sample_s: float
    method: str
    pairs: Mapping[str, Mapping[str, Any]]
    path: str = ""
    #: How the arm reached REST for this measurement: `lower_to_rest` (LOWER_TO_REST
    #: flown from PRESENT: REST as normally reached) or `commanded`.
    reached_by: str = "commanded"
    #: Earlier measurements, kept for comparison.
    history: Tuple[Mapping[str, Any], ...] = ()

    def mean_n(self, body: str) -> float:
        """The pair's settled-at-REST normal force, newtons.  A body the file
        has no entry for raises KeyError (an unmeasured pair has no cap)."""
        return float(self.pairs[body]["mean_n"])

    def cap_n(self, body: str, factor: Optional[float] = None) -> float:
        """``RESEAT_CONTACT_FORCE_FACTOR`` (read when called) x the baseline."""
        f = D.RESEAT_CONTACT_FORCE_FACTOR if factor is None else float(factor)
        return f * self.mean_n(body)

    def to_dict(self) -> Dict[str, Any]:
        return {"schema": self.schema, "scene": self.scene,
                "scene_sha256": self.scene_sha256, "model": self.model,
                "model_sha256": self.model_sha256,
                "mujoco_version": self.mujoco_version, "settle_s": self.settle_s,
                "sample_s": self.sample_s,
                "pairs": {k: {"mean_n": v["mean_n"], "min_n": v["min_n"],
                              "max_n": v["max_n"]} for k, v in self.pairs.items()}}


def load_baseline(path: Optional[str] = None) -> RestContactBaseline:
    """Load the baseline file (default: the one beside this module).  Raises
    OSError if it is missing and ValueError if it is not a schema-1 baseline
    naming the declared pairs: a flight with no baseline has no force cap and must
    not fly the in-flight allowance."""
    p = path or DEFAULT_PATH
    with open(p) as f:
        raw = json.load(f)
    if int(raw.get("schema", 0)) != SCHEMA:
        raise ValueError("rest contact baseline %s: schema %r, expected %d"
                         % (p, raw.get("schema"), SCHEMA))
    pairs = raw.get("pairs") or {}
    for body in raw.get("declared_pairs") or ():
        if body not in pairs:
            raise ValueError("rest contact baseline %s has no entry for %s" % (p, body))
    if not pairs:
        raise ValueError("rest contact baseline %s has no pairs" % p)
    return RestContactBaseline(
        schema=int(raw["schema"]), scene=str(raw["scene"]),
        scene_sha256=str(raw["scene_sha256"]), model=str(raw["model"]),
        model_sha256=str(raw["model_sha256"]),
        mujoco_version=str(raw["mujoco_version"]), settle_s=float(raw["settle_s"]),
        sample_s=float(raw["sample_s"]), method=str(raw.get("method", "")),
        pairs=pairs, path=p, reached_by=str(raw.get("reached_by", "commanded")),
        history=tuple(raw.get("history") or ()))
