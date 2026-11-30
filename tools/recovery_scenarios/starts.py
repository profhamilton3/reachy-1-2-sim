"""The scenario starts (design note section 8) and their seeds.  Pure.

A1  REST pulled 9-20 deg out of tolerance: the re-seat.  The starts are the
    PHYSICALLY REACHABLE STUCK starts of the stage A evaluation (the forearm or
    the thumb is held by the table: yaw -9/-15/-20, pitch +15/+20, yaw +15/+20)
    interleaved with the open-side starts (the arm free to move: pitch, roll and
    elbow -9/-15/-20).
A2  REST pulled more than 20 deg: the retreat (no re-seat applies).
A3  A withdrawal refused beside a part: the arm is seeded by `a3.py`.

A seed picks the start by a seeded shuffle of each list (the shuffle's own seed is
`ORDER_SEED`, fixed, so seeds 1..5 always give the same five starts) and adds a
jitter of at most `JITTER_DEG` to the offset, never out of the scenario's range.
"""

import random
from typing import Dict, List, Optional, Tuple

ORDER_SEED = 213
JITTER_DEG = 1.0

#: (joint, offset in degrees from REST), the physically reachable stuck starts.
A1_STUCK: List[Tuple[str, float]] = [
    ("r_arm_yaw", -9.0), ("r_arm_yaw", -15.0), ("r_arm_yaw", -20.0),
    ("r_shoulder_pitch", 15.0), ("r_shoulder_pitch", 20.0),
    ("r_arm_yaw", 15.0), ("r_arm_yaw", 20.0)]
#: ... and the open-side starts.
A1_OPEN: List[Tuple[str, float]] = [
    ("r_shoulder_pitch", -9.0), ("r_shoulder_pitch", -15.0), ("r_shoulder_pitch", -20.0),
    ("r_shoulder_roll", -9.0), ("r_shoulder_roll", -15.0), ("r_shoulder_roll", -20.0),
    ("r_elbow_pitch", -9.0), ("r_elbow_pitch", -15.0), ("r_elbow_pitch", -20.0)]
#: More than 20 deg from REST on one gross joint.
A2_STARTS: List[Tuple[str, float]] = [
    ("r_shoulder_pitch", 25.0), ("r_shoulder_pitch", -30.0), ("r_arm_yaw", -25.0),
    ("r_arm_yaw", 30.0), ("r_shoulder_roll", -30.0), ("r_elbow_pitch", -30.0),
    ("r_shoulder_pitch", 35.0), ("r_arm_yaw", -35.0)]

#: |offset| range of each scenario, deg; the jitter never leaves it.
RANGE = {"A1": (9.0, 20.0), "A2": (20.5, 45.0)}

SCENARIOS = ("A1", "A2", "A3")


def _shuffled(items: List[Tuple[str, float]], salt: int) -> List[Tuple[str, float]]:
    out = list(items)
    random.Random(ORDER_SEED * 1000 + salt).shuffle(out)
    return out


#: The two starts whose direct re-seat refusal margin is evidence for #210 (the
#: forearm's, in micrometres): first in the order and never jittered, so seeds 1 and
#: 3 always give them exactly.
MARGIN_STARTS: List[Tuple[str, float]] = [("r_arm_yaw", -9.0), ("r_arm_yaw", -20.0)]


def a1_order() -> List[Tuple[str, float]]:
    """Stuck and open-side starts, interleaved (stuck first); the two margin
    starts lead the stuck ones, so seeds 1-5 cover yaw -9 and -20."""
    rest = _shuffled([s for s in A1_STUCK if s not in MARGIN_STARTS], 1)
    stuck, open_ = list(MARGIN_STARTS) + rest, _shuffled(A1_OPEN, 2)
    out: List[Tuple[str, float]] = []
    for k in range(max(len(stuck), len(open_))):
        if k < len(stuck):
            out.append(stuck[k])
        if k < len(open_):
            out.append(open_[k])
    return out


def a2_order() -> List[Tuple[str, float]]:
    return _shuffled(A2_STARTS, 3)


def start_for(scenario: str, seed: int, *, all_starts: bool = False
              ) -> Dict[str, object]:
    """The start of run ``seed`` (1-based) of ``scenario``: ``{joint, offset_deg,
    base_offset_deg, jitter_deg, start_id}``.  With ``all_starts`` the seed
    indexes the whole list in order and carries no jitter (every start once)."""
    if scenario not in ("A1", "A2"):
        raise ValueError("%s has no joint-offset starts" % scenario)
    order = a1_order() if scenario == "A1" else a2_order()
    if seed < 1:
        raise ValueError("seeds are 1-based")
    joint, base = order[(seed - 1) % len(order)]
    jitter = 0.0
    if not all_starts and (joint, base) not in MARGIN_STARTS:
        rng = random.Random(seed * 7919 + (1 if scenario == "A1" else 2))
        jitter = round(rng.uniform(-JITTER_DEG, JITTER_DEG), 2)
    lo, hi = RANGE[scenario]
    mag = min(hi, max(lo, abs(base) + (jitter if base > 0 else -jitter)))
    offset = mag if base > 0 else -mag
    return {"scenario": scenario, "seed": seed, "joint": joint,
            "base_offset_deg": base, "jitter_deg": round(offset - base, 2),
            "offset_deg": round(offset, 2),
            "start_id": "%s %+g" % (joint, base)}


def target_pose(rest: Dict[str, float], start: Dict[str, object]) -> Dict[str, float]:
    pose = dict(rest)
    pose[str(start["joint"])] = pose[str(start["joint"])] + float(start["offset_deg"])
    return pose


def parse_seeds(text: str) -> List[int]:
    """``"1-5"`` or ``"1,3,5"`` or ``"4"``."""
    out: List[int] = []
    for part in text.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    if not out or any(s < 1 for s in out):
        raise ValueError("seeds are positive integers: %r" % text)
    return out
