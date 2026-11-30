"""The crane's commanded-path history, the input of `retreat:reverse` (design
note §2.1, #213 stage B).

`retreat:reverse` walks the interrupted ability's OWN COMMANDED path backward to
its last checked rung, then on to PRESENT.  `candidates.build_candidates` takes
that path as a list of joint vectors; this module is what RECORDS it while the
crane flies.

The crane streams its commands in small steps (thousands of them); a path of
thousands of legs is neither needed nor flyable as legs, so the recorder KEEPS A
POSE only when it is at least `MIN_STEP_DEG` from the last one kept (any arm
joint), always keeps the last commanded pose, and holds at most `MAX_POINTS`
(the OLDEST are dropped first).  A pose marked `checked` is a rung the crane
measured and checked: the history remembers the latest one so the reverse path
stops at it.

Pure, SDK-free, bounded.  Python 3.8 compatible.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

#: A command is kept when some joint moved at least this far from the last kept
#: pose, degrees.  An IMPLEMENTATION CHOICE (about the crane's own rung step).
MIN_STEP_DEG = 0.5
#: The most poses held; the oldest are dropped.
MAX_POINTS = 400


class CommandHistory:
    """Records the commanded arm joints (seven, SDK degrees)."""

    def __init__(self, max_points: int = MAX_POINTS,
                 min_step_deg: float = MIN_STEP_DEG) -> None:
        self._max = int(max_points)
        self._min = float(min_step_deg)
        self._joints: List[List[float]] = []
        self._checked: List[bool] = []
        self._dropped = 0
        self.recorded = 0

    def __len__(self) -> int:
        return len(self._joints)

    def record(self, q: Sequence[float]) -> None:
        """One commanded pose.  Never raises on a short or odd vector."""
        try:
            pose = [float(v) for v in list(q)[:7]]
        except (TypeError, ValueError):
            return
        if len(pose) != 7:
            return
        self.recorded += 1
        if self._joints:
            last = self._joints[-1]
            if max(abs(a - b) for a, b in zip(pose, last)) < self._min:
                # too close to keep as its own pose: the newest command replaces
                # the last kept one only if that one was not a checked rung
                if not self._checked[-1]:
                    self._joints[-1] = pose
                return
        self._joints.append(pose)
        self._checked.append(False)
        while len(self._joints) > self._max:
            self._joints.pop(0)
            self._checked.pop(0)
            self._dropped += 1

    def mark_checked(self) -> None:
        """The pose just recorded is a rung the crane checked."""
        if self._checked:
            self._checked[-1] = True

    def as_input(self, gripper_deg: Optional[float] = None) -> Dict[str, Any]:
        """The history as `build_candidates` wants it: ``joints`` (oldest
        first, the last being the last commanded pose) and ``last_checked_index``
        (the latest checked rung, 0 when none was marked: the whole history)."""
        idx = 0
        for i, flag in enumerate(self._checked):
            if flag:
                idx = i
        out: Dict[str, Any] = {
            "joints": [[round(v, 4) for v in q] for q in self._joints],
            "last_checked_index": idx,
            "dropped": self._dropped, "recorded": self.recorded}
        if gripper_deg is not None:
            out["gripper_deg"] = float(gripper_deg)
        return out
