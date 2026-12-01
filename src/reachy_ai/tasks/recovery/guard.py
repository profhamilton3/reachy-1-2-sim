"""The switches every recovery motion passes through (design note §0, §3, §6).

THE LEARNING MODE (#214a).  Two values, `normal` (the default) and `learning`.
The mode is NOT a module setting: the panel keeps it per session in its server
state (`web/panel_recovery.py`), puts it in each recovery it plans and in each
job it sends, and every function here that depends on it takes it as an
argument.  `effective_mode` is the one place a requested mode becomes the mode in
force: anything that is not the simulator is `normal`, whatever was asked.
`require_learning` is what the override, ratings, learned edges and every other
learning-only path call before they do anything.

SIMULATOR ONLY (N4).  Every motion entry point of this package calls
`recovery_allowed` first and refuses on anything that is not the simulator.
The robot uses none of this until reachy-tabletop-ai#66 opens it explicitly.

Python 3.8 compatible (the container-side panel and motion worker import it).
"""

from __future__ import annotations

import os
from typing import Any, Mapping, Optional, Tuple

#: The two recovery modes (design note §6), and the default.
MODE_NORMAL = "normal"
MODE_LEARNING = "learning"
MODES = (MODE_NORMAL, MODE_LEARNING)
DEFAULT_MODE = MODE_NORMAL

#: The only backend a recovery may move on.
SIM_BACKEND = "mujoco-remote"

#: The simulator identities a recovery may run under: the `backend_name` of a
#: `SimulatorIdentity` the simulator's own recorders write.  `native_mujoco` is
#: the compiled-model default; `sdk_bridge` is what `web/panel_provenance`
#: stamps on the panel's identity (the panel talks to the simulator through the
#: SDK bridge).  Neither names a robot.
SIMULATOR_IDENTITY_BACKENDS = ("native_mujoco", "sdk_bridge", "mujoco-remote")

#: Set to "true" when physical motion is enabled
#: (`experience.identity.assert_research_context`'s own switch).
PHYSICAL_MOTION_ENV = "REACHY_ENABLE_MOTION"


class RecoveryRefused(RuntimeError):
    """A recovery motion was refused before anything moved."""


def recovery_allowed(backend: Optional[str], identity: Any,
                     env: Optional[Mapping[str, str]] = None
                     ) -> Tuple[bool, str]:
    """May a recovery motion run here?  ``(allowed, reason)``.

    Allowed only when ALL of these hold (N4):

      * ``backend`` is `mujoco-remote`;
      * ``identity`` is a `SimulatorIdentity` (or anything with its fields)
        that names a simulator: a real compiled model (`model_sha256` set) and
        a `backend_name` in `SIMULATOR_IDENTITY_BACKENDS`;
      * physical motion is not enabled (`REACHY_ENABLE_MOTION` is not "true").

    ``reason`` is the sentence to show the operator, empty when allowed.
    """
    env = os.environ if env is None else env
    be = str(backend or "").strip().lower()
    if be != SIM_BACKEND:
        return False, ("recovery motion runs only on the simulator backend "
                       "(%s); this backend is %r, so I will not move the arm"
                       % (SIM_BACKEND, backend))
    if identity is None:
        return False, ("recovery motion needs a simulator identity and there "
                       "is none, so I will not move the arm")
    if not str(getattr(identity, "model_sha256", "") or ""):
        return False, ("the simulator identity has no compiled model hash, so "
                       "it does not name a simulator and I will not move the "
                       "arm")
    name = str(getattr(identity, "backend_name", "") or "")
    if name not in SIMULATOR_IDENTITY_BACKENDS:
        return False, ("the identity's backend %r is not a simulator, so I "
                       "will not move the arm" % name)
    if str(env.get(PHYSICAL_MOTION_ENV, "false")).strip().lower() == "true":
        return False, ("physical motion is enabled (%s=true); recovery "
                       "motion is simulator only" % PHYSICAL_MOTION_ENV)
    return True, ""


def require_recovery_allowed(backend: Optional[str], identity: Any,
                             env: Optional[Mapping[str, str]] = None) -> None:
    """`recovery_allowed`, raising `RecoveryRefused` with its reason."""
    ok, why = recovery_allowed(backend, identity, env)
    if not ok:
        raise RecoveryRefused(why)


def effective_mode(requested: Optional[str], backend: Optional[str], identity: Any,
                   env: Optional[Mapping[str, str]] = None) -> Tuple[str, str]:
    """The mode in force for ``requested``: ``(mode, reason)``.

    `normal` unless ``requested`` is exactly `learning` AND `recovery_allowed`
    holds (the simulator backend and identity, physical motion off).  Anything
    else, an unknown value included, is `normal`; ``reason`` then says why a
    request for `learning` was not granted (empty when nothing was refused).
    """
    if requested != MODE_LEARNING:
        return MODE_NORMAL, ""
    ok, why = recovery_allowed(backend, identity, env)
    if not ok:
        return MODE_NORMAL, "learning mode runs only on the simulator: " + why
    return MODE_LEARNING, ""


def require_learning(mode: Optional[str], backend: Optional[str], identity: Any,
                     env: Optional[Mapping[str, str]] = None,
                     what: str = "this") -> None:
    """Raise `RecoveryRefused` unless ``mode`` is `learning` on the simulator.
    ``what`` names the learning-only thing being refused, for the message."""
    if mode != MODE_LEARNING:
        raise RecoveryRefused(
            "%s exists only in learning mode, and the mode is %r; a failed search "
            "ends in today's refusal" % (what, mode))
    require_recovery_allowed(backend, identity, env)
