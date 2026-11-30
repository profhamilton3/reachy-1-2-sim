"""The two switches every recovery motion passes through (design note §0, §3, §6).

THE MODE IS FIXED AT `normal` UNTIL #214a.  `RECOVERY_MODE` is a module
constant, not a setting: nothing reads it from the environment, a request or a
panel control, and no function in this package takes a mode argument that could
change it.  The learning mode (the operator override, alternative strategies,
ratings, learned edges) does not exist yet; #214a (PR 3 of §9) supplies the
switch and replaces this constant with it.  Until then the override's flight
code (`flight.fly_override`) is built but unreachable: its entry point refuses
while the mode is `normal`.

SIMULATOR ONLY (N4).  Every motion entry point of this package calls
`recovery_allowed` first and refuses on anything that is not the simulator.
The robot uses none of this until reachy-tabletop-ai#66 opens it explicitly.

Python 3.8 compatible (the container-side panel and motion worker import it).
"""

from __future__ import annotations

import os
from typing import Any, Mapping, Optional, Tuple

#: The recovery mode.  FIXED at "normal" until #214a (design note §3, §6, §9).
RECOVERY_MODE = "normal"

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
