"""N3 for #214a: the NORMAL-mode proposal set of every A1/A2 start (and a few
others), planned with the stage A planner and a fixed IK answer, as JSON lines.
Run it in a checkout of main and of the branch and compare the outputs.
usage: PYTHONPATH=<checkout>/src python3 normal_sets.py SCENE OUT.jsonl"""
import json, sys
sys.path.insert(0, ".")
from reachy_ai.motion import rig_routes as R
from reachy_ai.scene.awareness import SceneModel
from reachy_ai.experience.models import SimulatorIdentity
from reachy_ai.tasks.recovery import plan as PL
from tools.recovery_scenarios import starts as S
scene = SceneModel.from_yaml(sys.argv[1])
SIM = SimulatorIdentity(model_sha256="m" * 8, backend_name="native_mujoco")
def ik(xyz, **kw):
    return [R.PRESENT[n] for n in R.ARM7]
starts = [("A1", j, o) for j, o in S.A1_STUCK + S.A1_OPEN] + [("A2", j, o) for j, o in S.A2_STARTS]
with open(sys.argv[2], "w") as out:
    for scen, joint, off in starts:
        for goal in ("rest", "present"):
            present = dict(R.REST); present[joint] += off
            rp = PL.plan_recovery(present, scene=scene, trigger_code="RecoveryNeeded",
                                  solve=ik, backend="mujoco-remote", identity=SIM, env={},
                                  lift_steps_m=[0.05], needed_posture=goal)
            s = dict(rp.proposal_set)
            s.pop("override_reason")          # the one text #214a changes, on purpose
            s.pop("values_in_force")          # #214a adds PROMOTION_K (owner-set)
            out.write(json.dumps({"start": "%s %s %+g" % (scen, joint, off), "goal": goal,
                                  "set": s}, sort_keys=True) + "\n")
            print(scen, joint, off, goal, len(s["proposals"]), flush=True)
