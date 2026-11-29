"""Pose the offline world from a live truth snapshot and list the right pads' contacts (#236)."""
import json, math, sys
sys.path[:0] = ["src", "native_mujoco", "tests/unit", "."]
import mujoco
import numpy as np
from tools.withdrawal_replay.rebuild import World

truth = json.load(open(sys.argv[1]))
settle = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
w = World()
w.core.reset()
state = {"joints": [{"name": n, "position_rad": v, "compliant": False} for n, v in truth["joints"].items()],
         "objects": [{"object_id": k, **v} for k, v in truth["objects"].items()]}
w.pose(state, velocities=False)
m, d = w.m, w.d
pads = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b): b for b in ("r_gripper_thumb", "r_gripper_finger")}

def contacts():
    out = []
    for i in range(d.ncon):
        c = d.contact[i]
        b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
        for pb, other_g, other_b, pad_g in ((b1, c.geom2, b2, c.geom1), (b2, c.geom1, b1, c.geom2)):
            if pb in pads and other_b not in pads:
                f = np.zeros(6); mujoco.mj_contactForce(m, d, i, f)
                out.append({"pad": pads[pb], "pad_geom": mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, pad_g),
                            "other_geom": mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, other_g),
                            "other_body": mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, other_b),
                            "dist_mm": round(1000 * float(c.dist), 3), "normal_n": round(abs(float(f[0])), 4),
                            "pos": [round(float(v), 4) for v in c.pos]})
    return out

print("t=0 grip_force", round(w.grip_force(), 4)); [print(" ", c) for c in contacts()]
for k in range(int(settle / 0.5)):
    w.run(0.5)
    print(f"t={0.5*(k+1):.1f} grip_force", round(w.grip_force(), 4), "gripper_deg", round(w.gripper(), 2))
    [print(" ", c) for c in contacts()]

if len(sys.argv) > 3:
    q = json.loads(sys.argv[3])
    from reachy_ai.motion.kinematics import R_ARM_JOINTS
    w.pose(state, velocities=False)
    w.command_arm(q); w.target("r_gripper", math.degrees(truth["joints"]["r_gripper"]))
    print("--- holding commanded", q)
    for k in range(int(settle / 0.5)):
        w.run(0.5)
        print(f"t={0.5*(k+1):.1f} grip_force", round(w.grip_force(), 4), "arm", [round(v, 2) for v in w.arm()])
        [print(" ", c) for c in contacts()]
