"""Offline PART221 r2c2 -> r1c1 side flight, recorded at 30 Hz with grip force,
gripper angle and right-pad contacts per state (#236).  The flight itself is
`tools.place_sweep.fly.fly` unchanged; only the state recorder is extended."""
import json, sys
sys.path[:0] = ["src", "native_mujoco", "tests/unit", "."]
import mujoco
import numpy as np
import tools.place_sweep.fly as F

orig_state = F._state

def _state(w, step, t):
    s = orig_state(w, step, t)
    m, d = w.m, w.d
    pads = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b): b for b in ("r_gripper_thumb", "r_gripper_finger")}
    con = []
    for i in range(d.ncon):
        c = d.contact[i]
        b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
        for pb, ob in ((b1, b2), (b2, b1)):
            if pb in pads and ob not in pads:
                f = np.zeros(6); mujoco.mj_contactForce(m, d, i, f)
                con.append([pads[pb], mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, ob),
                            round(1000 * float(c.dist), 3), round(abs(float(f[0])), 3)])
    s["grip_force_n"] = float(w.grip_force())
    s["pad_contacts"] = con
    return s

F._state = _state
r = F.fly(origin="r2c2", dest="r1c1", oid="part221_a", grasp="side", record=True)
out = {"outcome": json.loads(json.dumps(r["outcome"], default=str)), "kept_events": r["kept_events"],
       "states": r["states"]}
json.dump(out, open(sys.argv[1], "w"), default=str)
print("criteria", out["outcome"].get("criteria"), "states", len(out["states"]))
