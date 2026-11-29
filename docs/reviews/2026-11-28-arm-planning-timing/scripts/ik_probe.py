"""Measure Reachy v1 arm IK/FK RPC latency (no motion)."""
import json, sys, time
import numpy as np
from reachy_sdk import ReachySDK
r = ReachySDK(host="localhost", sdk_port=50051); time.sleep(0.8)
arm = r.r_arm
q = [0.0, -20.0, 0.0, -90.0, 0.0, 0.0, 0.0]
T = arm.forward_kinematics(q)
ik, fk = [], []
for i in range(int(sys.argv[1]) if len(sys.argv) > 1 else 20):
    t0 = time.perf_counter(); arm.forward_kinematics(q); fk.append(time.perf_counter() - t0)
    t0 = time.perf_counter(); arm.inverse_kinematics(T, q0=q); ik.append(time.perf_counter() - t0)
print(json.dumps({"utc": time.strftime("%H:%M:%S", time.gmtime()), "n": len(ik),
                  "ik_ms_median": round(1000 * float(np.median(ik)), 1), "ik_ms_max": round(1000 * max(ik), 1),
                  "fk_ms_median": round(1000 * float(np.median(fk)), 1), "fk_ms_max": round(1000 * max(fk), 1)}))
