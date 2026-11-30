"""RUNS INSIDE THE CONTAINER (copied to it by `client.DockerSeeder`): put the right
arm at a start by ramping its joints through the given waypoints with the Reachy v1
SDK, as any SDK client would, and print the measured joints as the last line.

usage: python3 container_seed.py '<json>'
  {"waypoints": [{"pose": {"r_shoulder_pitch": 10.5, ...}, "seconds": 3.0}, ...],
   "port": 50051, "hold_s": 1.0}

Moves the SIMULATED arm only (the SDK points at the simulator's gRPC on localhost).
Nothing here plans or checks: the caller chooses the waypoints.  Python 3.8.
"""

import json
import sys
import time

HZ = 20.0
ARM = ("r_shoulder_pitch", "r_shoulder_roll", "r_arm_yaw", "r_elbow_pitch",
       "r_forearm_yaw", "r_wrist_pitch", "r_wrist_roll", "r_gripper")


def main() -> int:
    spec = json.loads(sys.argv[1])
    port = int(spec.get("port", 50051))
    sys.path.insert(0, "/opt/src")
    from reachy_sdk import ReachySDK
    try:
        from reachy_ai.sdk_compat import fix_command_poll
        fix_command_poll()
    except Exception:                                  # noqa: BLE001 - optional
        pass
    robot = ReachySDK(host="localhost", sdk_port=port, camera_port=port)
    time.sleep(1.0)
    try:
        robot.turn_on("r_arm")
        time.sleep(0.5)
        arm = robot.r_arm
        for wp in spec["waypoints"]:
            pose = {k: float(v) for k, v in wp["pose"].items() if k in ARM}
            start = {k: float(getattr(arm, k).present_position) for k in pose}
            steps = max(1, int(float(wp["seconds"]) * HZ))
            for i in range(1, steps + 1):
                t = i / float(steps)
                for k, goal in pose.items():
                    # min-jerk, the profile the arm's own routes use
                    s = t * t * t * (10.0 - 15.0 * t + 6.0 * t * t)
                    getattr(arm, k).goal_position = start[k] + s * (goal - start[k])
                time.sleep(1.0 / HZ)
        time.sleep(float(spec.get("hold_s", 1.0)))
        measured = {k: float(getattr(arm, k).present_position) for k in ARM}
        print(json.dumps({"measured": measured}))
    finally:
        try:
            robot._stop()
        except Exception:                              # noqa: BLE001
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
