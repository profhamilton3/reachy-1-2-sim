import sys, time, json
sys.path.insert(0, "/opt/src")
from reachy_sdk import ReachySDK
from reachy_ai.sdk_compat import fix_command_poll
fix_command_poll()
import cv2
r = ReachySDK(host="localhost", sdk_port=50051, camera_port=50051)
time.sleep(1)
r.turn_on("head")
out = []
for (p, y) in json.loads(sys.argv[1]):
    t0 = time.time()
    while time.time() - t0 < 4.0:
        r.head.neck_roll.goal_position = 0.0
        r.head.neck_pitch.goal_position = p
        r.head.neck_yaw.goal_position = y
        time.sleep(0.05)
    meas = {n: round(float(getattr(r.head, n).present_position), 2) for n in ("neck_roll", "neck_pitch", "neck_yaw")}
    img = r.left_camera.last_frame
    fn = "/tmp/neck_p%d_y%d.jpg" % (p, y)
    if img is not None:
        cv2.imwrite(fn, img)
    out.append({"goal": [p, y], "measured": meas, "img": fn})
for n in ("neck_roll", "neck_pitch", "neck_yaw"):
    getattr(r.head, n).goal_position = 0.0
time.sleep(2)
print(json.dumps(out))
