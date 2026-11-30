import json, os, sys
sys.path.insert(0, os.getcwd()); sys.path.insert(0, "src")
from tools.recovery_scenarios.client import PanelClient, SimWs, DockerSeeder
from tools.recovery_scenarios.runner import Runner
out = sys.argv[1]
r = Runner(PanelClient(), SimWs(), DockerSeeder("reachy-1-2-sim", port=50051),
           scene_path="scenes/FWDCenterLabSivaPool.yaml", out_dir=out)
print("arm", r.posture(r.arm()), flush=True)
trig = r.trigger_task("probe-look")
print("trigger", trig.get("code"), trig.get("task_state"), flush=True)
plan = r.plan(trig.get("task_id", ""), {"code": trig.get("code"), "text": "probe"})
card = plan["card"]
rid = plan["recovery_id"]
p = card["proposals"][0]
r.panel.post("/recovery/look", {"recovery_id": rid, "proposal_id": p["id"]})
card = r._wait(lambda: r.panel.get("/recovery/" + rid)[1], lambda c: c.get("state") not in ("looking",), 180)
json.dump(card, open(os.path.join(out, "probe_card.json"), "w"), indent=1)
q = next(x for x in card["proposals"] if x["id"] == p["id"])
print(json.dumps({k: v for k, v in q.items() if "look" in k or "confirm" in k}, indent=1)[:4000])
