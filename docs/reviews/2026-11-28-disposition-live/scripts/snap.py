import json, sys, ws_lib
s = ws_lib.get_state()
out = {"sim_step": s["sim_step"], "sim_time_s": s["sim_time_s"], "scene_revision": s["scene_revision"],
       "joints": {j["name"]: j["position_rad"] for j in s["joints"]},
       "objects": {o["object_id"] if "object_id" in o else o.get("id"): {"pos_xyz": o["pos_xyz"], "quat_wxyz": o["quat_wxyz"]} for o in s["objects"]} if isinstance(s["objects"], list) else s["objects"],
       "raw_keys": sorted(s.keys())}
json.dump(out, open(sys.argv[1], "w"), indent=1, sort_keys=True)
print(sys.argv[1], s["sim_step"], len(out["objects"]))
