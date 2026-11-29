"""The closing and release windows of a recorded live run (native recorder:
states.jsonl + commands.jsonl), or of an offline flight recorded by
fly_recorded.py, as one time series per window (#236).

    release_window.py live RUN_DIR OUT.json [--object part221_a]
    release_window.py offline FLIGHT.json OUT.json [--object part221_a]

Per sample: sim time and wall time from the window start, the right gripper's
measured and commanded angle (deg), the right grip force (N), the object's yaw
(deg), and the right pads' contacts with the object.  The closing window starts
at the first gripper command that closes from the transit opening; the release
window at the last state with grip force above 20 N (the squeeze, before the hand opens).
Also the physics rate and real-time factor over the run (live)."""
import argparse, json, math, sys

GRIP = 7  # r_gripper's index in the joints list and in joint_command.target_rad


def yaw(q):
    w, x, y, z = q
    return math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def live_series(run, oid):
    cmds = {}
    with open(run + "/commands.jsonl") as f:
        for line in f:
            c = json.loads(line)
            if c.get("type") == "joint_command":
                cmds[c["seq"]] = math.degrees(c["target_rad"][GRIP])
    out = []
    with open(run + "/states.jsonl") as f:
        for line in f:
            s = json.loads(line)
            if s.get("type") != "state":
                continue
            o = next((o for o in s["objects"] if o["object_id"] == oid), None)
            g = next((g for g in s["grippers"] if g["side"] == "right"), {})
            con = [c for c in s.get("contacts") or [] if oid in json.dumps(c)
                   and ("r_gripper" in json.dumps(c) or "r_thumb" in json.dumps(c) or "r_finger" in json.dumps(c))]
            out.append({"sim_t": s["sim_time_s"], "wall_t": s["wall_time_ns"] / 1e9, "step": s["sim_step"],
                        "grip_deg": math.degrees(s["joints"][GRIP]["position_rad"]),
                        "cmd_deg": cmds.get(s.get("cmd_seq")), "force_n": g.get("grip_force_n", 0.0),
                        "yaw_deg": yaw(o["quat_wxyz"]) if o else None, "pos": o["pos_xyz"] if o else None,
                        "contacts": con})
    return out


def offline_series(path, oid):
    r = json.load(open(path))
    out = []
    for s in r["states"]:
        o = next((o for o in s["objects"] if o["object_id"] == oid), None)
        gd = next(math.degrees(j["position_rad"]) for j in s["joints"] if j["name"] == "r_gripper")
        out.append({"sim_t": s["sim_time_s"], "wall_t": s["sim_time_s"], "step": s["sim_step"], "grip_deg": gd,
                    "cmd_deg": None, "force_n": s["grip_force_n"], "yaw_deg": yaw(o["quat_wxyz"]) if o else None,
                    "pos": o["pos_xyz"] if o else None,
                    "contacts": [c for c in s["pad_contacts"] if c[1] == oid]})
    return out


def windows(series):
    close_i = next(i for i, s in enumerate(series) if s["force_n"] > 5.0)
    hi = [i for i in range(close_i, len(series)) if series[i]["force_n"] > 20.0]
    return close_i, (hi[-1] if hi else None)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=("live", "offline"))
    p.add_argument("src")
    p.add_argument("out")
    p.add_argument("--object", default="part221_a")
    p.add_argument("--before", type=float, default=1.0)
    p.add_argument("--after", type=float, default=4.0)
    a = p.parse_args()
    ser = live_series(a.src, a.object) if a.kind == "live" else offline_series(a.src, a.object)
    ci, ri = windows(ser)
    res = {"kind": a.kind, "src": a.src.split("/")[-1], "object": a.object}
    if a.kind == "live":
        d_sim = ser[-1]["sim_t"] - ser[0]["sim_t"]
        d_wall = ser[-1]["wall_t"] - ser[0]["wall_t"]
        steps = ser[-1]["step"] - ser[0]["step"]
        res["physics"] = {"sim_s": round(d_sim, 3), "wall_s": round(d_wall, 3), "steps": steps,
                          "steps_per_wall_s": round(steps / d_wall, 1), "real_time_factor": round(d_sim / d_wall, 4),
                          "state_rate_hz": round(len(ser) / d_wall, 1)}
    for name, i in (("closing", ci), ("release", ri)):
        if i is None:
            res[name] = None
            continue
        t0, w0 = ser[i]["sim_t"], ser[i]["wall_t"]
        rows = [dict(s, sim_t=round(s["sim_t"] - t0, 3), wall_t=round(s["wall_t"] - w0, 3))
                for s in ser if -a.before <= s["sim_t"] - t0 <= a.after]
        res[name] = rows
        if name == "release":
            seg = [r for r in rows if 0.2 <= r["sim_t"] <= a.after]
            res["release_summary"] = {"force_min": min(r["force_n"] for r in seg), "force_max": max(r["force_n"] for r in seg),
                                      "samples_over_0.5N": sum(r["force_n"] > 0.5 for r in seg), "samples": len(seg)}
    json.dump(res, open(a.out, "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in res.items() if k in ("physics", "release_summary")}))


if __name__ == "__main__":
    main()
