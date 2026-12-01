"""Tabulate the #248 live runs (usage: table.py LIVE_DIR): per run, how it ended and
by what; per plan, the rollout's time and every candidate it refused (with why);
per flight, the rollout before it, the stop and, for an override, the measured
consequences."""
import glob, json, os, sys
live = sys.argv[1]


def brief(r):
    if not r:
        return "no rollout"
    if not r.get("available"):
        return "UNAVAILABLE"
    sc = ["%s %.2fN->%s" % (c["pair"], c.get("start_force_n") or 0.0,
                           ("clear@%s" % c["cleared_at_leg"]) if c.get("cleared_at_leg") is not None
                           else ("WORSE@%s" % c["increased_at_leg"]) if c.get("increased_at_leg") is not None
                           else "%.2fN" % (c.get("max_force_n") or 0.0))
          for c in r.get("start_contacts") or []]
    out = "%s %s/%s legs %.2fs wall" % ("REFUSED" if r.get("refused") else "passed",
                                       r.get("legs_rolled"), r.get("legs_requested"),
                                       r.get("wall_s") or 0.0)
    if sc:
        out += " start[%s]" % "; ".join(sc)
    if r.get("new_contacts"):
        out += " new%s" % r["new_contacts"]
    if r.get("object_contacts"):
        out += " objects%s %.1fmm" % (r["object_contacts"], r.get("max_displacement_mm") or 0.0)
    if r.get("predicted_flight_stop"):
        ps = r["predicted_flight_stop"]
        out += " predicted-stop leg%s %s" % (ps.get("leg"), ps.get("reason"))
    return out


for f in sorted(glob.glob(os.path.join(live, "*_seed*.json")) + glob.glob(os.path.join(live, "*", "*_seed*.json"))):
    d = json.load(open(f))
    sv = d.get("setup_verification") or {}
    print("== %s s%s  recovered=%s by=%s final=%s plans=%s total=%ss%s" % (
        d["scenario"], d["seed"], d.get("recovered"), d.get("recovered_by"),
        d.get("final_posture"), [p.get("seconds") for p in d.get("plans") or []],
        d.get("total_recovery_seconds"),
        ("  A3 setup verified=%s" % sv.get("verified")) if sv else ""))
    if d.get("note"):
        print("   note:", d["note"][:200])
    for p in d.get("plans") or []:
        ro = p.get("rollout") or {}
        run = ro.get("run") or {}
        lg = p.get("learning") or {}
        o = lg.get("override") or {}
        print("   plan %s: %d proposals %s; rollout %s candidates in %ss (copy %sms, per candidate %s)"
              % (p.get("recovery_id"), len(p.get("proposal_ids") or []), p.get("proposal_ids"),
                 run.get("candidates"), run.get("wall_s"), run.get("snapshot_ms"),
                 run.get("candidate_wall_s")))
        for pid, r in (ro.get("proposals") or {}).items():
            print("     offered %s: %s" % (pid, brief(r)))
        for x in ro.get("refused_by_rollout") or []:
            print("     REFUSED BY ROLLOUT %s: %s" % (x.get("candidate"), " | ".join(
                (d_ or "")[:160] for d_ in x.get("details") or [])))
        for i, c in enumerate(lg.get("override_ranking") or []):
            print("     rank %d %s: rollout key %s refused=%s objects %s %s mm; failing %s worst %s mm" % (
                i + 1, c.get("id"), c.get("rollout_rank_key"), c.get("rollout_refused"),
                c.get("objects_touched"), c.get("max_displacement_mm"), c.get("failing_count"),
                c.get("worst_violation_mm")))
        if o:
            print("     override choice %s failed_by=%s n=%s: %s" % (
                o.get("candidate"), o.get("failed_by"), o.get("failing_count"), brief(o.get("rollout"))))
    for a in d.get("attempts") or []:
        fl = a.get("flight") or {}
        c = a.get("consequences") or {}
        print("   flew %s%s: %s %s stop=%s %ss rating=%s" % (
            "OVERRIDE " if a.get("override") else "", a.get("proposal_id"), a.get("state"),
            fl.get("final_posture"), fl.get("stop_reason"), fl.get("seconds"),
            (a.get("rating") or {}).get("rating")))
        if a.get("rollout_before_flight") is not None:
            print("     rollout before flight:", brief(a.get("rollout_before_flight")))
        if a.get("override"):
            print("     override rollout:", brief(a.get("rollout")))
            print("     measured:", [(p["bodies"], p["steps"], p["max_force_n"], p["min_distance_m"], p["predicted"])
                                     for p in c.get("contacts") or []])
            moved = {k: v for k, v in (c.get("object_displacement_m") or {}).items() if v > 0}
            print("     moved:", moved, "board_disturbed:", c.get("board_disturbed"))
        if fl.get("stop_reason") or fl.get("status") == "failed":
            print("     detail:", (fl.get("detail") or "")[:240])
