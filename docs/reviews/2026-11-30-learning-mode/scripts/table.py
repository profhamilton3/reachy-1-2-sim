"""Tabulate the #214a live learning-mode runs (usage: table.py LIVE_DIR)."""
import glob, json, os, sys
live = sys.argv[1]
for f in sorted(glob.glob(os.path.join(live, "*", "*_seed*.json"))):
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
        lg = p.get("learning") or {}
        o = lg.get("override") or {}
        print("   plan %s: %d proposals; tried=%s; override avail=%s cand=%s failed_by=%s n=%s worst=%smm" % (
            p.get("recovery_id"), len(p.get("proposal_ids") or []),
            [t.get("candidate") for t in lg.get("tried") or []], lg.get("override_available"),
            o.get("candidate"), o.get("failed_by"), o.get("failing_count"), o.get("worst_violation_mm")))
    for a in d.get("attempts") or []:
        fl = a.get("flight") or {}
        c = a.get("consequences") or {}
        print("   flew %s%s: %s %s stop=%s %ss rating=%s" % (
            "OVERRIDE " if a.get("override") else "", a.get("proposal_id"), a.get("state"),
            fl.get("final_posture"), fl.get("stop_reason"), fl.get("seconds"),
            (a.get("rating") or {}).get("rating")))
        if a.get("override"):
            print("     failing:", [(f.get("rule"), f.get("pair")) for f in a.get("failing_checks") or []][:6])
            print("     predicted:", [p.get("bodies") for p in a.get("predicted_contacts") or []][:8])
            print("     measured:", [(p["bodies"], p["steps"], p["max_force_n"], p["min_distance_m"], p["predicted"])
                                     for p in c.get("contacts") or []])
            moved = {k: v for k, v in (c.get("object_displacement_m") or {}).items() if v > 0}
            print("     moved:", moved, "board_disturbed:", c.get("board_disturbed"),
                  "unpredicted:", c.get("unpredicted_contacts"))
        elif fl.get("stop_reason"):
            print("     detail:", (fl.get("detail") or "")[:220])
