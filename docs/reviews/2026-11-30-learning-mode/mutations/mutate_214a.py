"""#214a: every new guard switched off must fail a test (2026-11-30).
usage: mutate_214a.py ROOT OUT.json   (ROOT: a checkout of the branch; files are restored)"""
import hashlib, json, re, subprocess, sys
ROOT, OUT = sys.argv[1], sys.argv[2]
T = {
 'learn': ['tests/unit/test_recovery_learning.py'],
 'panel': ['tests/unit/test_panel_learning.py'],
 'jobs': ['tests/unit/test_recovery_jobs.py::TestLearningJobs'],
 'flight': ['tests/unit/test_recovery_flight.py::TestOverride',
            'tests/unit/test_recovery_flight.py::TestRetreatStartContacts::test_fly_candidate_says_whether_the_candidate_is_a_retreat'],
 'guard': ['tests/unit/test_recovery_reseat.py::TestSimOnlyGuard', 'tests/unit/test_panel_learning.py::TestSwitch'],
 'page': ['tests/unit/test_panel_recovery.py::TestOverride::test_the_override_and_rating_controls_are_drawn_only_for_a_learning_card'],
 'store': ['tests/unit/test_recovery_learning.py::TestPromotion', 'tests/unit/test_recovery_learning.py::TestRatings'],
}
GD = 'src/reachy_ai/tasks/recovery/guard.py'
FL = 'src/reachy_ai/tasks/recovery/flight.py'
JB = 'src/reachy_ai/tasks/recovery/jobs.py'
PL = 'src/reachy_ai/tasks/recovery/plan.py'
LR = 'src/reachy_ai/tasks/recovery/learning.py'
RC = 'src/reachy_ai/tasks/recovery/records.py'
PA = 'src/reachy_ai/tasks/recovery/paths.py'
ST = 'src/reachy_ai/experience/store.py'
PR = 'web/panel_recovery.py'
PG = 'web/panel_recovery_page.py'
MUT = [
 # -- the mode: sim only, given, normal by default
 ('mode', 'g1 learning granted off the simulator', GD, 'guard',
  '    ok, why = recovery_allowed(backend, identity, env)\n    if not ok:\n        return MODE_NORMAL, "learning mode runs only on the simulator: " + why',
  '    ok, why = recovery_allowed(backend, identity, env)\n    if False:\n        return MODE_NORMAL, "learning mode runs only on the simulator: " + why'),
 ('mode', 'g2 require_learning ignores the mode', GD, 'guard',
  '    if mode != MODE_LEARNING:\n        raise RecoveryRefused(', '    if False:\n        raise RecoveryRefused('),
 ('mode', 'g3 the override flight does not check the mode', FL, 'flight',
  '    guard.require_learning(mode, backend, identity, env,\n                           what="the operator override")',
  '    guard.require_recovery_allowed(backend, identity, env)'),
 ('mode', 'g4 panel: the session mode is not forced normal off the simulator', PR, 'guard',
  '        ok, _why = self._sim_ok()\n        return "learning" if ok else "normal"',
  '        ok, _why = self._sim_ok()\n        return "learning"'),
 ('mode', 'g5 panel: learning may be set off the simulator', PR, 'guard',
  '        if mode == "learning":\n            ok, why = self._sim_ok()\n            if not ok:',
  '        if mode == "learning":\n            ok, why = self._sim_ok()\n            if False:'),
 ('mode', 'g6 panel: the mode may change while a motion runs', PR, 'guard',
  '        running, what = self._motion_running()\n        if running:\n            raise RecoveryError("the mode cannot change',
  '        running, what = self._motion_running()\n        if False:\n            raise RecoveryError("the mode cannot change'),
 ('mode', 'g7 panel: the executor busy flag is ignored', PR, 'guard',
  '            if fn is not None and fn():\n                return True, "the arm is moving"',
  '            if False:\n                return True, "the arm is moving"'),
 ('mode', 'g8 panel: any value is a mode', PR, 'guard',
  '        if mode not in ("normal", "learning"):\n            raise RecoveryError("mode is normal or learning", 400, "bad_body")',
  '        if mode is None:\n            raise RecoveryError("mode is normal or learning", 400, "bad_body")'),
 # -- the motion process
 ('jobs', 'j1 an override job flies in normal mode', JB, 'jobs',
  '        if ov is not None:\n            guard.require_learning(', '        if False:\n            guard.require_learning('),
 ('jobs', 'j2 a learned edge flies in normal mode', JB, 'jobs',
  '        if cand.kind == "learned":\n            guard.require_learning(', '        if False:\n            guard.require_learning('),
 ('jobs', 'j3 the override flies a consequence nobody accepted', JB, 'jobs',
  '    new = sorted(now - accepted)', '    new = []'),
 ('jobs', 'j4 the plan job plans learning without being told', JB, 'jobs',
  '    return guard.MODE_LEARNING if job.get("mode") == guard.MODE_LEARNING else guard.MODE_NORMAL',
  '    return guard.MODE_LEARNING'),
 # -- the plan
 ('plan', 'p1 tried kinds are offered again', PL, 'learn',
  '    if learning:\n        for t in tried:', '    if False:\n        for t in tried:'),
 ('plan', 'p2 learned edges in normal mode', PL, 'learn',
  '    # #214a: the learned edges in force whose start matches, learning mode only.\n    if learning:',
  '    # #214a: the learned edges in force whose start matches, learning mode only.\n    if True:'),
 ('plan', 'p3 a learned edge whatever the start', PL, 'learn',
  '            if not edge_matches_start(edge, present):\n                continue', '            pass'),
 ('plan', 'p4 the override offered beside proposals', PL, 'learn',
  '        "override_available": bool(choices) and not entries,', '        "override_available": bool(choices),'),
 ('plan', 'p5 the override to any posture', PL, 'learn',
  '        if cand.arrival_posture not in OV.TARGETS:\n            continue\n        failed_by',
  '        if False:\n            continue\n        failed_by'),
 ('plan', 'p6 assert_learning_set lets an override stand beside proposals', PL, 'learn',
  '        assert ov is not None and not s["proposals"], "override offered beside proposals"',
  '        assert ov is not None, "override offered beside proposals"'),
 ('plan', 'p7 assert_normal_set lets learning fields in', PL, 'learn',
  '    for banned in ("override", "tried", "rating_required", "experience"):\n        assert banned not in s, "%r in a normal set" % banned',
  '    pass'),
 ('plan', 'p8 a learned edge judged as a re-seat', PA, 'flight',
  '        return self.kind in RETREAT_KINDS or self.kind == "learned"', '        return self.kind in RETREAT_KINDS'),
 # -- the panel's override
 ('override', 'o1 panel: the override in a normal session', PR, 'panel',
  '        mode = self.mode_of(session_id)\n        if mode != "learning":\n            return 409, {"error": OVERRIDE_REASON',
  '        mode = self.mode_of(session_id)\n        if False:\n            return 409, {"error": OVERRIDE_REASON'),
 ('override', 'o2 panel: the override of a normal-mode recovery', PR, 'panel',
  '            if rec.mode != "learning":\n                return 409, {"error": OVERRIDE_REASON + " (this recovery',
  '            if False:\n                return 409, {"error": OVERRIDE_REASON + " (this recovery'),
 ('override', 'o3 panel: the second confirm without the words', PR, 'panel',
  '                if str(payload.get("confirm_text") or "") != OV.SECOND_CONFIRM_TEXT:',
  '                if False:'),
 ('override', 'o4 panel: the second confirm without the first', PR, 'panel',
  '                if not sel or sel.get("candidate") != choice["id"]:', '                if False:'),
 ('override', 'o5 panel: the second confirm before the look', PR, 'panel',
  '                if (look.get("decision") or {}).get("action") not in ("proceed", "refuse"):',
  '                if False:'),
 ('override', 'o6 panel: a stale look is accepted', PR, 'panel',
  '                if look.get("motion_epoch") is not None and look["motion_epoch"] != epoch:\n                    raise RecoveryError("the arm moved after the override',
  '                if False:\n                    raise RecoveryError("the arm moved after the override'),
 ('override', 'o7 panel: the override while proposals are left', PR, 'panel',
  '            if pending:\n                return None, ("the override is offered only when',
  '            if False:\n                return None, ("the override is offered only when'),
 ('override', 'o8 panel: another candidate than the override\'s', PR, 'panel',
  '            if asked != choice["id"]:', '            if False:'),
 ('override', 'o9 the page draws the override for a normal card', PG, 'page',
  "      if (rec.mode === 'learning' && rec.override) { box.appendChild(renderOverride(rec)); }",
  "      if (rec.override) { box.appendChild(renderOverride(rec)); }"),
 # -- ratings and records
 ('rating', 'r1 panel: a rating in a normal session', PR, 'panel',
  '        if self.mode_of(session_id) != "learning":\n            raise RecoveryError("ratings exist only in learning mode"',
  '        if False:\n            raise RecoveryError("ratings exist only in learning mode"'),
 ('rating', 'r2 a normal record is rated', RC, 'store',
  '    if meta.get("mode") != guard.MODE_LEARNING:\n        raise guard.RecoveryRefused(',
  '    if False:\n        raise guard.RecoveryRefused('),
 ('rating', 'r3 an override record in normal mode', RC, 'learn',
  '    if override and mode != guard.MODE_LEARNING:', '    if False:'),
 ('rating', 'r4 any word is a rating', RC, 'store',
  '    if rating not in RATINGS:\n        raise ValueError("a rating is one of', '    if not rating:\n        raise ValueError("a rating is one of'),
 ('rating', 'r5 a spec patch may add a field', ST, 'store',
  '        if unknown:\n            raise ExperienceStoreError(', '        if False:\n            raise ExperienceStoreError('),
 # -- clean and the count
 ('count', 'c1 an override counts', LR, 'learn',
  '    if spec.get("override") or meta.get("override"):\n        out.append("an override never counts")', '    pass'),
 ('count', 'c2 any rating is clean', LR, 'learn',
  '        if rating != "good":', '        if not rating:'),
 ('count', 'c3 partial look coverage is clean', LR, 'learn',
  '    if dec.get("action") != "proceed" or cov is None or float(cov) < 1.0:',
  '    if dec.get("action") != "proceed":'),
 ('count', 'c4 the target need not be reached', LR, 'learn',
  '    if not outcome.get("arrived") or outcome.get("posture_reached") != target:',
  '    if False:'),
 ('count', 'c5 an unclean attempt does not reset', LR, 'learn',
  '        else:\n            st.clean_run = []\n            st.last_unclean = a', '        else:\n            st.last_unclean = a'),
 ('count', 'c6 normal records count', LR, 'learn',
  '        if a.mode != "learning" or a.override or not a.strategy_key:\n            continue\n        st = out',
  '        if a.override or not a.strategy_key:\n            continue\n        st = out'),
 ('count', 'c7 a disallowed contact is clean', LR, 'learn',
  '    if bad:\n        out.append("a contact the rules disallow', '    if False:\n        out.append("a contact the rules disallow'),
 # -- promotion: the owner, who, when, revocable
 ('promotion', 'a1 panel: approval in a normal session', PR, 'panel',
  '        if self.mode_of(session_id) != "learning":\n            raise RecoveryError("%s exists only in learning mode" % what',
  '        if False:\n            raise RecoveryError("%s exists only in learning mode" % what'),
 ('promotion', 'a2 panel: approval without approve: true', PR, 'panel',
  '        if payload.get("approve") is not True:', '        if False:'),
 ('promotion', 'a3 panel: approval without an approver', PR, 'panel',
  '        if not approver:\n            raise RecoveryError("an approval names its approver"', '        if False:\n            raise RecoveryError("an approval names its approver"'),
 ('promotion', 'a4 an approval names nobody', LR, 'learn',
  '    if not who:\n        raise PromotionError("an approval names its approver")', '    pass'),
 ('promotion', 'a5 a stale candidate is approved', LR, 'learn',
  '    if not found:\n        raise PromotionError("there is no promotion candidate', '    if not found:\n        found = [dict(c, group_id=group) for c in candidates(store, 1)]\n    if not found:\n        raise PromotionError("there is no promotion candidate'),
 ('promotion', 'a6 a strategy outside the promotable list', LR, 'learn',
  '    if strategy_id not in PROMOTABLE_STRATEGIES:', '    if False:'),
 ('promotion', 'a7 a strategy without its acceptance runs', LR, 'learn',
  '    if missing:\n        raise PromotionError("the acceptance runs', '    if False:\n        raise PromotionError("the acceptance runs'),
 ('promotion', 'a8 a strategy without K clean runs', LR, 'learn',
  '    if not good:\n        raise PromotionError("the last %d', '    if not st:\n        raise PromotionError("the last %d'),
 ('promotion', 'a9 a revoked record revoked again (status not checked)', LR, 'learn',
  '    if meta.get("status") != STATUS_PROMOTED:\n        raise PromotionError("the record is %s', '    if False:\n        raise PromotionError("the record is %s'),
 ('promotion', 'a10 panel: a revocation names nobody', PR, 'panel',
  '        if not who:\n            raise RecoveryError("a revocation names who', '        if False:\n            raise RecoveryError("a revocation names who'),
 ('promotion', 'a11 a revoked record stays in force', LR, 'learn',
  '    return [r for r in recs if r.get("status") == STATUS_PROMOTED\n            and',
  '    return [r for r in recs if True\n            and'),
 ('promotion', 'a12 a demoting bad rating of a learned edge is ignored', PR, 'panel',
  '            why = ["rated bad"] if rating == "bad" else LR.unclean_reasons(', '            why = [] if rating == "bad" else LR.unclean_reasons('),
 ('promotion', 'a13 evidence is pruned', ST, 'store',
  "                    WHERE live_interactive=1 AND promotion_state='unpromoted'", "                    WHERE live_interactive=1"),
 ('promotion', 'a14 a learned edge of another identity', LR, 'learn',
  '        if identity_key(r.get("identity") or {}) != want:\n            continue\n        if geometry_scene',
  '        if False:\n            continue\n        if geometry_scene'),
 ('promotion', 'a15 a promoted strategy outside its scope', LR, 'learn',
  '            if context_key in ((r.get("context_scope") or {}).get("context_keys") or [])\n            and',
  '            if True\n            and'),
 ('promotion', 'a16 a non-recurring start is approvable', LR, 'learn',
  '    if worst > LEARNED_START_TOL_DEG + 1e-9:', '    if False:'),
 # -- experience
 ('experience', 'e1 a bad strategy stays offered', LR, 'learn',
  '        (dropped if p["id"] in bad and p.get("kind") != "learned" else keep).append(p)', '        keep.append(p)'),
 ('experience', 'e2 another identity\'s ratings count', LR, 'learn',
  '        if (a.mode != "learning" or a.override or a.context_key != context_key\n                or a.identity != want or not a.rating):',
  '        if (a.mode != "learning" or a.override or a.context_key != context_key\n                or not a.rating):'),
]
def sha(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()
env = {'PYTHONPATH': ROOT + '/src', 'PATH': '/usr/bin:/bin:/usr/sbin:/sbin:/usr/local/bin:/opt/homebrew/bin', 'HOME': '/tmp'}
results = []
for rule, mid, fname, tk, old, new in MUT:
    p = ROOT + '/' + fname
    before = sha(p); text = open(p).read()
    assert text.count(old) == 1, (mid, text.count(old))
    open(p, 'w').write(text.replace(old, new))
    try:
        r = subprocess.run(['/usr/local/bin/python3', '-m', 'pytest', '-q', '--tb=no', '-p', 'no:cacheprovider'] + T[tk],
                           cwd=ROOT, capture_output=True, text=True, env=env)
    finally:
        open(p, 'w').write(text)
    assert sha(p) == before, 'restore failed ' + mid
    fails = re.findall(r'^FAILED (\S+)', r.stdout, re.M)
    errs = re.findall(r'^ERROR (\S+)', r.stdout, re.M)
    tail = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-300:]
    results.append(dict(rule=rule, id=mid, file=fname, tests=T[tk], killed=bool(fails or errs),
                        failed=fails + errs, summary=tail))
    print(mid, '->', 'KILLED' if (fails or errs) else 'SURVIVED', len(fails + errs), tail, flush=True)
json.dump(results, open(OUT, 'w'), indent=1)
print('killed %d of %d' % (sum(r['killed'] for r in results), len(results)))
