"""#248b: every new guard switched off must fail a test (2026-12-02).
usage: mutate_248b.py ROOT OUT.json [PREFIX ...]
ROOT: a detached checkout of the branch (files are restored after each mutant).
PREFIX: run only the mutants whose id starts with one of these (to split the run)."""
import hashlib, json, re, subprocess, sys
ROOT, OUT = sys.argv[1], sys.argv[2]
ONLY = sys.argv[3:]
NEW = 'tests/unit/test_rollout_followups.py'
T = {
 'new': [NEW],
 'defaults': ['tests/unit/test_head_follow.py', NEW],
}
RO = 'src/reachy_ai/tasks/recovery/rollout.py'
FL = 'src/reachy_ai/tasks/recovery/flight.py'
PL = 'src/reachy_ai/tasks/recovery/plan.py'
JB = 'src/reachy_ai/tasks/recovery/jobs.py'
DF = 'src/reachy_ai/tasks/recovery_defaults.py'
PR = 'web/panel_recovery.py'
PG = 'web/panel_recovery_page.py'
MUT = [
 # -- the constants
 ('D1', 'c1 the depth margin is 2 mm', DF, 'defaults',
  'ROLLOUT_ACCEPT_DEPTH_M = 1.0e-3', 'ROLLOUT_ACCEPT_DEPTH_M = 2.0e-3'),
 ('D1', 'c2 the force factor is 2', DF, 'defaults',
  'ROLLOUT_ACCEPT_FORCE_FACTOR = 1.5', 'ROLLOUT_ACCEPT_FORCE_FACTOR = 2.0'),
 # -- D2: rule 5
 ('D2', 'r1 the rule version stays 1', RO, 'new',
  'ROLLOUT_RULE_VERSION = 2', 'ROLLOUT_RULE_VERSION = 1'),
 ('D2', 'r2 a predicted flight stop does not refuse', RO, 'new',
  '    if stop is not None:                                  # rule 5 (version 2)',
  '    if False:                                  # rule 5 (version 2)'),
 ('D2', 'r3 only a stop in leg 0 refuses', RO, 'new',
  '    if stop is not None:                                  # rule 5 (version 2)',
  '    if stop is not None and stop.get("leg") == 0:                                  # rule 5 (version 2)'),
 # -- D4: the survivors' order
 ('D4', 'k1 the relief ranks before the existing order', RO, 'new',
  '        return self.object_key() + (int(position), -int(round(\n            self.start_force_relief_n / RELIEF_RESOLUTION_N)))',
  '        return self.object_key() + (-int(round(\n            self.start_force_relief_n / RELIEF_RESOLUTION_N)), int(position))'),
 ('D4', 'k2 the object terms rank after the existing order', RO, 'new',
  '        return self.object_key() + (int(position), -int(round(\n            self.start_force_relief_n / RELIEF_RESOLUTION_N)))',
  '        return (int(position),) + self.object_key() + (-int(round(\n            self.start_force_relief_n / RELIEF_RESOLUTION_N)),)'),
 ('D4', 'k3 the plan ranks by the old key', PL, 'new',
  '        verdicts[ic[1].candidate.id].survivor_key(ic[0]), ic[0]))]',
  '        verdicts[ic[1].candidate.id].rank_key(), ic[0]))]'),
 ('D4', 'k4 the relief is not a tie-break at all', RO, 'new',
  '        return self.object_key() + (int(position), -int(round(\n            self.start_force_relief_n / RELIEF_RESOLUTION_N)))',
  '        return self.object_key() + (int(position), 0)'),
 # -- D1: the pairs a rollout predicts
 ('D1', 'p1 the verdict keeps no pairs', RO, 'new',
  '    _collect_pairs(v, start, legs)\n', '    pass\n'),
 ('D1', 'p2 the start window is not in the pairs', RO, 'new',
  '    for k, w in [(-1, start)] + list(enumerate(legs)):',
  '    for k, w in list(enumerate(legs)):'),
 ('D1', 'p3 the pair keeps its first numbers, not its worst', RO, 'new',
  '            e["deepest_m"] = max(e["deepest_m"], float(p.get("deepest_m") or 0.0))',
  '            e["deepest_m"] = e["deepest_m"] or float(p.get("deepest_m") or 0.0)'),
 ('D1', 'p4 the pair keeps its last force, not its worst', RO, 'new',
  '            e["max_force_n"] = max(e["max_force_n"], float(p.get("max_force_n") or 0.0))',
  '            e["max_force_n"] = float(p.get("max_force_n") or 0.0)'),
 # -- D1: the accepted set
 ('D1', 'a1 the accepted set drops the model pairs', RO, 'new',
  '    for m in model_pairs or ():', '    for m in ():'),
 ('D1', 'a2 the accepted set drops the rollout pairs', RO, 'new',
  '        for p in rollout.get("pairs") or ():\n            key = _bodies_key(p.get("bodies") or ())',
  '        for p in ():\n            key = _bodies_key(p.get("bodies") or ())'),
 ('D1', 'a3 the depth bound has no margin', RO, 'new',
  '"bound_depth_m": deepest + D.ROLLOUT_ACCEPT_DEPTH_M,', '"bound_depth_m": deepest,'),
 ('D1', 'a4 the force bound has no factor', RO, 'new',
  '"bound_force_n": force * D.ROLLOUT_ACCEPT_FORCE_FACTOR,', '"bound_force_n": force,'),
 ('D1', 'a5 a pair both predict becomes bounded', RO, 'new',
  '                cur["source"] = SOURCE_BOTH\n',
  '                cur["source"] = SOURCE_BOTH\n                cur["bound_depth_m"] = D.ROLLOUT_ACCEPT_DEPTH_M\n'),
 ('D1', 'a6 a rollout that did not run still adds pairs', RO, 'new',
  '    if isinstance(rollout, Mapping) and rollout.get("available"):',
  '    if isinstance(rollout, Mapping):'),
 ('D1', 'a7 the source is not recorded', RO, 'new',
  '            out[key] = {"bodies": list(key), "source": SOURCE_ROLLOUT,',
  '            out[key] = {"bodies": list(key), "source": SOURCE_MODEL,'),
 # -- D1: what the card did not show
 ('D1', 'u1 a new pair is not noticed', RO, 'new',
  '    pairs = sorted({_bodies_key(p.get("bodies") or ()) for p in (fresh.get("pairs") or ())}\n                   - seen_pairs)',
  '    pairs = []'),
 ('D1', 'u2 a new moved object is not noticed', RO, 'new',
  '    objs = sorted(set(str(o) for o in (fresh.get("displacement_mm") or {})) - seen_objs)',
  '    objs = []'),
 ('D1', 'u3 a move under the resolution counts', RO, 'new',
  '                                    if v >= DISPLACEMENT_RESOLUTION_M},',
  '                                    if v >= 0.0},'),
 # -- D1: the flight
 ('D1', 'f1 the depth bound is not enforced', FL, 'new',
  '        if depth > bounds[0] + 1e-12:', '        if False:'),
 ('D1', 'f2 the force bound is not enforced', FL, 'new',
  '        if force > bounds[1] + 1e-12:', '        if False:'),
 ('D1', 'f3 an unreported force passes', FL, 'new',
  '        if force is None:\n            return ("%s, which the rollout predicted, has no normal force',
  '        if force is None:\n            return None\n        if False:\n            return ("%s, which the rollout predicted, has no normal force'),
 ('D1', 'f4 a rollout-predicted pair is always accepted', FL, 'new',
  '                problem = self._rollout_bound_problem(raw, s, bounds)\n',
  '                problem = None\n'),
 ('D1', 'f5 the override registers no bounds', FL, 'new',
  '            flight._rollout_bounds[_pair(bodies[0], bodies[1])] = (',
  '            _ignored = ('),
 ('D1', 'f6 a pair both predict is bounded', FL, 'new',
  '            if override and was_predicted:\n                continue                  # recorded, not a stop (§3)',
  '            if override and was_predicted and bounds is None:\n                continue                  # recorded, not a stop (§3)'),
 ('D1', 'f7 the entry does not say where the prediction came from', FL, 'new',
  '            if override and (was_predicted or bounds is not None):\n                entry["predicted_by"]',
  '            if False:\n                entry["predicted_by"]'),
 ('D1', 'f8 the entry does not keep the bounds', FL, 'new',
  '            if bounds is not None:\n                entry["rollout_bounds"]',
  '            if False:\n                entry["rollout_bounds"]'),
 # -- D1: the flight job
 ('D1', 'j1 the override is not rolled out again', JB, 'new',
  '    if rollout is not None:\n        phase("rolling out the override',
  '    if False:\n        phase("rolling out the override'),
 ('D1', 'j2 the override is rolled out after the motors come on', JB, 'new',
  '    if rollout is not None:\n        phase("rolling out the override',
  '    if not io.turn_on():\n        return _fail("motors", motors_off=True)\n    if rollout is not None:\n        phase("rolling out the override'),
 ('D1', 'j3 what the card did not show flies anyway', JB, 'new',
  '        if new["pairs"] or new["objects"]:', '        if False:'),
 ('D1', 'j4 a rollout that cannot run flies the override', JB, 'new',
  '        if not v.available:\n            return _fail("the physics rollout could not run, so I will not fly the "',
  '        if False:\n            return _fail("the physics rollout could not run, so I will not fly the "'),
 ('D1', 'j5 the bounds are not handed to the flight', JB, 'new',
  '        rollout_bounds=bounds)', '        rollout_bounds=None)'),
 ('D1', 'j6 the pairs the model showed count as unshown', JB, 'new',
  '    shown = {"pairs": [list(p) for p in predicted]\n             + [list(p) for p in ((ov.get("shown") or {}).get("pairs") or [])],',
  '    shown = {"pairs": [list(p) for p in ((ov.get("shown") or {}).get("pairs") or [])],'),
 ('D1', 'j7 the evidence drops the accepted set', JB, 'new',
  '                                  "accepted_set": accepted,\n', '                                  "accepted_set": [],\n'),
 ('D1', 'j8 the return keeps the pairs of the fresh rollout out', JB, 'new',
  '                         accepted_set=accepted, shown=shown, rollout=roll,',
  '                         accepted_set=[], shown=shown, rollout=roll,'),
 ('D1', 'j9 the override flies on after its rollout is refused for the card', JB, 'new',
  '                         recovery_refused=True, reconfirm=True, new_prediction=new,',
  '                         recovery_refused=True, reconfirm=False, new_prediction=new,'),
 # -- D1: the panel
 ('D1', 'n1 the job carries nothing the card showed', PR, 'new',
  'for a in override.get("accepted_pairs") or []],', 'for a in []],'),
 ('D1', 'n2 the return to the card is not made', PR, 'new',
  '            self._back_to_the_card(rec, proposal_id, out)\n            return',
  '            pass'),
 ('D1', 'n3 the second confirm stands after the return', PR, 'new',
  '            rec.override_confirmed = None\n            rec.confirms = [c for c in rec.confirms if not c.get("override")]\n            rec.state = "ready"\n            rec.detail = str(out.get("detail") or "")',
  '            rec.state = "ready"\n            rec.detail = str(out.get("detail") or "")'),
 ('D1', 'n4 the card keeps the old prediction after the return', PR, 'new',
  '        fresh = getattr(rec, "override_fresh", {}) or {}', '        fresh = {}'),
 ('D1', 'n5 the record drops the accepted set', PR, 'new',
  '"accepted_set": ((ev.get("override") or {}).get("accepted_set")),', '"accepted_set": None,'),
 ('D1', 'n6 the return is not listed on the card', PR, 'new',
  '            "override_confirmed": rec.override_confirmed,\n            "reconfirms": list(rec.reconfirms),\n',
  '            "override_confirmed": rec.override_confirmed,\n            "reconfirms": [],\n'),
 ('D1', 'n7 the card does not list the accepted pairs', PG, 'new',
  'the flight accepts these contacts and stops on any other', 'the flight does what it does'),
 ('D1', 'n8 the page does not say it went back', PG, 'new',
  'back to the card: the rollout before the flight', 'something happened: the rollout before the flight'),
]
if ONLY:
    MUT = [m for m in MUT if any(m[1].startswith(p) for p in ONLY)]
def sha(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()
# a mutant that keeps the file's size (1.5 -> 2.0) restored within the same second would leave
# a stale .pyc that every later mutant then imports: never write bytecode
env = {'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONPATH': ROOT + '/src', 'PATH': '/usr/bin:/bin:/usr/sbin:/sbin:/usr/local/bin:/opt/homebrew/bin', 'HOME': '/tmp'}
results = []
for rule, mid, fname, tk, old, new in MUT:
    p = ROOT + '/' + fname
    before = sha(p); text = open(p).read()
    assert text.count(old) == 1, (mid, text.count(old))
    open(p, 'w').write(text.replace(old, new))
    try:
        r = subprocess.run(['/usr/local/bin/python3', '-m', 'pytest', '-q', '--tb=no', '-p', 'no:cacheprovider', '-x'] + T[tk],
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
