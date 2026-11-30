"""#213 follow-ups: each owner rule switched off must fail a test (2026-11-30).
usage: mutate_followups.py ROOT OUT.json   (ROOT: a checkout of the branch; files are restored)"""
import hashlib, json, re, subprocess, sys
ROOT, OUT = sys.argv[1], sys.argv[2]
T = {
 'rule': ['tests/unit/test_recovery_rule55.py', 'tests/unit/test_recovery_candidates.py::TestRetreatStartExemption'],
 'flight': ['tests/unit/test_recovery_flight.py::TestRetreatStartContacts'],
 'monitor': ['tests/unit/test_contact_monitor.py', 'tests/unit/test_recovery_jobs.py::TestEndOfWindowValues'],
 'radius': ['tests/unit/test_recovery_reseat.py'],
 'a3': ['tests/unit/test_recovery_scenarios.py::TestA3', 'tests/unit/test_recovery_scenarios.py::TestRunA3'],
}
R55 = 'src/reachy_ai/tasks/recovery/rule55.py'
CK = 'src/reachy_ai/tasks/recovery/check.py'
FL = 'src/reachy_ai/tasks/recovery/flight.py'
MON = 'native_mujoco/contact_monitor.py'
MONC = 'src/reachy_ai/tasks/recovery/monitor.py'
DEF = 'src/reachy_ai/tasks/recovery_defaults.py'
A3 = 'tools/recovery_scenarios/a3.py'
RN = 'tools/recovery_scenarios/runner.py'
MUT = [
 ('2a model', 'm1 retreat uses the re-seat bound (separating mode off)', R55, 'rule',
  '            if exempt.from_start and exempt.start_separating:', '            if False:'),
 ('2a model', 'm2 depth may hold (non-strict decrease)', R55, 'rule',
  '        if not c[t] > c[t - 1]:\n            return t, t', '        if not c[t] >= c[t - 1]:\n            return t, t'),
 ('2a model', 'm3 no surface hold once clear', R55, 'rule',
  '        if v >= 0.0 or t < covered:', '        if v >= 0.0 or t < covered or (in_contact and broke_at is None):'),
 ('2a model', 'm4 check never marks a retreat', CK, 'rule',
  '    separating = bool(cand.is_retreat)', '    separating = False'),
 ('2a flight', 'm5 no start exemption in flight', FL, 'flight',
  '        self._start_on = not why\n', '        self._start_on = False\n'),
 ('2a flight', 'm6 depth may hold window to window', FL, 'flight',
  '        elif not depth < st["prev_depth_m"]:', '        elif not depth <= st["prev_depth_m"]:'),
 ('2a flight', 'm7 force may hold window to window', FL, 'flight',
  '        elif not force < st["prev_force_n"]:', '        elif not force <= st["prev_force_n"]:'),
 ('2a flight', 'm8 window max depth unchecked', FL, 'flight',
  '        elif float(s.deepest_m) > st["start_max_depth_m"] + 1e-12:', '        elif False:'),
 ('2a flight', 'm9 window max force unchecked', FL, 'flight',
  '        elif st["start_max_force_n"] is None or win_force > st["start_max_force_n"] + 1e-12:', '        elif False:'),
 ('2a flight', 'm10 never cleared (exemption lasts the whole flight)', FL, 'flight',
  '                    st["cleared_at_leg"] = leg          # absent: it has cleared', '                    pass'),
 ('2a flight', 'm11 any arm body on the support is a declared REST pair', FL, 'flight',
  '            if b in AL.EXEMPT_BODIES:\n                return b', '            if b.startswith("r_"):\n                return b'),
 ('2a flight', 'm12 the radius gate dropped', FL, 'flight',
  '        elif not AL.within_reseat_radius(self._read()):\n            why = "the start is not within the reseat radius of REST"\n        pairs',
  '        elif False:\n            why = ""\n        pairs'),
 ('2a monitor', 'm13 server end values are the maxima', MON, 'monitor',
  '                    p.last_force = force\n', '                    p.last_force = p.max_force\n'),
 ('2a monitor', 'm14 client drops the end values', MONC, 'monitor',
  '            last_force_n=_opt(p.get("last_force_n")),', '            last_force_n=None,'),
 ('2b', 'm15 radius back to 20', DEF, 'radius',
  'RESEAT_RADIUS_DEG = 25.0', 'RESEAT_RADIUS_DEG = 20.0'),
 ('2c', 'm16 setup ignores the palm', A3, 'a3',
  '    inside = {n: v for n, v in clear.items() if v < 0.0}', '    inside = {n: v for n, v in clear.items() if v < 0.0 and n != "palm"}'),
 ('2c', 'm17 setup ignores the part moving', A3, 'a3',
  '    if moved_mm > 1000.0 * C.CraneLimits().object_moved_m:\n        out["abort"]', '    if False:\n        out["abort"]'),
 ('2c', 'm18 standoff beside the part, not above it', A3, 'a3',
  'ABOVE_TOP_MM = 10.0', 'ABOVE_TOP_MM = -20.0'),
 ('2c', 'm23 the whole ladder is flown (open loop, down to the grasp rung)', A3, 'a3',
  '        if _pads_above_top_mm(q, gripper_deg, box) < ABOVE_TOP_MM:\n            break', '        if False:\n            break'),
 ('2c', 'm24 the part is not stowed while the hand moves', RN, 'a3',
  '        self.sim.place(self.object_id, None)\n        commanded, gm, aborted = self._a3_setup(rec, con, ctx)', '        commanded, gm, aborted = self._a3_setup(rec, con, ctx)'),
 ('2c', 'm25 the descent is not one column (sideways seek above the top)', A3, 'a3',
  '        wanted = (list(ctx["wide"]) if h <= 0.0 else\n                  _shift_along(planner, plan, ctx["wide"], h * ctx["up"]))',
  '        wanted = (list(ctx["wide"]) if h <= 0.0 else\n                  _shift_along(planner, plan, ctx["wide"], h * ctx["up"]))\n        if wanted is not None and h > 0.0:\n            wanted = _seek(planner, plan, wanted, ctx["closing"] / 1000.0, lambda q: 1000.0 * float(G.obb_separation(G.hand_frames(q, gm).finger, box)), ctx["finger_target_mm"] + DESCENT_SIDE_MARGIN_MM)'),
 ('2c', 'm19 verify ignores the sim contact read', A3, 'a3',
  '        "no_arm_part_contact_in_sim": contacts == [],', '        "no_arm_part_contact_in_sim": True,'),
 ('2c', 'm20 verify ignores the palm', A3, 'a3',
  '        "palm_not_in_part": clear["palm"] >= 0.0,', '        "palm_not_in_part": True,'),
 ('2c', 'm21 recovery planned even when the setup is not verified', RN, 'a3',
  '        if not ver["verified"]:\n            rec.update(note="A3 setup not verified', '        if False:\n            rec.update(note="A3 setup not verified'),
 ('2c', 'm22 no approach gain (full step toward the part)', A3, 'a3',
  'APPROACH_GAIN = 0.7', 'APPROACH_GAIN = 1.6'),
]
def sha(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()
env = {'PYTHONPATH': ROOT + '/src', 'PATH': '/usr/bin:/bin:/usr/sbin:/sbin:/usr/local/bin', 'HOME': '/tmp'}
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
    tail = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-300:]
    results.append(dict(rule=rule, id=mid, file=fname, tests=T[tk], killed=bool(fails), failed=fails, summary=tail))
    print(mid, '->', 'KILLED' if fails else 'SURVIVED', len(fails), tail, flush=True)
json.dump(results, open(OUT, 'w'), indent=1)
print('killed %d of %d' % (sum(r['killed'] for r in results), len(results)))
