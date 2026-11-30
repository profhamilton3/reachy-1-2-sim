import hashlib, json, re, subprocess, sys, shutil
ROOT = '<repo>'
RC = ROOT + '/src/reachy_ai/tasks/recovery/'
TESTS = ['tests/unit/test_recovery_candidates.py', 'tests/unit/test_recovery_flight.py', 'tests/unit/test_recovery_records.py::TestGoalAndOrder']
MUT = [
 ('cap every window', 'm1 cap only out of tolerance (skipped at pose rest)', 'flight.py',
  '            if self._allow_on:\n                # THE FORCE CAP APPLIES', '            if self._allow_on and pose != "rest":\n                # THE FORCE CAP APPLIES'),
 ('cap every window', 'm2 cap skipped when the route exception allows the contact', 'flight.py',
  '                body = self._exempt_body(j)\n                if body is not None:\n                    problem', '                body = self._exempt_body(j) if not j.allowed else None\n                if body is not None:\n                    problem'),
 ('lift_lower context', 'm3 lift-and-lower offered outside the context', 'candidates.py',
  '    return plan is not None and plan.posture == R.POSTURE_REST', '    return True'),
 ('lift_lower order', 'm4 lift-and-lower after the retreats', 'plan.py',
  'return direct + lift_lower + others', 'return direct + others + lift_lower'),
 ('lift_lower order', 'm5 no direct re-seat first', 'plan.py',
  'return direct + lift_lower + others', 'return lift_lower + direct + others'),
 ('goal', 'm6 follow-on to REST also with goal PRESENT', 'plan.py',
  'if rest_goal and cand.arrival_posture == R.POSTURE_PRESENT else ())', 'if cand.arrival_posture == R.POSTURE_PRESENT else ())'),
]
def sha(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()
results = []
for rule, mid, fname, old, new in MUT:
    p = RC + fname
    before = sha(p); text = open(p).read()
    assert text.count(old) == 1, (mid, text.count(old))
    open(p, 'w').write(text.replace(old, new))
    try:
        r = subprocess.run(['/usr/local/bin/python3', '-m', 'pytest', '-q', '--tb=line', '-p', 'no:cacheprovider', '-x' if False else '-q'] + TESTS,
                           cwd=ROOT, capture_output=True, text=True)
    finally:
        open(p, 'w').write(text)
    assert sha(p) == before, 'restore failed ' + mid
    fails = re.findall(r'^FAILED (\S+)', r.stdout, re.M)
    lines = re.findall(r'^(/\S+:\d+: .*)$', r.stdout, re.M)
    tail = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ''
    results.append(dict(rule=rule, id=mid, file=fname, failed=fails, lines=lines[:6], summary=tail))
    print(mid, '->', len(fails), 'failed;', tail, flush=True)
json.dump(results, open(sys.argv[1], 'w'), indent=1)
