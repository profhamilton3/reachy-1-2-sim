import hashlib, json, re, subprocess, sys, shutil
ROOT = '<repo>'
RC = ROOT + '/src/reachy_ai/tasks/recovery/'
TESTS = ['tests/unit/test_recovery_rule55.py', 'tests/unit/test_recovery_candidates.py',
         'tests/unit/test_recovery_flight.py', 'tests/unit/test_rest_contact_baseline.py']
MUT = [
 # (rule, id, file, old, new)
 ('a start exemption', 'a1 never applies (check)', 'check.py',
  'start_exempt = bool(tsamples) and _start_within_reseat_radius(tsamples[0])', 'start_exempt = False'),
 ('a start exemption', 'a2 always applies (check)', 'check.py',
  'start_exempt = bool(tsamples) and _start_within_reseat_radius(tsamples[0])', 'start_exempt = bool(tsamples)'),
 ('a start exemption', 'a3 never applies (rule55)', 'rule55.py',
  'bound = exempt_bound_m(c[0], declared) if ex.from_start else None', 'bound = None'),
 ('a start exemption', 'a4 flight allowance active outside the radius', 'allowance.py',
  'return all(abs(float(joints[n]) - float(R.REST[n])) <= D.RESEAT_RADIUS_DEG\n               for n in R.GROSS_JOINTS)', 'return True'),
 ('a start exemption', 'a5 flight allowance never active', 'allowance.py',
  'return all(abs(float(joints[n]) - float(R.REST[n])) <= D.RESEAT_RADIUS_DEG\n               for n in R.GROSS_JOINTS)', 'return False'),
 ('a start exemption', 'a6 the finger pad becomes an exempt pair', 'check.py',
  'REST_CONTACT_LINKS = ("forearm", "thumb_pad", "palm")', 'REST_CONTACT_LINKS = ("forearm", "thumb_pad", "palm", "finger_pad")'),
 ('b REST-depth bound', 'b1 no bound from a start-exempt path', 'rule55.py',
  '        if bound is not None:\n            floor = bound', '        if bound is not None:\n            floor = -1.0'),
 ('b REST-depth bound', 'b2 no arrival check', 'rule55.py',
  'if c[-1] < declared - _DEPTH_EPS_M:', 'if False:'),
 ('b REST-depth bound', 'b3 bound is the declared depth only', 'rule55.py',
  'return min(float(c0), float(declared))', 'return float(declared)'),
 ('b REST-depth bound', 'b4 bound is the start depth only', 'rule55.py',
  'return min(float(c0), float(declared))', 'return float(c0)'),
 ('b REST-depth bound', 'b5 no model depth check in flight', 'flight.py',
  'if v < bound - 1e-9:', 'if False:'),
 ('c force cap', 'c1 no force comparison', 'flight.py',
  'if force > cap + 1e-12:', 'if False:'),
 ('c force cap', 'c2 an unreported force is not a problem', 'flight.py',
  '        if force is None:\n            return (', '        if False:\n            return ('),
 ('c force cap', 'c3 the factor is not applied', 'baseline.py',
  'return f * self.mean_n(body)', 'return self.mean_n(body)'),
 ('c force cap', 'c4 the cap is huge', 'baseline.py',
  'return f * self.mean_n(body)', 'return f * self.mean_n(body) + 1e6'),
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
