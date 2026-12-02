"""#248b, PR #257 (owner decisions E1, E2, E4): every new guard switched off must
fail a test (2026-12-02).
usage: mutate_248e.py ROOT OUT.json [PREFIX ...]
ROOT: a detached checkout of the branch (files are restored after each mutant).
PREFIX: run only the mutants whose id starts with one of these (to split the run)."""
import hashlib, json, re, subprocess, sys
ROOT, OUT = sys.argv[1], sys.argv[2]
ONLY = sys.argv[3:]
E = 'tests/unit/test_rollout_e.py'
T = {
 'e': [E],
 'defaults': ['tests/unit/test_head_follow.py', E],
 'noise': ['tests/unit/test_rollout_noise.py', E],
 'server': ['tests/unit/test_rollout_server.py', E],
}
RO = 'src/reachy_ai/tasks/recovery/rollout.py'
DF = 'src/reachy_ai/tasks/recovery_defaults.py'
PR = 'web/panel_recovery.py'
PG = 'web/panel_recovery_page.py'
PT = 'native_mujoco/protocol.py'
SV = 'native_mujoco/rollout.py'
NZ = 'tools/recovery_scenarios/noise.py'
MUT = [
 # -- E1: the force factor
 ('E1', 'f1 the force factor is 2.0', DF, 'defaults',
  'ROLLOUT_ACCEPT_FORCE_FACTOR = 2.5', 'ROLLOUT_ACCEPT_FORCE_FACTOR = 2.0'),
 ('E1', 'f2 the force factor is 3.0', DF, 'defaults',
  'ROLLOUT_ACCEPT_FORCE_FACTOR = 2.5', 'ROLLOUT_ACCEPT_FORCE_FACTOR = 3.0'),
 ('E1', 'f3 the depth margin is 2 mm', DF, 'defaults',
  'ROLLOUT_ACCEPT_DEPTH_M = 1.0e-3', 'ROLLOUT_ACCEPT_DEPTH_M = 2.0e-3'),
 ('E1', 'f4 the accepted set ignores the constant (1.5)', RO, 'e',
  '"bound_force_n": force * D.ROLLOUT_ACCEPT_FORCE_FACTOR,', '"bound_force_n": force * 1.5,'),
 # -- E2: the board warning
 ('E2', 'w1 no warning ever', RO, 'e',
  '            if float(mm) > tol_mm:', '            if False:'),
 ('E2', 'w2 exactly the tolerance warns', RO, 'e',
  '            if float(mm) > tol_mm:', '            if float(mm) >= tol_mm:'),
 ('E2', 'w3 the tolerance is 10 mm', RO, 'e',
  '    tol_mm = R.OBJECT_DRIFT_TOL * 1000.0\n    over', '    tol_mm = R.OBJECT_DRIFT_TOL * 500.0\n    over'),
 ('E2', 'w4 the line leaves out the millimetres', RO, 'e',
  '"; ".join("%s %.1f mm" % (o["object"], o["displacement_mm"]) for o in over)',
  '"; ".join("%s" % (o["object"],) for o in over)'),
 ('E2', 'w5 a rollout that did not run still warns', RO, 'e',
  '    if isinstance(rollout, Mapping) and rollout.get("available"):\n        for k, mm in sorted',
  '    if isinstance(rollout, Mapping):\n        for k, mm in sorted'),
 ('E2', 'w6 the card carries no warning', PR, 'e',
  '                        board_warning=RO.board_warning(\n                            fresh.get(c["id"], c.get("rollout")))) for c in choices]',
  '                        board_warning={}) for c in choices]'),
 ('E2', 'w7 a choice over the tolerance is withheld (a hard bound)', PR, 'e',
  '        if not choices:\n            return [], ("no failing candidate goes',
  '        choices = [c for c in choices if not c["board_warning"]["predicted_board_disturbed"]]\n        if not choices:\n            return [], ("no failing candidate goes'),
 ('E2', 'w8 the record keeps no predicted flag', PR, 'e',
  '                               "predicted_board_disturbed": bool(\n                                   (entry.get("board_warning") or {})\n                                   .get("predicted_board_disturbed")),\n                               "predicted_board_objects"',
  '                               "predicted_board_disturbed": False,\n                               "predicted_board_objects"'),
 ('E2', 'w9 the record keeps no predicted objects', PR, 'e',
  '"predicted_board_objects": list(\n                                   (entry.get("board_warning") or {}).get("objects") or []),',
  '"predicted_board_objects": [],'),
 ('E2', 'w10 the record keeps no measured flag', PR, 'e',
  '"board_disturbed": bool(\n                                   (flight.get("consequences") or {}).get("board_disturbed")),',
  '"board_disturbed": False,'),
 ('E2', 'w11 the page draws no warning', PG, 'e',
  '      if (bw.predicted_board_disturbed) {', '      if (false) {'),
 # -- E4: the hold leg
 ('E4', 'h1 an empty pose is accepted again', PT, 'e',
  '                if not isinstance(pose, Mapping) or not pose:', '                if not isinstance(pose, Mapping):'),
 ('E4', 'h2 any truthy hold is accepted', PT, 'e',
  'if leg["hold"] is not True or "pose" in leg:', 'if not leg["hold"] or "pose" in leg:'),
 ('E4', 'h3 a hold with a pose is accepted', PT, 'e',
  'if leg["hold"] is not True or "pose" in leg:', 'if leg["hold"] is not True:'),
 ('E4', 'h4 an unknown joint is accepted', PT, 'e',
  '                if unknown:', '                if False:'),
 ('E4', 'h5 the server does not know a hold leg', SV, 'server',
  '        held = leg.get("hold") is True', '        held = False'),
 ('E4', 'h6 the probe still sends an empty pose', NZ, 'noise',
  '{"hold": True, "seconds": LEG_S}] * FIRST_LEGS', '{"pose": {}, "seconds": LEG_S}] * FIRST_LEGS'),
 ('E4', 'h7 the hold leg is not counted in its seconds bound', PT, 'e',
  '            _bounded(leg, "seconds", 0.0, MAX_ROLLOUT_LEG_S, lo_open=True)', '            pass'),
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
