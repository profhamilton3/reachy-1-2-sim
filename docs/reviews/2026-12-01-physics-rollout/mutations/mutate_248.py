"""#248: every new guard switched off must fail a test (2026-12-01).
usage: mutate_248.py ROOT OUT.json   (ROOT: a checkout of the branch; files are restored)"""
import hashlib, json, re, subprocess, sys
ROOT, OUT = sys.argv[1], sys.argv[2]
T = {
 'server': ['tests/unit/test_rollout_server.py'],
 'client': ['tests/unit/test_recovery_rollout.py'],
}
NR = 'native_mujoco/rollout.py'
SV = 'native_mujoco/server.py'
PT = 'native_mujoco/protocol.py'
RO = 'src/reachy_ai/tasks/recovery/rollout.py'
FL = 'src/reachy_ai/tasks/recovery/flight.py'
PL = 'src/reachy_ai/tasks/recovery/plan.py'
JB = 'src/reachy_ai/tasks/recovery/jobs.py'
RC = 'src/reachy_ai/tasks/recovery/records.py'
PR = 'web/panel_recovery.py'
PE = 'web/panel_executor.py'
SL = 'web/panel_sim_link.py'
RJ = 'web/recovery_jobs.py'
MUT = [
 # -- the copy: read-only, its own, deterministic
 ('copy', 's1 the snapshot shares the live model', NR, 'server',
  '    model = copy.deepcopy(sim.model)\n    data = mujoco.MjData(model)\n    mujoco.mj_copyData(data, model, sim.data)\n    ctrl = _clone_controller(sim.controller, model)',
  '    model = sim.model\n    data = mujoco.MjData(model)\n    mujoco.mj_copyData(data, model, sim.data)\n    ctrl = _clone_controller(sim.controller, model)'),
 ('copy', 's2 the snapshot shares the live data', NR, 'server',
  '    data = mujoco.MjData(model)\n    mujoco.mj_copyData(data, model, sim.data)\n    ctrl = _clone_controller(sim.controller, model)',
  '    data = sim.data\n    ctrl = _clone_controller(sim.controller, model)'),
 ('copy', 's3 the snapshot shares the live controller', NR, 'server',
  '    ctrl = _clone_controller(sim.controller, model)\n    objs',
  '    ctrl = sim.controller\n    objs'),
 ('copy', 's4 every candidate steps the same copy', NR, 'server',
  '    data = mujoco.MjData(model)\n    mujoco.mj_copyData(data, model, snap.data)\n    ctrl = _clone_controller(snap.controller, model)\n    dt',
  '    data = snap.data\n    ctrl = _clone_controller(snap.controller, model)\n    dt'),
 # -- the command profile and the windows
 ('profile', 's5 no start window', NR, 'server',
  '    ok = run.advance(int(round(float(req["hold_s"]) / dt)))',
  '    ok = run.advance(0)'),
 ('profile', 's6 the goto starts from the present position, not the goal', NR, 'server',
  '        start = self.goals_deg()\n        sample',
  '        start = np.array([self.joints_deg()[n] for n in ARM_JOINTS])\n        sample'),
 ('profile', 's7 a compliant arm is not stiffened', NR, 'server',
  '    stiffened = _stiffen(run)', '    stiffened = []'),
 ('profile', 's8 the re-stream passes are not flown', NR, 'server',
  '            for r in range(int(req["retries"])):\n                if worst <= tol:',
  '            for r in range(0):\n                if worst <= tol:'),
 # -- the bounds
 ('bounds', 's9 no simulated bound', NR, 'server',
  '            if self.step >= self.max_steps:\n                return False',
  '            if False:\n                return False'),
 ('bounds', 's10 no wall budget', NR, 'server',
  '            if self.clock() > self.deadline:', '            if False:'),
 ('bounds', 's11 a leg that does not converge is not a stop', NR, 'server',
  '        if worst > tol:\n            out["stop"]', '        if False:\n            out["stop"]'),
 # -- the server
 ('server', 'v1 the server does not validate', SV, 'server',
  '        try:\n            validate_rollout(msg)\n        except ValueError as exc:\n            return str(exc)',
  '        pass'),
 ('server', 'v2 several rollouts outstanding per connection', SV, 'server',
  '            if self._rollout_pending.get(conn_id, 0) >= 1:', '            if False:'),
 ('server', 'v3 a full queue is not refused', SV, 'server',
  "        except stdqueue.Full:\n            self._rollout_done(conn_id)\n            return \"the rollout queue is full; try again\"",
  "        except stdqueue.Full:\n            self._rollout_done(conn_id)\n            return \"\""),
 ('server', 'v4 a pose may command other joints', PT, 'server',
  '            if unknown:\n                raise ValueError(f"rollout candidate {cid!r}: a rollout commands',
  '            if False:\n                raise ValueError(f"rollout candidate {cid!r}: a rollout commands'),
 ('server', 'v5 a failed job kills the reply', SV, 'server',
  '            reply = RolloutResult(request_id=rid, ok=False, queued_s=queued,',
  '            raise\n            reply = RolloutResult(request_id=rid, ok=False, queued_s=queued,'),
 # -- the refusal rules
 ('rules', 'r1 a start contact pressed harder passes', RO, 'client',
  '                    depth > st["start_depth_m"] + EPS or force > st["start_force_n"] + EPS):',
  '                    depth > st["start_depth_m"] + EPS):'),
 ('rules', 'r2 a start contact pushed deeper passes', RO, 'client',
  '                    depth > st["start_depth_m"] + EPS or force > st["start_force_n"] + EPS):',
  '                    force > st["start_force_n"] + EPS):'),
 ('rules', 'r3 a start contact never clears', RO, 'client',
  '            if p is None:\n                cleared[key] = k\n                st["cleared_at_leg"] = k\n                continue',
  '            if p is None:\n                continue'),
 ('rules', 'r4 no new-contact rule', RO, 'client',
  '        if not is_new or e.get("allowed") or key in flagged:', '        if True:'),
 ('rules', 'r5 a new contact is refused whatever the rules say', RO, 'client',
  '        if not is_new or e.get("allowed") or key in flagged:', '        if not is_new or key in flagged:'),
 ('rules', 'r6 no object rule', RO, 'client',
  '        if d > R.OBJECT_DRIFT_TOL:', '        if False:'),
 ('rules', 'r7 an incomplete rollout passes', RO, 'client',
  '    if not v.complete:\n        stop = v.server_stop or {}', '    if False:\n        stop = v.server_stop or {}'),
 ('rules', 'r8 a rollout that could not run passes', RO, 'client',
  '    v = RolloutVerdict(candidate_id, available=False, refused=True)',
  '    v = RolloutVerdict(candidate_id, available=False, refused=False)'),
 ('rules', 'r9 a candidate missing from the reply is skipped', RO, 'client',
  '        if r is None:\n            out[c.id] = unavailable(c.id, "the reply has no entry for it")\n            continue',
  '        if r is None:\n            continue'),
 ('rules', 'r10 no link is no refusal', RO, 'client',
  '        verdicts = {c.id: unavailable(c.id, "no simulator link to roll it out on")\n                    for c in cands}',
  '        verdicts = {}'),
 ('rules', 'r11 candidates past the request bound are dropped', RO, 'client',
  '    for c in over:\n        verdicts[c.id] = unavailable(', '    for c in []:\n        verdicts[c.id] = unavailable('),
 ('rules', 'r12 a leg that does not converge is not predicted', RO, 'client',
  '    if v.server_stop and v.server_stop.get("reason") == "not_converged":',
  '    if False:'),
 ('rules', 'r13 the flight judge runs off the simulator', FL, 'client',
  '    guard.require_recovery_allowed(backend, identity, env)\n    from reachy_ai.tasks.recovery import monitor as MON',
  '    from reachy_ai.tasks.recovery import monitor as MON'),
 ('rules', 'r14 the flight judge stops at its first stop', FL, 'client',
  '        if stop and not res.stopped:\n            res.stopped, res.stop_reason, res.detail = True, stop[0], stop[1]\n            res.legs_flown = k + 1',
  '        if stop and not res.stopped:\n            res.stopped, res.stop_reason, res.detail = True, stop[0], stop[1]\n            res.legs_flown = k + 1\n            break'),
 # -- the plan
 ('plan', 'p1 a refused rollout is still offered', PL, 'client',
  '        v = verdicts[chk.candidate.id]\n        if v.refused:', '        v = verdicts[chk.candidate.id]\n        if False:'),
 ('plan', 'p2 the survivors are not ranked by the rollout', PL, 'client',
  '    return ranked, verdicts, meta, out_refused', '    return keep, verdicts, meta, out_refused'),
 ('plan', 'p3 the plan does not roll out', PL, 'client',
  '    if rollout is not None:\n        ordered, rollouts, rollout_meta, rollout_refused = _roll_out(',
  '    if False:\n        ordered, rollouts, rollout_meta, rollout_refused = _roll_out('),
 ('plan', 'p4 the failing candidates are not rolled out in learning mode', PL, 'client',
  '    if learning:\n        to_roll += [c for c in checks', '    if False:\n        to_roll += [c for c in checks'),
 ('plan', 'p5 the override choices are not ranked by objects first', PL, 'client',
  '        obj = v.object_key() if v is not None else (math.inf, math.inf)', '        obj = (0.0, 0.0)'),
 ('plan', 'p6 a proposal refused by its rollout is not an override choice', PL, 'client',
  '        if cand.id in rollout_refused:\n            failed_by.append("rollout")',
  '        if False:\n            failed_by.append("rollout")'),
 ('plan', 'p7 the plan judges a re-seat without its allowance', PL, 'client',
  '            if a is not None:\n                allowances[chk.candidate.id] = a', '            if a is not None:\n                pass'),
 # -- the flight job
 ('fly', 'f1 the flight is not rolled out again', JB, 'client',
  '    if rollout is not None:\n        phase("rolling out', '    if False:\n        phase("rolling out'),
 ('fly', 'f2 a refused second rollout flies', JB, 'client',
  '        if v.refused:\n            return _fail("the physics rollout refuses it now',
  '        if False:\n            return _fail("the physics rollout refuses it now'),
 ('fly', 'f3 the second rollout without the allowance', JB, 'client',
  '        verdicts, meta = RO.run([cand], rollout, allowances={cand.id: allow},',
  '        verdicts, meta = RO.run([cand], rollout, allowances={},'),
 # -- the panel, the record and the plumbing
 ('panel', 'n1 the panel ranks the override choice without the rollout', PR, 'client',
  '            return RO.object_key_of(c.get("rollout")) + (', '            return (0.0, 0.0) + ('),
 ('panel', 'n2 the record drops the rollout', RC, 'client',
  '                    "rollout": dict(rollout or {})},', '                    "rollout": {}},'),
 ('plumbing', 'w1 the executor asks a link without the capability', PE, 'client',
  '        if link is None or not getattr(link, "supports_rollout", False):', '        if link is None:'),
 ('plumbing', 'w2 the link sends to a server without the capability', SL, 'client',
  '        if not self.supports_rollout:\n            return {"ok": False, "error": ("this simulator does not advertise the "\n                                           "physics rollout")}\n        if not isinstance(request, dict):',
  '        if not isinstance(request, dict):'),
 ('plumbing', 'w3 the worker takes any reply as its own', RJ, 'client',
  '                if int(reply.get("seq", -1)) == seq:\n                    return reply.get("result")',
  '                if True:\n                    return reply.get("result")'),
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
