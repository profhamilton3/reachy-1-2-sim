"""Mutation checks of the workspace rules: each mutant must make a targeted test fail; the file is restored after."""
import subprocess, sys, json, os, glob
REPO = '<repo>'
PY = '/usr/local/bin/python3'
TESTS = ['tests/unit/test_recovery_workspace.py', 'tests/unit/test_panel_recovery.py', '-k', 'Workspace or TestHeight or TestPartition or TestFromTheScene or TestPlanLook or TestThrough or TestOutside']
MUTANTS = [
 ('keep-out off (columns not applied)', 'src/reachy_ai/tasks/recovery/workspace.py',
  "        for k in self.keepouts:\n            ok &= ~self._in_column(p, k)\n        return ok",
  "        return ok"),
 ('keep-out margin ignored (columns not grown)', 'src/reachy_ai/tasks/recovery/workspace.py',
  "columns.append(KeepOut(prim.name, a - margin, b + margin, c - margin, d + margin))",
  "columns.append(KeepOut(prim.name, a, b, c, d))"),
 ('top off (no height cap)', 'src/reachy_ai/tasks/recovery/workspace.py',
  "& (p[:, 2] > self.floor_z) & (p[:, 2] <= self.top_z))", "& (p[:, 2] > self.floor_z))"),
 ('top exclusive (edge counted outside)', 'src/reachy_ai/tasks/recovery/workspace.py',
  "(p[:, 2] <= self.top_z))", "(p[:, 2] < self.top_z))"),
 ('floor off', 'src/reachy_ai/tasks/recovery/workspace.py',
  "& (p[:, 2] > self.floor_z) & (p[:, 2] <= self.top_z))", "& (p[:, 2] <= self.top_z))"),
 ('floor inclusive', 'src/reachy_ai/tasks/recovery/workspace.py',
  "(p[:, 2] > self.floor_z)", "(p[:, 2] >= self.floor_z)"),
 ('footprint ignored', 'src/reachy_ai/tasks/recovery/workspace.py',
  "ok = (self._in_footprint(p) & (p[:, 2]", "ok = (np.ones(len(p), bool) & (p[:, 2]"),
 ('outside points counted inside (partition keeps all)', 'src/reachy_ai/tasks/recovery/look.py',
  "    mask = workspace.inside_mask(points.xyz)\n    inside = SweptPoints", "    mask = np.ones(len(points), dtype=bool)\n    inside = SweptPoints"),
 ('outside points planned and graded (plan on every point)', 'src/reachy_ai/tasks/recovery/look.py',
  "    plan = _plan_look_points(inside, max_poses, zoom, visibility, neck_offset_deg)\n    plan.workspace",
  "    plan = _plan_look_points(points, max_poses, zoom, visibility, neck_offset_deg)\n    plan.workspace"),
 ('wrong denominator: the job hands the panel every swept point as the total', 'src/reachy_ai/tasks/recovery/jobs.py',
  '    return {"poses": poses, "total": plan.total,',
  '    return {"poses": poses, "total": (plan.outside or {}).get("swept_total", plan.total),'),
 ('wrong denominator: the panel divides by every swept point', 'web/panel_recovery.py',
  '"total": int(plan.get("total") or 0),',
  '"total": int(((plan.get("workspace") or {}).get("swept_total")) or plan.get("total") or 0),'),
 ('workspace not passed to the look planner', 'src/reachy_ai/tasks/recovery/plan.py',
  "plan_look(swept_points(cand), visibility=vis, workspace=region)", "plan_look(swept_points(cand), visibility=vis)"),
 ('height constant drifts', 'src/reachy_ai/tasks/recovery_defaults.py',
  "LOOK_WORKSPACE_HEIGHT_M = 0.302", "LOOK_WORKSPACE_HEIGHT_M = 0.30"),
 ('card drops the mast caveat', 'src/reachy_ai/tasks/recovery/look.py',
  '                "caveat": W.MAST_CAVEAT}', '                "caveat": ""}'),
]
results = []
for name, rel, old, new in MUTANTS:
    path = os.path.join(REPO, rel)
    src = open(path).read()
    assert src.count(old) == 1, (name, src.count(old))
    def purge():
        d, f = os.path.split(path)
        for pyc in glob.glob(os.path.join(d, '__pycache__', f[:-3] + '.*pyc')):
            os.remove(pyc)
    purge()
    open(path, 'w').write(src.replace(old, new))
    try:
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
        r = subprocess.run([PY, '-B', '-m', 'pytest', '-q', '-x', '-p', 'no:cacheprovider'] + TESTS, cwd=REPO, capture_output=True, text=True, timeout=900, env=env)
        tail = r.stdout.strip().splitlines()[-3:]
        failed = [l for l in r.stdout.splitlines() if l.startswith('FAILED')]
        results.append(dict(mutant=name, killed=r.returncode != 0, first_failure=(failed[0] if failed else tail[-1])[:170]))
    finally:
        open(path, 'w').write(src)
        purge()
    print(results[-1], flush=True)
json.dump(results, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'mutation_ws.json'), 'w'), indent=1)
print('survivors:', [r['mutant'] for r in results if not r['killed']])
