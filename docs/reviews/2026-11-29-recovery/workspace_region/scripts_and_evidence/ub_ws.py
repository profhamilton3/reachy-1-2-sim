"""Pose-independent view: the points NO neck pose can see (the earlier dense-grid upper bound, out/*.npz),
partitioned by the workspace.  A candidate whose unseeable-inside share exceeds 2 % can not proceed under ANY planner."""
import json, sys, collections
import numpy as np
sys.path.insert(0, 'ws')
import workspace as WSP
order = [l.split()[2] for l in open('starts.txt')]
SC = WSP.ROOT + '/scenes/FWDCenterLabSivaPool.yaml'
configs = [('table H=0.302', WSP.derive(SC)), ('table H=0.25', WSP.derive(SC, height=0.25)), ('table H=0.20', WSP.derive(SC, height=0.20)),
           ('table H=0.15', WSP.derive(SC, height=0.15)), ('table H=0.40', WSP.derive(SC, height=0.40)),
           ('grid H=0.302', WSP.derive(SC, footprint='grid')),
           ('table H=0.302 keepout 5cm', WSP.derive(SC, keepout_m=0.05)), ('table H=0.302 keepout 10cm', WSP.derive(SC, keepout_m=0.10)),
           ('table H=0.302 keepout 15cm', WSP.derive(SC, keepout_m=0.15))]
res = collections.OrderedDict((c[0], collections.OrderedDict()) for c in configs)
per = {}
for lab in order:
    try:
        z = np.load('out/%s.npz' % lab, allow_pickle=True)
    except Exception: continue
    U = z['U']; ever = z['ever']; ids = list(z['cand_ids']); idxs = z['idx']
    dstart = z['d_start']; zrel = z['z_rel']
    if not ids: continue
    for name, ws in configs:
        ins_all = WSP.inside(U, ws)
        best = None; n_ok = 0
        for k, cid in enumerate(ids):
            idx = np.array(idxs[k], int)
            ins = ins_all[idx]
            n_in = int(ins.sum()); un = int((ins & ~ever[idx]).sum())
            frac = un / max(n_in, 1) if n_in else 0.0
            frac_all = un / max(len(idx), 1)
            if best is None or frac < best[0]: best = (frac, cid, n_in, len(idx), un, frac_all)
            n_ok += frac <= 0.02
        res[name][lab] = dict(best_inside_frac=best[0], cand=best[1], n_in=best[2], n=best[3], unseeable_in=best[4], frac_of_all=best[5], n_candidates_under_2pct=n_ok, n_cands=len(ids))
    # where are the unseeable inside points of the best candidate (table H=0.302): distance to start volume and height
    ws = configs[0][1]; ins_all = WSP.inside(U, ws)
    k = ids.index(res['table H=0.302'][lab]['cand']); idx = np.array(idxs[k], int)
    sel = idx[ins_all[idx] & ~ever[idx]]
    per[lab] = dict(n=len(sel), dstart_mm=[int(round(1000 * np.percentile(dstart[sel], q))) if len(sel) else None for q in (0, 50, 100)],
                    height_cm=[round(100 * float(np.percentile(zrel[sel] + 0.0 - 0.0, q)), 1) if len(sel) else None for q in (0, 50, 100)],
                    within_5mm=int((dstart[sel] <= 0.005).sum()), within_20mm=int((dstart[sel] <= 0.02).sum()), within_50mm=int((dstart[sel] <= 0.05).sum()))
print('best candidate per start: min over candidates of (unseeable inside / inside)   [* = at most 2 %]')
print('%-14s' % 'start' + ' | '.join('%-26s' % c[0] for c in configs[:6]))
for lab in order:
    row = []
    for name, _ in configs[:6]:
        r = res[name].get(lab)
        row.append('%5.1f%% %s %s' % (100 * r['best_inside_frac'], '*' if r['best_inside_frac'] <= 0.02 else ' ', '(%d/%d)' % (r['unseeable_in'], r['n_in'])) if r else '-')
    print('%-14s' % lab + ' | '.join('%-26s' % c for c in row))
print()
print('starts with a candidate at most 2 % (unseeable inside / inside), per configuration, and per denominator all:')
for name, _ in configs:
    ok_in = sum(1 for lab, r in res[name].items() if r['best_inside_frac'] <= 0.02)
    ok_all = sum(1 for lab, r in res[name].items() if r['frac_of_all'] <= 0.02)
    mean_share = np.mean([r['n_in'] / r['n'] for r in res[name].values()])
    print('%-30s %2d of %d (inside denominator) | %2d (all-points denominator)' % (name, ok_in, len(res[name]), ok_all))
print()
print('where the unseeable inside points of the best candidate are (table H=0.302): start-volume distance, height above table')
for lab, p in per.items(): print(lab, p)
json.dump(dict(res=res, per=per), open('ws/ub_ws.json', 'w'), indent=1, default=float)
