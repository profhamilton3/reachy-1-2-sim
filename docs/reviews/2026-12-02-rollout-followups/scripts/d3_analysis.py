"""#248b, owner decision D3: the margin of rollout rule 1, MEASURED (no rule changes).

usage: d3_analysis.py NEW_LIVE_ROOT OUT_DIR
  NEW_LIVE_ROOT: the new live runs (live_normal/, live_learning/, each A*_seed*.json with
  a `noise_probe`, and noise/REST_noise.json).  The #254 and #247 evidence is read from
  `docs/reviews/` beside this review folder.

(a) the resting-contact noise per start and pair: from the probe (goals unchanged, 2.0 s,
    consecutive 0.1 s windows).  Two spreads per measure: `exceed` (how far a later window is
    ABOVE the start window: what rule 1 compares) and `step` (window to window).
(b) the 78 start-contact refusals of #254: each one's increase over its start values against
    the noise of the same pair at the same start; how many would pass rule 1 with a margin of
    3 x the p95 noise.
(c) the flight's own strictly separating start rule in #247: what stopped each flight, by how
    much, and whether the same margin would have let its first window pass.
"""
import glob, json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
REVIEWS = os.path.abspath(os.path.join(HERE, '..', '..'))
NEW, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
K = 3.0
DETAIL = re.compile(r'the start contact (\S+) gets worse in leg (\d+) of the rollout: '
                    r'([\d.]+) mm and ([\d.]+) N, from ([\d.]+) mm and ([\d.]+) N at the start')


def pct(v, q):
    v = sorted(v)
    if not v:
        return 0.0
    k = (len(v) - 1) * q / 100.0
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def stats(v):
    return dict(n=len(v), median=pct(v, 50), p95=pct(v, 95), max=max(v) if v else 0.0)


def load(path):
    return json.load(open(path))


# -- (a) the noise ---------------------------------------------------------------------------
noise = {}      # (mode, scenario, seed) -> pair -> {depth: spread, force: spread}
rows_a = []
for mode in ('normal', 'learning'):
    for f in sorted(glob.glob(os.path.join(NEW, 'live_%s' % mode, '*_seed*.json'))):
        d = load(f)
        p = d.get('noise_probe') or {}
        if not p.get('ok'):
            rows_a.append(dict(mode=mode, scenario=d['scenario'], seed=d['seed'], ok=False,
                               error=p.get('error', 'no probe')))
            continue
        sp = p['spread']['pairs']
        if p['spread']['windows'] < 20 or not all(p.get('complete') or [False]):
            # the probe did not cover 2.0 s (A2 seed 5: the blocked thumb is more than the tracking
            # tolerance from its goals, so the rollout's re-stream passes ran into its 8 s bound):
            # that is not a noise measurement
            rows_a.append(dict(mode=mode, scenario=d['scenario'], seed=d['seed'], ok=False,
                               error='probe incomplete: %d windows, stops %s' % (p['spread']['windows'], p.get('stops'))))
            continue
        noise[(mode, d['scenario'], d['seed'])] = sp
        for pair, rec in sorted(sp.items()):
            rows_a.append(dict(
                mode=mode, scenario=d['scenario'], seed=d['seed'], ok=True, pair=pair,
                windows=p['spread']['windows'], present_in_windows=rec['present_in_windows'],
                start_depth_um=rec['deepest_m']['start'] * 1e6, start_force_n=rec['max_force_n']['start'],
                depth_exceed_um=dict((k, v * 1e6 if k != 'n' else v) for k, v in rec['deepest_m']['exceed'].items()),
                depth_step_um=dict((k, v * 1e6 if k != 'n' else v) for k, v in rec['deepest_m']['step'].items()),
                force_exceed_n=rec['max_force_n']['exceed'], force_step_n=rec['max_force_n']['step']))
for mode in ('normal', 'learning'):
  rest_path = os.path.join(NEW, 'live_%s' % mode, 'noise', 'REST_noise.json')
  if os.path.exists(rest_path):
    r = load(rest_path)
    if r.get('ok'):
        for pair, rec in sorted(r['spread']['pairs'].items()):
            rows_a.append(dict(
                mode=mode, scenario='REST', seed=0, ok=True, pair=pair, windows=r['spread']['windows'],
                present_in_windows=rec['present_in_windows'],
                start_depth_um=rec['deepest_m']['start'] * 1e6, start_force_n=rec['max_force_n']['start'],
                depth_exceed_um=dict((k, v * 1e6 if k != 'n' else v) for k, v in rec['deepest_m']['exceed'].items()),
                depth_step_um=dict((k, v * 1e6 if k != 'n' else v) for k, v in rec['deepest_m']['step'].items()),
                force_exceed_n=rec['max_force_n']['exceed'], force_step_n=rec['max_force_n']['step']))
        if not r['spread']['pairs']:
            rows_a.append(dict(mode=mode, scenario='REST', seed=0, ok=True, pair='(none)', note='no start contact at REST'))
json.dump(rows_a, open(os.path.join(OUT, 'a_noise.json'), 'w'), indent=1)

# -- (b) the 78 refusals ----------------------------------------------------------------------
refusals = []
for mode in ('normal', 'learning'):
    for f in sorted(glob.glob(os.path.join(REVIEWS, '2026-12-01-physics-rollout', 'live_%s' % mode, '*_seed*.json'))):
        d = load(f)
        for pi, plan in enumerate(d.get('plans') or []):
            for x in (plan.get('rollout') or {}).get('refused_by_rollout') or []:
                if 'rollout_start_contact' not in (x.get('rules') or []):
                    continue
                incs = []
                for det in x.get('details') or []:
                    m = DETAIL.search(det)
                    if m:
                        pair, leg, dep, frc, dep0, frc0 = m.groups()
                        incs.append(dict(pair=pair, leg=int(leg), depth_um=float(dep) * 1000, force_n=float(frc),
                                         start_depth_um=float(dep0) * 1000, start_force_n=float(frc0)))
                refusals.append(dict(mode=mode, scenario=d['scenario'], seed=d['seed'], plan=pi,
                                     candidate=x['candidate'], increases=incs))
b_rows = []
for r in refusals:
    key = (r['mode'], r['scenario'], r['seed'])
    sp = noise.get(key)
    out = dict(r)
    out['noise_available'] = sp is not None
    verdicts = {}
    for variant, stat_d, stat_f in (('exceed_p95', 'depth_exceed', 'force_exceed'),
                                    ('step_p95', 'depth_step', 'force_step')):
        ok_all = True
        det = []
        for inc in r['increases']:
            n = (sp or {}).get(inc['pair'])
            if n is None:
                ok_all = False
                det.append(dict(pair=inc['pair'], note='no noise for this pair at this start'))
                continue
            key_d = 'deepest_m'
            key_f = 'max_force_n'
            pd = n[key_d]['exceed' if 'exceed' in variant else 'step']['p95'] * 1e6
            pf = n[key_f]['exceed' if 'exceed' in variant else 'step']['p95']
            dd = inc['depth_um'] - inc['start_depth_um']
            df = inc['force_n'] - inc['start_force_n']
            pass_d = dd <= K * pd + 1e-9
            pass_f = df <= K * pf + 1e-9
            ok_all = ok_all and pass_d and pass_f
            det.append(dict(pair=inc['pair'], depth_increase_um=round(dd, 3), force_increase_n=round(df, 4),
                            noise_p95_depth_um=round(pd, 3), noise_p95_force_n=round(pf, 4),
                            margin_depth_um=round(K * pd, 3), margin_force_n=round(K * pf, 4),
                            depth_over_margin=not pass_d, force_over_margin=not pass_f))
        verdicts[variant] = dict(passes_rule_1_with_margin=bool(ok_all and r['increases']), pairs=det)
    out['with_margin'] = verdicts
    b_rows.append(out)
json.dump(b_rows, open(os.path.join(OUT, 'b_refusals.json'), 'w'), indent=1)

# -- (c) #247's flights -------------------------------------------------------------------------
c_rows = []
for f in sorted(glob.glob(os.path.join(REVIEWS, '2026-11-29-recovery', 'followups', 'live', 'A*', 'A*_seed*.json'))):
    d = load(f)
    for ai, att in enumerate(d.get('attempts') or []):
        rse = att.get('retreat_start_exemption') or {}
        if not rse.get('active'):
            continue
        fl = att.get('flight') or {}
        for pair, st in (rse.get('pairs') or {}).items():
            w0 = (st.get('windows') or [None])[0]
            row = dict(scenario=d['scenario'], seed=d['seed'], attempt=ai, proposal=att.get('proposal_id'),
                       pair=pair, flight_status=fl.get('status'), stop_reason=fl.get('stop_reason'),
                       broken=st.get('broken'), cleared_at_leg=st.get('cleared_at_leg'),
                       start=dict(last_depth_um=st.get('start_last_depth_m', 0) * 1e6,
                                  last_force_n=st.get('start_last_force_n'),
                                  max_force_n=st.get('start_max_force_n')))
            if w0:
                row['first_window'] = dict(leg=w0.get('leg'), last_depth_um=w0['last_depth_m'] * 1e6,
                                           last_force_n=w0['last_force_n'], max_depth_um=w0['max_depth_m'] * 1e6,
                                           max_force_n=w0['max_force_n'], ok=w0.get('ok'))
                row['excess'] = dict(end_depth_um=round(row['first_window']['last_depth_um'] - row['start']['last_depth_um'], 3),
                                     end_force_n=round(w0['last_force_n'] - st['start_last_force_n'], 4),
                                     max_force_n=round(w0['max_force_n'] - st['start_max_force_n'], 4))
            import re as _re
            m = _re.search(r'reached ([\d.]+) mm deep in leg \d+, deeper than its ([\d.]+) mm', st.get('broken') or '')
            if m:
                row['excess']['max_depth_um'] = round((float(m.group(1)) - float(m.group(2))) * 1000.0, 1)
            c_rows.append(row)
json.dump(c_rows, open(os.path.join(OUT, 'c_flights_247.json'), 'w'), indent=1)
print('(a) %d noise rows; (b) %d start-contact refusals; (c) %d #247 start-exemption pairs'
      % (len(rows_a), len(refusals), len(c_rows)))
