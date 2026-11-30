import json, collections
old = {}
for lab in [l.split()[2] for l in open('starts.txt')]:
    try: old[lab] = [c['id'] for c in json.load(open('out/%s.json' % lab))['candidates']]
    except Exception: old[lab] = []
order = [l.split()[2] for l in open('starts.txt')]
lines = ['# per start, per candidate (proposal order): look under the line-of-sight planner and the robot-shadow decision', '',
         '| start | rank | candidate | poses | coverage % | exempt (n, %) | env/oof | refused by | bound b cells (hypothetical if refused earlier) |', '|---|---|---|---|---|---|---|---|---|']
summ = ['| start | passing model check | refused at plan (look framing) | looks | proceed | refused bound a | refused coverage | refused bound b | lowest exempt % (candidate) | runner takes | outcome |', '|---|---|---|---|---|---|---|---|---|---|---|']
tot = collections.Counter(); minfrac = []
for lab in order:
    r = json.load(open('out4/%s.json' % lab)); att = r['attempts'][0]; props = att['proposals']
    model_pass = old[lab]
    here = [e['id'] for e in props]
    plan_refused = [c for c in model_pass if c not in here]
    for e in props:
        a = e['look']; bb = a.get('bound_b') or {}
        cells = ','.join('%s:%s' % (c, v) for c, v in (bb.get('cell_verdicts') or {}).items()) if bb else ''
        lines.append('| %s | %d | %s | %d | %.1f | %d (%.2f) | %d/%d | %s | %s |' % (lab, e['rank'], e['id'], a['poses'], 100 * a['coverage'], a['exempt'], 100 * a['fraction'],
                     a['blocked_by_environment'], a['out_of_frame'], a['refused_by'] or 'PROCEED', cells))
    if not props and not model_pass:
        summ.append('| %s | 0 (all %d refused by the model check) | - | - | - | - | - | - | - | - | stuck, no proposal |' % (lab, len(att['refused']))); continue
    c = collections.Counter(e['look']['refused_by'] or 'proceed' for e in props)
    exe = [e for e in props if e['look']['blocked_by_environment'] == 0 and e['look']['out_of_frame'] == 0]
    lo = min(exe, key=lambda e: e['look']['fraction']) if exe else None
    if lo: minfrac.append((100 * lo['look']['fraction'], lab, lo['id']))
    summ.append('| %s | %d | %d | %d | %d | %d | %d | %d | %s | %s | %s |' % (lab, len(model_pass), len(plan_refused), len(props), c['proceed'], c['bound_a'], c['coverage'], c['bound_b'],
                ('%.2f (%s)' % (100 * lo['look']['fraction'], lo['id']) if lo else '-'), att['runner_takes'],
                ('recovered by %s, final %s' % (r['recovered_by'], r['final_posture'])) if r['recovered_by'] else ('STUCK (no look proceeds)' if att['runner_takes'] is None else 'flew; final %s' % r['final_posture'])))
    for e in props: tot[e['look']['refused_by'] or 'proceed'] += 1
open('table_new.md', 'w').write('\n'.join(lines) + '\n'); open('summary_new.md', 'w').write('\n'.join(summ) + '\n')
print('\n'.join(summ)); print(dict(tot)); print(sorted(minfrac))
