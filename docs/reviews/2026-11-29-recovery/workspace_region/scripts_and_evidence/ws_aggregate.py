import json, glob, sys, collections
tag = sys.argv[1] if len(sys.argv) > 1 else ''
src = sys.argv[2] if len(sys.argv) > 2 else 'ws_out'
order = [l.split()[2] for l in open('starts.txt')]
runs = {}
for lab in order:
    try: runs[lab] = json.load(open('%s/%s_A%s.json' % (src, lab, tag)))
    except Exception: pass
def pct(x): return '%5.1f' % (100 * x)
print('# per start: candidates (first three + best) A=committed plan, workspace partition, bound a over INSIDE points')
for lab, r in runs.items():
    att = r['attempts'][0]; cs = att['candidates']
    if not cs: print('%-13s no candidate passed the model check' % lab); continue
    print('%-13s N=%d' % (lab, len(cs)))
    inside = [e for e in cs if not e['refused_at_look_plan']]
    best = min(cs, key=lambda e: (e['A']['inside'].get('shadow_fraction', 9) + (1 if e['A']['inside']['refused_by'] == 'coverage' else 0)))
    show = cs[:3] + ([best] if best not in cs[:3] else [])
    for e in show:
        a = e['A']['inside']; n = max(a['n_inside'], 1)
        print('   %-38s in-ws %s%%  of inside: seen %s%% shadow %s%% env %s%% oof %s%% -> %s %s%s' % (
            e['id'][:38], pct(a['share_inside']), pct(a['seen_inside'] / n), pct(a['exempt'] / n), pct(a['env'] / n), pct(a['oof'] / n), a['action'], a['refused_by'],
            ' (refused at look plan)' if e['refused_at_look_plan'] else ''))
print()
print('# per start summary (workspace H = %.3f m above the table surface, table footprint)' % list(runs.values())[0]['workspace']['height'])
tot = collections.Counter()
for lab, r in runs.items():
    att = r['attempts'][0]; cs = att['candidates']
    if not cs: print('%-13s -- no candidate (rule 4 at the start)' % lab); tot['nocand'] += 1; continue
    pa_in = [e['id'] for e in cs if e['A']['inside']['action'] == 'proceed' and not e['refused_at_look_plan']]
    pa_all = [e['id'] for e in cs if e['A']['all']['action'] == 'proceed' and not e['refused_at_look_plan']]
    pb_in = [e['id'] for e in cs if e['B']['inside']['action'] == 'proceed']
    pb_all = [e['id'] for e in cs if e['B']['all']['action'] == 'proceed']
    fl = ''
    for a in r['attempts']:
        if a.get('flight'): fl += ' flew %s -> %s' % (a['runner_takes'], 'ARRIVED' if a['flight']['arrived'] else 'STOP ' + str(a['flight']['stop_reason']))
    print('%-13s N=%2d | A-inside proceed %2d | A-all %2d | B-inside %2d | B-all %2d | takes %s |%s final %s %s' % (lab, len(cs), len(pa_in), len(pa_all), len(pb_in), len(pb_all), att['runner_takes'], fl, r['final_posture'], r['recovered_by']))
    tot['A_in'] += bool(pa_in); tot['A_all'] += bool(pa_all); tot['B_in'] += bool(pb_in); tot['B_all'] += bool(pb_all); tot['n'] += 1
print(dict(tot))
print()
print('# height sensitivity: starts (of %d with candidates) with a proceeding look, variant|footprint|H  [bound a over inside | over all]' % tot['n'])
keys = collections.OrderedDict()
for lab, r in runs.items():
    for e in r['attempts'][0]['candidates']:
        for k in e['sens']: keys[k] = 1
for k in keys:
    cnt_in = cnt_all = 0; shares = []
    for lab, r in runs.items():
        cs = r['attempts'][0]['candidates']
        if not cs: continue
        ok_in = any(e['sens'].get(k, {}).get('inside', ['x'])[0] == 'proceed' and not (k.startswith('A') and e['refused_at_look_plan']) for e in cs)
        ok_all = any(e['sens'].get(k, {}).get('all', ['x'])[0] == 'proceed' and not (k.startswith('A') and e['refused_at_look_plan']) for e in cs)
        cnt_in += ok_in; cnt_all += ok_all
    print('%-16s %2d | %2d' % (k, cnt_in, cnt_all))
