import json, os, sys
LC = '<scratch>/lookcov'
PR = '<scratch>/prod'
order = [l.split()[2] for l in open(LC + '/starts.txt')]
def flights_h(r):
    out = []
    for a in r['attempts']:
        if a.get('flight'):
            out.append('%s:%s' % (a['runner_takes'].replace('retreat:joint:', 'rj:').replace('reseat:', 'rs:'), 'ARR' if a['flight']['arrived'] else 'STOP'))
    return ' > '.join(out) or '-'
def old_recovered(r):
    # the harness rule of ws_outk, restated by the scenario tool's rule: arrived + rest/present
    return bool(r.get('recovered_by')) and r['final_posture'] in ('rest', 'present')
rows = []; n_old = n_new = 0; diffs = []
for lab in order:
    try: new = json.load(open('%s/out/%s_prod.json' % (PR, lab)))
    except Exception: rows.append((lab, 'MISSING')); continue
    old = json.load(open('%s/ws_outk/%s_A_k05.json' % (LC, lab)))
    o_rec = old_recovered(old); n_rec = new['recovered']
    n_old += o_rec; n_new += n_rec
    oc = old['attempts'][0]['candidates']
    o_proc = sum(1 for e in oc if e['A']['inside']['action'] == 'proceed' and not e['refused_at_look_plan']) if oc else None
    np_ = new['attempts'][0]['proposals']
    n_proc = sum(1 for e in np_ if e['action'] == 'proceed') if np_ else None
    n_in = np_[0]['inside'] if np_ else None
    o_fl = flights_h(old) if oc else 'no candidate'
    n_fl = flights_h(new) if np_ else 'no proposal'
    same = (o_rec == n_rec)
    rows.append((lab, 'rec' if o_rec else 'STUCK', 'rec' if n_rec else 'STUCK', o_proc, n_proc, o_fl, n_fl, same))
    if not same or o_fl != n_fl or o_proc != n_proc: diffs.append(rows[-1])
print('%-13s | ws_outk | product | proceed old/new | flights old | flights new' % 'start')
for r in rows:
    if len(r) == 2: print(r); continue
    print('%-13s | %-7s | %-7s | %3s / %-3s | %s | %s %s' % (r[0], r[1], r[2], r[3], r[4], r[5], r[6], '' if r[7] else '  <-- recovery differs'))
print('recovered: ws_outk %d, product %d (of %d)' % (n_old, n_new, len(order)))
print('rows differing in outcome, proceed count or flights: %d' % len(diffs))
