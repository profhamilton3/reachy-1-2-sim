import json, glob, os, collections
rs = {}
for f in sorted(glob.glob('out/*.json')):
    r = json.load(open(f)); rs[r['label']] = r
order = [l.split()[2] for l in open('starts.txt')]
rs = collections.OrderedDict((k, rs[k]) for k in order if k in rs)
pct = lambda x: '%5.1f' % (100 * x)
lines = ['# per-start, per-candidate table (a = current plan_look poses graded by line of sight; b = greedy <=4 poses 5deg+1deg refinement; c = union over all evaluated poses)', '',
         '| start | rank | candidate | pts | excl | (a) seen % | a poses | (b) seen % | b poses | (c) upper bound % | neck unseen-by-geometry |', '|---|---|---|---|---|---|---|---|---|---|---|']
summ = ['# per-start summary', '', '| start | passing cands | best (a) % | best (b) % | best (c) % | cands with (b)=100% | cands with (c)=100% |', '|---|---|---|---|---|---|---|']
for lab, r in rs.items():
    cs = r['candidates']
    if not cs:
        summ.append('| %s | 0 | - | - | - | 0 | 0 |' % lab); continue
    for c in cs:
        lines.append('| %s | %d | %s | %d | %d | %s | %d | %s | %d | %s | %d |' % (
            lab, c['rank'], c['id'], c['points'], c['excluded_in_start_volume'], pct(c['a']['coverage']), len(c['a']['poses']),
            pct(c['b']['coverage']), len(c['b']['poses']), pct(c['c']['upper_bound']), c['points'] - c['c']['upper_bound_seen']))
    summ.append('| %s | %d | %s | %s | %s | %d | %d |' % (lab, len(cs), pct(max(c['a']['coverage'] for c in cs)), pct(max(c['b']['coverage'] for c in cs)),
                pct(max(c['c']['upper_bound'] for c in cs)), sum(c['b']['proceeds'] for c in cs), sum(c['c']['upper_bound'] >= 1.0 for c in cs)))
open('table.md', 'w').write('\n'.join(lines) + '\n'); open('summary.md', 'w').write('\n'.join(summ) + '\n')
# rules
rn = list(next(iter(rs.values()))['candidates'][0]['rules'].keys())
rl = ['# rules: number of passing candidates (of N) whose look would PROCEED if the exemption were admitted', '', '| start | N | ' + ' | '.join(rn) + ' |', '|---|---|' + '---|' * len(rn)]
for lab, r in rs.items():
    cs = r['candidates']
    if not cs:
        rl.append('| %s | 0 |' % lab + ' - |' * len(rn)); continue
    rl.append('| %s | %d | ' % (lab, len(cs)) + ' | '.join(str(sum(c['rules'][n]['proceeds'] for c in cs)) for n in rn) + ' |')
open('rules.md', 'w').write('\n'.join(rl) + '\n')
print(open('summary.md').read()); print(open('rules.md').read())
