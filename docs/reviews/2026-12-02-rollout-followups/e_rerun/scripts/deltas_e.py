"""#248b E1-E4: the learning-mode live runs against this PR's own before the owner decisions
(usage: deltas_e.py NEW_ROOT OUT.md; NEW_ROOT holds live_learning/).  The old side is
`docs/reviews/2026-12-02-rollout-followups/live_learning` (PR #257 at f8fb0f1).  For A1-A3: runs
recovered, flights flown and stopped, override flights, and in A3 the cube's displacement per
override flight, the runs with the board disturbed and the board warning the card showed.
Everything is counted from the raw per-run records, never from a summary."""
import glob, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
REVIEWS = os.path.abspath(os.path.join(HERE, '..', '..'))
OLD = os.path.abspath(os.path.join(HERE, '..', '..'))   # this PR's live_learning before E1-E4
NEW = sys.argv[1]
RULES = ['rollout_start_contact', 'rollout_new_contact', 'rollout_object_moved',
         'rollout_incomplete', 'rollout_flight_stop']


def runs(root, mode):
    out = {}
    for f in sorted(glob.glob(os.path.join(root, 'live_%s' % mode, '*_seed*.json'))):
        d = json.load(open(f))
        out[(d['scenario'], d['seed'])] = d
    return out


def count(run):
    c = dict(recovered=bool(run.get('recovered')), by=run.get('recovered_by'), flights=0, stopped=0,
             refused_before=0, override_flights=0, refused={r: 0 for r in RULES}, offered_with_stop=0,
             returns=0, cube_mm=[], board_disturbed=False, warned=0, warned_objs=[], plans=len(run.get('plans') or []))
    for p in run.get('plans') or []:
        ro = p.get('rollout') or {}
        for x in ro.get('refused_by_rollout') or []:
            for r in set(x.get('rules') or []):
                if r in c['refused']:
                    c['refused'][r] += 1
        for r in (ro.get('proposals') or {}).values():
            if r and r.get('predicted_flight_stop'):
                c['offered_with_stop'] += 1
    for a in run.get('attempts') or []:
        fl = a.get('flight') or {}
        c['returns'] += len(a.get('returns_to_card') or [])
        if 'the physics rollout refuses it now' in str(fl.get('detail') or ''):
            c['refused_before'] += 1
            continue
        if a.get('confirm_http') is not None and a.get('error') and not fl:
            continue
        c['flights'] += 1
        if a.get('override'):
            c['override_flights'] += 1
            cons = a.get('consequences') or {}
            disp = cons.get('object_displacement_m') or {}
            if disp:
                c['cube_mm'].append(round(1000.0 * max(disp.values()), 1))
            c['board_disturbed'] = c['board_disturbed'] or bool(cons.get('board_disturbed'))
            bw = a.get('board_warning') or {}
            if bw.get('predicted_board_disturbed'):
                c['warned'] += 1
                c['warned_objs'].append(bw.get('line'))
        if not a.get('arrived'):
            c['stopped'] += 1
    return c


def table(mode):
    old, new = runs(OLD, mode), runs(NEW, mode)
    lines = ['### %s mode' % mode, '',
             '| | PR #257 before E1-E4 | with E1-E4 |', '|---|---|---|']
    for scen in ('A1', 'A2', 'A3'):
        o = [count(r) for (s, _), r in sorted(old.items()) if s == scen]
        n = [count(r) for (s, _), r in sorted(new.items()) if s == scen]

        def agg(cs):
            if not cs:
                return None
            by = {}
            for c in cs:
                if c['recovered']:
                    k = 'override' if c['by'] == 'override' else 'proposal'
                    by[k] = by.get(k, 0) + 1
            refused = {r: sum(c['refused'][r] for c in cs) for r in RULES}
            return dict(runs=len(cs), recovered=sum(c['recovered'] for c in cs),
                        by_proposal=by.get('proposal', 0), by_override=by.get('override', 0),
                        flights=sum(c['flights'] for c in cs), stopped=sum(c['stopped'] for c in cs),
                        refused_before=sum(c['refused_before'] for c in cs),
                        override_flights=sum(c['override_flights'] for c in cs),
                        extra_override=sum(max(0, c['override_flights'] - 1) for c in cs),
                        refused=refused, offered_with_stop=sum(c['offered_with_stop'] for c in cs),
                        returns=sum(c['returns'] for c in cs),
                        cube_mm=[x for c in cs for x in c['cube_mm']],
                        board=sum(c['board_disturbed'] for c in cs),
                        warned=sum(c['warned'] for c in cs),
                        warned_runs=sum(1 for c in cs if c['warned']))
        A, B = agg(o), agg(n)

        def cell(a, key, fmt='%s'):
            return '-' if a is None else fmt % a[key]
        lines.append('| **%s** recovered | %s/%s | %s/%s |' % (scen, cell(A, 'recovered'), cell(A, 'runs'),
                                                              cell(B, 'recovered'), cell(B, 'runs')))
        for label, key in (('by a proposal', 'by_proposal'), ('by the override', 'by_override'),
                           ('flights flown', 'flights'), ('stopped in flight', 'stopped'),
                           ('refused before they moved', 'refused_before'),
                           ('override flights', 'override_flights'),
                           ('extra override flights (beyond the first of a run)', 'extra_override'),
                           ('proposals offered with a predicted flight stop', 'offered_with_stop'),
                           ('returns to the card', 'returns')):
            lines.append('| %s: %s | %s | %s |' % (scen, label, cell(A, key), cell(B, key)))
        for r in RULES:
            lines.append('| %s: refused by `%s` | %s | %s |' % (
                scen, r, '-' if A is None else A['refused'][r], '-' if B is None else B['refused'][r]))
        if scen == 'A3':
            lines.append('| A3: cube moved per override flight (mm) | %s | %s |' % (
                A and A['cube_mm'], B and B['cube_mm']))
            lines.append('| A3: runs with the board disturbed | %s | %s |' % (A and A['board'], B and B['board']))
            lines.append('| A3: override flights whose card showed the board warning | %s | %s |' % (
                A and A['warned'], B and B['warned']))
            lines.append('| A3: runs whose card showed the board warning | %s | %s |' % (
                A and A['warned_runs'], B and B['warned_runs']))
    per = ['', '| run | PR #257 before E1-E4 | with E1-E4 |', '|---|---|---|']
    for key in sorted(set(old) | set(new)):
        def one(d):
            if key not in d:
                return '-'
            c = count(d[key])
            return '%s%s; %d flight(s), %d stopped, %d refused before moving%s' % (
                'recovered' if c['recovered'] else 'STUCK', (' by ' + str(c['by'])) if c['by'] else '',
                c['flights'], c['stopped'], c['refused_before'],
                ('; cube %s mm' % c['cube_mm']) if c['cube_mm'] else '') + ('; warned %d' % c['warned'] if c['warned'] else '')
        per.append('| %s s%s | %s | %s |' % (key[0], key[1], one(old), one(new)))
    return '\n'.join(lines + per) + '\n'


out = '# #248b E1-E4 live runs against this PR before them (learning mode)\n\n' + table('learning')
open(sys.argv[2], 'w').write(out)
print(out[:3000])
