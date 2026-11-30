import json
cases = []
order = [l.split()[2] for l in open('starts.txt')]
for lab in order:
    old = {c['id']: c for c in json.load(open('out/%s.json' % lab))['candidates']}
    new = json.load(open('out4/%s.json' % lab))['attempts'][0]['proposals']
    for e in new:
        o = old.get(e['id'])
        if o is None: continue
        cases.append(dict(start=lab, candidate=e['id'], points=o['points'],
                          framing_truth_coverage=o['a']['coverage'], framing_poses=len(o['a']['poses']),
                          los_truth_coverage=e['look']['coverage'], los_poses=e['look']['poses']))
doc = dict(input_source='sim_truth',
           provenance=('Offline physics world (SimulationCore on FWDCenterLabSivaPool, calibration_measured_2026_08_27, zoom OUT), '
                       '22 starts of A1/A2 settled as in the stage A evaluation.  framing_*: the framing planner\'s poses graded by line of '
                       'sight (look_coverage/out); los_*: the line-of-sight planner\'s poses graded the same way with the same candidates '
                       '(look_coverage/out4).  Scripts (lookloop.py, lookworld.py, make_fixture.py) are kept with the 2026-11-30 look-rule re-run.'),
           cases=cases)
json.dump(doc, open('<repo>/tests/fixtures/look_los_cases.json', 'w'), indent=1, sort_keys=True)
import statistics
d = [c['los_truth_coverage'] - c['framing_truth_coverage'] for c in cases]
print(len(cases), 'mean delta %.4f min %.4f max %.4f' % (statistics.mean(d), min(d), max(d)), 'worse by >0.5pt:', sum(1 for x in d if x < -0.005), 'better by >0.5pt:', sum(1 for x in d if x > 0.005))
