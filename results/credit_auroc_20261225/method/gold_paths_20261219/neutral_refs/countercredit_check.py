"""Recount archived labels only. No model, refitting, pair selection or new threshold."""
from csv import DictReader
from pathlib import Path
from collections import Counter
from math import isclose

base = Path(__file__).resolve().parent
archive = base.parents[2] / "ideaspark_run/condition-continue-credit/cc_counter_window_20261213/annotated.csv"
with archive.open() as f:
    rows = list(DictReader(f))
assert len(rows) == 512
for r in rows:
    d, e, e1, eps = map(float, (r['D'], r['E'], r['E1'], r['eps']))
    eligible = r['support'] == 'True'
    assert eligible
    assert (d > eps) == bool(int(r['Dpass']))
    assert (e > eps) == bool(int(r['Epass']))
    assert (d > eps and e > eps) == bool(int(r['verified']))
    assert (d > eps and e1 > eps) == bool(int(r['one']))
for name, group in [('all',rows), ('correct',[r for r in rows if int(r['Y'])])]:
    n = len(group)
    candidates = sum(int(r['Dpass']) for r in group)
    print(name, n, 'D passes', candidates, 'D+E passes',sum(int(r['verified']) for r in group))
    print('logical requests, full vs D first', 5*n, 2*n+3*candidates)
    print('K3,K1 label counts', sorted(Counter((r['verified'],r['one']) for r in group).items()))
with (base/'turns.csv').open() as f:
    t = next(r for r in DictReader(f) if r['arm']=='SG51' and r['uid'].endswith(':138') and 'tree' in r['uid'].lower() and r['k']=='2')
s, g = map(float, (t['S'],t['raw_change']))
assert isclose(s-g,float(t['delta_D']))
print(t['arm'],t['uid'],t['k'],'delta M, delta G, delta D', s,g,s-g)
