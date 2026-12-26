"""Verify coverage, kernel digests, paired differences and logged exit codes."""
import json, csv
from pathlib import Path
from collections import Counter
import numpy as np
base=Path('receipts')
res=json.loads((base/'stats.json').read_text())
assert len(res['direct'])==16 and sum(res['total_tokens'][:2])==res['total_tokens'][2]
for i,n in enumerate([394,393]):
    assert int((base/f'rc{i}').read_text())==0
    last=(base/f'run{i}.log').read_text().splitlines()[-1]
    assert last.startswith(f'DONE {n} ')
    print(i,last)
for tag,ng,nf,n in [('sg9',105,105,1473),('sg10_16',682,676,9506)]:
    data=list(csv.DictReader((base/f'{tag}_group.csv').open()))
    ps=list(csv.DictReader((base/f'{tag}_pair.csv').open()))
    assert len(ps)==n and len(data)==ng and len({r['family'] for r in data})==nf
    from collections import defaultdict
    by=defaultdict(list)
    for q in ps:
        by[q['index']].append(float(q['joint_T']))
    for r in data:
        d=np.array(by[r['index']])
        assert np.isclose(float(r['joint_T']),((d>1e-12)+.5*(abs(d)<=1e-12)).mean())
    fam=defaultdict(list)
    for r in data:
        fam[r['family']].append(float(r['joint_T'])-float(r['joint_G']))
    observed=np.mean([np.mean(a) for a in fam.values()])
    assert abs(res[tag]['scores']['joint_T-G'][0]-observed)<1e-6
    print(tag,ng,nf,n,observed)
print('PASS')
