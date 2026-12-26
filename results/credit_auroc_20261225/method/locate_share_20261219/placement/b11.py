"""Join existing B11 paths and archived diagnostic tags. No model calls."""
from pathlib import Path
import csv,json,gzip
from collections import Counter,defaultdict
here=Path(__file__).resolve().parent
root=here.parents[2]/'ideaspark_run/condition-continue-credit/sg51_mentor_20261219/raw'
prior=here.parents[1]/'premise_audit_20261219'
D=json.load(gzip.open(prior/'cache.gz'))
tags={(d['uid'],d['arm']):d for d in csv.DictReader((prior/'trajectories.csv').open(encoding='utf-8-sig'))}
case={x['uid']:x for x in map(json.loads,next(root.glob('eval*/cases.jsonl')).open())}
assert len(D)==8296 and D.keys()==case.keys()
data=defaultdict(Counter)
for arm,f in [('B51','B51.json'),('SG51','SG51_B11.json')]:
    vals=json.loads((root/f).read_text())
    assert vals.keys()==D.keys()
    for u,r in vals.items():
        h=D[u][arm]; d=tags[u,arm]
        assert int(d['y'])==h['y']==r['correct'] and int(d['crops'])==h['n']==r['crops']
        assert r['end']==h['end']
examples=[]
with (here/'b11.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow(['uid','bench','B51_crops','SG51_crops','B51_y','SG51_y','B51_primary','SG51_primary','B51_ref','B51_submitted','SG51_submitted'])
    for u in sorted(D):
        b,s=[D[u][k] for k in ['B51','SG51']]
        bt,st=tags[u,'B51'],tags[u,'SG51']
        bench=case[u]['benchmark']
        w.writerow([u,bench,b['n'],s['n'],b['y'],s['y'],bt['primary'],st['primary'],bt['ref'],bt['submitted'],st['submitted']])
        if b['n']<=s['n']:continue
        for k in ['all',bench]:
            for v in ['fewer', 'multi_one' if b['n']>=2 and s['n']==1 else 'other_fewer']:
                q=data[k+'/'+v];q['n']+=1;q['gain']+=s['y']>b['y'];q['loss']+=s['y']<b['y']
                if s['y']<b['y']:q['loss_'+st['primary']]+=1
                if s['y']>b['y']:q['gain_'+bt['primary']]+=1
        if bench in ('o3bench','hrbench_8k','mmmu_pro') and b['y']!=s['y'] and b['end']==s['end']=='answer':
            examples.append(dict(uid=u,question=case[u]['question'],ref=bt['ref'],B=b,S=s))
assert data['all/fewer']['loss']==476 and data['all/fewer']['gain']==440
(here/'b11.json').write_text(json.dumps(data,indent=1))
with gzip.open(here/'examples.json.gz','wt') as f:json.dump(examples,f,ensure_ascii=False)
for k in ['all/fewer','all/multi_one','o3bench/fewer','hrbench_8k/fewer','mmmu_pro/fewer']:print(k,dict(data[k]))
print(len(examples))
