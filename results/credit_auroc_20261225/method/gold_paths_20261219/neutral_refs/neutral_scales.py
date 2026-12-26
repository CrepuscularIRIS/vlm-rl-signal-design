"""Descriptive only. Reuse old B16 bands for counting; no optimization or model calls."""
import csv, gzip
from pathlib import Path
from collections import defaultdict
from statistics import mean
from math import isclose
here=Path(__file__).resolve().parent
with gzip.open(here.parent/'B16.csv.gz','rt') as f:
    paths=list(csv.DictReader(f))
assert len(paths)==1197
def describe(name,seq):
    rows=[]
    for family,m,tau in seq:
        diff=[b-a for a,b in zip(m,m[1:])]
        L=sum(map(abs,diff))
        net=m[-1]-m[0]
        assert isclose(sum(diff),net,abs_tol=1e-10)
        rows.append(dict(family=family,small=abs(net)<=tau,flip=net*(m[-1]-m[1])<0 and abs(m[-1]-m[1])>tau,
                     mixed=max(diff)>tau and min(diff)<-tau,
                     opposite=sum(abs(d) for d in diff if d*net<0)/L if L else 0,
                     rebound=any(m[k]-m[k-1]>tau and m[k]<=max(m[:k]) for k in range(2,len(m)))))
    clear=[r for r in rows if not r['small']]
    print(name,'multi',len(rows),'families',len(set(r['family'] for r in rows)),'net within band',len(rows)-len(clear),'clear',len(clear))
    for label,part in [('clear',clear),('all',rows)]:
        print(label,'mixed',sum(r['mixed'] for r in part),'rebound below or at peak',sum(r['rebound'] for r in part))
    print('clear: opposite direction share %.4f, reversed vs clear post-first'%mean(r['opposite'] for r in clear),sum(r['flip'] for r in clear))
for kind in ['G2','G4']:
    describe('B16 '+kind,[(p['family'],[float(p['m'+str(k)]) for k in range(int(p['n'])+1)],float(p['tau'])) for p in paths if p['kind']==kind and int(p['n'])>=2])
data=defaultdict(list)
with (here/'turns.csv').open() as f:
    for r in csv.DictReader(f):
        m=data[r['family'],r['arm'],r['uid']]
        if not m: m.append(float(r['G0']))
        assert len(m)==int(r['k'])
        m.append(float(r['M']))
assert len(data)==96
describe('3-arm common failures',[(key[0],m,.05) for key,m in data.items() if len(m)>2])
