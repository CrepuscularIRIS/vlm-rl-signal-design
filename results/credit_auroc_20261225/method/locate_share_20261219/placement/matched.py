"""Accounting controls only. Keep the K0 mean/SD fixed for all variants."""
import gzip,json,math,csv
from pathlib import Path
from collections import Counter, defaultdict
from itertools import groupby
here=Path(__file__).resolve().parent
root=here.parents[2]/'ideaspark_run/condition-continue-credit/sg51_mentor_20261219'
file=next((root/'raw/formal_v1_grpo').glob('signed*/cost_rollouts.jsonl'))
mix=Counter(); tally=defaultdict(Counter)
def add(name,base,z):
    a=tally[name];a['n']+=1
    for loc,v in zip(('prev','now','next'),z):
        a[loc+'_pos']+=int(base+v>0);a[loc+'_z']+=v
    a['abs']+=sum(map(abs,z))
for x in map(json.loads,gzip.open(here/'paths.jsonl.gz')):
    if 'added' in x['labels']:mix[x['qid'].split(':')[1]]+=1
def read():
    for x in map(json.loads,file.open()):
        if x['step']>1:yield x
for _,rows in groupby(read(),key=lambda x:(x['step'],x['uid'])):
    batch=list(rows);assert len(batch)==8
    wins=sum(int(x['Y']) for x in batch)
    fw=[x for x in batch if x.get('fw')]
    if not fw:continue
    for x in fw:
        g=x['fw']['gold']
        h=g if x['kind']=='G2' else list(map(math.log,g))
        x['s']=[b-a for a,b in zip(h,h[1:])]
    v=[a for x in fw for a in x['s']]
    mu=math.fsum(v)/len(v);sd=math.sqrt(math.fsum((t-mu)**2 for t in v)/len(v))
    for x in fw:
        f=x['fw'];g=f['gold'];s=x['s'];base=f['base']
        tau=.06209738914294238 if x['kind']=='G2' else .01
        for j in range(1,len(s)-1):
            u=g[j+1]-g[j];w=g[j+1]-g[j-1]
            if abs(g[j]-g[j-1])>tau or u<=tau or w<=tau:continue
            delta=s[j]*min(.25*w/u,.5)
            # Each event in isolation. No simultaneous redistribution at other windows.
            for key in ['all','old' if f['share'][j-1] else 'added','mixed_loss' if 0<wins<8 and not x['Y'] else 'rest']:
                for label,d in [('now',[0,0,0]),('prev',[delta,-delta,0]),('next',[0,-delta,delta])]:
                    z=[max(-5,min(5,(a+b-mu)/(sd+1e-6))) for a,b in zip(s[j-1:j+2],d)]
                    add(key+'/'+label,base,z)
assert tally['all/now']['n']==4542 and tally['added/prev']['n']==1248
assert sum(mix.values())==1835
(here/'matched.json').write_text(json.dumps(dict(sources=mix,placement=tally),indent=1))
for k,x in tally.items():print(k,x['n'],*[x[t+'_pos'] for t in ('prev','now','next')],round(x['abs']/x['n'],3))
