"""Independent aggregation of balanced physical choices and display-position effects."""
from analysis import *
from collections import defaultdict
ds=load()
assert len(ds)==1668
out=[]
for idx,(j,a,b) in enumerate(pairs):
    z={'j':j,'uid':qs[j]['uid'],'i':idx}
    for k in [0,1]:
        for c in ['real','blur']:
            key=('pick',idx,k,c); vals=[s.strip().upper() for s in ds[key]['draws']]
            z[c+str(k)]=mean(1 if t=='A' else 0 if t=='B' else .5 for t in vals)
    for c in ['real','blur']:
        z[c+'_A']=(z[c+'0']+z[c+'1'])/2
        z[c+'_phys']=(1+z[c+'0']-z[c+'1'])/2
        z[c+'_gconsistent']=int(ds['pick',idx,0,c]['greedy']!=ds['pick',idx,1,c]['greedy'])
    z['posDiff']=z['real_A']-z['blur_A']
    z['physDiff']=z['real_phys']-z['blur_phys']
    z['posSquared']=z['posDiff']**2
    z['physSquared']=z['physDiff']**2
    # Same distinct-draw pairs as S. Off-diagonal products remove sample variance.
    def delta(k):
        return [int(a=='A')-int(b=='A') for a,b in zip(ds['pick',idx,k,'real']['draws'],ds['pick',idx,k,'blur']['draws'])]
    assert all(t in ['A','B'] for c in ['real','blur'] for k in [0,1] for t in ds['pick',idx,k,c]['draws'])
    def square(v):
        return mean(v[x]*v[y] for x in range(4) for y in range(4) if x!=y)
    z['posAdj']=square([(x+y)/2 for x,y in zip(delta(0),delta(1))])
    z['physAdj']=square([(x-y)/2 for x,y in zip(delta(0),delta(1))])
    out.append(z)
by=[]
for j,q in enumerate(qs):
    vals=[r for r in out if r['j']==j]
    by.append({k:mean(r[k] for r in vals) for k in vals[0] if k not in ['j','uid','i']})
result=conf(by,['real_A','blur_A','posDiff','real_gconsistent','blur_gconsistent','posAdj','physAdj'])
print(result)
scores=list(csv.DictReader(open('pairs.csv')))
for r,s in zip(out,scores,strict=True):
    assert abs(float(s['L'])-r['physDiff']*(float(s['QA'])-float(s['QB'])))<1e-10
    assert abs(r['posAdj']+r['physAdj']-float(s['S']))<1e-10
    for k in ('pR','pC','QA','QB','VR','VC','valid'):
        assert 0<=float(s[k])<=1
    q=qs[r['j']]
    for name in ['real','blur','overview']:assert Path(q[name]).is_file()
for v in acts.values():
    for name in ['marked','tile']:assert Path(v[name]).is_file()
print('Panel, files, ordered decomposition and L identity OK')
result['choices']=dict(Counter(t for k,r in ds.items() if k[0]=='pick' for t in r['draws']))
result['short_clip_check']=[str(k) for k,r in ds.items() if k[0]=='read' and any(len(t)>45 for t in r['draws'])]
result['ctrl_tie']=[]
for j,q in enumerate(qs):
    v=[k[-1] for k in ds if k[0]=='ctrl' and k[1]==j]
    if sum(v)!=1: result['ctrl_tie'].append(j)
print(result['choices'],result['ctrl_tie'])
assert not result['ctrl_tie']
save('order.csv',out)
Path('checks.json').write_text(json.dumps(result,indent=2)+'\n')
