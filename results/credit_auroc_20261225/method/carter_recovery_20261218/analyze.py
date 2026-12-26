import csv,json
from pathlib import Path
import numpy as np
from carter_reference import Path as Traj,advantage
root=Path(__file__).resolve().parent
def load(p):return list(map(json.loads,(root.parent/p).open()))
data=load('probe_suite_20261218/scores.jsonl')
def row(d):
    obs=d['actual']; assert len(obs)==8 and len(d['forced'])==4
    z=sum(d['forced'])
    good=[int(n) for n,y in obs if y]
    plus=[n for n in good if n>0]
    fail=[n for n,y in obs if n>0 and not y]
    qs=[Traj(int(y),int(n)) for n,y in obs]
    aa=advantage(qs,guided=True).auxiliary
    ea=advantage(qs,guided=False).auxiliary
    active=lambda x:int(max(map(abs,x))>1e-9)
    assert active(aa)==int(0 in good and bool(plus))
    assert active(ea)==int(len(set(good))>1)
    assert all(aa[i]==ea[i]==0 for i,(n,y) in enumerate(obs) if not y)
    return dict(model=d['model'],key=d['key'],source=d['source'],family=d['family'],f4=z,retry=int(bool(d['retry'])),
        callrate=sum(n>0 for n,y in obs)/8,avg=np.mean([n for n,y in obs]),variance=np.var([n for n,y in obs]),
        success=len(good),with_image=len(plus),fail_image=len(fail),mixed=int(0<len(good)<8),
        both=int(bool(plus and fail)),anyC=int(bool(plus)),oneC=int(len(plus)==1),oneY=int(len(good)==1),
        anyY=int(bool(good)),all_cont=int(len(plus)+len(fail)==8),AA=active(aa),EA=active(ea),
        EA_C=int(len(set(plus))>1),direct_only=int(bool(good) and not plus),
        exact_n_opposite=int(bool(set(plus)&set(fail))))
rows=[row(d) for d in data if d['model'] in ('B','A','SFT')]
with (root/'rows.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def report(z):
    assert len(z)==len(set(r['family'] for r in z))
    a=dict(n=len(z))
    bs=np.random.default_rng(20261218).integers(len(z),size=(10000,len(z)))
    for k in list(z[0])[6:]:
        v=np.array([r[k] for r in z],float)
        a[k]=dict(total=v.sum(),mean=v.mean(),ci=np.quantile(v[bs].mean(1),[.025,.975]).tolist())
    return a
results={}
for tag in ('SFT','A','B'):
    r=[v for v in rows if v['model']==tag]
    assert len(r)==152
    for label,subset in [('all',r),('easy',[x for x in r if x['f4']>=3]),('mid',[x for x in r if x['f4'] in (1,2)]),('hard',[x for x in r if x['f4']==0]),('hardClean',[x for x in r if x['f4']==0 and not x['retry']])]:
        a=results[tag+'_'+label]=report(subset)
        print(tag,label,a['n'],round(a['callrate']['mean'],3),round(a['avg']['mean'],3),*[int(a[k]['total']) for k in ('anyY','oneY','mixed','anyC','oneC','both','AA','EA','EA_C','exact_n_opposite')])
paths=[x for x in load('commit_attention_20261218/paths.jsonl') if x['uid']=='P2:zwz2:zwz2_14455']
print('example',[(x['slot'],x['T'],x['Y']) for x in paths])
assert sum(x['Y'] for x in paths)==3
for guided in [True,False]:
    ex=advantage([Traj(int(x['Y']),x['T']) for x in paths],guided=guided)
    print(guided,[(x['slot'],ex.auxiliary[i]) for i,x in enumerate(paths) if x['Y']])
(root/'metrics.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
