"""Post-hoc counts only. No model fits, policy changes, or filtering on Y."""
from pathlib import Path
from collections import defaultdict,Counter
import gzip,json
P=Path(__file__).resolve().parent
D=P.parents[1]/'ideaspark_run/condition-continue-credit'
B=P.parent/'state_bank_20261218/bank'
orig=P.parent/'stop_readout_20261218/recovery_panel.json'
out={}
panel=defaultdict(dict)
for x,y in zip(*[map(json.loads,(B/(k+'.jsonl')).open()) for k in ('state','labels')],strict=True):
    assert x['key']==y['key']
    if x['split']!='panel' or x['readout'] not in ('SFT','B','SG16'):continue
    assert x['budget']==4 and x['depth']==1 and x['temperature']==.7 and len(y['draws'])==8
    assert x['readout'] not in panel[x['family']]
    panel[x['family']][x['readout']]=(x,y)
assert len(panel)==152
for key in ['sft_F4_zero','sft_mixed_after_image']:
    keep=[]
    for r in panel.values():
        assert len(r)==3 and len({(x['uid'],x['prefix'],x['bench']) for x,y in r.values()})==1
        s=r['SFT'][1]
        if sum(s['force']):continue
        if key=='sft_mixed_after_image' and len({y for n,y in s['draws'] if n>0})!=2:continue
        keep.append(r)
    ref=json.loads(orig.read_text())[key]
    assert len(keep)==ref['families']
    out[key]={}
    for model,tag in [('B16','B'),('SG16','SG16')]:
        c=Counter(sum(n>0 and y==1 for n,y in r[tag][1]['draws']) for r in keep)
        assert sum(k*v for k,v in c.items())==ref['new_success'][model]
        out[key][model]=[c[i] for i in range(9)]
def rows(f,m):
    with gzip.open(D/f) as stream:
        for x in map(json.loads,stream):
            if x[0]==m:yield x
fw=rows('sg16_mentor_20261218/fw.jsonl.gz','SG')
tr=rows('signed_gold_8_20261218_v1/review16/raw/rollouts.jsonl.gz','SG16')
samples=defaultdict(list)
tot=0
for x,y in zip(fw,tr,strict=True):
    _,step,q,n,Y,base,kind,g,_,delta,_=x
    assert [step,q,Y,n]==y[1:5] and (delta or [])==y[6]
    tot+=1
    if not g or kind!='G2':continue
    assert len(g)==n+1 and n<=5
    for a in [.5,.7,.9]:
        # First visible drawdown following a high cropped view. Stop now is allowed.
        for t in range(2,min(4,n)+1):
            if max(g[1:t])>=a and g[t]<a-.06210:
                samples[a].append((q,t,n,Y,y[5],any(v>=a for v in g[t+1:]),g[-1]>=a))
                break
assert tot==32768
def summary(xs):
    return dict(n=len(xs),questions=len({r[0] for r in xs}),continued=sum(n>t for q,t,n,*_ in xs),success=sum(r[3] for r in xs),legal=sum(r[4]=='answer' for r in xs),ever=sum(r[-2] for r in xs),end=sum(r[-1] for r in xs),end_success=sum(r[3] for r in xs if r[-1]),success_without_ever=sum(r[3] for r in xs if not r[-2]))
for a,data in samples.items():
    out[str(a)]={k:summary(v) for k,v in [('all',data),('continued',[r for r in data if r[2]>r[1]])]+[(str(b),[r for r in data if 5-r[1]==b]) for b in [1,2,3]]}
(P/'counts.json').write_text(json.dumps(out,indent=2)+'\n')
print(out['sft_mixed_after_image'])
for a in [.5,.7,.9]:print(a,out[str(a)]['all'],out[str(a)]['continued'])
print(out['0.7'])
