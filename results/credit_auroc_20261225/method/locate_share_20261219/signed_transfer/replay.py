"""CPU accounting only, fixed SG51 paths. No selection of a weight or label."""
from pathlib import Path
from collections import Counter, defaultdict
import json, itertools, sys, math, struct
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from delayed_example import credit
source=next((here.parents[2]/'ideaspark_run/condition-continue-credit/sg51_mentor_20261219/raw/formal_v1_grpo').glob('signed*/cost_rollouts.jsonl'))
f32=lambda x:struct.unpack('f',struct.pack('f',x))[0]
def normalize(v):
    mu=math.fsum(v)/len(v)
    sd=math.sqrt(math.fsum((x-mu)**2 for x in v)/len(v))
    return [max(-5.,min(5.,(x-mu)/(sd+1e-6))) if abs(x-mu)>4*math.ulp(1.) else 0. for x in v]
def split(s,lam):
    d=[0.]+[lam*x for x in s[1:]]+[0.]
    return [x-d[i]+d[i+1] for i,x in enumerate(s)]
assert split([1.],.25)==[1.] and split([1.,-1.],.25)==[.75,-.75]
c=Counter()
rows=defaultdict(Counter)
slices=defaultdict(Counter)
for (step,uid),batch in itertools.groupby(map(json.loads,source.open()),key=lambda x:(x['step'],x['uid'])):
    if step==1:continue
    batch=list(batch)
    assert len(batch)==8
    wins=sum(int(x['Y']) for x in batch)
    pool=defaultdict(list)
    base=[];groups=[];actual=[];kinds=[]; subset=[]
    for x in batch:
        f=x.get('fw')
        if not f:continue
        g=f['gold'];kind=x['kind']
        tau,unit=(.06209738914294238,'prob') if kind=='G2' else (.01,'log')
        s=credit(g,tau,0,measure=unit)[0]
        k=credit(g,tau,1,measure=unit)[0]
        r=split(s,.25)
        assert split(s,0.)==s and math.isclose(math.fsum(r),math.fsum(s),abs_tol=1e-10)
        group={0:'all_wrong',8:'all_correct'}.get(wins,'mix_win' if x['Y'] else 'mix_loss')
        for i in range(1,len(s)):
            u,v=f['S'][i-1:i+1]
            c['pairs']+=1
            label='updown' if u>tau and v < -tau else 'downup' if u < -tau and v>tau else None
            if label:subset.append((len(base)+i-1,label))
            c['negative_donor']+=s[i]<0
            c['positive_donor']+=s[i]>0
            c['large_pos_neg']+=u>tau and v < -tau
            c['large_neg_pos']+=u < -tau and v>tau
            c['K1_donors']+=abs(u)<=tau and v>tau and g[i+1]-g[i-1]>tau
            c['large_pos_neg_flip_raw']+=u>tau and v < -tau and r[i-1]<0
            c['large_neg_pos_flip_raw']+=u < -tau and v>tau and r[i-1]>0
        for name,a in [('K0',s),('K1',k),('fixed',r),('SG',f['r'])]:pool[name].extend(a)
        n=len(s)
        base.extend([f['base']]*n);groups.extend([group]*n);kinds.extend([kind]*n)
        actual.extend(f['actual_delta'])
    if not base:continue
    z={key:normalize(a) for key,a in pool.items()}
    assert [f32(b+t)-b for b,t in zip(base,z['SG'])]==actual
    for j,label in subset:
        for arm in ('K1','fixed'):
            a,b=[f32(base[j]+z[t][j]) for t in ('K0',arm)]
            h,l=[f32(base[j+1]+z[t][j+1]) for t in ('K0',arm)]
            slices[label+'_'+arm].update(dict(n=1,early_neg_pos=int(a<0<b),early_pos_neg=int(a>0>b),late_neg_pos=int(h<0<l),late_pos_neg=int(h>0>l),early_delta=b-a,late_delta=l-h))
    for j,b in enumerate(base):
        for name in ('K1','fixed'):
            a=pool['K0'][j];r=pool[name][j]
            before=f32(b+z['K0'][j]);after=f32(b+z[name][j])
            metrics=dict(turns=1,raw_change=int(abs(a-r)>1e-10),raw_flip=int(a*r<0),
                sign_cross=int(before*after<0),pos_neg=int(before>0>after),neg_pos=int(before<0<after),
                z_change_01=int(abs(z['K0'][j]-z[name][j])>=.1))
            for label in ('all',groups[j],kinds[j]):rows[name+'_'+label].update(metrics)
assert c['K1_donors']==6573 and rows['K1_all']['raw_change']==13146 and rows['fixed_all']['turns']==188643
print(json.dumps(dict(weight=0.25,events=c,vs_K0=rows,adjacent_vs_K0=slices),indent=2))
