"""Paired offline accounting only. No outcomes are regraded or used for ranking."""
import csv, gzip, hashlib, json, math
from collections import Counter
from pathlib import Path
import numpy as np
from credit import from_ledger

here=Path(__file__).resolve().parent
base=here.parents[1]/'ideaspark_run/condition-continue-credit/pair_credit_log_20261224/raw/formal_v1_grpo'
tau={'G2':.06209738914294238,'G4':.01}


def table(arm):
    path=base/('pair_credit_20261222_v1_'+arm)/'cost_rollouts.jsonl'
    counts=Counter()
    records=[]
    groups=Counter()
    wins=Counter()
    with path.open() as inp:
        for line,raw in enumerate(inp,1):
            row=json.loads(raw)
            key=(row['step'],row['uid'])
            groups[key]+=1
            wins[key]+=row['Y']
            counts['all']+=1
            if row['Y']==1 and not row['excluded'] and not row['raw_all'] and row['C']>=2:
                counts['candidate']+=1
            a=from_ledger(row)
            assert bool(row.get('fw')) == (a is not None)
            if a is None:continue
            f=row['fw'];p=f['gold'];n=f['lengths'];N=row['policy_tokens'];r=row['stock']
            assert r>=0 and sum(n)<=N and all(sum(z)==l for z,l in zip(zip(f['caption_tokens'],f['box_tokens'],f['source_tokens']),n))
            t=tau[row['kind']]
            hits=[j for j in range(2,len(p)) if abs(p[j-1]-p[j-2])<=t and p[j]>max(p[j-1],p[j-2])+t]
            assert hits==f['second_turns']
            expected=[0.]*len(n)
            if hits:
                j=hits[0]
                expected[j-2:j]=[0.,1.] if arm=='immediate' else [.25,.75]
            assert all(abs(x*k-v)<.0004 for x,k,v in zip(f['actual_delta'],n,expected))
            e=math.fsum(a.gain); gross=math.fsum(a.donated)
            net=.5*math.fsum(abs(x-y) for x,y in zip(a.immediate,a.delayed))
            assert net<=gross+1e-12 and gross<=.25+1e-12
            for delta in [a.per_token_i,a.per_token_d]:
                assert math.isclose(math.fsum(k*x for k,x in zip(n,delta)),int(e>0),abs_tol=1e-12)
            assert not hits or gross>0
            # Portions restoring previous levels, as a fraction of the positive increments.
            recovery=e-(max(p)-p[0])
            assert -1e-12<=recovery<=e+1e-12
            records.append(dict(step=row['step'],line=line,i=row['i'],uid=row['uid'],qid=row['qid'],
                kind=row['kind'],N=N,T=len(n),base=r,old=bool(hits),E=e,gross=gross,net=net,
                recovered=max(0.,recovery)/e if e else 0.,
                sends_to_falling=sum(v for v,g,b in zip(a.donated[1:],p,p[1:]) if b<g-t),
                gold=p,lengths=n,Immediate=a.immediate,Delay=a.delayed,
                delta_I=a.per_token_i,delta_D=a.per_token_d))
    assert len(groups)==12992 and set(groups.values())=={8} and counts['all']==103936
    assert all(0<wins[x['step'],x['uid']]<8 for x in records)
    assert sum(x['old'] for x in records)=={'immediate':9703,'delay':8983}[arm]
    with gzip.open(here/(arm+'.csv.gz'),'wt',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(records[0]));w.writeheader()
        for x in records:w.writerow({k:json.dumps(v) if isinstance(v,(list,tuple)) else v for k,v in x.items()})
    return records,dict(input=str(path.relative_to(here.parents[1])),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),**counts)


def stats(d):
    vec=lambda key:np.array([x[key] for x in d])
    e=vec('E'); pos=e>0; old=vec('old');g=vec('gross');net=vec('net');N=vec('N')
    k=np.array([tau[x['kind']] for x in d])
    maxstep=np.array([max(np.diff(x['gold'])) for x in d])
    assert old.sum()>0
    errors=[];lost=0;intended=0
    for key in ['delta_I','delta_D']:
        vals=np.array([v for x in d for v in x[key]])
        n=np.array([v for x in d for v in x['lengths']])
        starts=np.cumsum(np.r_[0,vec('T')[:-1]])
        b=np.repeat(vec('base'),vec('T')).astype(np.float32)
        actual=(vals+b.astype(float)).astype(np.float32)-b
        lost+=int(((vals>0)&(actual==0)).sum())
        intended+=int((vals>0).sum())
        errors.append(float(np.max(np.abs(np.add.reduceat(actual*n,starts)-pos.astype(float)))))
    return dict(ready=len(d),old=int(old.sum()),positive=int(pos.sum()),zero=int((~pos).sum()),
        first_only=int((pos&(g==0)).sum()),transfer=int((g>0).sum()),multi_gain=sum(sum(a>0 for a in x['Immediate'])>=2 for x in d),
        old_dose=float(old.sum()),normalized_dose=float(pos.sum()),raw_dose=float(e.sum()),
        normalized_seq_ratio=float((pos/N).sum()/(old/N).sum()),raw_seq_ratio=float((e/N).sum()/(old/N).sum()),
        weak=int((pos&(maxstep<=k)).sum()),tiny=int((pos&(e<=1e-6)).sum()),
        no_new_peak=int((vec('recovered')>1-1e-10).sum()),recovery_mass=float(vec('recovered')[pos].mean()),
        avg_gross=float(g[pos].mean()),avg_net=float(net[pos].mean()),donated_fraction_to_drop=float(vec('sends_to_falling').sum()/g.sum()),
        seq_gross_vs_fixed_delay=float((g/N).sum()/(.25*old/N).sum()),seq_net_vs_fixed_delay=float((net/N).sum()/(.25*old/N).sum()),
        rounded_to_zero=lost,positive_writes=intended,fp32_max_error=max(errors))


if __name__=='__main__':
    output={}
    for arm in ['immediate','delay']:
        d,meta=table(arm)
        output[arm]=dict(meta=meta,all=stats(d))
        for name in ['G2','G4']:output[arm][name]=stats([x for x in d if x['kind']==name])
        print(arm,meta,output[arm]['all'],flush=True)
    (here/'summary.json').write_text(json.dumps(output,indent=2)+'\n')
