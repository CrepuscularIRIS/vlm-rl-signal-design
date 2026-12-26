"""Read-only arithmetic illustration on logged Immediate and Delay trajectories."""
from pathlib import Path
import csv,gzip,json,math,statistics
from collections import Counter
D=Path(__file__).resolve().parent
R=D.parents[1]/'ideaspark_run/condition-continue-credit/pair_credit_log_20261224/raw/formal_v1_grpo'
TAU={'G2':.06209738914294238,'G4':.01}
def calculate(r):
    w=r.get('fw')
    if w is None:return
    assert r['Y']==1 and not r['raw_all'] and not r['excluded'] and r['C']>=2
    p=w['gold'];kind=r['kind'];t=TAU[kind]
    assert len(p)==r['C']+1
    hits=[j for j in range(2,len(p)) if abs(p[j-1]-p[j-2])<=t and p[j]>max(p[j-2:j])+t]
    assert hits==w['second_turns']
    if not hits:return
    j=hits[0];g=p[j-1];a,b=w['lengths'][j-2:j]
    rho=g*(1-g) if kind=='G2' else .25
    assert 0<=rho<=.25 and min(a,b)>0
    da=rho/a;db=(1-rho)/b
    assert math.isclose(da*a+db*b,1)
    return dict(step=r['step'],qid=r['qid'],kind=kind,crops=r['C'],prev=j-1,post=j,g0=p[j-2],g1=g,g2=p[j],
        change1=g-p[j-2],change2=p[j]-g,excess=p[j]-max(p[j-2:j]),uncertainty=4*rho if kind=='G2' else '',
        rho=rho,back=1-rho,Lprev=a,Lpost=b,delta_prev=da,delta_post=db,A=r['stock'],
        Aprev=r['stock']+da,Apost=r['stock']+db,N=r['policy_tokens'])
def main():
 for arm in ['immediate','delay']:
    path=R/('pair_credit_20261222_v1_'+arm)/'cost_rollouts.jsonl'
    rows=[];count=Counter()
    with path.open() as f:
        for i,l in enumerate(f,1):
            r=json.loads(l);count['total']+=1
            if r.get('fw'):count['ready']+=1
            x=calculate(r)
            if not x:continue
            assert all(abs(d*n-(v if k==x['prev'] else 1-v if k==x['post'] else 0))<.0004
                    for v in [.25 if arm=='delay' else 0] for k,(d,n) in enumerate(zip(r['fw']['actual_delta'],r['fw']['lengths']),1))
            rows.append(dict(line=i,**x))
    assert len(rows)==dict(immediate=9703,delay=8983)[arm]
    with gzip.open(D/(arm+'_scores.csv.gz'),'wt',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(arm,dict(count))
    for kind in ['G2','G4','all']:
        rr=[x for x in rows if kind=='all' or x['kind']==kind]
        v=[x['rho'] for x in rr];seq=sum(x['rho']/x['N'] for x in rr)/sum(1/x['N'] for x in rr)
        print(kind,len(v),'mean',statistics.mean(v),'median',statistics.median(v),'below10',sum(s<.1 for s in v),'seq',seq)
if __name__=='__main__':main()
