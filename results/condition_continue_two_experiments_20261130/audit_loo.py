"""Read-only counterfactual arithmetic, fixed actual experiment-1 ledger (no model rerun)."""
import json,collections,statistics,math,hashlib
from pathlib import Path
d=Path('evidence/formal_v1_grpo/shadow_commit_gate_loo_warmup1_20261130T050936Z')
EPS=1e-6
def sign(x):return 1 if x>EPS else -1 if x < -EPS else 0
def agg():return collections.Counter()
tot=agg(); by=collections.defaultdict(agg); scope=collections.defaultdict(agg); bystep={}; special=collections.defaultdict(agg); hashes={}; maxerr=0.
def add(c,n,stock,center,loo,actual,valid_scale,seqweight):
    c['tokens']+=n;c['turns']+=1
    for name,x in [('stock',stock),('center',center),('loo',loo),('actual',actual)]:
        c['abs_'+name]+=n*abs(x);c['seqweighted_abs_'+name]+=seqweight*abs(x)
        c[name+'_sign_'+str(sign(x))+'_tokens']+=n
    c['center_vs_loo_changed_tokens']+=n*(abs(center-loo)>EPS)
    c['center_vs_loo_sign_diff_tokens']+=n*(sign(center)!=sign(loo))
    c['center_vs_loo_l1_tokens']+=n*abs(center-loo)
    c['loo_vs_stock_changed_tokens']+=n*(abs(loo-stock)>EPS)
    c['loo_vs_stock_sign_diff_tokens']+=n*(sign(loo)!=sign(stock))
    c['loo_vs_stock_opposite_tokens']+=n*(sign(loo)*sign(stock)==-1)
    c['center_vs_stock_opposite_tokens']+=n*(sign(center)*sign(stock)==-1)
    if valid_scale:
        c['eligible_tokens']+=n;c['eligible_turns']+=1
        c['eligible_abs_center']+=n*abs(center);c['eligible_abs_loo']+=n*abs(loo)
for step in range(1,52):
    p=d/f'credit_rows_{step:02d}.jsonl'; data=p.read_bytes();hashes[p.name]=hashlib.sha256(data).hexdigest()
    rows=[json.loads(line) for line in data.splitlines()];groups=collections.defaultdict(list)
    for r in rows:groups[r['uid']].append(r)
    assert all(len(g)==8 for g in groups.values()); bs=agg()
    for g in groups.values():
        valid=[r for r in g if r['valid']]
        if not valid:continue
        mixed=len({r['Y'] for r in valid})>1
        sigma=statistics.stdev(r['Y'] for r in valid) if mixed else 0.
        for t in range(max(len(r['spans']) for r in valid)):
            R=[r for r in valid if t<len(r['spans']) and r['spans'][t][1]>r['spans'][t][0]]
            if not R:continue
            m=len(R); eligible=mixed and m>=2 and all(r['S'][t] is not None for r in R)
            if eligible:
                xs=[r['Y']-r['S'][t] for r in R];sumx=sum(xs)
                tot['eligible_group_turns']+=1;by[str(m)]['eligible_group_turns']+=1;scope['root' if t==0 else 'deep']['eligible_group_turns']+=1
            for r in R:
                a,b,k=r['spans'][t];n=b-a;stock=r['stock']; actual=stock+r['deltas'][t]
                if eligible:
                    x=r['Y']-r['S'][t];center=(m*x-sumx)/(m*(sigma+EPS));loo=(m*x-sumx)/((m-1)*(sigma+EPS))
                    assert abs(loo-actual)<2e-6,(step,loo,actual)
                else:center=loo=stock;assert abs(actual-stock)<EPS
                maxerr=max(maxerr,abs(loo-actual)); w=n/sum(e-a for a,e,k in r['spans'])
                args=(n,stock,center,loo,actual,eligible,w)
                for c in [tot,bs,scope['root' if t==0 else 'deep']]:add(c,*args)
                if eligible:add(by[str(m)],*args)
                if mixed and t>0 and r['S'][t] is not None:
                    # last natural action is commit; group legality still recorded.
                    if t==len(r['spans'])-1 and r['behavior'][t]=='commit' and r['Y']==1:
                        name='correct_terminal_commit_S'+str(r['S'][t])
                        add(special[name],*args)
                        for label,val in [('stock',stock),('center',center),('loo',loo)]:
                            special[name][label+'_sign_'+str(sign(val))+'_turns']+=1
                    if r['Y']==0 and r['S'][t]==0 and r['behavior'][t]!='commit':
                        name='wrong_noncommit_S0Y0'
                        add(special[name],*args)
                        for label,val in [('stock',stock),('center',center),('loo',loo)]:
                            special[name][label+'_sign_'+str(sign(val))+'_turns']+=1
    bystep[str(step)]=dict(bs)
print(json.dumps(dict(scope='51 committed training ledgers, unchanged natural trajectories; valid natural policy tokens; eligibility from actual group rules; no new model calls',steps=51,source_sha256=hashes,max_abs_actual_vs_replay=maxerr,totals=dict(tot),by_group_size={k:dict(v) for k,v in by.items()},by_scope={k:dict(v) for k,v in scope.items()},special_signs={k:dict(v) for k,v in special.items()},by_step=bystep),ensure_ascii=False))
