from stats import *
from replay import C
from collections import Counter
out=[]
for tag in ['immediate','delay']:
 f=next((C/'pair_credit_log_20261224/raw/formal_v1_grpo').glob('*'+tag+'/cost_rollouts.jsonl'))
 g={}
 for r in map(json.loads,f.open()):
    g.setdefault((r['step'],r['uid']),[]).append((int(r['Y']),r['excluded'],r['C'],bool(r.get('fw')),r.get('fw_status'),len(r['fw']['second_turns']) if r.get('fw') else 0))
 ctr=Counter()
 for k,l in g.items():
    assert len(l)==8
    n=sum(z[0] for z in l)
    for y,ex,c,fw,status,hits in l:
        key='all_yes' if n==8 else 'all_no' if not n else 'mixed_win' if y else 'mixed_loss'
        ctr[key,'n']+=1
        if not ex and c>=2:
            ctr[key,'eligible_length']+=1
            ctr[key,'logical_if_read']+=c+1
        if fw:
            assert key=='mixed_win' and status=='ready'
            ctr[key,'read']+=1;ctr[key,'requests_ready']+=c+1
        if hits:ctr[key,'selected']+=1
 for k in ['mixed_win','mixed_loss','all_yes','all_no']:
    out.append(dict(arm=tag,group=k,**{m:ctr[k,m] for m in ['n','eligible_length','logical_if_read','read','requests_ready','selected']}))
t=pd.DataFrame(out);print(t.to_string(index=False));t.to_csv('coverage.csv',index=False)
