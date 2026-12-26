"""Read only existing tables and training receipts. No new model runs or threshold search."""
from pathlib import Path
import pandas as pd
import json
root=Path(__file__).resolve().parent
c=root.parents[1]/'ideaspark_run/condition-continue-credit/pair_credit_log_20261224/raw/formal_v1_grpo'
for variant,rho in [('immediate',0.),('delay',.25)]:
    f=c/('pair_credit_20261222_v1_'+variant)/'stage_gate.jsonl'
    g=[json.loads(x)['gf'] for x in f.open()]
    assert len(g)==51 and all(a['variant']==variant and a['rho']==rho and a['strength']==1 and a['placement']=='joint' for a in g)
    print(variant,len(g),rho)
out=[]
for tag in ['sft','a51','b51','ia51','ib51','da51','db51']:
    d=root.parent/('sft_latest_auc_20261225/dev152' if tag=='sft' else 'evidence_return_20261224')
    q=pd.read_csv(d/(tag+'_slots.csv'),float_precision='round_trip').query('crop==1')
    v=q[q.raw_gate==1]
    assert q.depend.notna().all() and v.boxdepend.notna().all()
    a=pd.read_csv(d/(tag+'_single.csv'))
    r=dict(reader=tag[:-3] or tag,actions=tag[-3:],n=len(q),positive=(q.depend>0).sum(),gold_pair=len(v),families=v.fam.nunique(),full_positive=(v.depend>0).sum(),bbox_positive=(v.boxdepend>0).sum(),full_blocked=(v.depend<=0).sum())
    for label,panel in [('all','all'),('direction','all_decisive')]:
        for score in ['depend','raw_positive','raw_weighted']:
            t=a[(a.panel==panel)&(a.target=='guide')&(a['match']=='all')&(a.signal==score)]
            assert len(t)==1
            for key in ['n','auc','lo','hi']:r[label+'_'+score+'_'+key]=t.iloc[0][key]
    out.append(r)
pd.DataFrame(out).to_csv(root/'summary.csv',index=False)
