"""Corroboration only. Old natural K8 has no control side and uses the policy's own answers."""
from analysis_common import *
from collections import Counter
from pathlib import Path
import hashlib
cc=D.parents[2]
legacy=cc/'behavior_testbed/crossbench_reset_audit_20261203/cloud_recovery_F4K8_20261204/results'
ab=cc/'c2c_router_stage2_20261206/results'
inputs=dict(sft=legacy/'SFT.jsonl',std=legacy/'Standard.jsonl',a51=ab/'A51.jsonl',b51=ab/'B51.jsonl',ron=legacy/'R51.jsonl',roff=legacy/'MaskOff.jsonl')
arms={};log={};allrows=[]
for t,path in inputs.items():
    receipt=json.loads(path.with_name(path.stem+'_receipt.json').read_text())
    assert receipt['prefix_match'] and receipt['strict_double_score']
    assert receipt['panel_sha']=='1d8b25a1895db6cb4ce72250822f3c1f083cb7ff034782fbb35e00c1ff0231a7'
    series=list(map(json.loads,path.open()))
    assert len(series)==receipt['rows']
    rs=[r for r in series if r['arm']=='K']
    assert len(rs)==1216
    log[t]=dict(path=str(path.relative_to(cc)),sha=hashlib.sha256(path.read_bytes()).hexdigest(),receipt=receipt)
    arms[t]=[]
    for i,a in enumerate(panel):
        v=[r for r in rs if r['uid']==a['uid']]
        assert sorted(r['rep']for r in v)==list(range(8))
        assert all(r['prefix']==r['natural_prefix']==a['prefix'] and r['boxes'][0]==a['box'] and r['benchmark']==a['source'] for r in v)
        crop=[int(bool(r['turns'][0].get('box_abs')))for r in v]
        stop=[int(r['turns'][0]['parsed'].get('kind')=='answer' and r['legal'] and len(r['turns'])==1)for r in v]
        assert all(c+s<=1 for c,s in zip(crop,stop))
        ys=[r['Y']for r in v]
        assert all(y in [0,1]for y in ys)
        win_crop=sum(c*y for c,y in zip(crop,ys))
        win_stop=sum(s*y for s,y in zip(stop,ys))
        assert win_stop+win_crop==sum(ys)
        m=dict(continue_rate=sum(crop)/8,stop=sum(stop)/8,invalid=1-(sum(stop)+sum(crop))/8,success=sum(ys)/8,
            win_crop=win_crop/8,win_stop=win_stop/8,cost=sum(r['new_crops'] for r in v)/8,
            mixed=int(0<sum(ys)<8),all_crop=int(sum(crop)==8),both_actions=int(sum(stop)>0 and sum(crop)>0),
            obs1=sum(c and r['turns'][0]['parsed']['source']=='observation_1'for r,c in zip(v,crop))/8)
        arms[t].append(m);allrows.append(dict(tag=t,uid=a['uid'],source=a['source'],**m))
    print(t,sum(int(x['continue_rate']*8)for x in arms[t]),sum(int(x['success']*8)for x in arms[t]),sum(x['both_actions']for x in arms[t]))
fields=list(m)
result=dict(inputs=log,all=estimate(arms,fields),new147=estimate(arms,fields,range(5,152)))
save_rows('natural_k8.csv',allrows)
(D/'natural_k8.json').write_text(json.dumps(result,indent=1))
for k,v in result['all']['macro']['b_minus_a'].items():print(k,[round(x,4)for x in v])
