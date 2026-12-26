import json,pandas as pd,numpy as np
from pathlib import Path
C=Path('../../ideaspark_run/condition-continue-credit')
out=[]
for tag in ['A','B','SFT','A51','B51']:
 old=C/('behavior_testbed/crossbench_reset_audit_20261203/cloud_recovery_F4K8_20261204' if tag=='SFT' else 'c2c_router_stage2_20261206' if tag.endswith('51') else 'v6_min_training_20261206/step16_audit/baselines')
 path=Path('results' if tag.endswith('51') else 'records/results')
 if not (path/(tag+'_receipt.json')).exists():continue
 def get(base):return {(v['uid'],v['rep']):v for v in map(json.loads,(base/(tag+'.jsonl')).open()) if v['arm']=='K'}
 a,b=get(old/'results'),get(path)
 assert a.keys()==b.keys() and len(b)==1216
 for k,r in b.items():
    z=a[k]
    assert r['prefix']==z['prefix']==r['natural_prefix']
    assert len(r['visibility'])==len(r['turns']) and all(w==[0,j+1] for j,(w,nt) in enumerate(r['visibility']))
    u,v=z['turns'][0],r['turns'][0]
    out.append(dict(model=tag,uid=k[0],rep=k[1],Y_full=z['Y'],Y_latest=r['Y'],flip=z['Y']!=r['Y'],first_same=u['text']==v['text'],box_same=u.get('box_abs')==v.get('box_abs'),crop_full=z['new_crops'],crop_latest=r['new_crops'],invalid=not r['legal'],eligible=z['new_crops']>0 and u['text']==v['text']))
d=pd.DataFrame(out)
d.to_csv('k8_pairs.csv',index=False)
for sub in (d,d[d.eligible],d[d.first_same & (d.crop_full==0)]):
 print(sub.groupby('model')[['Y_full','Y_latest','flip','first_same','box_same','invalid']].sum().assign(n=sub.groupby('model').size()))
