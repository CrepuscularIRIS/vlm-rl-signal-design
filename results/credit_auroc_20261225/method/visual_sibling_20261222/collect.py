import json,os,hashlib,glob
from pathlib import Path
import numpy as np
p=Path(os.environ['p'])
e=p/'evidence/formal_v1_grpo'/os.environ['tag']
def lines(f):return list(map(json.loads,open(f)))
def sha(f): return hashlib.sha256(Path(f).read_bytes()).hexdigest()
data=lines('panel.jsonl')
f=[np.load('features%d.npy'%r) for r in range(4)]
rows=[]
for i,g in enumerate(data):
   u=f[i%4][i//4].astype(float);assert g['index']==i
   masks=np.array(g['y'])>=0
   for k,ix in [('main',slice(0,2560)),('deep',slice(2560,5120)),('color',slice(5120,None))]:
       z=u[:,ix];z=z/np.maximum(np.linalg.norm(z,axis=-1,keepdims=True),1e-9)
       K=z@z.T
       if k!='color':assert np.allclose(K.diagonal()[masks],1.)
       g[k]=K.tolist()
   g.pop('path'); rows.append(g)
Path('kernels.jsonl').write_text(''.join(json.dumps(g)+'\n' for g in rows))
gate=lines(e/'stage_gate.jsonl')
for g in gate:assert all(x['grad_finite'] and x['frozen_unchanged'] for x in g['actor'])
sg=lines(p/'evidence/formal_v1_grpo/signed_gold_q4b_20261218_v1/stage_gate.jsonl')
assert all(x['frozen_unchanged'] for g in sg if 9<=g['step']<=16 for x in g['actor'])
cost=lines(e/'cost_steps.jsonl')
result=dict(timing=[g['timing'] for g in gate],cache={},steps=cost,sgverified=[g['step'] for g in sg if 9<=g['step']<=16],hashes={str(k):sha(k) for k in [e/'cost_rollouts.jsonl',e/'stage_gate.jsonl',e/'cost_steps.jsonl',Path('panel.jsonl'),Path('kernels.jsonl'),Path(os.environ['w'])/'runtime.sha256',Path(os.environ['w'])/'package/launch_arm.sh']})
for s in ('actor','old'):
 a=[json.load(open(f)) for f in e.glob('vision_cache/*/*_'+s+'.json')]
 assert len(a)==32
 result['cache'][s]={k:sum(x['cache']['stats'].get(k,0) for x in a) for k in ['calls','views','hit_views','encoded_views','within_batch_duplicates']}
Path('training.json').write_text(json.dumps(result,indent=1))
print(len(rows),result['cache'])
