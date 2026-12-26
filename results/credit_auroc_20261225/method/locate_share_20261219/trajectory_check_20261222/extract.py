import json,gzip,hashlib,re,sys
from pathlib import Path
from collections import Counter
import pandas as pd,numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer
D=Path(__file__).resolve().parent
C=D.parents[2]/'ideaspark_run/condition-continue-credit'
sys.path.insert(0,str(C/'beyond_turn_20261222/overlay'))
import os
os.environ['BP_READER']='rollout'
from path_credit import normalize
t=Tokenizer.from_file('DATA_ROOT/icml/models_sft/sft_fv2beh4kch_q3vl4b/tokenizer.json')
pool={r['uid']:r['reward_model'] for r in pq.read_table(C/'gold_continue_20261214/train.parquet',columns=['uid','reward_model']).to_pylist()}
pics={r['uid']:r for r in map(json.loads,open(C.parent/'verified-visual-reward-shaping/point_box_annotation_20261124/batch/local_source_resolution.jsonl'))}
sha=lambda a:hashlib.sha256(a).hexdigest()
panels=[]
for f in sorted((C/'gold_condition_20261212/data/rows').glob('*.json')):
 q=json.load(open(f));u=q['uid']
 if not q['options']:continue
 path=C/'soft_anchor_s2_independent_20261208/traces'/q['file']
 assert sha(path.read_bytes())==q['trace_sha'] and pics[u]['source_sha256']==q['sha']
 target=pool[u];assert target['ground_truth']==q['gold']
 qq={(e['rep'],e['k']):e for e in q['records']}
 def prob(a):
  v=np.array(a['opt']);v=np.exp(v-v.max());return (v/v.sum())[q['options'].index(q['gold'])]
 group=json.load(gzip.open(path));assert len(group)==8
 nodes=[]
 for tr in group:
  i=tr['rep'];n=tr['new_crops'];s=tr['snapshot']
  assert n==len(s['views'])-1==len(s['boxes'])-1
  acts=[v for v,a in tr['segments'] if a]
  assert len(acts)==n+1
  gold=[prob(qq[i,k]) for k in range(n+1)]
  texts=[t.decode(v,skip_special_tokens=True).strip() for v in acts]
  for k in range(1,n+1):
   assert qq[i,k-1]['delivered'] and qq[i,k-1]['Y']==tr['Y']
   msg=texts[k-1];payload=json.loads(msg.split('<grounding>')[1].split('</grounding>')[0])
   cap=re.fullmatch(r'<think>\s*Step\s*\d+\s*\|\s*\w+\s*\n(.*?)</think>.*',msg,re.S)[1].strip()
   assert cap and '<grounding>' not in cap
   before=tr['segments'][:2*k-2]
   j=qq[i,k-1]
   ref=re.findall(r'(?i)observation_(\d+)',cap)
   nodes.append(dict(uid=u,rep=i,k=k,n=n,Y=tr['Y'],end=tr['end'],family=q['sha'],question=target['question'],gold=q['gold'],
      submit=texts[-1],pre=gold[k-1],post=gold[k],dp=gold[k]-gold[k-1],mid=prob(j['insert']) if 'insert' in j else None,
      bboxfirst=list(payload)[0]=='bbox_2d',source=payload['source'],caption=cap,behavior=j['act'],box=s['boxes'][k],
      prevbox=s['boxes'][k-1],words=len(cap.split()),req_tokens=len(acts[k-1]),req=msg,request_ids=sha(json.dumps(acts[k-1]).encode()),
      prefix=sha(json.dumps(before).encode()),ref=ref,view=s['views'][k],root=s['boxes'][0],rootview=s['views'][0],
      exact=pics[u]['exact_path'],trace=q['file']))
 ok=[r for r in nodes if r['end'] in ['invalid','answer']]
 mu,sd,zs=normalize([r['dp'] for r in ok])
 for a,z in zip(ok,zs):a.update(mu=mu,sd=sd,base=.3*z)
 panels.extend(nodes)
x=pd.DataFrame(panels)
x.to_json('requests.jsonl',orient='records',lines=True,force_ascii=False,double_precision=15)
print(len(x),x.groupby(['uid','rep']).ngroups,x['bboxfirst'].sum(),x.source.value_counts(),x.mid.notna().sum())
print('exact',x.exact.notna().sum(),'prefix',x.groupby(['uid','prefix']).size().value_counts())
print('diff',x[x.k>1].groupby(['uid','prefix']).size().value_counts())
