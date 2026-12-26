from pathlib import Path
import json,sys,hashlib,collections
from common import *
L=Path(__file__).resolve().parent
d=L.parents[2]/'ideaspark_run/condition-continue-credit/behavior_testbed'
r=d/'r51_four_state_20261203';e=d/'three_state_passk_extra_20261203';api=d/'three_state_api_20261203';p=d/'three_state_passk_pilot_20261203'
read=lambda f:json.loads(f.read_bytes())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
av=read(api/'VERIFICATION.json');ev=read(e/'VERIFICATION.json');rv=read(r/'SUMMARY.json')
assert av['full'] and av['strict_scoring_replay'] and not av['infra_missing']
assert sha(p/'panel.json')==av['panel_sha']==ev['panel_sha256']==read(r/'source_contract.json')['panel_sha']==sha(e/'panel.json')
panel={x['uid']:x for x in read(p/'panel.json')}
assert len(panel)==len(set(t['family'] for t in panel.values()))==12
for rr in read(r/'panel.json'):
 orig=panel[rr['uid']]
 assert all(orig[k]==rr[k] for k in ['uid','family','question','gold','focus','source'])
 for state in 'CBMT':
  for lhs,rhs in zip(orig['states'][state],rr['states'][state],strict=True):
   assert all(lhs[k]==rhs[k] for k in ['box','size','sha256'])
slots={(u,c,i) for u in panel for c in 'CBMT' for i in range(8)}|{(u,'C_ref',-1) for u in panel}
def slot(a):return a['uid'],a['arm'],a['rep']
def raw(f,h):
 assert sha(f)==h
 return list(map(json.loads,f.open()))
def infra(a):
 t=a['terminal']
 return t in ('provider_paused','route_paused','http_error','model_mismatch','runner_error') or t.startswith(('transport_','envelope_'))
runs={'GLM-5.4':{},'DeepSeek-v4.1-flash':{}}
for fn,h in av['source_files'].items():
 for a in raw(api/fn,h):
  model={'glm':'GLM-5.4','ds1':'DeepSeek-v4.1-flash','ds2':'DeepSeek-v4.1-flash','ds':'DeepSeek-v4.1-flash','deepseek':'DeepSeek-v4.1-flash'}[a['route_api']]
  key=slot(a);g=runs[model]
  if key in g:
   assert infra(g[key]);ts=[t for t in g[key]['turns'] if t['status']=='crop'];assert a['turns'][:len(ts)]==ts
  g[key]=a
for m in ['SFT','Standard','R51']:
 v=rv['verification'][m+'_B5'];assert v['score_replay'] and v['all_prefixes_match']
 runs[m]={slot(a):a for a in raw(r/'results'/(m+'_B5.jsonl'),v['raw_sha256'])}
for m in ['Qwen3-VL-4B-Instruct_JSON','Shadow51']:
 v=ev['models'][m];assert v['score_replay']
 runs[m]={slot(a):a for a in raw(e/(m+'.jsonl'),v['raw_sha256'])}
for m in ['SFT','GRPO']:
 v=read(p/'VERIFICATION.json')['models'][m];assert v['score_replay']
 runs[m+'-pilot']={slot(a):a for a in raw(p/(m+'.jsonl'),v['sha256']) if a['arm'] in ['C','B','M','T','C_ref']}
rows=[]
for m,g in runs.items():
 assert set(g)==slots
 for (u,c,i),a in g.items():
  assert not infra(a)
  if c=='C_ref':continue
  t=panel[u];states=t['states'][c];target=t['focus'];w,h=states[0]['box'][2:]
  assert len(states)==2
  if c=='M':assert cover(states[1]['box'],target)==0
  if isinstance(a['views'],int):
   assert a['initial_sha']==[s['sha256'] for s in states]
   boxes=[s['actual_box'] for s in a['turns'] if s['status']=='crop']
   assert len(boxes)==a['views']-2
   protocol='JSON'
  else:
   assert [s['box'] for s in a['views'][:2]]==[s['box'] for s in states]
   boxes=[s['box'] for s in a['views'][2:]];protocol='Caption'
  assert len(boxes)<=4 and all(0<=b[0]<b[2]<=w and 0<=b[1]<b[3]<=h for b in boxes)
  cv=[cover(b,target) for b in boxes] or [0.]
  best=max(cv);y=int(a['Y']);hit=int(best>=.9)
  rows.append(dict(model=m,protocol=protocol,uid=u,family=t['family'],state=c,rep=i,y=y,n=len(boxes),invalid=int(a['terminal']!='answer'),new=int(bool(boxes)),first=int(cv[0]>=.9),ever=hit,f50=int(best>=.5),f100=int(best>=1),both=hit*y,outside=(1-hit)*y,first_area=(boxes[0][2]-boxes[0][0])*(boxes[0][3]-boxes[0][1])/(w*h) if boxes else np.nan,boxes=json.dumps(boxes),focus=json.dumps(target)))
v=pd.DataFrame(rows);v.to_csv(L/'testbed_rows.csv',index=False)
assert len(v)==9*384
check=pd.read_csv(e/'combined_core.csv').query("scope=='all12'").set_index(['model','state'])
old=pd.read_csv(d/'five_model_cbmt_20261203/table.csv').query("scope=='all12'").set_index(['model','state'])
labels={'SFT':'4K SFT','Standard':'SFT+GRPO (51)','R51':'Reset+GRPO (51)'}
stats=[];comparisons=[]
for (m,c),g in v.groupby(['model','state']):
 assert len(g)==96
 w=g.groupby('family').y.max()
 if m in labels:z=old.loc[(labels[m],c)]
 else:z=check.loc[(m.removesuffix('-pilot'),c)]
 if len(g):
  assert np.isclose(z.pass1,g.y.mean()) and np.isclose(z.pass8,w.mean()) and np.isclose(z.new_crops,g.n.mean()),(m,c,g.y.mean(),w.mean(),g.n.mean(),z)
 stats.append(dict(state=c,model=m,**g[['new','first','ever','f50','f100','y','both','outside','invalid']].sum(),mean_n=g.n.mean(),p8=w.sum(),first_area=g.first_area.median()))
 b=v.query('state==@c and model=="SFT"').groupby('family').mean(numeric_only=True)
 for field in ['new','first','ever','both','outside','y','n']:
  a=g.groupby('family')[field].mean()
  comparisons.append([c,m,field,*ci(a.reset_index(),a-b[field])])
t=pd.DataFrame(stats);t.to_csv(L/'testbed.csv',index=False)
pd.DataFrame(comparisons,columns='state model metric delta lo hi'.split()).to_csv(L/'testbed_vs_sft.csv',index=False)
print(t[t.state=='M'].round(3).to_string(index=False))
print(t.pivot(index='model',columns='state',values='y').to_string())
print('validated',len(v),av['panel_sha'])
