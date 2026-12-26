from pathlib import Path
import json,gzip,hashlib
import pandas as pd,numpy as np
C=Path('../../ideaspark_run/condition-continue-credit');B=C/'commit_retest_20261215'
P=next((C/'sg51_mentor_20261219/raw/formal_v1_grpo').glob('signed*'))
def sg():
 sh={x['uid']:x['source_sha256'] for x in map(json.loads,open(C.parent/'verified-visual-reward-shaping/point_box_annotation_20261124/batch/local_source_resolution.jsonl'))}
 bs={r['step']:r['bands'] for r in map(json.loads,open(P/'cost_steps.jsonl'))}
 rows=[]
 for r in map(json.loads,open(P/'cost_rollouts.jsonl')):
  u=r['qid'];k=r['kind'];n=r['C'];f=r.get('fw')
  a=dict(uid=u,rep=r['i'],family=sh[u],step=r['step'],src=u.split(':')[1],kind=k,y=int(r['Y']),n=n,ok=r['terminal']=='answer' and not r['excluded'] and f is not None,tau=bs[r['step']][k])
  if f is not None:
   g=f['gold']
   assert n==len(g)-1 and n>0 and min(g)>=0 and max(g)<=1 and len(f['actual_delta'])==n
   assert max(abs(x-(v-w)) for w,v,x in zip(g,g[1:],f['S']))<1e-6
   a.update({'r'+str(i):v for i,v in enumerate(g)})
   a.update(base=f['base'],adj=f['actual_delta'][-1],after=f['base']+f['actual_delta'][-1])
  rows.append(a)
 t=pd.DataFrame(rows);assert len(t)==103936 and t.groupby('uid').size().eq(8).all() and t.step.nunique()==51
 t['wins']=t.groupby('uid').y.transform('sum')
 print('SG supply',t.groupby(['ok','kind']).size(),t.groupby('ok').n.value_counts())
 return t[t.ok].copy()
def b16():
 s=pd.read_csv(B/'trajectory.csv.gz').sort_values(['uid','rep','k'])
 d0=pd.read_csv(B/'D0_raw.csv').set_index('uid').G0_body.to_dict()
 q={x['uid']:x for x in json.load(gzip.open(B/'panel.json.gz'))}
 assert len({x['sha'] for x in q.values()})==152
 raw={};meta={}
 for r in map(json.loads,open(C/'b_rc_training_20261206/receipts/headerfix1/step16/eval/baselines/B.jsonl')):
  if r['arm']=='K':raw[r['uid'],r['rep']]=r
 assert len(raw)==1216 and len(s)==3303
 z=[]
 for (u,rep),a in s.groupby(['uid','rep']):
  e=a.iloc[-1];x=q[u];r=raw[u,rep]
  assert (r['Y'],r['new_crops']+1,r['terminal'])==(e.Y,e.n,e.terminal)
  assert list(a.k)==list(range(1,e.n+1))
  typ='G2' if x['case']['answer_kind']=='mcq' else 'G4'
  b=dict(uid=u,rep=rep,family=x['sha'],src=x['benchmark'],step=16,kind=typ,n=e.n,y=e.Y,ok=e.terminal=='answer',tau=.0621 if typ=='G2' else .01)
  for col,p in [('raw','r'),('neutral','m')]:
   b.update({p+str(i):v for i,v in enumerate([d0[u]]+list(a[col+'G0_body']))})
  z.append(b)
  if b['ok']:
   t=[x['trajectory']['turns'][0]]+r['turns']
   assert len(t)==e.n+1
   meta[f'{u}/{rep}']=dict(question=x['case']['question'],answer=x['case']['answer'],submitted=t[-1]['parsed'].get('answer'),texts=[v['text'].split('<grounding>')[0].strip() for v in t],boxes=[v.get('box_abs') for v in t[:-1]])
 t=pd.DataFrame(z);assert len(t)==1216 and t.ok.sum()==1197 and t.groupby('uid').r1.nunique().max()==1
 t['wins']=t.groupby('uid').y.transform('sum')
 Path('captions.json').write_text(json.dumps(meta,ensure_ascii=False))
 return t[t.ok].copy()
def enrich(t,p):
 g=t[[p+str(i) for i in range(6)]].to_numpy();j=np.arange(len(t));k=t.n.values
 assert np.array_equal(np.isfinite(g).sum(1),k+1)
 last=g[j,k];prev=g[j,k-1]
 peak=np.max(np.where((np.arange(6)>0)&(np.arange(6)<k[:,None]),g,-np.inf),axis=1)
 peak[k==1]=np.nan
 for col,v in dict(last=last,prev=prev,peak=peak,best=np.fmax(peak,last),gain=last-g[:,0],diff=last-prev,drawdown=peak-last).items():t[p+col]=v
 t[p+'move']=np.select([last-prev>t.tau,prev-last>t.tau],['up','down'],'flat')
 t[p+'everdrop']=np.any(np.diff(g,axis=1)<-t.tau.values[:,None],axis=1)
 t[p+'dip']=np.nanmin(g[:,1:],axis=1)
 return t
if __name__=='__main__':
 for name,fn in [('B16',b16),('SG',sg)]:
  t=enrich(fn(),'r')
  if name=='B16':t=enrich(t,'m')
  print(name,len(t),t.family.nunique(),t.groupby('kind').y.agg(['size','mean']))
  t.to_csv(name+'.csv.gz',index=False)
