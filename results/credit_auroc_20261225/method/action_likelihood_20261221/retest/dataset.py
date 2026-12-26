from pathlib import Path
import json,hashlib,gzip,sys,collections
import pandas as pd,numpy as np
P=Path(__file__).resolve().parent
C=P.parents[2]/'ideaspark_run/condition-continue-credit'
G=C/'gold_condition_20261212'
def read(p): return json.loads(p.read_text())
def opts(x,j):
 v=np.array(x,float)
 p=np.exp(v-v.max());p/=p.sum()
 return {'g':p[j],'lp':np.log(p[j]),'margin':p[j]-np.delete(p,j).max(),'logmargin':v[j]-np.delete(v,j).max(),'negH':(p*np.log(p)).sum(),'top':float(p[j]>np.delete(p,j).max()),'odds':np.log(p[j])-np.log1p(-p[j]),'brier':2*p[j]-p@p,'vector':p}
def changes(a,b):
 x,y=a['g'],b['g']
 d=dict(pre=x,post=y,dp=y-x,dlog=b['lp']-a['lp'],trace=np.log((.1-a['lp'])/(.1-b['lp'])),abs_dp=abs(y-x),binary_brier=(y-x)*(2-y-x))
 for k in ['margin','logmargin','negH','top','odds','brier','vocab','wrap']:
  if k in a:d[k]=b[k]-a[k]
 if 'vector' in a:
  v,w=a['vector'],b['vector'];m=(v+w)/2
  d.update(tv=abs(v-w).sum()*.5,js=.5*(v@np.log(v/m)+w@np.log(w/m)),kl=w@np.log(w/v))
 return d
def f4():
 from tokenizers import Tokenizer
 tk=Tokenizer.from_file('DATA_ROOT/icml/models_sft/sft_fv2beh4kch_q3vl4b/tokenizer.json')
 ev=read(C/'gold_path_hypothesis_20261212/events.json')
 plan={x['id']:x for x in read(C/'signal_search_within_20261210/design.json')}
 obs={}
 for old,sd in enumerate(['signal_search_within_20261210','signal_search_rank_20261210']):
  for f in (C/sd/'expanded').glob('*.json'):
   doc=read(f)
   for r in doc['items']:
    if r['id'] not in plan:continue
    assert plan[r['id']]['prior_receipt']==bool(old)
    k=r['uid'],r['rep'],r['k'];assert k not in obs
    a=r['answers'];assert len({z['seed'] for v in a.values() for z in v})==8
    obs[k]=(doc['sha'],*[sum(z['Y'] for z in a[side]) for side in ('pre','post')])
 assert len(obs)==948
 rows={};traces={}
 for f in (G/'data/rows').glob('*.json'):
  q=read(f);u=q['uid'];gold=q['gold']
  trace=C/'soft_anchor_s2_independent_20261208/traces'/q['file']
  assert hashlib.sha256(trace.read_bytes()).hexdigest()==q['trace_sha']
  traces[u]={h['rep']:h for h in json.load(gzip.open(trace))}
  enc=tk.encode('<answer>'+gold+'</answer>',add_special_tokens=False)
  assert q['tail']==enc.ids
  body=[i for i,(l,h) in enumerate(enc.offsets) if l<8+len(gold) and h>8]
  assert len(body)>0
  for r in q['records']:
   lp=np.mean([r['per_token'][i] for i in body])
   z=dict(g=np.exp(lp),lp=lp) if not q['options'] else opts(r['opt'],q['options'].index(gold))
   z.update(wrap=r['wrap'],vocab=lp,sha=q['sha'],act=r['act'],truth=r['Y'],mc=int(bool(q['options'])))
   rows[u,r['rep'],r['k']]=z
 vis={(v['u'],v['i'],v['k']):v for v in read(C/'gold_visual_20261212/events.json') if v['panel']=='train'}
 out=[]
 for e in ev:
  u,i,k=e['uid'],e['rep'],e['k'];key=u,i,k
  a,b=rows[u,i,k-1],rows[key]
  tr=traces[u][i]
  assert a['act']==e['action'] and tr['Y']==a['truth']==b['truth']==e['Y']
  assert hashlib.sha256(json.dumps([u,tr['segments'][:2*k-2],tr['snapshot']['boxes'][1:k]]).encode()).hexdigest()==e['state']
  if 'hf' in e:assert abs(e['hf']-(b['wrap']-a['wrap']))<1e-6
  d=dict(uid=u,rep=i,k=k,sha=a['sha'],bench=e['source'],y=e['Y'],mc=b['mc'],kept=int(key in vis),**changes(a,b))
  if k>1:
   assert obs[key]==(a['sha'],e['before'],e['after'])
   d.update(before=e['before'],after=e['after'],rise=int(e['after']>e['before']))
  if key in vis:
   v=vis[key]
   assert v['Y']==e['Y'] and not e['drop']
   def get(n):return v[n]['p'] if d['mc'] and n!='caption' else np.exp(v[n]['content'])
   gray,old=get('gray'),get('old')
   assert abs(get('real')-d['post'])<1e-6
   d.update(gray=d['post']-gray,detail=d['post']-old,dual_gray=min(d['dp'],d['post']-gray))
  out.append(d)
 df=pd.DataFrame(out).sort_values(['uid','rep','k']).reset_index(drop=True)
 assert len(df)==1248 and df.sha.nunique()==71 and not df.duplicated(['uid','rep','k']).any()
 g=df.groupby(['uid','rep'])
 assert (df.k==g.cumcount()+1).all() and g.ngroups==300
 df['start']=df.post-g.pre.transform('first')
 df['peak']=df.post-g.pre.cummax()
 df['prior']=g.dp.shift()
 df['two']=df.dp+df.prior
 for x in ['dp','dlog','trace','odds','margin']:
  for j in [1,2]:df[x+str(j)]=g[x].shift(-j)
 df['after1']=g.after.shift(-1)
 df['after2']=g.after.shift(-2)
 d=df[df.k>1].copy()
 old=pd.read_csv(P.parents[1]/'caption_auc_20261221/train.csv')
 check=d.query('kept==1 and mc==1').merge(old,on=['uid','rep','k'],validate='1:1',suffixes=('','_old'))
 assert len(check)==362 and np.allclose(check.dp,check.p_round) and np.allclose(check.gray,check.p_visual)
 d=d.merge(old[['uid','rep','k','p_resid','p_text']],how='left',on=['uid','rep','k'],validate='1:1')
 d.to_csv(P/'F4.csv',index=False)
 print('F4',pd.crosstab([d.mc,d.kept],d.bench),d.groupby(['mc','kept']).rise.agg(['size','sum']))
def spatial(tag):
 q={r['i']:r for r in map(json.loads,gzip.open(P.parent/(tag+'.jsonl.gz')))}
 old={}
 for fn in (['B','B.first','B.last'] if tag=='B' else ['S']):
  for r in map(json.loads,open(P.parent/(fn+'.jsonl'))):
   assert r['i'] not in old
   old[r['i']]=r
 assert len(q)==len(old)==(383 if tag=='B' else 206)
 frames={};err=[]
 for fn in (['B0','B1'] if tag=='B' else ['S1']):
  inputs={r['key']:r for r in map(json.loads,gzip.open(P/(fn+'.gz')))}
  for x in map(json.loads,open(P/(fn+'.jsonl'))):
   r=inputs.pop(x['key']);o=opts(x['logits'],x['target']);o['vocab']=x['vocab_lp']
   assert np.allclose(o['vector'],x['probs'],atol=1e-7) and x['options'][x['target']]==r['case']['answer']
   for i,side,known in r['uses']:
    assert (i,side) not in frames and r['uid']==old[i]['uid'] and q[i]['sha']==r['sha']
    frames[i,side]=o;err.append(abs(x['gold']-old[i][side]))
  assert not inputs
 assert len(frames)==2*len(q)
 print(tag,'matched',len(err),'max |replay-archive|',max(err),'p95',np.quantile(err,.95))
 out=[]
 for i,r in sorted(q.items()):
  a,b=frames[i,'pre'],frames[i,'post'];bb=np.array(r['boxes']);refs=np.array(r['refs'])
  def coverage(rect):
   wh=np.maximum(0,np.minimum(rect[2:],refs[:,2:])-np.maximum(rect[:2],refs[:,:2]))
   return (wh.prod(1)/(refs[:,2:]-refs[:,:2]).prod(1)).max()
  cov=coverage(bb[-1]);assert coverage(bb[-2])==0
  center=(bb[-1,2:]+bb[-1,:2])/2;wh=(bb[-2,2:]-bb[-2,:2])/2
  z=old[i]
  d={k:r[k] for k in ['i','uid','rep','k','sha','y','prefix']}
  d.update(bench=r['case']['benchmark'],never=int(max(map(coverage,bb[:-1]))==0),touch=int(cov>0),cov90=int(cov>=.9),shift=int(coverage(np.r_[center-wh,center+wh])>0),**changes(a,b))
  for name in ('cap','box','full','eos'):
   d[name]=z[name+'_real']-z[name+'_blur'];d['abs_'+name]=abs(d[name]);d[name+'_real']=z[name+'_real'];d[name+'_sum']=z[name+'_real']*z['n_'+name]
  out.append(d)
 df=pd.DataFrame(out)
 check=pd.read_csv(P.parent/(tag+'_rows.csv')).sort_values('i')
 assert (df[['uid','k','touch','shift','cov90','y','never']].values==check[['uid','k','touch','shift','cov90','y','never']].values).all()
 if tag=='S':
  h=pd.read_csv(C/'commit_retest_20261215/trajectory.csv.gz').sort_values(['uid','rep','k'])
  for name in ('raw','neutral'):
   v=h[name+'G0_body']
   h[name+'_old']=v-h.groupby(['uid','rep'])[name+'G0_body'].shift()
  df=df.merge(h[['uid','rep','k','raw_old','neutral_old']],on=['uid','rep','k'],validate='1:1')
 df.to_csv(P/(tag+'.csv'),index=False)
if __name__=='__main__':
 for arg in sys.argv[1:]:
  if arg=='F4':f4()
  else:spatial(arg)
