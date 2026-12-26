from pathlib import Path
import json,statistics
import numpy as np
import pandas as pd
D=Path(__file__).resolve().parent;R=D/'receipts'
def read(s):return list(map(json.loads,(R/s).read_text().splitlines()))
def history():
 a=read('stage_gate.jsonl')
 h=[read(f'gold_rank{i}.jsonl') for i in range(4)]
 assert list(map(len,h))==[203]*4
 out=[]
 for s in range(51):
  d=a[s];assert d['step']==s+1
  batches=[r[s*4:(s+1)*4] for r in h]
  assert sum(sum(x['physical'] for x in r) for r in batches)==d['gold_inputs']
  assert abs(sum(max(x['elapsed_s'] for x in q) for q in zip(*batches))-d['estimated_gold_critical_s'])<1e-5
  for rank,seq in enumerate(batches):
   for j,x in enumerate(seq):
    assert x['rank']==rank and x['skipped']==0
    out.append(dict(step=s+1,block=j,rank=rank,step_s=d['timing']['step'],critical_s=d['estimated_gold_critical_s'],mc=x['mc'],short=x.get('short',0),mc_s=x['seconds_forward']-x.get('body_seconds',0),body_s=x.get('body_seconds',0),elapsed_s=x['elapsed_s'],fallback=x['mc_fallback'],n=x['requests']))
 return pd.DataFrame(out)
def critical(g,k):return g.groupby('block')[k].max().sum()
def main():
 h=history();s=h[h.step.between(17,50)].copy()
 print('history each full step',s.groupby('step')[['mc_s','body_s','mc','short','fallback','elapsed_s']].sum().mean())
 print('historical timing',s.groupby('step').first()[['critical_s','step_s']].mean())
 a=pd.DataFrame(read('speed.jsonl'))
 assert len(a)==8 and a[['mode','rank']].drop_duplicates().shape[0]==8
 assert (a.missed==0).all() and (a.requests==a.mc+a.short).all()
 assert (a.logical>=a.requests).all()
 src=[]
 for rank in range(4):
  p=json.loads((R/f'panel{rank}.json').read_text());src+=p['sources']
  assert p['history']==read(f'gold_rank{rank}.jsonl')[64]
  for col in ('logical','requests','mc','short'):
   assert a[a['rank']==rank][col].eq(p['history'][col]).all()
 assert len(src)==64 and len(set(q[0] for q in src))==64
 print('unique source images',len(set(q[1] for q in src)))
 print('source ledger sets',a.groupby('mode')[['elapsed_s','plan_s','rewrite_s','mc_s','body_seconds','logical','requests','mc','short','mc_tokens','mc_new','body_tokens','mc_fallback','warm_s']].sum().T)
 print('MC hits',1-a.groupby('mode').mc_new.sum()/a.groupby('mode').mc_tokens.sum())
 print(a[['rank','mode','position','elapsed_s','mc_s','body_seconds','mc_hit','mc_fallback','input_tokens','cached_tokens','token_diff','mean_abs','max_abs']].round(5).to_string(index=False))
 a.to_csv(D/'paired.csv',index=False)
 raw=a[a['mode']=='raw'].set_index('rank').sort_index()
 alt=a[a['mode']=='neutral'].set_index('rank').sort_index()
 assert raw.position.eq(1-alt.position).all() and (raw.mc==alt.mc).all() and (raw.short==alt.short).all()
 print('actual SG time by rank',s[(s.step==17)&(s.block==0)].elapsed_s.tolist())
 print('replay raw/alt max',raw.elapsed_s.max(),alt.elapsed_s.max())
 # Add measured incremental score time to each original rank and recompute max in each synchronous block.
 coef={}
 for label,col,n in [('mc','mc_s','mc'),('body','body_seconds','short'),('rewrite','rewrite_s','n')]:
  coef[label]=(alt[col].sum()-raw[col].sum())/(raw[n if n!='n' else 'requests'].sum())
 print('increment s/query',coef)
 def predict(use,weights):
  z=use.copy()
  z['new']=z.elapsed_s+z.mc*weights['mc']+z.short*weights['body']+z.n*weights['rewrite']
  out=[]
  for i,g in z.groupby('step'):
   old=g.step_s.iloc[0];crit=critical(g,'elapsed_s');new=critical(g,'new')
   out.append(dict(step=i,old_s=old,crit=crit,newcrit=new,delta=new-crit,new_s=old+new-crit,increase=(new-crit)/old))
  return pd.DataFrame(out)
 res=predict(s,coef);res.to_csv(D/'estimate.csv',index=False);print('main',res.mean(),res.iloc[0])
 print('assuming G4 unchanged',predict(s,dict(coef,body=0)).mean())
 # Alternative extrapolation scales historical component times.
 z=s.copy()
 z['new']=z.elapsed_s+z.mc_s*(alt.mc_s.sum()/raw.mc_s.sum()-1)+z.body_s*(alt.body_seconds.sum()/raw.body_seconds.sum()-1)+z.n*coef['rewrite']
 print('ratio projection delta',np.mean([critical(g,'new')-critical(g,'elapsed_s') for _,g in z.groupby('step')]))
 for i in range(4):
  r=raw.drop(i);b=alt.drop(i)
  coeff=dict(mc=(b.mc_s.sum()-r.mc_s.sum())/r.mc.sum(),body=(b.body_seconds.sum()-r.body_seconds.sum())/r.short.sum(),rewrite=b.rewrite_s.sum()/r.requests.sum())
  print('omit',i,predict(s,coeff).delta.mean())
 print('GPU process seconds',int((R/'gpu.end').read_text())-int((R/'gpu.start').read_text()))
if __name__=='__main__':main()
