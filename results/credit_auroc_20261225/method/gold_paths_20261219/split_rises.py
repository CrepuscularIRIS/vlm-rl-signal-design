"""Descriptive decomposition of SG's existing Gold reads. No reward or fitted model."""
from pathlib import Path
import pandas as pd
import numpy as np
here=Path(__file__).resolve().parent
t=pd.read_csv(here/'SG.csv.gz')
assert len(t)==97654 and t.step.nunique()==51
a=t[['r'+str(i) for i in range(6)]].to_numpy()
peak=np.maximum.accumulate(a,axis=1)
i,j=np.where(np.isfinite(a[:,1:]))
prev=a[i,j];now=a[i,j+1];top=peak[i,j];delta=now-prev
recover=np.minimum(np.maximum(delta,0),top-prev)
new=np.maximum(0,now-top)
assert np.allclose(recover+new,np.maximum(delta,0))
z=t.iloc[i][['kind','uid','rep','step','family','n','y','tau','wins']].reset_index(drop=True)
z['k']=j+1;z['change']=delta;z['restore']=recover;z['new']=new
z['stage']=np.select([z.step<=16,z.step<=32],['01-16','17-32'],'33-51')
z['group']=np.select([z.wins==0,z.wins==8,z.y==1],['all_wrong','all_right','mixed_right'],'mixed_wrong')
z['start']=a[i,0];z['above']=now>z.start;z['only_recover']=now<=top
z['part']=np.select([now<=top,now<=top+z.tau],['at_or_below','small_record'],'clear_record')
assert (j<t.n.to_numpy()[i]).all() and len(z)==t.n.sum()
out=[]
for cutoff in [0,0.5,1,2]:
 for span,base in [('later',z[z.k>1]),('all',z)]:
  sub=base[base.change>cutoff*base.tau]
  for kind,v in sub.groupby('kind'):
   for axis,groups in [('all',[('all',v)]),('stage',v.groupby('stage')),('group',v.groupby('group')),('depth',v.groupby('k'))]:
    for val,w in groups:
     out.append([cutoff,span,kind,axis,val,len(w),w.family.nunique(),w.only_recover.sum(),(w.part=='small_record').sum(),(w.part=='clear_record').sum(),(~w.above).sum(),w.restore.sum()/w.change.sum(),w.new.sum()/w.change.sum()])
s=pd.DataFrame(out,columns='multiple scope kind axis value rises families no_record small_record clear_record le_start restore_share new_share'.split())
assert (s.rises==s.no_record+s.small_record+s.clear_record).all()
s.to_csv(here/'split_rises.csv',index=False)
print(s.query("scope=='later' and (axis=='all' or (kind=='G2' and multiple==1 and axis in ['stage','group']))").round(4).to_string(index=False))
steps=pd.read_csv(here/'../../ideaspark_run/condition-continue-credit/sg51_mentor_20261219/vlm-rl-signal-design/results/signed_gold_51_20261219/data/training.csv')
assert steps.groupby('arm').size().eq(51).all()
print(steps.groupby('arm')[['step_s','gold_critical_s','mean_crops']].mean())
print(steps.query('step<=3').groupby('arm')[['step_s','gold_critical_s','mean_crops']].mean())
# Eligibility counts for the already implemented two-cut sharing rule, before standardization.
import json
raw=next((here/'../../ideaspark_run/condition-continue-credit/sg51_mentor_20261219/raw/formal_v1_grpo').glob('signed*/cost_rollouts.jsonl'))
rows=[]
for line in raw.open():
 x=json.loads(line);f=x.get('fw')
 if not (f and x['terminal']=='answer' and not x['excluded']):continue
 g=f['gold'];r=f['r'];n=x['C'];d=f['share'];S=f['S']
 assert len(d)==n and d[-1]==0 and abs(sum(r)-(g[-1]-g[0]))<1e-6
 assert all(abs(v-(S[k]+d[k]-(d[k-1] if k else 0)))<1e-6 for k,v in enumerate(r))
 tau=.01 if x['kind']=='G4' else .06209738914294238
 rows.append([x['kind'],x['qid'],x['i'],n,n-1,sum(p>0 for p in d),any(d),max(r)>0 and min(r)<0,max(r)>tau and min(r)<-tau])
v=pd.DataFrame(rows,columns='kind uid rep n windows shared sharing_paths signed_paths strong_both'.split())
assert v[['uid','rep','n']].equals(t[['uid','rep','n']])
w=v[v.n>=2].groupby('kind').agg(paths=('n','size'),windows=('windows','sum'),shared=('shared','sum'),sharing_paths=('sharing_paths','sum'),signed_paths=('signed_paths','sum'),strong_both=('strong_both','sum'))
w.to_csv(here/'two_cut_supply.csv')
print(w.to_string())
