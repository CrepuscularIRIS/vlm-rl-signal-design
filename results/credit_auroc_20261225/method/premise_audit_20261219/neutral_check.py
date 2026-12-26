from pathlib import Path
import json
import pandas as pd, numpy as np
C=Path(__file__).resolve().parents[2]/'ideaspark_run/condition-continue-credit'
rng=np.random.default_rng(20261219)
def corr(label,x,y,id):
 x,y=np.array(x),np.array(y)
 assert np.isfinite(x+y).all()
 i=pd.factorize(id)[0];m=i.max()+1
 a=np.column_stack([np.ones_like(x),x,y,x*y,x*x,y*y])
 s=np.zeros((m,6));np.add.at(s,i,a)
 v=np.vstack((s.sum(0),s[rng.integers(m,size=(5000,m))].sum(1)))
 n,u,w,uw,u2,w2=v.T
 with np.errstate(invalid='ignore',divide='ignore'):
  b=(uw-u*w/n)/np.sqrt((u2-u*u/n)*(w2-w*w/n))
 print(label,len(x),m,'r',np.round([b[0],*np.nanquantile(b[1:],[.025,.975])],4),'usable',np.isfinite(b[1:]).sum())
def dif(label,x,y,id):
 corr(label,x,y,id)
 a=np.sign(np.asarray(x));b=np.sign(np.asarray(y))
 print('Dgold rows -,0,+; DeltaF4 cols -,0,+',pd.crosstab(a,b).values.tolist(),'nonties',sum(a*b>0),sum(b!=0),'tiehalf',np.mean((1+a*b)/2))
r=C/'commit_retest_20261215'
n,h=[pd.read_csv(r/f'D1_{k}.csv').set_index('uid').sort_index() for k in ('neutral','raw')]
assert n.index.equals(h.index) and n.F4.equals(h.F4) and len(n)==n.index.nunique()==152
for label,d in [('neutral',n),('raw',h),('neutral MC',n[n.mcq]),('neutral short',n[~n.mcq])]:
 corr(label,d.G0_body,d.F4,d.index)
 print('MSE',((d.G0_body-d.F4)**2).mean())
 if label=='neutral':
  print(d.groupby(pd.cut(d.G0_body,[0,.2,.4,.6,.8,1],include_lowest=True),observed=True).agg({'F4':['size','mean'],'G0_body':'mean'}))
p=C/'conditional_continue_plan_20261213/gold_lookahead_20261214/caption_restore'
t=pd.read_csv(p/'records.csv');assert len(t)==288
corr('neutral to neutral F4 H51→A51',t.N,t.FN,t.family)
corr('raw to raw F4 H51→A51',t.H,t.FH,t.family)
dif('delta log G to F4',t.N-t.H,t.FN-t.FH,t.family)
o=pd.read_csv(p/'option/data.csv').pivot(index=['j','i'],columns='mode',values='prob').reset_index()
w=t.merge(o,left_on=['family','i'],right_on=['j','i'],validate='1:1',suffixes=('','_a'));assert len(w)==192
corr('delta log G to A51 option probability delta',w.N-w.H,w.N_a-w.H_a,w.family)
dif('A51 option probability delta vs A51 F4 change',w.N_a-w.H_a,w.FN-w.FH,w.family)
p=C/'bh51_swap_20261213'
s=pd.read_csv(p/'gold_actions.csv')
exact={(q['uid'],t['actor'],int(t['j'])) for q in json.load(open(p/'panel.json')) for t in q['items'] if t['raw'].split('\n')[:2]==t['std'].split('\n')[:2] and t['raw'].split('</think>')[1]==t['std'].split('</think>')[1]}
e=s[s.apply(lambda r:(r.uid,r.actor,r.j) in exact,axis=1)]
assert len(e)==47 and e.uid.nunique()==34
for m in ['B','H']:
 for label,d in [('all2',s),('caption only',e)]:
  dif(m+' '+label,d[m+'gstd']-d[m+'graw'],d[m+'_std']-d[m+'_raw'],d.uid)
for col in ['N','H']:
 corr('A51 option vs same A51 F4 '+col,w[col+'_a'],w['F'+col],w.family)
 print('mean p, F4',w[col+'_a'].mean(),w['F'+col].mean())
print('mcq F4 diff',w.FN.mean()-w.FH.mean())
print('N, H legal from receipt')
for k in ['N','H']:
 rr=[r for j in w.family.unique() for r in json.load(open(C/'conditional_continue_plan_20261213/gold_lookahead_20261214/caption_restore'/f'receipt/out/A/{j}.json'))['rows'] if r['mode']==k]
 print(k,len(rr),rr[0].keys())
