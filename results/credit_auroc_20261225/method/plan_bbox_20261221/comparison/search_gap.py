"""Read existing, verified CBMT ledgers only. No model calls or new scoring."""
import json
from pathlib import Path
from common import cover, ci, pd, np
L=Path(__file__).resolve().parent
D=L.parents[2]/'ideaspark_run/condition-continue-credit/behavior_testbed/five_model_cbmt_20261203'
group=json.loads((D/'SUMMARY.json').read_text())
common=set(group['common_C_ref'])
assert common==set.intersection(*(set(v) for v in group['C_ref'].values())) and len(common)==7
models={'SFT':'4K SFT','Standard':'SFT+GRPO (51)','R51':'Reset+GRPO (51)','GLM-5.4':'GLM-5.4','DeepSeek-v4.1-flash':'DeepSeek-v4.1-flash'}
old=pd.read_csv(D/'table.csv').set_index(['scope','model','state'])
df=pd.read_csv(L/'testbed_rows.csv')
df=df[df.model.isin(models)].copy()
assert len(df)==5*384 and not df.duplicated(['uid','state','model','rep']).any()
extra=pd.read_csv(L/'extra_rows.csv')
out=[]; fam=[]; gaps=[]
for scope,g in [('all12',df),('fixed7',df[df.uid.isin(common)])]:
 m=g[g.state=='M'].merge(extra,on=['model','family','uid','rep','y','n','new','both'],validate='one_to_one')
 assert len(m)==len(g)//4 and (m.hit4==m.ever).all()
 for i in [1,2,4]:
  mx=np.array([max([cover(b,json.loads(x.focus)) for b in json.loads(x.boxes)[:i]] or [0]) for x in m.itertuples()])
  m['touch'+str(i)]=(mx>0).astype(int)
  m['half'+str(i)]=(mx>=.5).astype(int)
  assert ((mx>=.9)==m['hit'+str(i)]).all()
 assert (m.touch4==m.any_inter).all() and (m.half4==m.f50).all()
 m['late_touch']=m.touch4-m.touch1
 m['late_hit']=m.hit4-m.hit1
 m['touch_no_hit']=m.touch4-m.hit4
 m['no_touch']=1-m.touch4
 m['hit_no_y']=m.hit4-m.both
 m['retry']=((m.touch1==0)&(m.n>=2)).astype(int)
 m['atleast2']=(m.n>=2).astype(int)
 m['left_touch']=m.first_disjoint*m.touch4
 m['left_hit']=m.first_disjoint*m.hit4
 metrics='new atleast2 first_disjoint left_touch left_hit touch1 touch2 touch4 retry late_touch half2 half4 hit1 hit2 hit4 late_hit any_center both outside y invalid no_touch touch_no_hit hit_no_y n'.split()
 f=m.groupby(['model','family','uid'])[metrics].sum().reset_index()
 p=g.groupby(['model','family','uid','state']).y.sum().unstack().reset_index()
 f=f.merge(p,validate='one_to_one');f['C_minus_M']=f.C-f.M
 assert (f.M==f.y).all()
 f.insert(0,'scope',scope);fam.append(f)
 for name,lab in models.items():
  a=f[f.model==name].set_index('uid')
  for s in 'CBMT':
   v=old.loc[scope,lab,s]
   assert a[s].sum()==v.correct and len(a)*8==v.draws
  out.append(dict(scope=scope,model=name,N=len(a)*8,**a[metrics+list('CBMT')].sum().to_dict(),p8_hit=(a.hit4>0).sum(),p8_both=(a.both>0).sum(),p8_y=(a.y>0).sum()))
  if name in ['GLM-5.4','DeepSeek-v4.1-flash']:
   for base in ['SFT','Standard','R51']:
    b=f[f.model==base].set_index('uid').loc[a.index]
    for k in ['C','B','M','T','C_minus_M','touch2','touch4','half4','hit4','both','new','n']:
     delta=(a[k]-b[k])/8
     gaps.append([scope,name,base,k,*ci(a,delta),int((delta>0).sum()),int((delta<0).sum())])
out=pd.DataFrame(out)
out.to_csv(L/'search_gap.csv',index=False)
pd.concat(fam).to_csv(L/'search_family.csv',index=False)
pd.DataFrame(gaps,columns='scope model ref field delta lo hi more less'.split()).to_csv(L/'search_delta.csv',index=False)
print(out.set_index(['scope','model']).T.to_string())
