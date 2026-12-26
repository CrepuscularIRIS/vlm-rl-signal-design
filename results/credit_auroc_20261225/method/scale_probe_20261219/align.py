from panel import *
d=src.parent
data=pd.DataFrame(json.load(open(d/'gold_path_hypothesis_20261212/events.json'))).sort_values(['uid','rep','k'])
assert len(data)==1248
assert np.allclose(data[data.k>1].pre,data.post.shift()[data.k>1])
group=['uid','rep']
g=data.groupby(group)
data['origin']=g.pre.transform('first');data['finish']=g.post.transform('last')
data=data[data.k>1].copy()
s=d/'signal_search_within_20261210'
plan={r['id']:r for r in json.load((s/'design.json').open())}
obs={}
for old,path in [(True,d/'signal_search_rank_20261210'),(False,s)]:
 for file in (path/'expanded').glob('*.json'):
  doc=json.load(file.open())
  for r in doc['items']:
   if r['id'] not in plan:continue
   assert plan[r['id']]['prior_receipt']==old
   k=(r['uid'],r['rep'],r['k']);assert k not in obs
   obs[k]=(r['answers'],doc['sha'])
fam=[]
for x in data.itertuples():
 a,f=obs[x.uid,x.rep,x.k];fam.append(f)
 assert len({z['seed'] for side in a.values() for z in side})==8
 assert sum(v['Y'] for v in a['pre'])==x.before and sum(v['Y'] for v in a['post'])==x.after
data['family']=fam
assert len(obs)==len(data)==948 and len(set(fam))==71
g=data.groupby(group)
data['delta']=(data.after-data.before)/4
data['ds']=np.exp(data.post)-np.exp(data.pre)
data['abs']=data.ds.abs()
data['w']=data['abs']/g['abs'].transform('sum').replace(0,np.nan)
data.w=data.w.fillna(0)
data['local']=np.sign(data.ds)
data['whole']=np.sign(data.finish-data.origin)
data['suffix']=np.sign(data.finish-g.pre.transform('first'))
data['conflict']=data.local*data.whole<0
data['endDelta']=(g.after.transform('last')-g.before.transform('first'))/4
for name in ['local','whole','suffix']:
 data[name+'Align']=data[name]*data.delta
 data[name+'W']=data[name+'Align']*data.w
data['adv']=data.localAlign-data.wholeAlign
data['advS']=data.localAlign-data.suffixAlign
data.to_csv('align_events.csv',index=False)
rng=np.random.default_rng(20261219);out=[]
def stats(key,a,cols):
 b=a.groupby('family')[cols].mean()
 ids=rng.integers(0,len(b),(3000,len(b)))
 for f in cols:
  x=b[f].values
  out.append([key,len(a),len(x),f,x.mean(),*np.quantile(x[ids].mean(1),[.025,.975])])
for key,a in [('all',data),('conflict',data[data.conflict]),('wrong',data[data.Y==0]),('correct',data[data.Y==1])]:
 stats(key,a,['localAlign','wholeAlign','adv','suffixAlign','advS'])
u=g.agg(family=('family','first'),local=('localW','sum'),whole=('wholeW','sum'),suffix=('suffixW','sum'),endDelta=('endDelta','first'),suffixSign=('suffix','first'),wholeSign=('whole','first'))
assert len(u)==300
u['diff']=u.local-u.whole;u['diffS']=u.local-u.suffix
u['endAlign']=u.endDelta*u.suffixSign
stats('path',u,['local','whole','diff','suffix','diffS','endAlign'])
z=pd.DataFrame(out,columns=['scope','n','families','score','mean','lo','hi']);print(z.round(4).to_string(index=False));z.to_csv('align.csv',index=False)
print(data.groupby(['local','whole']).agg(n=('ds','size'),actual=('delta','mean')).round(4))
data['suffix_minus_whole']=data.suffixAlign-data.wholeAlign
stats('all',data,['suffix_minus_whole'])
u['bridge']=u.suffix-u.whole
stats('path',u,['bridge'])
print(out[-2:])
pd.DataFrame(out,columns=['scope','n','families','score','mean','lo','hi']).to_csv('align.csv',index=False)
print(pd.crosstab(u.wholeSign,u.suffixSign))
