from data import *
import pandas as pd,numpy as np
f=pd.read_csv(O/'turn_target.csv')
v=pd.read_csv(O/'items.csv')
s=v[v.single.eq(1)&v.Bnocrop.eq(0)].copy()
for k,m in [('B','B51'),('K','K')]:
 d=f.loc[(f.arm==m)&(f.turn==1)&f.uid.isin(s.uid),['uid','coverage','occupancy','short','width','height']]
 s=s.merge(d.add_prefix(k),left_on='uid',right_on=k+'uid',validate='one_to_one')
def short(u):
 x=panel[u];b=x['target'];r=x['refs'][0]
 return min((hi-lo)*t/span for hi,lo,t,span in zip(r[2:],r[:2],present_size(b[2]-b[0],b[3]-b[1]),(b[2]-b[0],b[3]-b[1])))
s['targetshort']=s.uid.map(short)
s['gain']=(s.ref>s.nat).astype(int);s['loss']=(s.ref<s.nat).astype(int)
s.to_csv(O/'paired.csv',index=False)
print(s[s.uid=='vstar:44'][['Bshort','targetshort','Boccupancy','Bwidth','Bheight','natvalid','refvalid']])
for b,g in [('all',s),*s.groupby('bench')]:
 r=g[(g.Bfirst==1)&(g.Kfirst==1)]
 print(b,len(r),r[['Boccupancy','Koccupancy','Bshort','Kshort','Bfrac','Kfrac']].median().round(4).to_dict(),sum(r.Bshort<r.Kshort),r.By.sum(),r.Ky.sum())
 print('first to ref',g[['gain','loss']].sum().tolist(),g[g.Bfirst==1][['gain','loss']].sum().tolist(),g[g.gain==1][['Bshort','targetshort']].median().round(2).to_dict())
print(s[(s.bench=='vstar')&(s.ref!=s.nat)][['uid','Bfirst','Bshort','targetshort','nat','ref','By','natvalid','refvalid']].round(2).to_string(index=False))
print(s[(s.Bfirst==0)&(s.Bever==0)].groupby('bench')[['gain','loss','By','Bmore']].sum())
print(s[s.Bfirst==1].groupby('bench').apply(lambda d: pd.crosstab(d.By,d.nat).to_dict(),include_groups=False))
print('comparable natural',sum((s.Bever==0)&(s.By==0)&(s.ref==1)&(s.nat==0)))
print('actual paired',sum((s.Bfirst==0)&(s.By==0)&(s.ref==1)&(s.nat==0)))
print('N groups',v.groupby(['single','bench'])[['Bfirst','Kfirst','By','Ky']].sum())
print('other',s.Bn.sum(),len(f[['uid','arm','turn']].drop_duplicates()))
