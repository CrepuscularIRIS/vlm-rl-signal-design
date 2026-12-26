"""Post hoc sensitivity: distinguish mixed and pure groups, use identical pairs."""
import pandas as pd,numpy as np
df=pd.read_csv('fields.csv.gz')
rng=np.random.default_rng(20261218)
def item(d,cols,**kw):
    g=d.groupby('family')[cols].mean()
    res={**kw,'families':len(g),'n_items':len(d)}
    ix=rng.integers(len(g),size=(10000,len(g)))
    for c in cols:
        a=g[c].to_numpy()
        res[c]=np.mean(a)
        res[c+'_lo'],res[c+'_hi']=np.quantile(a[ix].mean(1),[.025,.975])
    return res
d=df[(df.step<17)&df.base.notna()].copy()
# A nonzero negative base on a successful path is only possible with all-correct B0.
# Recover raw all-correct group flags from ledger, even for unmatched paths.
import json,gzip
with gzip.open('../../ideaspark_run/condition-continue-credit/signed_gold_8_20261218_v1/review16/raw/rollouts.jsonl.gz','rt') as f:
    from collections import defaultdict
    wins=defaultdict(list)
    for l in f:
        a=json.loads(l)
        if a[0]=='SG16':wins[(a[1],a[2])].append(int(a[3]))
assert len(wins)==4096 and all(len(v)==8 for v in wins.values())
d['wins']=[sum(wins[s,u]) for s,u in zip(d.step,d.qid)]
d['type']=np.where(d.wins==8,'pure_good',np.where(d.wins==0,'pure_bad','mixed'))
g=d[d.field=='caption']
print(pd.crosstab(g.type,g.tag))
assert ((g.type!='mixed') | ((g.base>0)==(g.Y==1))).all()
groups=[]
for (cat,field,tag),r in d.groupby(['type','field','tag']):
    groups.append(item(r,['u','w8','w16','pup','adv'],category=cat,field=field,tag=tag))
pd.DataFrame(groups).to_csv('by_group.csv',index=False)
# Align controls across the two fields. No caliper or outcome selection on change.
M=d[(d.type=='mixed') & d.field.isin(['caption','box','crop_word'])]
by=['family','qid','i','t','tag','word','step']
j=M.pivot(index=by,columns='field',values=['u','lp8','n']).reset_index()
j.columns=['_'.join([v for v in c if v]) for c in j.columns]
pairs=[]
for tag,ref,s in [('up','neg',1),('down','pos',-1)]:
    for f in j[j.tag==tag].itertuples():
        c=j[(j.qid==f.qid)&(j.t==f.t)&(j.tag==ref)]
        for how in ['depth','word']:
            z=c[c.word==f.word] if how=='word' else c
            if z.empty:continue
            near=sum(abs(z['lp8_'+col]-getattr(f,'lp8_'+col))+abs(np.log(z['n_'+col]/getattr(f,'n_'+col))) for col in ['caption','box'])
            u=z.loc[near.idxmin()]
            a={col:s*(getattr(f,'u_'+col)-u['u_'+col]) for col in ['caption','box','crop_word']}
            pairs.append(dict(family=f.family,how=how,tag=tag,period='early' if f.step<=12 else 'late',**a,gap=a['caption']-a['box']))
p=pd.DataFrame(pairs)
R=[]
for (how,tag),v in p.groupby(['how','tag']):
    for period in ('all','early','late'):
        sub=v if period=='all' else v[v.period==period]
        if len(sub):R.append(item(sub,['caption','box','crop_word','gap'],how=how,tag=tag,period=period))
pd.DataFrame(R).to_csv('mixed_pairs.csv',index=False)
# Coefficient-weighted contributions in logit space under ratio=1, not actual gradients.
D=d[d.field.isin(['caption','box'])].copy()
for key in ['w8','w16']:
    D[key+'_sum']=D[key]*D.n
    D[key+'_proc']=D[key]*D.n*((D.adv-D.base)/D.ntok)**2
    D[key+'_total']=D[key]*D.n*(D.adv/D.ntok)**2
mass=D.groupby('field')[['n']+[k for k in D if k.startswith(('w8_','w16_'))]].sum()
(mass/mass.sum()).to_csv('mass.csv')
print(mass/mass.sum())
print('G2 final, p(y) >= 0.99, SG8 then SG16')
ans=df[(df.field=='answer')&(df.kind=='G2')]
assert (ans.n==1).all()
R=[]
for (sp,y),v in ans.groupby(['split','Y']):
    R.append(dict(split=sp,Y=y,n=len(v),p8=int((v.lp8>=np.log(.99)).sum()),p16=int((v.lp16>=np.log(.99)).sum()),medw8=v.w8.median(),medw16=v.w16.median()))
print(pd.DataFrame(R));pd.DataFrame(R).to_csv('saturation.csv',index=False)
