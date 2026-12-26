"""Summarize fixed SG8 vs SG16 paired outputs by image family."""
import numpy as np,pandas as pd,json
from pathlib import Path
out=[];clock=[];allmeta=[];ntot=0
for rank in range(4):
    with np.load(f'result{rank}.npz') as z:
        clock.append(json.loads(str(z['timing'])))
        data=z['data'].astype(float)
        meta=json.loads(str(z['meta']));offset=0
    assert np.isfinite(data).all() and data.shape==(clock[-1]['tokens'],8)
    assert (data[:,[0,4]]<=0).all() and ((data[:,[1,5]]>=0)&(data[:,[1,5]]<=2.00001)).all()
    for m in meta:
        allmeta.append(m)
        b=m['base'];ds=m['delta'];T=m['T']
        modes=[]
        if ds is not None:
            assert len(ds)==T
            for d in ds:
                v=b+d
                modes.append('up' if b<0<v else 'down' if b>0>v else 'neg' if v<0 and b<0 else 'pos' if v>0 and b>0 else 'from0' if v and b==0 else 'zero')
        flip=any(c in ('up','down') for c in modes)
        traj=('held' if m['step']==17 else 'amb') if b is None else ('flip' if flip else 'no_flip')
        for field,t,word,n,bound in m['fields']:
            last=t>T
            if field=='act':field='submit' if last else 'crop_word'
            tag=(traj if b is None or last else modes[t-1])
            arr=data[offset:offset+n];offset+=n
            change=arr[:,4]-arr[:,0]
            av=np.nan if b is None else b+(ds[t-1] if field in ('caption','box') else 0)
            vs=dict(family=m['family'],step=m['step'],qid=m['uid'],i=m['i'],Y=m['Y'],T=T,ntok=m['ntok'],kind=m['kind'],field=field,t=t,word=word,n=n,
               boundary=bound,tag=tag,group=traj,base=b,adv=av,lp8=arr[:,0].mean(),lp16=arr[:,4].mean(),
               u=change.mean(),abs_u=abs(change).mean(),first_u=change[0],w8=arr[:,1].mean(),w16=arr[:,5].mean(),
               c8=arr[0,2],c16=arr[0,6],s8=arr[0,3],s16=arr[0,7],w_first=arr[0,1],
               nplus=(change>0).sum(),nminus=(change<0).sum())
            out.append(vs)
    assert offset==len(data)
    ntot+=offset
df=pd.DataFrame(out)
df['split']=np.where(df.step==17,'holdout','train')
df['dc']=df.c16-df.c8
df['align']=(np.sign(df.u*df.adv)+1)/2
df['pup']=(np.sign(df.u)+1)/2
df['drift_pos']=(np.sign(df.dc)+1)/2
df.to_csv('fields.csv.gz',index=False,compression={'method':'gzip','mtime':0})
tr=df[df.step<17];chosen=tr[tr.base.notna()]
rng=np.random.default_rng(20261218)
def ci(vals):
    a=np.asarray(vals,dtype=float)
    assert np.isfinite(a).all()
    return np.quantile(rng.choice(a,(10000,len(a))).mean(1),[.025,.975])
def report(d,cols,fn,measures=('u','w8','w16','lp8','first_u','abs_u','pup','align')):
    items=[]
    for group,v in d.groupby(cols,sort=True):
        item=dict(zip(cols,group))
        g=v.groupby('family')[list(measures)].mean()
        item.update(n_fam=len(g),n_fields=len(v),n_tok=v.n.sum())
        for t in measures:
            val=g[t].dropna()
            if not len(val):continue
            item[t]=val.mean()
            if t in ['u','w8','align','dc','pup','first_u']:item[t+'_lo'],item[t+'_hi']=ci(val)
        items.append(item)
    pd.DataFrame(items).to_csv(fn,index=False,float_format='%.9g')
report(df,['split','field'],'overall.csv')
report(tr,['field','tag'],'by_sign.csv')
report(chosen[chosen.field.isin(['submit','answer'])],['field','Y','tag'],'by_path.csv')
report(df[df.field=='answer'],['split','kind','Y'],'answer_type.csv')
report(df[df.field.isin(['crop_word','submit'])],['split','word'],'behavior.csv')
report(chosen[chosen.field.isin(['caption','box'])].assign(period=lambda f:np.where(f.step<13,'early','late')),['period','field','tag'],'period.csv')
decision=df[df.field.isin(['crop_word','submit'])].copy()
decision['depth']=decision.t-1
assert not decision.duplicated(['qid','i','depth']).any()
report(decision,['split','depth'],'continue.csv',('c8','c16','s8','s16','dc','drift_pos','w_first'))
report(decision[decision.depth==1],['split','field'],'continue1.csv',('c8','c16','dc','drift_pos'))
# Same question, depth and starting sign. Pair once per flipped action with nearest unflipped
# using pre-update NLL and token length. Retain all comparisons as exploratory.
pairs=[]
for fname in ('caption','box','crop_word'):
    sub=chosen[chosen.field==fname]
    for tag,control,sgn in [('up','neg',1),('down','pos',-1)]:
        for f in sub[sub.tag==tag].itertuples():
            c=sub[(sub.tag==control)&(sub.qid==f.qid)&(sub.t==f.t)]
            if c.empty:continue
            for mode in ('all','near'):
                z=c
                if mode=='near':
                    z=c[(c.word==f.word)&(abs(c.lp8-f.lp8)<=.2)&(abs(np.log(c.n/f.n))<=np.log(1.5))]
                    if z.empty:continue
                    z=z.loc[[(abs(z.lp8-f.lp8)+abs(np.log(z.n/f.n))).idxmin()]]
                pairs.append(dict(field=fname,tag=tag,mode=mode,family=f.family,qid=f.qid,adv=f.adv,n=f.n,
                                  u=sgn*(f.u-z.u.mean()),u_flip=f.u,u_ref=z.u.mean(),nllgap=abs(z.lp8.mean()-f.lp8),
                                  sizegap=abs(z.n.mean()-f.n)))
pairs=pd.DataFrame(pairs)
report(pairs,['field','tag','mode'],'matched.csv',('u','u_flip','u_ref','nllgap','sizegap'))
summary={'gpu':clock,'rows':len(allmeta),'tokens':ntot,'length_sum':sum(m['length'] for m in allmeta),'exact_hashes':len(set(m['hash'] for m in allmeta))}
for split,d in df.groupby('split'):
    a=d[d.field=='answer'];c=d[d.field=='caption']
    summary[split]=dict(paths=len(a),questions=a.qid.nunique(),families=a.family.nunique(),kinds=a.kind.value_counts().to_dict(),
                        boundary=int(a.boundary.sum()),group=a.group.value_counts().to_dict(),turns=len(c),turn_classes=c.tag.value_counts().to_dict(),
                        sources=a.drop_duplicates('family').qid.str.split(':').str[1].value_counts().to_dict(),tokens=int(d.n.sum()))
summary['overlap']=len(set(tr.family)&set(df[df.step==17].family))
assert len(df[df.field=='answer'])==len(allmeta)==637 and ntot==df.n.sum()
assert not df.duplicated(['step','qid','i','t','field']).any()
Path('summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
print(Path('summary.json').read_text())
