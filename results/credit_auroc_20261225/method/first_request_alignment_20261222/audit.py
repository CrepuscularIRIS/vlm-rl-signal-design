"""Read two independent historical panels. No model calls or reward changes."""
import json, gzip, hashlib
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
k0=HERE.parent/'hybrid_k0_eval_20261220/greedy/cost_rollouts.jsonl'
sg=HERE.parent/'gradient_probe_20261218/fields.csv.gz'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def supply():
    groups=defaultdict(list)
    for line in k0.open():
        r=json.loads(line)
        use=r['C']>=1 and not r['excluded'] and r['terminal']=='answer'
        groups[r['step'],r['qid']].append((int(r['Y']),use,use and r.get('fw_status')=='ready'))
    count=Counter()
    for key,g in groups.items():
        assert len(g)==8
        count['G8']+=1;count['mixed_raw']+=int(0<sum(x[0] for x in g)<8)
        for name,j in [('crop',1),('ready',2)]:
            a=[x[0] for x in g if x[j]]
            n=min(sum(a),len(a)-sum(a))
            count[name+'_posneg']+=int(n>=1)
            count[name+'_two_each']+=int(n>=2)
            count[name+'_all8_two_each']+=int(n>=2 and len(a)==8)
            if n>=2:count[name+'_rows']+=len(a)
    return count

def rows():
    d=pd.read_csv(sg)
    assert np.allclose(d.u,d.lp16-d.lp8)
    ix=['family','step','qid','i','split','kind','Y','ntok']
    f=d.loc[((d.t==1)&d.field.isin(['caption','box']))|(d.field=='answer')].copy()
    assert not f.duplicated(ix+['field']).any()
    f['total']=f.n*f.u
    w=f.pivot(index=ix,columns='field',values=['n','total']).dropna()
    n=w.n.copy();s=w.total.copy()
    for v in (n,s):v['joint']=v.caption+v.box
    x=(s/n).reset_index()
    for k in n:
        x['mass_'+k]=s[k].to_numpy()/x.ntok
        x['length_'+k]=n[k].to_numpy()
    x['diff']=x.answer-x.joint
    x['mass_diff']=x.mass_answer-x.mass_joint
    x['src']=x.qid.str.split(':').str[1]
    assert len(x)==d.loc[(d.field=='answer')&(d['T']>0)].shape[0]
    return x,dict(total_answers=int(sum(d.field=='answer')),cross_boundary=int(sum((d.field=='answer')&d.boundary)),
                  g2_cross_boundary=int(sum((d.field=='answer')&d.boundary&(d.kind=='G2'))),
                  g2_total=int(sum((d.field=='answer')&(d.kind=='G2'))))
def summarize(x,total):
    groups=[]
    cols=['caption','box','joint','answer','diff']
    cols+=['mass_'+k for k in cols]
    for (fam,step,q),g in x.groupby(['family','step','qid']):
        good=g[g.Y==1];bad=g[g.Y==0]
        if good.empty or bad.empty: continue
        groups.append(dict(family=fam,step=step,qid=q,src=g.src.iloc[0],kind=g.kind.iloc[0],m=len(good),n=len(bad),
                           **(good[cols].mean()-bad[cols].mean()).to_dict()))
    groups=pd.DataFrame(groups)
    out={'normal_groups':total,'crop_answer_rows':len(x)}
    for tag,mask in [('two_each',(groups.m>=2)&(groups.n>=2)),('one_each',groups.m>=1),
                     ('complete8',(groups.m+groups.n==8)&(groups.m>=2)&(groups.n>=2))]:
        g=groups[mask]
        a=g.groupby('family')[cols].mean().to_numpy()
        if not len(a):out[tag]={'groups':0};continue
        rng=np.random.default_rng(20261222)
        b=a[rng.integers(0,len(a),(10000,len(a)))].mean(axis=1)
        mat=np.vstack([a.mean(axis=0),np.quantile(b,[.025,.975],axis=0)]).T
        out[tag]=dict(groups=len(g),families=len(a),rows=int((g.m+g.n).sum()),success=int(g.m.sum()),failure=int(g.n.sum()),
                      sources=g.src.value_counts().to_dict(),kinds=g.kind.value_counts().to_dict(),
                      C_mean_lo_hi=dict(zip(cols,mat.round(7).tolist())))
    # Post-hoc decomposition. Keep the same groups and family weights.
    picked=groups[(groups.m>=2)&(groups.n>=2)]
    v=x.merge(picked[['step','qid']],on=['step','qid'],how='inner')
    sides={}
    for label,part in v.groupby('Y'):
        a=part.groupby(['family','step','qid'])[cols[:4]].mean().groupby('family').mean().to_numpy()
        b=a[np.random.default_rng(20261222).integers(0,len(a),(10000,len(a)))].mean(axis=1)
        sides[int(label)]=dict(zip(cols[:4],np.vstack([a.mean(0),np.quantile(b,[.025,.975],axis=0)]).T.round(7).tolist()))
    out['posthoc_components']=sides
    out['median_joint_tokens_per_group']=float(v.groupby(['step','qid']).length_joint.sum().median())
    return out,groups

if __name__=='__main__':
    x,meta=rows()
    res=dict(k0=supply(),sg_fields=meta,sha256={p.name:sha(p) for p in (sg,k0)})
    batch=[]
    for split,g in x.groupby('split'):
        total=len(g[['family','step','qid']].drop_duplicates())
        res[split],v=summarize(g,total);batch.append(v)
    pd.concat(batch).to_csv(HERE/'by_question.csv',index=False)
    (HERE/'audit.json').write_text(json.dumps(res,indent=2))
    print(res['k0'],meta)
    for name in ['train','holdout']:
        print(name,res[name]['two_each'])
        for key in ['one_each','complete8']:
            b=res[name][key];print(key,b['groups'],b.get('C_mean_lo_hi',{}).get('joint'))
