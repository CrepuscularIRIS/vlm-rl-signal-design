"""Same-pair descriptive checks, not independent confirmatory endpoints."""
import numpy as np, json
from analysis import prepare,boot,base,raw
def extra(items):
  feats=['caption','request','observe','image','res_caption','res_box','res_request','head','words','vision','iou']
  diff=[('request','caption'),('observe','caption'),('image','request'),('observe','words'),('avg_lp','request'),('request','length'),('res_box','res_caption')]
  agg=[];fams=[];steps={}
  for x,g in items:
    y,k,i,j,m=prepare(x,g)
    auc={t:(.5+.5*(u>1e-12)-.5*(u< -1e-12)).mean() for t,u in m.items()}
    from collections import defaultdict
    fams.append(g['fam'])
    steps.setdefault(x['step'],[]).append(auc)
    row={a+'-'+b:auc[a]-auc[b] for a,b in diff}
    s=y.astype(float);n=s.sum();f=1.-s;l=f.sum()
    mat=np.outer(s,s)/(n*(n-1))+np.outer(f,f)/(l*(l-1))-(np.outer(s,f)+np.outer(f,s))/(n*l)
    np.fill_diagonal(mat,0.)
    for name in feats:
        row['A_'+name]=np.sum(mat*k[name])
        if name in ['observe','request','res_request','head']:
            np.testing.assert_allclose(row['A_'+name],m[name].mean(),atol=1e-6)
    agg.append(list(row.values()))
  fam,fi,cnt=np.unique(fams,return_inverse=True,return_counts=True)
  av=np.zeros((len(fam),len(agg[0])))
  np.add.at(av,fi,agg)
  return dict(family_stats=dict(zip(row,boot(av/cnt[:,None]))),step_question_mean={s:{t:float(np.mean([r[t] for r in rs])) for t in rs[0]} for s,rs in steps.items()})
if __name__=='__main__':
    d=list(raw())
    out={name:extra([(x,g) for x,g in d if (x['step']==9)==test]) for name,test in [('sg9',True),('sg10_16',False)]}
    (base/'extra.json').write_text(json.dumps(out,indent=2))
