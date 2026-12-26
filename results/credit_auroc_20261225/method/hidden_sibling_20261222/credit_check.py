"""Check if the sign of within-failure ordering is already present in the assigned advantages."""
import json
from analysis import raw,base,prepare,win,boot
import pandas as pd
import numpy as np
from itertools import combinations
d=pd.read_csv('../gradient_probe_20261218/fields.csv.gz')
d=d[(d.split=='train') & (d.t==1)&d.field.isin(['caption','box'])]
by={(s,q):f.sort_values(['i','field']) for (s,q),f in d.groupby(['step','qid'])}
rows=[]
for x,g in raw():
 f=by.get((x['step'],x['q']))
 if f is None:continue
 assert np.array_equal(f.i.values,np.arange(8).repeat(2))
 y,K,_,_,_=prepare(x,g)
 l=f.n.to_numpy().reshape(8,2)
 avg=lambda c:np.average(f[c].to_numpy().reshape(8,2),weights=l,axis=1)
 adv=avg('adv');base0=avg('base');u=avg('u');lp=avg('lp8')
 assert np.allclose(adv,f.adv.values[::2])
 mass=adv*l.sum(1)/avg('ntok')
 for i,j in combinations(np.where(y==0)[0],2):
    keep=~np.isin(np.arange(8),[i,j])
    pos=keep&(y==1);neg=keep&(y==0)
    if not neg.any():continue
    assert abs(base0[i]-base0[j])<1e-6
    r=dict(fam=g['fam'],source=g['src'],step=g['step'],q=g['q'],i=i,j=j)
    for name in ['request','observe','head']:
        sim=K[name][i]-K[name][j];sign=np.sign(sim[pos].mean()-sim[neg].mean())
        for key,var in [('adv',adv),('mass',mass),('u',u),('lp8',lp)]:
            r[name+'_'+key]=float(win(np.array([sign*(var[i]-var[j])]))[0])
    r['adv_u']=float(win(np.array([(adv[i]-adv[j])*np.sign(u[i]-u[j])]))[0])
    r['observe_adv_minus_u']=r['observe_adv']-r['observe_u']
    rows.append(r)
z=pd.DataFrame(rows);a=z.groupby('fam')[z.columns[6:]].mean()
out=dict(n=len(z),sources=z.drop_duplicates('fam').source.value_counts().to_dict(),stats=dict(zip(a.columns,boot(a.to_numpy()))))
z.to_csv(base/'failure_writes.csv',index=False)
(base/'failure_writes.json').write_text(json.dumps(out,indent=2));print(out)
