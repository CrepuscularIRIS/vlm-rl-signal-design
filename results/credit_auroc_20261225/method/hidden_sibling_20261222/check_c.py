"""Post-hoc, descriptive overlap of old SG training samples. No held-out C."""
from analysis import prepare,boot,base,raw,win
import pandas as pd
import numpy as np
import json
from itertools import combinations
def check(data):
    d=pd.read_csv('../gradient_probe_20261218/fields.csv.gz')
    d=d[(d['split']=='train')&(d.t==1)&d.field.isin(['caption','box'])]
    groups={(step,q):f for (step,q),f in d.groupby(['step','qid'])}
    records=[];count=0
    for x,g in data:
        key=x['step'],x['q']
        if key not in groups:continue
        f=groups[key].sort_values(['i','field'])
        assert f.i.to_list()==list(np.arange(8).repeat(2))
        assert f.Y.to_list()==list(np.repeat(g['y'],2))
        length=f.n.to_numpy().reshape(8,2)
        assert np.array_equal(length.sum(1),x['length'])
        l8=np.average(f.lp8.to_numpy().reshape(8,2),axis=1,weights=length)
        delta=np.average(f.u.to_numpy().reshape(8,2),axis=1,weights=length)
        np.testing.assert_allclose(l8,x['avg_lp'],atol=.005)
        y,K,*_=prepare(x,g)
        count+=1
        for yy in [0,1]:
            for a,b in combinations(np.where(y==yy)[0],2):
                keep=~np.isin(np.arange(8),[a,b])
                ok=keep&(y==1);bad=keep&(y==0)
                support=bool(ok.any() and bad.any())
                r=dict(step=key[0],qid=key[1],family=g['fam'],side=yy,i=int(a),j=int(b),delta=delta[a]-delta[b],support=support)
                for name in ['request','observe','res_request','head','vision','iou']:
                    v=K[name][a]-K[name][b]
                    margin=v[ok].mean()-v[bad].mean() if support else 0.
                    r[name]=float(win(np.array([margin*np.sign(r['delta'])]))[0])
                records.append(r)
    f=pd.DataFrame(records)
    f.to_csv(base/'C_same_outcome.csv',index=False)
    cols=list(f.columns[-6:]);out={'overlap_groups':count}
    for v in [0,1]:
        for sup in [0,1]:
            z=f[(f.side==v)&(f.support|bool(sup))]
            by=z.groupby('family')[cols].mean()
            out[f'side{v}_ties{int(sup)}']=dict(pairs=len(z),families=len(by),score=dict(zip(cols,boot(by.to_numpy()))))
    (base/'c_check.json').write_text(json.dumps(out,indent=2))
    print(out)
if __name__=='__main__':check(list(raw()))
