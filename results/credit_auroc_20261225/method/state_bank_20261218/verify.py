"""Validate saved data and recompute every held-out score from exported heads."""
from pathlib import Path
from collections import Counter
from scipy.special import expit,softmax
import numpy as np,json
from behavior import behavior
root=Path(__file__).resolve().parent
b=root/'bank'
def read(k):return [json.loads(s) for s in (b/(k+'.jsonl')).open()]
a,y,p=[read(k) for k in ['state','labels','probe']]
m=json.loads((b/'manifest.json').read_text())
with np.load(b/'hidden.npz') as file:
    d,h,keys=file['D'],file['H'],file['key']
assert d.shape==h.shape==(2067,2560)
assert len(set(keys))==2067 and all(np.isfinite(t).all() for t in (d,h))
assert [x['key'] for x in a]==[x['key'] for x in y]==[x['key'] for x in p]==keys.tolist()
fold={}
for r,t in zip(a,p):
    assert fold.setdefault(r['family'],t['fold'])==t['fold']
    assert (t['fold']==-1)==(r['split']!='fit')
    assert (r['delta_margin'] is None)==(r['split']!='panel')
    assert np.isclose(r['p_continue']+r['p_stop'],1)
    assert np.isclose(r['p_stop'],expit(r['margin']))
    assert np.isclose(r['p_stop'],sum(softmax(np.array(r['lp'])/r['temperature'])[3:]))
    assert len(t)==50 and np.isfinite([v for k,v in t.items() if k!='key']).all()
    assert not set(r)&{'N','S','Y','force','draws','word'}
for l in ([0,-999,-999,-999,-999],[-999,-999,-999,0,-999]):
    z=behavior(l,.7,.1,l)
    assert z['delta_margin']==0 and z['entropy']==0
def col(k):return np.array([x[k] for x in a])
lp=col('lp')
test=col('split')!='fit'
X=dict(B=np.column_stack([col('mc'),col('length'),col('vis')]),L=lp-lp.mean(1,keepdims=True),P=col('p'),H=h,D=d,G=col('gold')[:,None])
with np.load(b/'heads.npz') as heads:
    assert len(heads.files)==48
    for key in heads.files:
        name,model=key.split('__')
        vec=np.column_stack([X[j][test] for j in model]).astype(float)
        w=heads[key]
        raw=vec@w[1:]+w[0]
        val=raw.clip(int(name=='more_cost'),4) if name.endswith('cost') else expit(raw)
        assert np.allclose(val,np.array([r[key] for r in p])[test],atol=1e-10,rtol=0)
print('OK',len(a),'states,',sum(test),'held-out,',sum(test)*48,'predictions verified, folds by SHA disjoint')
print('F4 rows by type, raw score vs F4 MSE, paired Gold - H and 95% CI')
for k in ['SFT','A','B']:
    for mc in [None,1,0]:
        ii=[i for i,r in enumerate(a) if r['readout']==k and (mc is None or r['mc']==mc)]
        f=np.array([np.mean(y[i]['force']) for i in ii])
        e=np.stack([(v-f)**2 for v in (col('p_stop')[ii],np.array([p[i]['answer_Y__H'] for i in ii]),col('gold')[ii])])
        diff=e[2]-e[1]
        bs=np.random.default_rng(20261218).integers(len(ii),size=(10000,len(ii)))
        print(k,mc,len(ii),e.mean(1).round(5),np.round([diff.mean(),*np.quantile(diff[bs].mean(1),[.025,.975])],5),'retries',sum(y[i]['force_retry'] for i in ii))
print('SG16 natural continues', Counter((v['N'],v['Y']) for v,r in zip(y,a) if r['split']=='natural' and v['N']>0))
