"""CARTER Table 3 protocol applied to the current horizon scores; no threshold fitting on validation."""
import json,csv,sys
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
from scipy.special import softmax,expit
from sklearn.metrics import roc_auc_score,balanced_accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
here=Path(__file__).resolve().parent
def rows(p):return list(map(json.loads,p.open()))
def summarize(y,scores,groups,cls=None):
    y=np.array(y,int)
    a=int(y.sum());b=int(len(y)-a)
    result={'positive':a,'negative':b}
    if min(a,b)==0:return result
    f,idx=np.unique(groups,return_inverse=True)
    weight=1/np.bincount(idx)[idx]
    result['families']=len(f)
    rng=np.random.default_rng(20261218)
    if len(f)==len(y):
        pos=rng.multinomial(a,[1/a]*a,size=10000).astype(float)
        neg=rng.multinomial(b,[1/b]*b,size=10000).astype(float)
    else:
        counts=rng.multinomial(len(f),[1/len(f)]*len(f),size=10000)
        weights=counts[:,idx]*weight
        pos=weights[:,y==1];neg=weights[:,y==0]
    den=pos.sum(1)*neg.sum(1)
    valid=den>0;res={}
    for key,s in scores.items():
        s=np.asarray(s)
        actual=roc_auc_score(y,s,sample_weight=weight)
        gt=.5+.5*np.sign(s[y==1,None]-s[None,y==0])
        samples=((pos@gt)*neg).sum(1)[valid]/den[valid]
        res[key]=[actual,*np.quantile(samples,[.025,.975])]
        if key=='H8':base=samples
        elif key=='behavior':
            res['H8_minus_behavior']=[res['H8'][0]-actual,*np.quantile(base-samples,[.025,.975])]
    if cls:
        result['BA05']=balanced_accuracy_score(y,np.asarray(scores[cls])>=.5,sample_weight=weight)
    result['auc']=res
    return result
samples={}
for rank in range(4):
    a=np.load(here.parent/f'r{rank}.npz')
    for r,h in zip(json.loads(str(a['meta'])),a['h'],strict=True):
        if r['i']==-1:samples[r['uid']]=r,h
train=[u for u,(r,h) in samples.items() if r['step']<17]
val=[x['uid'] for x in json.loads((here/'panel.json').read_text())]
pred={x['key']:x for x in rows(here.parent/'predictions.jsonl') if x['split']=='root'}
assert set(pred)==set(val) and len(train)==512
def X(u):return np.stack([samples[k][1] for k in u]).astype(float)
def K(u):return np.array([sum(n<=1 for n in samples[k][0]['counts']) for k in u])
f=[samples[k][0]['family'] for k in train]
freq=Counter(f);w=np.array([1/freq[x] for x in f])
s=StandardScaler().fit(X(train),sample_weight=w)
scale=s.scale_*np.sqrt(np.average((s.transform(X(train))**2).sum(1),weights=w))
reg=LogisticRegression(C=1.,max_iter=500,tol=1e-7).fit((X(train)-s.mean_)/scale,K(train)==0,sample_weight=w)
coef=reg.coef_[0]/scale
bias=reg.intercept_[0]-coef@s.mean_
np.save(here/'natural_long_logit.npy',np.r_[bias,coef])
scores={'H8':np.array([pred[u]['g8'] for u in val]),'behavior':np.array([pred[u]['behavior'] for u in val]),
        'raw_continue':np.array([softmax(samples[u][0]['lp'])[:3].sum() for u in val]),
        'H2':np.array([pred[u]['g2'] for u in val]),'logistic':expit(X(val)@coef+bias)}
def table(k,valid,cls=None):
    r={}
    for m in (1,4,5,6,7,8):
        ix=valid&((k==0)|(k>=m))
        r[m]=summarize(k[ix]==0,{a:v[ix] for a,v in scores.items()},np.array(val)[ix],cls)
    return r
out={'natural':table(K(val),np.ones(len(val),bool),'logistic'),
     'mean_gt2':summarize([pred[u]['target']>2 for u in val],scores,val)}
bank=here.parents[1]/'state_bank_20261218/bank'
ss={r['key']:r for r in rows(bank/'state.jsonl')}
sel=[r for r in rows(here.parent/'predictions.jsonl') if r['split']=='natural']
out['after_first']=summarize([r['target']>=3 for r in sel],dict(H8=[r['g8'] for r in sel],H2=[r['g2'] for r in sel]),[ss[r['key']]['family'] for r in sel])
if (here/'draws.jsonl').exists():
    data=rows(here/'draws.jsonl')
    assert len(data)==len(set(d['seed'] for d in data))==512
    groups=defaultdict(list)
    for r in data:
        assert r['Y'] in (0,1) and (r['valid'] or not r['Y'])
        groups[r['uid']].append(r)
    assert set(groups)==set(val) and all({d['rep'] for d in row}==set(range(8)) for row in groups.values())
    k=np.array([sum(d['Y'] for d in groups[u]) for u in val])
    valid=np.array([all(d['valid'] for d in groups[u]) for u in val])
    out['tool_free']=table(k,valid)
    out['invalid_as_zero']=table(k,np.ones(len(val),bool))
    out['counts']=dict(valid_rows=sum(r['valid'] for r in data),valid_questions=int(sum(valid)),hist=np.bincount(k,minlength=9).tolist())
    with (here/'scores.csv').open('w') as file:
        writer=csv.writer(file)
        writer.writerow(['uid','k_correct','complete','k_short','mean_crops',*scores])
        for j,u in enumerate(val):writer.writerow([u,k[j],valid[j],K(val)[j],pred[u]['target'],*[x[j] for x in scores.values()]])
for t,d in out.items():
    if t=='counts':print(d);continue
    for m,r in ([(0,d)] if 'positive' in d else d.items()):
        print(t,m,r['positive'],r['negative'],{k:np.round(v if k=='H8' else v[0],4).tolist() for k,v in r.get('auc',{}).items()},round(r.get('BA05',-1),3))
(here/'auc.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
