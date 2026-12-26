from pair import *
from schedule import choose
q=json.load((base/'cost.json').open())
p=json.load((base/'paired.json').open())
g=json.load((base/'gate.json').open())
decomp=json.load((base/'decomposition.json').open())
for tag in ['SFT','A','B']:
    data=list(csv.DictReader((base/f'gate_{tag}.csv').open()))
    C=np.array([list(map(int,x['repC'])) for x in data])
    Y=np.array([list(map(int,x['repY'])) for x in data])
    e=np.array([float(x['e']) for x in data])
    first=C[:,:4].copy()
    picks,probs=choose(e,first)
    assert len(picks)==38 and np.all(np.diff(probs)<=0)
    k=first.sum(1)
    assert all(k[i] in (0,4) for i in picks)
    k[picks]=C[picks].sum(1);n=np.full(len(data),4);n[picks]=8
    assert sum((k>0)&(k<n))==q[tag]['logit']['both']
    assert sum((k>=2)&(k<=n-2))==q[tag]['logit']['two_each']
    est=((C-e[:,None])*Y).mean()/(e*(1-e)).mean()
    assert np.isclose(est,g[tag]['all']['logit'][0])
    ii,jj=np.where((C.sum(1)>0)[:,None] & (C==1))
    num=den=0
    for i,j in zip(ii,jj):
        num+=sum(Y[i,j]-Y[i,h] for h in np.where(C[i]==0)[0])
        den+=sum(C[i]==0)
    assert np.isclose(num/den,g[tag]['all']['natural'][0])
    for level in ('low','mid','high'):
        v=np.array(decomp[tag]['raw'][level]['mean'])[:,0]
        assert np.isclose(v[0],v[1]+v[2]) and np.isclose(v[0],v[4]-v[5])
    print(tag,'OK',len(data),'histories,',len(picks),'selected')
assert choose([0,1,.3],[[0,0],[1,1],[1,0]])[0].size==0
s=list(csv.DictReader((base/'scores.csv').open()))
z=defaultdict(list)
for t in s:
    if t['step']=='17':z[t['uid']].append(t)
for name in ('rowH','pairH','pairL','pairLH'):
    v=[roc_auc_score([int(float(x['Y'])) for x in r],[float(x[name]) for x in r]) for r in z.values() if len(set(x['Y'] for x in r))==2]
    assert len(v)==22 and np.isclose(np.mean(v),p['holdout'][name]['paired'][0])
print('All held-out within-question AUROCs checked')
