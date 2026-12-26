from pair import *
def measure(tag):
    r=list(csv.DictReader((base/f'gate_{tag}.csv').open()))
    s=(cc/'behavior_testbed/crossbench_reset_audit_20261203/cloud_recovery_F4K8_20261204' if tag=='SFT' else cc/'v6_min_training_20261206/step16_audit/baselines')/'results'
    z={(t['uid'],t['rep']):t for t in read(s/f'{tag}.jsonl') if t['arm']=='K'}
    C=np.array([[int(w) for w in t['repC']] for t in r]);e=np.array([float(t['e']) for t in r])
    tokens=np.array([[z[t['uid'],i]['generated_tokens'] for i in range(8)] for t in r])
    n=np.array([[z[t['uid'],i]['new_crops'] for i in range(8)] for t in r])
    first=np.arange(8)[None,:]<4;first=np.tile(first,(len(C),1))
    k=C[:,:4].sum(1);available=(k==0)|(k==4)
    score=np.where(k==0,1-(1-e)**4,1-e**4)
    best=np.argsort(-np.where(available,score,-1.),kind='stable')[:38]
    mask=first.copy(); mask[best]=True
    assert available[best].all()
    def count(m):
        c=(C*m).sum(1);s=m.sum(1)-c
        return dict(paths=int(m.sum()),both=int(sum(np.minimum(c,s)>0)),two_each=int(sum(np.minimum(c,s)>1)),
                    info=float(np.sum(c*s/(c+s))),tokens=int((tokens*m).sum()),crops=int((n*m).sum()))
    sub=count(mask);old=count(first);full=count(np.ones_like(mask))
    expected={k:old[k]+(count(first|available[:,None])[k]-old[k])*38/sum(available) for k in old}
    assert sub['paths']==760 and sub['both']==json.load((base/'allocation.json').open())[tag]['fixed']['logits']+old['both']
    return dict(start=old,logit=sub,full=full,random=expected)
r={k:measure(k) for k in ['SFT','A','B']}
dump('cost.json',r)
for k,v in r.items():print(k,v)
