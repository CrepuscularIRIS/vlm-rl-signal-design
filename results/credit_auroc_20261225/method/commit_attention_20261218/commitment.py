"""Option-restricted proxy. No free decoding. Include unstable/wrong trajectories."""
from data import *
import csv
from sklearn.metrics import roc_auc_score
def analyze(cases):
    mc=[r for r in cases if r['step']==17 and r['mc']]
    roots={r['uid']:r for r in mc if r['t']==0}
    assert len(roots)==sum(r['t']==0 for r in mc)
    paths=defaultdict(dict)
    for r in mc:
        if r['t']>0:
            key=r['uid'],r['i']
            assert r['t'] not in paths[key]
            paths[key][r['t']]=r
    out=[];ties=0
    for uid,root in roots.items():
        for i in range(8):
            z=paths[uid,i]
            if not z:
                # Only add zero-crop trajectories on explicit evidence from their own slot.
                if i==0 and root['T']==0:z={0:root}
                else:continue
            end=z[max(z)];T=end['T']
            z[0]=root
            assert set(z)==set(range(T+1)) and all(r['gold']==root['gold'] for r in z.values())
            g=root['gold']
            probs=np.array([z[t]['probs'] for t in range(T+1)])
            top=probs.argmax(1);win=top==g
            hi=probs.max(1);gap=hi-np.sort(probs,axis=1)[:,-2]
            ties+=int((gap[1:]==0).sum())
            first=np.flatnonzero(win)
            t=int(first[0]) if len(first) else T+1
            stable=next((k for k in range(T+1) if win[k:].all()),T+1)
            final=end['final']
            valid=final in list('ABCDE')[:probs.shape[1]]
            if valid:assert end['Y']==int(final==chr(65+g))
            r=dict(family=root['family'],uid=uid,slot=i,T=T,Y=end['Y'],gold=g,top=top.tolist(),
                   confidence=hi.tolist(),margin=gap.tolist(),p_gold=probs[:,g].tolist(),
                   first=t if t<=T else None,stable=stable if stable<=T else None,
                   early=int(t<T),ever=int(t<=T),revert=int(t<T and not win[t:].all()),
                   lost=int(t<T and not win[T]),extra=max(T-t,0),ratio=max(T-t,0)/max(T,1),
                   direct0=int(win[0]),directT=int(win[T]),correct_end=int(end['Y']==1),
                   stable_wrong=int(not win[0] and (top==top[0]).all()),valid=int(valid))
            if T:
                r.update(correct1=int(win[1]),next=int(T>1),confidence1=float(hi[1]),
                    stable1=int((top[1:]==top[1]).all()),loss1=int(win[1] and not win[1:].all()),
                    agree1=int(final==chr(65+top[1])) if valid else None,margin1=float(gap[1]),
                    wrong1=int(not win[1]),recover1=int(not win[1] and win[T]),
                    tie1=int(gap[1]==0),same_end1=int(top[1]==top[-1]))
            out.append(r)
    # Primary cohort requires at least one observed delivered crop for every path.
    rows=[r for r in out if r['T']>=1]
    early=[r for r in rows if r['early']]
    later=[r for r in rows if r['T']>=2]
    cohorts={'delivered':rows,'early':early,'early_t1plus':[r for r in early if r['first']>0],
             'no_hit':[r for r in rows if not r['ever']], 'continued':later,
             'correct1':[r for r in rows if r['correct1']],
             'correct1_cont':[r for r in later if r['correct1']],
             'wrong1_cont':[r for r in later if not r['correct1']],
             'stable_wrong1_cont':[r for r in later if not r['correct1'] and r['stable1']],
             'confident1_cont':[r for r in later if r['confidence1']>=.9],
             'confident1_correct_cont':[r for r in later if r['correct1'] and r['confidence1']>=.9],
             'confident1_wrong_cont':[r for r in later if not r['correct1'] and r['confidence1']>=.9]}
    stats=dict(questions=len(roots),states=len(mc),ties_post=ties,cohorts={})
    for k,z in cohorts.items():
        sub=dict(n=len(z),families=len({r['family'] for r in z}),sources=dict(Counter(r['uid'].split(':')[1] for r in z)))
        for t in ['T','Y','early','ever','revert','lost','extra','ratio','direct0','directT','stable_wrong','correct1','next','stable1','loss1','wrong1','recover1','same_end1','tie1','valid','agree1']:
            selected=[r for r in z if r.get(t) is not None]
            sub[t]=dict(total=sum(r[t] for r in selected),count=len(selected),avg=summarize(selected,t)['value'])
        stats['cohorts'][k]=sub
        print(k,len(z),sub['families'],[(t,sub[t]['total'],round((sub[t]['avg'] or [0])[0],3)) for t in ['Y','early','revert','stable1','wrong1']])
    def auc(z,key,target):
        z=[v for v in z if v.get(target) is not None]
        ids,inv,cnt=np.unique([v['family'] for v in z],return_inverse=True,return_counts=True)
        scores=np.array([v[key] for v in z])
        y=np.array([v[target] for v in z])
        if len(set(y))<2:return None
        A=(inv[None,:]==np.arange(len(ids))[:,None])/cnt[:,None]
        W=.5+.5*np.sign(scores[:,None]-scores[None,:])
        d=y[:,None]*(1-y)[None,:]
        num=A@(W*d)@A.T;den=A@d@A.T
        n=len(ids)
        bs=np.random.default_rng(20261218).integers(n,size=(10000,n))
        bw=np.zeros((10000,n));np.add.at(bw,(np.arange(10000)[:,None],bs),1)
        with np.errstate(divide='ignore',invalid='ignore'):
            dist=((bw@num)*bw).sum(1)/((bw@den)*bw).sum(1)
        assert np.isclose(num.sum()/den.sum(),roc_auc_score(y,scores,sample_weight=1/cnt[inv]))
        return [num.sum()/den.sum(),*np.quantile(dist[np.isfinite(dist)],[.025,.975])]
    for r in later:r['G1']=r['p_gold'][1]
    stats['auc']={t:{v:auc(later,v,t) for v in ('confidence1','margin1','G1')} for t in ['stable1','agree1','Y']}
    (base/'commitment.json').write_text(json.dumps(stats,allow_nan=False,indent=2)+'\n')
    (base/'paths.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in rows))
    print('AUC',stats['auc'])
if __name__=='__main__':analyze(load()[0])
