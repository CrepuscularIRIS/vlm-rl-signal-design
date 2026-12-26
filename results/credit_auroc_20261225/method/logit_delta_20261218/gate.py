"""All panel data are evaluation only. Distinguish natural stop, delivery and forced answer."""
from pair import *
import re
from scipy.special import logsumexp
from sklearn.metrics import roc_auc_score
def auc(y,score,src):
    keep=(y==0)|(y>=2)
    y=y[keep];src=src[keep];score=score[keep]
    p=(y>=2);z=~p;np1=p.sum();nz=z.sum()
    if not np1*nz:return None
    m=acc(score[p,None]-score[None,z]);within=(src[p,None]==src[None,z])
    assert np.isclose(m.mean(),roc_auc_score(p,score))
    rng=np.random.default_rng(20261218)
    a=rng.multinomial(np1,np.ones(np1)/np1,10000)
    b=rng.multinomial(nz,np.ones(nz)/nz,10000)
    def stat(w):
        den=((a@w.astype(float))*b).sum(1)
        v=((a@(m*w))*b).sum(1)
        return [m[w].mean(),*np.quantile(v[den>0]/den[den>0],[.025,.975])]
    return dict(positive=int(np1),negative=int(nz),pooled=stat(np.ones_like(within)),within=stat(within))
def panel(tag,states,labels):
    folder=(cc/'behavior_testbed/crossbench_reset_audit_20261203/cloud_recovery_F4K8_20261204' if tag=='SFT' else cc/'v6_min_training_20261206/step16_audit/baselines')/'results'
    raw=defaultdict(list)
    for r in read(folder/(tag+'.jsonl')):raw[r['uid'],r['arm']].append(r)
    panel=[]
    for x,y in zip(states,labels):
        if x['readout']!=tag or x['split']!='panel':continue
        def arm(k):
            d=sorted(raw[x['uid'],k],key=lambda row:row['rep'])
            assert [r['rep'] for r in d]==list(range(8 if k=='K' else 4))
            assert all(r['natural_prefix']==x['prefix'] for r in d)
            return d
        Z=arm('K');D=arm('F');R=arm('F0')
        assert [r['Y'] for r in D]==y['force']
        assert [[r['new_crops'],r['Y']] for r in Z]==y['draws']
        c=[];yn=[]
        for z in Z:
            word=re.search(r'Step 2 \| (\w+)',z['turns'][0]['text'])[1]
            assert word in ('locate','re_examine','fallback','commit','abstain')
            c.append(int(word not in ('commit','abstain')));yn.append(z['Y'])
        c=np.array(c);yn=np.array(yn)
        e=x['p_continue'];q=c.mean()
        panel.append(dict(uid=x['uid'],src=x['bench'],family=x['family'],kind=x['mc'],e=e,q=q,G=x['gold'],mass=x['mass'],change=x['delta_margin'],
            disagreement=int(sum(c!=[z['new_crops']>0 for z in Z])),V=yn.mean(),cy=(c*yn).mean(),Yc=yn[c==1].mean() if c.sum() else None,Ys=yn[c==0].mean() if not c.all() else None,
            F4=sum(v['Y'] for v in D),F0=sum(v['Y'] for v in R),repC=''.join(map(str,c)),repY=''.join(map(str,yn))))
    assert len(panel)==len({x['family'] for x in panel})==152
    with (base/f'gate_{tag}.csv').open('w') as out:
        w=csv.DictWriter(out,fieldnames=panel[0].keys());w.writeheader();w.writerows(panel)
    def col(k):return np.array([x[k] for x in panel])
    g,e,q,v,cy,src,f,f0,dm=[col(k) for k in ['G','e','q','V','cy','src','F4','F0','change']]
    mixed=(q>0)&(q<1);d=e*(1-e)
    # C,Y observed in the same independent draw. U-statistic subtracts C times a different Y.
    true_den=q*(1-q)*8/7
    true_num=(cy-q*v)*8/7
    yC=cy/np.where(q==0,1,q);yS=(v-cy)/np.where(q==1,1,1-q)
    assert np.allclose(true_num,true_den*(yC-yS))
    assert np.allclose(cy-e*v,(7/8)*true_num+(q-e)*v)
    def ratio(a,b,i):
        if not i.any() or not b[i].sum():return None
        n=i.sum();draw=np.random.default_rng(20261218).integers(n,size=(10000,n))
        den=b[i][draw].sum(1);num=a[i][draw].sum(1);ok=den>1e-10
        if ok.mean()<.90:return None
        return [a[i].sum()/b[i].sum(),*np.quantile(num[ok]/den[ok],[.025,.975])]
    def summarize(i):
        n=int(sum(i));m=i&mixed;cnt=i&(q>0)
        if not n:return {}
        out=dict(n=n,mixed=int(m.sum()),continues=int(cnt.sum()),saturated=int(((e<=.01)|(e>=.99))[i].sum()),effective=float(d[i].sum()**2/np.sum(d[i]**2)),
             q=q[i].mean(),e=e[i].mean(),mae=abs(q[i]-e[i]).mean(),gap=ci((q-e)[i]),
             logit=ratio(cy-e*v,d,i),natural=ratio(true_num,true_den,i),equal=ci((yC-yS)[m]),
             direct=ci((yC-f/4)[cnt]),naturalS_F4=ci((yS-f/4)[m]),direct_mix=ci((yC-f/4)[m]),
             overlap=d[i].mean(),recorded=true_den[i].mean(),raw_moment=(cy-e*v)[i].mean(),offset=((q-e)*v)[i].mean())
        return out
    t={'all':np.ones(len(q),bool),'open':col('kind')==0,'mc':col('kind')==1}
    for k in (0,1):
        for j in range(3):t[f'{k}_{j}']=(col('kind')==k)&(np.minimum(2,(g*3).astype(int))==j)
    for k in sorted(set(src)):t[k]=(src==k)
    for name,mask in [('low',g<1/3),('mid',(g>=1/3)&(g<2/3)),('high',g>=2/3)]:t[name]=mask
    out={name:summarize(i) for name,i in t.items()}
    out['other']=dict(delivery_mismatch=int(col('disagreement').sum()),mass_min=col('mass').min(),delta=ci(acc((f-f0)*dm)[f!=f0]),changed=int(sum(f!=f0)),
                      delta_all=ci(acc((f-f0)*dm)),up=int(sum(f>f0)),down=int(sum(f<f0)),
                      Gold_auc=auc(f,g,src),stop_auc=auc(f,1-e,src),delta_auc=auc(f,dm,src))
    return out
if __name__=='__main__':
    r={}
    for tag in ('SFT','A','B'):
        r[tag]=panel(tag,read(bank/'state.jsonl'),read(bank/'labels.jsonl'))
        print(tag,r[tag]['all'])
        for k in ('low','mid','high','mc','open'):
            v=r[tag][k];print(k,v['n'],v['mixed'],np.round([v[key][0] if v[key] else np.nan for key in ('logit','natural','equal','direct')],3))
        v=r[tag]['other'];print(v['changed'],v['up'],v['down'],v['delivery_mismatch'],v['delta'],[v[k]['within'][0] for k in ('Gold_auc','stop_auc','delta_auc')])
    dump('gate.json',r)
