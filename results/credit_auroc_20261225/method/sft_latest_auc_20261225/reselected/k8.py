from echo import *
from panel import C
from scipy.stats import rankdata
from scipy.special import logit
from sklearn.metrics import roc_auc_score
import json,hashlib
from itertools import combinations
D=Path('../../state_bank_20261218/bank')
def rows():
 s,l,p=[[json.loads(t) for t in (D/(name+'.jsonl')).read_text().splitlines()] for name in ['state','labels','probe']]
 head=np.load(D/'heads.npz')
 hid=dict(np.load(D/'hidden.npz'))
 a=[]
 for idx,(r,w,h) in enumerate(zip(s,l,p,strict=True)):
    assert r['key']==w['key']==h['key']==hid['key'][idx]
    if r['split']!='panel' or w['force'] is None:continue
    assert h['fold']==-1 and len(w['force'])==4 and len(w['draws'])==8
    pr=np.clip(r['gold'],1e-12,1-1e-12)
    href=head['more_cost__H']
    assert abs(np.clip(hid['H'][idx]@href[1:]+href[0],1,4)-h['more_cost__H'])<1e-7
    m=dict(uid=r['uid'],fam=r['family'],bench=r['bench'],model=r['readout'],prefix=r['prefix'],mc=r['mc'],G=pr,logG=np.log(pr),odds=logit(pr),lowG=1-pr,U=4*pr*(1-pr),commit=r['p'][3],stop=r['p_stop'],cont=r['p_continue'],continue_margin=-r['margin'],delta_stop=r['delta_stop'],entropy=r['entropy'],actionEntropy=r['action_entropy'],sat=r['saturation'],H=h['more_Y__H'],Hnatural=h['natural_Y__H'],Hstop=h['answer_Y__H'],horizon=h['more_cost__H'],one_more=h['one_more__H'],H_cost=h['cost__H'],H_full=h['full_budget__H'],HCminusG=h['more_Y__H']-pr,BGLP=h['more_Y__BGLP'],BGLPminusG=h['more_Y__BGLP']-pr,expected_cost=r['p_continue']*h['more_cost__H'],length=r['length'],vis=r['vis'][-1],incl=1.,retry=w['force_retry'])
    for i,z in enumerate(['locate','reexamine','fallback','commit','abstain']):m[z]=r['p'][i]
    a.append(m)
 d=pd.DataFrame(a)
 assert len(d)==456 and d.groupby('uid').prefix.nunique().max()==1 and d.groupby('model').uid.nunique().min()==152
 for tag in ['A','B','SFT']:
    base=C/('behavior_testbed/crossbench_reset_audit_20261203/cloud_recovery_F4K8_20261204' if tag=='SFT' else 'v6_min_training_20261206/step16_audit/baselines')
    rc=json.loads((base/f'results/{tag}_receipt.json').read_text())
    assert rc['prefix_match'] and rc['strict_double_score']
    bank={}
    for l in (base/f'results/{tag}.jsonl').open():
        v=json.loads(l)
        if v['arm']=='F':bank.setdefault(v['uid'],[]).append(v)
    kr=Path('records/results')
    assert json.load(open(kr/(tag+'_receipt.json')))['rows']==1216
    for v in map(json.loads,(kr/(tag+'.jsonl')).open()):
        assert v['arm']=='K' and all(k==[0,j+1] for j,(k,n) in enumerate(v['visibility']))
        bank[v['uid']].append(v)
    for i,r in d[d.model==tag].iterrows():
        z=bank[r.uid]
        assert len(z)==12 and all(v['natural_prefix']==r.prefix for v in z)
        f=[v['Y'] for v in z if v['arm']=='F']
        nat=sorted([v for v in z if v['arm']=='K'],key=lambda x:x['rep'])
        assert len(f)==4 and len(nat)==8 and all(v['prefix']==r.prefix for v in nat)
        co=[v['Y'] for v in nat if v['new_crops']>0]
        stop=[v['Y'] for v in nat if not v['new_crops'] and v['legal'] and v['terminal']=='answer']
        d.loc[i,['S','nC','hits','QC','nStop','QStop','Y','invalid0','length_real']]=[np.mean(f),len(co),sum(co),np.mean(co) if co else np.nan,len(stop),np.mean(stop) if stop else np.nan,np.mean([v['Y'] for v in nat]),8-len(co)-len(stop),np.mean([v['new_crops'] for v in nat])]
        d.loc[i,'force_vec']=''.join(map(str,map(int,f)));d.loc[i,'cont_vec']=''.join(map(str,map(int,co)))
 d['gain']=d.QC-d.S;d['stop_gain']=d.QC-d.QStop;d['policy_gain']=d.Y-d.S
 return d
methods=['G','odds','logG','lowG','U','commit','stop','cont','continue_margin','delta_stop','locate','reexamine','fallback','abstain','entropy','actionEntropy','sat','H','Hnatural','Hstop','horizon','one_more','H_cost','H_full','HCminusG','BGLP','BGLPminusG','expected_cost','length','vis']
def fast(d,event,cols,match=None):
 # pair-weighted AUC, with family resampling. No population weights on these complete panels.
 idx,n,w=boot(d);p,b=np.where(event)[0],np.where(~event)[0]
 i=np.repeat(p,len(b));j=np.tile(b,len(p))
 if match:
    m=d[match].to_numpy();k=m[i]==m[j];i=i[k];j=j[k]
 if not len(i):return []
 a=d[cols].to_numpy(dtype=float);assert np.isfinite(a).all()
 wins=.5+.5*np.sign(a[i]-a[j])
 den=None
 if match in ['uid','fam','path']:
    assert np.all(idx[i]==idx[j])
    ww=w[:,idx[i]]
    den=ww.sum(1);num=ww@wins
 else:
    num=[];den=[]
    for ww in np.array_split(w,32):
        h=ww[:,idx[i]]*ww[:,idx[j]]
        num.append(h@wins);den.append(h.sum(1))
    den=np.concatenate(den);num=np.concatenate(num)
 t=np.divide(num,den[:,None],out=np.full_like(num,np.nan),where=den[:,None]>0)
 res=[]
 for k,s in enumerate(cols):
    v=t[:,k];lo,hi=ci(v);delta=v-t[:,0];l,r=ci(delta)
    if not match:assert np.isclose(v[0],roc_auc_score(event,a[:,k]))
    res.append(dict(score=s,n=len(d),pos=len(p),pairs=len(i),families=len(set(idx[i])|set(idx[j])),auc=v[0],lo=lo,hi=hi,ref=cols[0],delta=delta[0],dlo=l,dhi=r,valid=sum(np.isfinite(v[1:]))))
 return res
def noise(x,cols):
 rng=np.random.default_rng(20261224)
 nc=x.nC.to_numpy(int);wins=x.hits.to_numpy(int)+(x.S.to_numpy()*4).astype(int)
 f=rng.hypergeometric(wins,nc+4-wins,4,size=(5000,len(x)))
 an=(wins-f)*4>nc*f
 # Under equal arms, redistribute the observed successes across F and C, keeping sample counts.
 an[0]=x.gain>0
 n=an.sum(1);den=n*(len(x)-n)
 ranks=rankdata(x[cols].values,axis=0)
 mat=(an@ranks-(n*(n+1)/2)[:,None])/den[:,None]
 lo,hi=np.quantile(mat[1:],[.025,.975],axis=0)
 return [dict(score=s,auc=mat[0,k],null=mat[1:,k].mean(),q025=lo[k],q975=hi[k]) for k,s in enumerate(cols)]
def main():
 d=rows();d.to_csv('continue_k8.csv',index=False)
 rows_out=[];mix=[];count=[]
 for tag,t in d.groupby('model'):
    for kind,a in [('mc',t[t.mc==1]),('short',t[t.mc==0])]:
        x=a[a.nC>0].copy()
        count.append(dict(model=tag,type=kind,n=len(a),nC=len(x),stop_both=x.QStop.notna().sum(),nC4=sum(a.nC>=4),Cdraws=int(a.nC.sum()),invalid0=int(a.invalid0.sum()),positive=sum(x.gain>0),negative=sum(x.gain<0),ties=sum(x.gain==0),gain=x.gain.mean(),q=x.QC.mean(),s=x.S.mean(),retry=sum(a.retry)))
        cols=methods if kind=='mc' else [k for k in methods if k not in ['U','odds']]
        if kind=='mc':mix+=[dict(tag=tag,**r) for r in noise(x,cols)]
        for target,v,y in [('gain',x,'gain'),('gain4',x[x.nC>=4],'gain'),('direction',x[x.gain!=0],'gain'),('vs_stop',x[x.QStop.notna()],'stop_gain'),('policy',a,'policy_gain'),('cost3',a,'cost3'),('qc50',x,'qc50'),('S50',a,'S50')]:
            if not len(v):continue
            y0={'cost3':v.length_real>=3,'qc50':v.QC>=.5,'S50':v.S>=.5}.get(y)
            if y0 is None:y0=v[y]>0
            for m in ([None,'bench','S'] if target=='gain' else [None]):
                for r in fast(v,y0.to_numpy(),cols,m):
                    rows_out.append(dict(tag=tag,kind=kind,target=target,match=m or 'all',**r))
            if target=='gain':assert not fast(v,y0.to_numpy(),cols,'uid')
 pd.DataFrame(count).to_csv('k8_counts.csv',index=False)
 pd.DataFrame(rows_out).to_csv('k8_auc.csv',index=False);pd.DataFrame(mix).to_csv('k8_noise.csv',index=False)
 print(pd.DataFrame(count).round(3).to_string(index=False))
 print(pd.DataFrame(rows_out).query('kind=="mc" and match=="all" and target=="gain"').pivot(index='score',columns='tag',values='auc').round(3))
if __name__=='__main__':main()
