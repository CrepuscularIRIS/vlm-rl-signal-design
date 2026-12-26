from regrade import *
from compare import paired_auc,stats,pairboot
from itertools import combinations
import re
def supplements(d,a):
 relaxed={};err=Counter()
 for m in ['actor','sft']:
    for r in d.itertuples():
        t=json.loads((root/m/(r.id+'.json')).read_text())
        for seq in t['res']:
            if seq['end']=='answer':continue
            v=seq['trace'][-1]
            n=seq['base']+len(seq['boxes'])
            z,errors=parse(v,n,seq['arm']=='force')
            err[m,seq['arm'],str(errors) if seq['end']=='invalid' else 'length']+=1
            text=g.txt(v)
            hit=re.findall(r'<answer>(.*?)</answer>',text,flags=re.S)
            if len(hit)!=1 or not judge('G2',hit[0].strip(),r.gold):continue
            for j,key in enumerate(t['keys']):
                if key==seq['key']:relaxed[m,r.id,seq['arm'],j,seq['rep']]=1
 pd.DataFrame([[m,h,e,n] for (m,h,e),n in err.items()],columns=['mode','arm','err','n']).sort_values('n',ascending=False).to_csv('invalid.csv',index=False)
 a['relaxed']=[max(r.y,relaxed.get((r.mode,r.id,'force' if r.stop or r.k==4 else r.arm,r.j,r.rep),0)) for r in a.itertuples()]
 assert (a.relaxed<=a.y+a.invalid).all()
 return a
def main():
 d=read_l();u=read('endpoints.csv')
 a=supplements(d,read('outcomes.csv.gz'))
 rng=np.random.default_rng(20261224)
 out=[];aa=[];perms=[];loo=[];examples=[]
 for model,gp in u.groupby('mode'):
    q=d.merge(gp,on='id')
    data=a[a['mode']==model]
    for arm in ['force','free']:
        armdata=data[data.arm==arm].groupby(['id','j'])[['y','relaxed','extra','invalid']].mean()
        for k in ['y','relaxed','extra','invalid']:
            v=armdata[k].unstack().loc[q.id].values
            g=v[:,:4].mean(1)-v[:,4:].mean(1)
            if k=='y':assert np.array_equal(q[arm].values,g)
            else:q[arm+'_'+k]=g
    for seg,cond in [('all',q.k<5),('open',q.k<4),('1',q.k==1),('2',q.k==2),('3',q.k==3),('4',q.k==4)]:
        r=q[cond];t=data[data.id.isin(r.id)]
        for arm in ['force','free']:
            z=t[t.arm==arm]
            for name,j in [('both',z),('real',z[z.j<4]),('swap',z[z.j>=4])]:
                out.append(dict(model=model,seg=seg,arm=arm,side=name,n=r.shape[0],slots=len(j),more=(j.extra>0).mean(),additional=j.extra.mean(),two=(j.extra>=2).mean(),err=j.invalid.mean(),strict=j.y.mean(),valid_only=j[j.invalid==0].y.mean(),relaxed=j.relaxed.mean()))
    for y,xx in q[q.k<4].groupby('y'):
        for name,q0 in [('old_open',xx[xx.gate_pick]),('open',xx)]:
            x=q0.copy()
            for sub in ['relaxed','strong','allcrop']:
                t=x.copy()
                if sub=='allcrop':t=t[t.allcrop].copy()
                for arm in ['force','free']:
                    if sub=='relaxed':t[arm]=t[arm+'_relaxed']
                    if sub=='strong':t[arm]=t[arm].where(t[arm].abs()>=.125,0)
                aa+=paired_auc(t,dict(reader=model,y=y),name+'_'+sub)
            if name!='old_open':continue
            idx,n,w,total=pairboot(x)
            for method in ['echoG','u','amountG','amountOdds','echoOdds']:
                for arm in ['force','free']:
                    wt=x[method].to_numpy();val=x[arm].to_numpy()
                    org=np.average(val,weights=wt)-val.mean()
                    delta=[np.average(val[idx!=i],weights=wt[idx!=i])-val[idx!=i].mean() for i in range(n)]
                    loo.append(dict(reader=model,y=y,method=method,arm=arm,n=len(wt),gap=org,low=min(delta),high=max(delta),eff=wt.sum()**2/(wt@wt),top=wt.max()/wt.sum()))
            ids=x.id;arr=np.stack([data[data.arm==arm].groupby(['id','j']).y.mean().unstack().loc[ids].values for arm in ['force','free']])
            j=np.array(list(combinations(range(8),4)))
            mixed=2*(arr[:,:,j].mean(-1)-arr.mean(-1)[:,:,None])
            assert np.array_equal(mixed[:,:,0].T,x[['force','free']].to_numpy())
            which=rng.integers(0,70,size=(5000,len(ids)));which[0]=0
            samples=mixed[:,np.arange(len(ids)),which]
            for goal in ['change','mis','big','weighted']:
                for method in ['u','echoG','amountG','Odds']:
                    h=x[method].to_numpy()
                    if goal=='weighted':
                        if method=='Odds':continue
                        z=samples@(h/h.sum()-1/len(h))
                    else:
                        labs={'change':samples!=0,'big':abs(samples)>=.125,'mis':(2*y-1)*samples<0}[goal]
                        p=labs.astype(float);neg=1-p
                        c=h[:,None]-h[None,:]
                        den=p.sum(-1)*neg.sum(-1)
                        z=np.divide(((p@((c>0)+.5*(c==0)))*neg).sum(-1),den,out=np.full_like(den,np.nan),where=den>0)
                    for arm,l in zip(['force','free','difference'],[z[0],z[1],z[1]-z[0]]):
                        low,hi=np.nanquantile(l[1:],[.025,.975])
                        perms.append(dict(reader=model,y=y,arm=arm,method=method,target=goal,obs=l[0],shuffle=np.nanmean(l[1:]),lo=low,hi=hi))
    examples.append(q[['mode','uid','rep','k','id','path','fam','y','depth','gate_pick','p','b','u','echoG','Odds','force','free','force_real_y','force_swap_y','free_real_y','free_swap_y','free_real_steps','free_swap_steps','free_real_bad','free_swap_bad','force_bad' if 'force_bad' in q else 'force_invalid','free_ha','free_hb','free_pa','free_pb']])
 pd.concat(examples).to_csv('cases.csv',index=False)
 for f,v in [('depth',out),('sensitivity',aa),('permutation',perms),('leverage_new',loo)]:
    pd.DataFrame(v).to_csv(f+'.csv',index=False)
    print(f,len(v))
if __name__=='__main__':main()
