from nine_table import *
from collections import Counter
import sys
sys.path.insert(0,'../visual_sibling_20261222')
from analyze import scores,win
rows=[];status=Counter();eps=[]
def cos(x):
 t=np.maximum(np.diagonal(x),0)**.5
 return x/np.maximum(t[:,None]*t[None,:],1e-30)
for i,c in enumerate(j('nine.json')):
 q=get('kernels',i)
 status[q.get('reason','ok')]+=1
 if 'y' not in q:continue
 r=get('episodes',i);t=r['rows'];y=np.array(q['y']);assert np.array_equal(y,[a['Y'] for a in t])
 b=np.array([a['boxes'][0] for a in t])
 a=np.prod(b[:,2:]-b[:,:2],axis=-1)
 inter=np.maximum(0,np.minimum(b[:,None,2:],b[None,:,2:])-np.maximum(b[:,None,:2],b[None,:,:2])).prod(-1)
 ks=dict(iou=inter/(a[:,None]+a[None,:]-inter),area=np.minimum(a[:,None],a[None,:])/np.maximum(a[:,None],a[None,:]))
 for key,z in q['vec'].items():ks[key]=cos(np.array(z))
 cent=np.eye(8)-1/8
 ks['main_center']=cos(cent@np.array(q['vec']['main'])@cent)
 for temp,v in q['stats'].items():
    eps.append(v['err'])
    for f,g,l in zip(['caption','bbox','joint'],np.array(v['gram']),np.array(v['lp'])):
        for k,mat in zip('HXUTPG',g[:6]):ks[f'{f}_{k}_{temp}']=cos(mat)
        for coef in [.25,.5,.75]:ks[f'{f}_mix{coef}_{temp}']=cos(g[3]+coef**2*g[4]-coef*(g[6]+g[6].T))
        ks[f'{f}_lp_{temp}']=l[:,None]-l[None,:]
 ks['positive']=ks['main']
 K=np.stack(list(ks.values()));d,h,k=scores(y,K)
 for u,key in enumerate(ks):
    if '_lp_' in key:d[u]=K[u,h,k]
 vals=win(d).mean(1);a=dict(zip(ks,vals))
 for f in ['bbox','caption','joint']:
    for temp in ['1.0','0.7']:
        for pair in ['TG','PG','HG','XU']:
            a[f'{f}_{pair}_diff_{temp}']=a[f'{f}_{pair[0]}_{temp}']-a[f'{f}_{pair[1]}_{temp}']
 a['end_delta']=a['after_bbox']-a['before_bbox']
 rows.append(dict(i=i,bench=c['benchmark'],fam=r['families'][0],pairs=len(h),**a))
print(status,'max residual',max(eps))
d=pd.DataFrame(rows);d.to_csv('kernel_groups.csv',index=False)
rg=np.random.default_rng(20261225);out=[];reps=[];cols=list(d.columns[4:])
def emit(b,x,bs,v,nb):
 lo,hi=np.quantile(bs,[.025,.975],axis=0)
 for a,s,l,h in zip(cols,v,lo,hi):
    out.append(dict(bench=b,score=a,n=len(x),fam=x.fam.nunique(),pairs=x.pairs.sum(),benches=nb,auc=s if 'diff' not in a and 'delta' not in a else np.nan,estimate=s,lo=l,hi=h))
for b,x in d.groupby('bench'):
 z=x.groupby('fam')[cols].mean().values
 bs=rg.multinomial(len(z),np.full(len(z),1/len(z)),5000)@z/len(z)
 reps.append(bs);emit(b,x,bs,z.mean(0),1)
emit('MACRO',d,np.mean(reps,0),d.groupby(['bench','fam'])[cols].mean().groupby(level=0).mean().mean().values,len(reps))
pd.DataFrame(out).to_csv('kernel_auc.csv',index=False)
