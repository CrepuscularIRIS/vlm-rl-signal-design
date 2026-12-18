"""Rebuild all panels from pseudonymous paired counts, without a model or network."""
import csv, json, os, sys
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parent
out=Path(sys.argv[1]) if len(sys.argv)>1 else base/'recomputed'
out.mkdir(parents=True,exist_ok=True)
def read(f):
    with (base/'data'/(f+'.csv')).open() as stream:return list(csv.DictReader(stream))
def write(f,rows):
    with (out/f).open('w') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
p=read('panel')
assert len(set(r['item'] for r in p))==len(p)==1000
B=list(dict.fromkeys(r['benchmark'] for r in p))
assert len(B)==9
labels=['FW8','SG8','B16','SG16']
def arr(k):
    a=np.array([[int(r[k+'_'+m]) for m in ('correct','crops','gen_tokens')] for r in p])
    c=a[:,1]
    assert (c>=0).all() and (c<=11).all() and np.isin(a[:,0],[0,1]).all()
    return np.column_stack([a[:,0],c,c>=6,c==11,a[:,2],c==0,c==1,c>0,np.maximum(0,c-1),[r[k+'_end']=='answer' for r in p]])
names=['accuracy','crops','sixth','full11','tokens','zero','one','first','extra','answer']
a={k:arr(k) for k in labels}
mask=np.array([[r['benchmark']==b for b in B] for r in p],float)
rows=[]
for k,x in a.items():
    for b,w in zip(['micro','macro']+B,[np.ones(len(p)),(mask/mask.sum(0)).sum(1)]+list(mask.T)):
        rows.append(dict(model=k,split=b,n=int((w>0).sum()),**dict(zip(names,np.average(x,axis=0,weights=w)))))
write('summary.csv',rows)
pairs=[('SG8','FW8'),('SG16','B16'),('SG16','SG8'),('FW8','B16')]
ds=np.stack([a[l][:,:5]-a[r][:,:5] for l,r in pairs],1)
ids,ix=np.unique([int(r['cluster']) for r in p],return_inverse=True)
assert len(ids)==938
rng=np.random.default_rng(20261218)
stats=[]
for _ in range(100):
    z=rng.integers(len(ids),size=(100,len(ids)))
    off=np.arange(len(z))[:,None]*len(ids)
    w=np.bincount((z+off).ravel(),minlength=z.size).reshape(z.shape)[:,ix]
    den=w@mask
    assert (den>0).all()
    macro=((1/den)@mask.T)*w/len(B)
    micro=w/w.sum(1,keepdims=True)
    stats.append(np.stack([macro,micro],axis=1)@ds.reshape(len(p),-1))
ci=np.quantile(np.concatenate(stats).reshape(10000,2,len(pairs),5),[.025,.975],axis=0)
results=[];by=[]
for i,(l,r) in enumerate(pairs):
    d=ds[:,i,:]
    for j,w in enumerate([(mask/mask.sum(0)).sum(1),np.ones(len(p))]):
        for m,k in enumerate(names[:5]):
            results.append(dict(pair=l+'-'+r,scope=['macro','micro'][j],metric=k,delta=np.average(d[:,m],weights=w),low=ci[0,j,i,m],high=ci[1,j,i,m]))
    for b,sel in [('all',np.ones(len(p),bool))]+list(zip(B,mask.T.astype(bool))):
        y=d[sel]
        by.append(dict(pair=l+'-'+r,benchmark=b,n=len(y),gains=int((y[:,0]>0).sum()),losses=int((y[:,0]<0).sum()),crop_delta=int(y[:,1].sum()),fewer=int((y[:,1]<0).sum()),more=int((y[:,1]>0).sum())))
write('paired.csv',results);write('by_source.csv',by)
k8=read('k8')
assert len(k8)==152
rng=np.random.default_rng(20261215)
avg=[];draw=[]
for bench in sorted({r['bench'] for r in k8}):
    y=np.array([[[int(r[k+'_correct'])/8,int(int(r[k+'_correct'])>0)] for k in ('B16','SG16')] for r in k8 if r['bench']==bench])
    avg.append(y.mean(0))
    draw.append((y[:,1]-y[:,0])[rng.integers(len(y),size=(20000,len(y)))].mean(1))
ki=np.quantile(np.mean(draw,0),[.025,.975],axis=0)
imm=[sum(int(r[k+'_immediate_correct'])>0 for r in k8 if r['solved']=='1') for k in ('B16','SG16')]
print('K8 macro and Pass@8',np.mean(avg,0),'CI',ki,'immediate',imm)
assert imm==[28,29] and np.isclose(ki[0,1],-.05)
t=read('training')
for arm,n in [('SG',16),('FW',10),('B0',16)]:
    rr=[r for r in t if r['arm']==arm]
    assert list(map(lambda r:int(r['step']),rr))==list(range(1,n+1))
    for r in rr:
        counts=np.array([int(r[m]) for m in ('zero','one','count2','count3','count4','five')])
        pr=counts[counts>0]/2048
        assert sum(counts)==int(r['n'])==2048 and counts@np.arange(6)==int(r['crops'])
        assert np.isclose(-sum(pr*np.log(pr)),float(r['entropy_C']))
        assert int(r['right'])/2048==float(r['reward'])
    print(arm,'steps',n,'complete minutes',sum(float(r['step_s']) for r in rr)/60)
for m in ['no_share','no_peak']:
    print(m,{k:sum(float(r[m+'_'+k]) for r in t if r['arm']=='SG') for k in ['groups','change','flip','abs']})

# Keep outcome changes distinct from cost changes in the same pair.
x,y=a['B16'],a['SG16']
cost=[]
for u,v in [(1,1),(0,0),(0,1),(1,0)]:
    sel=(x[:,0]==u)&(y[:,0]==v)
    diff=(y-x)[sel,1].astype(int)
    cost.append(dict(B16_correct=u,SG16_correct=v,n=len(diff),fewer=(diff<0).sum(),more=(diff>0).sum(),
                     saved=-diff[diff<0].sum(),added=diff[diff>0].sum(),net_saved=-diff.sum()))
assert [r['net_saved'] for r in cost]==[47,69,-9,-7]
write('cost.csv',cost)
sub=(x[:,1]>=2)&(y[:,1]==1)
assert sub.sum()==139 and x[sub,0].sum()==y[sub,0].sum()==66
assert ((x[sub,0]<y[sub,0]).sum(),(x[sub,0]>y[sub,0]).sum())==(15,15)
assert [w[w[:,1]>=6,1].sum() for w in (x,y)]==[594,643]
for arm in ('B0','FW','SG'):
    rr=[r for r in t if r['arm']==arm and int(r['step'])<=8]
    def total(k):return sum(float(r[k]) for r in rr)
    print(arm,'min per step',total('step_s')/480)
    if arm!='B0':
        print('mixed mean abs',total('mix_abs_delta')/total('mix_turns'),
              'flips',(total('pos_to_neg')+total('neg_to_pos'))/total('mix_turns'))
assert all(float(r['max_error'])==0 for r in t if r['arm']!='B0')
