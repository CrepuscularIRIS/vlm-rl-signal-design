from nine_table import *
methods=['K0','Signed','Positive','Gate','Soft','Negative','Net2','Next','Peak','MixSigned','Signed50','SignedOnTail','positive_I','positive_D','fixed_I','fixed_D','raw_I','raw_D']
s=pd.read_csv('states.csv',float_precision='round_trip')
import sys
sys.path.insert(0,'../locate_share_20261219/gold_delay_write_20261221')
from reference import uncentered
token_names=['orig','mask','tokenPos','knife','raw','rawSigned']
methods+=token_names
masks=pd.read_csv('token_masks.csv')
u=s[s.k>0].merge(masks,on=['i','rep','k'],validate='1:1')
assert len(u)==len(masks)==8294 and u.error.isna().all()
u['mask_n']=u.box+u.source
u['raw']=np.where(u.mc==1,u.dG,u.dlg)
u['orig']=u.groupby('i').raw.transform(lambda z:uncentered(z.tolist()))
tr=u.groupby(['i','rep'])
w=tr.mask_n.shift(-1);z=tr.orig.shift(-1)
u['mask']=u.orig+.25*z*np.minimum(w,u.mask_n)/u.mask_n
u['tokenPos']=u.orig+.25*z.clip(lower=0)*np.minimum(w,u.mask_n)/u.mask_n
u['knife']=u.orig+.25*z
u['rawSigned']=u.raw+.25*tr.raw.shift(-1)
a=u[(u.k==1)&(u.n>=2)].copy()
rows=[]
for i,g in a.groupby('i'):
 if g.Y.nunique()<2:continue
 r=g.iloc[0];assert np.ptp(g.pre.values)<1e-10
 Y,T,ok=g.Y.values,g.n.values,g.clean.values
 x,y=g[['dG','nextG'] if r.mc else ['dlg','nextLG']].values.T
 pos=np.maximum(y,0);neg=np.minimum(y,0);gate=g.gate.values
 scores=np.column_stack([x,x+.25*y,x+.25*pos,x+.25*gate*pos,x+.25*np.maximum(y-abs(x),0),x+.25*neg,x+y,y,x+pos,x,x+.5*y,.75*y,g.positive_I,g.positive_D,g.fixed_I,g.fixed_D,g.dG,g.dG+.25*g.nextG])
 scores=np.column_stack([scores,g[token_names].values])
 assert np.allclose(scores[:,1],scores[:,-1])
 win,loss=np.where(Y[:,None]>Y)
 concord=(np.sign(scores[win]-scores[loss])+1)/2
 ii,jj=np.where(~np.eye(len(x),dtype=bool))
 concord[:,9]=(.5+.5*np.sign((x[win,None]+.25*y[ii])-(x[loss,None]+.25*y[jj]))).mean(1)
 for name,mask in [('two',np.ones(len(win),bool)),('sameT',T[win]==T[loss]),('three',np.minimum(T[win],T[loss])>=3),('ok',ok[win]&ok[loss])]:
    if mask.sum():rows.append(dict(i=i,bench=r.bench,fam=r.fam,arm=name,n=int(mask.sum()),**dict(zip(methods,concord[mask].mean(0)))))
d=pd.DataFrame(rows);d.to_csv('g8_groups.csv',index=False)
out=[];rng=np.random.default_rng(20261225)
def emit(x,arm,b,v,ws):
 for i,key in enumerate(methods):
    ref={'positive_D':'positive_I','fixed_D':'fixed_I','raw_D':'raw_I'}.get(key,'K0')
    j=methods.index(ref)
    lo,hi=np.quantile(ws[:,i],[.025,.975])
    dl,dh=np.quantile(ws[:,i]-ws[:,j],[.025,.975])
    out.append(dict(arm=arm,bench=b,benches=x.bench.nunique(),score=key,n=len(x),pairs=x.n.sum(),fam=x.fam.nunique(),auc=v[i],lo=lo,hi=hi,ref=ref,delta=v[i]-v[j],dlo=dl,dhi=dh))
for arm,x in d.groupby('arm'):
 vs=[];bs=[]
 for b,u in x.groupby('bench'):
    z=u.groupby('fam')[methods].mean().values
    w=rng.multinomial(len(z),np.full(len(z),1/len(z)),5000)/len(z)
    v=z.mean(0);ws=w@z;vs.append(v);bs.append(ws)
    emit(u,arm,b,v,ws)
    assert np.isfinite(v).all() and np.allclose(v[1],v[-1])
 emit(x,arm,'MACRO',np.mean(vs,0),np.mean(bs,0))
pd.DataFrame(out).to_csv('g8_auc.csv',index=False)
v=s[(s.k>0)&(s.Y==1)&(s.mixed==1)&(s.n>=2)]
mass=v.groupby(['bench','path'])[['positive_D','positive_I','fixed_D','donation']].sum()
assert np.allclose(mass.positive_D,mass.positive_I)
print(mass.groupby(level=0).agg(paths=('fixed_D','size'),fixed=('fixed_D','sum'),pos=('positive_D',lambda x:x.gt(0).sum()),sent=('donation',lambda x:x.gt(0).sum()),credit=('positive_D','mean'),moved=('donation','mean')).round(4))
mass.to_csv('path_mass.csv')
