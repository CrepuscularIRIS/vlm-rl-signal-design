from audit import *
sha={r['uid']:r['source_sha256'] for r in map(json.loads,(C.parent/'verified-visual-reward-shaping/point_box_annotation_20261124/batch/local_source_resolution.jsonl').open())}
t=read(M/'action_likelihood_20261221/competition_delay/turns.csv')
g=t.groupby(['qid','i'])
t['raw']=np.where(t.kind=='G2',t.post-t.pre,np.log(t.post)-np.log(t.pre))
t['rawSigned']=t.raw+.25*g.raw.shift(-1)
t['knife']=t.orig+.25*g.orig.shift(-1)
t['tokenPos']=t.orig+.25*g.orig.shift(-1).clip(lower=0)*np.minimum(g.n.shift(-1),t.n)/t.n
t['mask']=t.orig_send
a=t[(t.t==1)&(t['T']>=2)].copy()
names=['orig','mask','tokenPos','knife','raw','rawSigned']
rr=[]
for u,q in a.groupby('qid'):
 x=q[names].to_numpy(); y=q.y.to_numpy()
 win,loss=np.where(y[:,None]>y)
 if len(win)==0:continue
 assert q.pre.max()-q.pre.min()<1e-6
 rr.append(dict(sha=sha[u],bench=u.split(':')[1],n=len(win),**dict(zip(names,(.5+.5*np.sign(x[win]-x[loss])).mean(0)))))
p=pd.DataFrame(rr)
macro('step1','Y',p,names,dict(pairs=p.n.sum()))
pd.DataFrame(out).to_csv(D/'token.csv',index=False)
