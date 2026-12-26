from audit import *
from itertools import groupby
from collections import defaultdict
import math
sha={r['uid']:r['source_sha256'] for r in map(json.loads,record(M.parent/'ideaspark_run/verified-visual-reward-shaping/point_box_annotation_20261124/batch/local_source_resolution.jsonl').open())}
assert len(sha)==13000 and all(len(x)==64 for x in sha.values())
methods2=['K0','Signed','Positive','Gate','Soft','Negative','Net2','Next','Peak','MixSigned','Signed50','SignedOnTail']
def calc(tag,file):
 results=[];cnt=Counter()
 for (step,uid),g in groupby(map(json.loads,record(file).open()),key=lambda a:(a['step'],a['uid'])):
  a=list(g);cnt['groups']+=1;assert len(a)==8
  u=a[0]['qid'];assert all(r['qid']==u for r in a)
  z=[]
  for r in a:
   if not r.get('fw') or r['C']<2 or r['excluded']:continue
   f=r['fw'];p,q,t=f['gold'][:3]
   assert len(f['gold'])==r['C']+1 and min(p,q,t)>0
   mc=r['kind']=='G2'
   x,y=(q-p,t-q) if mc else (math.log(q)-math.log(p),math.log(t)-math.log(q))
   if tag=='K0':assert max(abs(f['progress'][0]-x),abs(f['progress'][1]-y))<1e-6
   h=.06209738914294238 if mc else .01
   gate=abs(q-p)<=h and t-max(p,q)>h
   z.append((r['Y'],r['C'],r['terminal']=='answer',p,x,y,float(gate),mc))
  if not z:continue
  cnt['effective']+=len(z)
  assert max(i[3] for i in z)-min(i[3] for i in z)<1e-6
  if len(set(i[0] for i in z))<2:continue
  cnt['mixed']+=1
  Y,T,ok,p,x,y,gate,mc=np.array(z).T
  pos=np.maximum(y,0);neg=np.minimum(y,0)
  score=np.column_stack([x,x+.25*y,x+.25*pos,x+.25*gate*pos,x+.25*np.maximum(y-abs(x),0),x+.25*neg,x+y,y,x+pos,x,x+.5*y,.75*y])
  win,loss=np.where(Y[:,None]>Y)
  concord=(np.sign(score[win]-score[loss])+1)/2
  ii,jj=np.where(~np.eye(len(x),dtype=bool))
  concord[:,9]=(.5+.5*np.sign((x[win,None]+.25*y[ii])-(x[loss,None]+.25*y[jj]))).mean(1)
  for gname,mask in [('two',np.ones(len(win),bool)),('sameT',T[win]==T[loss]),('three',np.minimum(T[win],T[loss])>=3),('ok',(ok[win]*ok[loss])==1)]:
   if mask.sum()==0:continue
   results.append(dict(run=tag,arm=gname,step=step,sha=sha[u],uid=u,src=u.split(':')[1],kind='MC' if mc[0] else 'SA',n=int(mask.sum()),**dict(zip(methods2,concord[mask].mean(0)))))
 print(tag,cnt)
 assert cnt['groups']==12992
 return pd.DataFrame(results)
def run():
 q=pd.concat([calc('SG',C/'sg51_mentor_20261219/raw/formal_v1_grpo/signed_gold_q4b_20261218_v1/cost_rollouts.jsonl'),calc('K0',M/'hybrid_k0_eval_20261220/greedy/cost_rollouts.jsonl')],ignore_index=True)
 q.to_csv(D/'g8_by_item.csv.gz',index=False)
 return q
def bootstrap(q):
 out=[]
 for (tag,arm),x in q.groupby(['run','arm']):
  views=[('all',x)]
  if arm=='two':
   views.extend(list(x.groupby('src'))+list(x.groupby('kind')))
   views.append(('late',x[x.step>=33]))
  for sub,v in views:
   z=v.groupby('sha')[methods2].mean().to_numpy()
   n=len(z);rng=np.random.default_rng(seed);mu=z.mean(0)
   bs=np.concatenate([z[rng.integers(0,n,(100,n))].mean(1) for _ in range(100)])
   for i,m in enumerate(methods2):
    for j in ([0,2,6,7,9] if m=='Signed' else [0]):
     lo,hi=CI(bs[:,i]);dl,dh=CI(bs[:,i]-bs[:,j])
     out.append(dict(run=tag,arm=arm,sub=sub,n=len(v),pairs=v.n.sum(),families=n,method=m,ref=methods2[j],auc=mu[i],lo=lo,hi=hi,diff=mu[i]-mu[j],dlo=dl,dhi=dh))
 pd.DataFrame(out).to_csv(D/'g8.csv',index=False)
 print('unique family count',q.sha.nunique())
 (D/'g8_inputs.json').write_text(json.dumps(inputs,indent=2))
if __name__=='__main__':
 q=run()
 bootstrap(q)
