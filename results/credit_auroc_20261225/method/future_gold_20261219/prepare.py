from pathlib import Path
import gzip,json,numpy as np
from collections import Counter,defaultdict
D=Path(__file__).resolve().parent
M=D.parent
A=M/'commit_attention_20261218'
def prepare():
 tr,le=json.load(gzip.open(D/'receipt.gz'))
 order=json.loads((M/'logit_delta_20261218/ordered.json').read_text())
 ts={(t,q,i):(n,end,p) for t,q,i,n,end,p in tr}
 assert len(ts)==len(tr)==4608
 for (t,q,i),(n,e,p) in ts.items():
  if t<17: assert order[q][i][::2]==[n,e]
 def key(t,q,n,e,p,y):return t,q,n,e,p,int(y)
 by=defaultdict(list)
 for t,q,_,n,e,p,y,k,g in le:
  if t<17:by[key(t,q,n,e,p,y)].append((k,g))
 assert sum(map(len,by.values()))==4096
 nt=Counter(key(t,q,n,e,p,order[q][i][1]) for (t,q,i),(n,e,p) in ts.items() if t<17)
 ld=Counter({k:len(v) for k,v in by.items()})
 print('trace unmatched',nt-ld,'ledger unmatched',ld-nt)
 old=json.loads((M/'logit_delta_20261218/ordered.json').read_text())
 it=[r for r in tr if r[0]==17]; ids={x[1] for x in it}
 sig=lambda r:(*r[:2],*r[3:6])
 print('17 initial/re-run count intersection:',sum((Counter(map(sig,it)) & Counter(sig(r) for r in le if r[0]==17 and r[1] in ids)).values()))
 rows=[];hs=[];ats=[];log=Counter();meta=[];records={}
 for rank in range(4):
  z=np.load(A/f'r{rank}.npz'); H=z['H']; att=z['att'][:,:,:,0,:]
  assert att.shape[1:]==(36,32,2) and H.shape[1]==2560
  for m in json.loads(str(z['meta'])):
   t,q,i=m['step'],m['uid'],m['i']
   if t==17 and m['mc']:
    records[q,i,m['t']]=m['probs'][m['gold']]
   if 'idx' not in m or m['T']<2:continue
   assert m['match'] and m['t']==1
   meta.append((m,H[m['idx']],att[m['idx']].ravel()))
 for m,h,a in meta:
  t,q,i=m['step'],m['uid'],m['i']
  n,e,p=ts[t,q,i];y=int(m['Y']);kind='G2' if m['mc'] else 'G4'
  assert m['T']==n
  if e!='answer':log[t,kind,'nonanswer']+=1;continue
  if t==17:
   if kind!='G2':log[t,kind,'no_target']+=1;continue
   g1,gt=records[q,i,1],records[q,i,n]
  else:
   assert old[q][i]==[n,y,e]
   k=key(t,q,n,e,p,y)
   if nt[k]!=1 or ld[k]!=1:log[t,kind,'uncertain']+=1;continue
   typ,g=by[k][0]
   if g is None:log[t,kind,'missing']+=1;continue
   assert len(g)==n+1 and typ==kind
   g1,gt=g[1],g[-1]
  assert 0<=g1<=1 and 0<=gt<=1
  log[t,kind,'included']+=1
  rows.append(dict(uid=q,fam=m['family'],slot=i,step=t,Y=y,n=n,kind=kind,g=g1,t=gt))
  hs.append(h);ats.append(a)
 print(sorted(log.items()))
 assert len(meta)==1462 and len({(r['uid'],r['slot']) for r in rows})==len(rows)
 for t in (15,16,17):
  for k in ('G2','G4'):
   s=[r for r in rows if r['step']==t and r['kind']==k]
   print(t,k,len(s),len(set(r['fam'] for r in s)))
 return rows,{'G':np.array([r['g'] for r in rows])[:,None],'H':np.stack(hs).astype(float),'A':np.stack(ats).astype(float)}
if __name__=='__main__':prepare()
