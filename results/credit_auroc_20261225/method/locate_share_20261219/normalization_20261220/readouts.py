import math,gzip,json,itertools,collections,statistics
from replay import norm
def comp(file,lo):
 c=collections.defaultdict(collections.Counter)
 for (s,u),g in itertools.groupby(map(json.loads,file),key=lambda a:(a['step'],a['uid'])):
  if s<lo:continue
  g=[a for a in g if a.get('fw')]
  if not g:continue
  k=g[0]['kind'];assert all(a['kind']==k for a in g)
  good=[[i for i,r in enumerate(g) if r['terminal']=='answer' and r['Y']==1 and int(r['C']>1)==j] for j in [0,1]]
  def diff(vals):return statistics.mean(vals[i] for i in good[0])-statistics.mean(vals[i] for i in good[1])
  for name,key in [('Hybrid','progress'),('Prob','S')]:
   v=c[k,name];p=[a['fw'][key] for a in g]
   for a,b in zip(g,p):
    if k=='G2':assert a['fw']['S']==a['fw']['progress']
   z=norm(p,'K0')[0];v['turns']+=sum(map(len,p));v['positive_mu']+=sum(map(sum,p))>0;v['groups']+=1
   if all(good):
    v['paired']+=1
    gap=diff([sum(b) for b in p])
    v['longbetter']+=gap<-1e-9
    v['reverse']+=gap<-1e-9 and diff([sum(b) for b in z])>1e-7
 for k,v in sorted(c.items()):print(k,dict(v))
with gzip.open('../k0_pure_audit_20261220/timing/pure14.jsonl.gz') as f:comp(f,11)
with open('../../hybrid_k0_eval_20261220/greedy/cost_rollouts.jsonl') as f:comp(f,2)
