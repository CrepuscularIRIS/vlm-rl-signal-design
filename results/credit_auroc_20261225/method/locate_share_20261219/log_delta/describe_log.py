"""Descriptive only. On the same old-policy samples, compare the units of adjacent changes."""
from pathlib import Path
from itertools import groupby
from collections import defaultdict,Counter
import json,math,sys,struct
root=Path(__file__).resolve().parents[3]/'ideaspark_run/condition-continue-credit'
sys.path.insert(0,str(root/'signed_gold_8_20261218_v1/runtime/formal_v1/code_grpo'))
from path_credit import normalize
ledger=root/'sg51_mentor_20261219/raw/formal_v1_grpo/signed_gold_q4b_20261218_v1/cost_rollouts.jsonl'
out=defaultdict(Counter)
f32=lambda x:struct.unpack('f',struct.pack('f',x))[0]
def describe(k,p,l,base,y):
 c=out[k];c['n']+=1;c['Y']+=y
 c['opposite_z']+=int(p*l<0)
 c['opposite_total']+=int(f32(base+p)*f32(base+l)<0)
 for u,v in [('p',p),('log',l)]:
  c[u+'_positive_sum']+=max(v,0.)
  c[u+'_abs_sum']+=abs(v)
  c[u+'_ge1']+=int(v>=1.)
  c[u+'_le_neg1']+=int(v<=-1.)
  c[u+'_ge1_y']+=int(v>=1.)*y
  c[u+'_positive']+=int(v>0)
  c[u+'_clip']+=int(abs(v)>=5)
lo=1;ng=0
for _,cases in groupby(map(json.loads,ledger.open()),lambda t:(t['step'],t['qid'])):
 rows=list(cases);assert len(rows)==8
 ng+=1
 seq=[];p=[];l=[];pr=[];lr=[]
 for x in rows:
  if not x.get('fw'):continue
  fw=x['fw'];g=fw['gold'];lo=min(lo,min(g));assert min(g)>0
  logs=[math.log(b)-math.log(a) for a,b in zip(g,g[1:])]
  share=[v*logs[j+1]/fw['S'][j+1] if v else 0. for j,v in enumerate(fw['share'])]
  adj=[v+share[j]-(share[j-1] if j else 0) for j,v in enumerate(logs)]
  assert abs(math.fsum(adj)-(math.log(g[-1])-math.log(g[0])))<1e-12
  for j,(a,b) in enumerate(zip(g,g[1:])):
   seq.append((x,j,a,b))
  p.extend(fw['S']);l.extend(logs);pr.extend(fw['r']);lr.extend(adj)
 for mode,r1,r2 in [('plain',p,l),('same_transfer_fraction',pr,lr)]:
  z1=normalize(r1)['z'];z2=normalize(r2)['z']
  for (x,j,a,b),u,v in zip(seq,z1,z2,strict=True):
   if mode!='plain':
    assert u==x['fw']['z'][j]
    assert f32(x['fw']['base']+u)-x['fw']['base']==x['fw']['actual_delta'][j]
   keys=['all']
   if a<b<=.05:keys+=['small_up']
   if a<.05 and b>=.5:keys+=['large_up']
   if .5<=a<b:keys+=['high_up']
   if a<b and b-a>=.2:keys+=['up_20pp']
   if b<a<=.05:keys+=['small_down']
   for k in keys:
    for kind in ['all',x['kind']]:
     describe('/'.join((mode,kind,k)),u,v,x['fw']['base'],int(x['Y']))
assert ng==12992 and out['plain/all/all']['n']==195389
print(json.dumps(dict(groups=ng,min_support=lo,stats=out),indent=2))
