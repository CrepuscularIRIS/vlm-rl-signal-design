"""Only count observed windows and existing SG terms. No policy/score changes."""
import json,sys,collections
from pathlib import Path
from itertools import groupby
p=Path('../../ideaspark_run/condition-continue-credit/sg51_mentor_20261219')
sys.path.insert(0,str(p/'vlm-rl-signal-design/results/signed_gold_20261218'))
from credit import windows
root=next((p/'raw/formal_v1_grpo').glob('signed*/cost_rollouts.jsonl')).parent
steps=list(map(json.loads,open(root/'cost_steps.jsonl')))
d=collections.defaultdict(collections.Counter)
def record(k,x,t):
 f=x['fw'];g=f['gold'];s=f['S'][t];r=f['r'][t];z=f['actual_delta'][t];a=f['base']+z;tau=steps[x['step']-1]['bands'][x['kind']]
 q=d[k];q['n']+=1;q['y']+=int(x['Y']);q['G2']+=int(x['kind']=='G2')
 q['later']+=int(t>0);q['mixed']+=int(0<wins<8);q['all_wrong']+=int(wins==0)
 q['r_pos']+=int(r>0);q['positive_to_negative']+=int(r>0 and z<0)
 q['negative_to_positive']+=int(r<0 and z>0)
 q['z_neg']+=int(z<0);q['z_pos']+=int(z>0);q['final_neg']+=int(a<0);q['final_pos']+=int(a>0)
 q['abs_z_over1']+=int(abs(z)>=1);q['start_deficit']+=int(g[t]<g[0]-tau)
 q['abs_z_mass']+=abs(z)
def rows():
 yield from map(json.loads,open(root/'cost_rollouts.jsonl'))
for group,raw in groupby(rows(),key=lambda x:(x['step'],x['qid'])):
 xs=list(raw);assert len(xs)==8
 wins=sum(x['Y'] for x in xs)
 maxr=max((abs(r) for y in xs if y.get('fw') for r in y['fw']['r']),default=0)
 for x in xs:
  f=x.get('fw')
  if not f:continue
  g=f['gold'];tau=steps[x['step']-1]['bands'][x['kind']]
  s,a=windows(g,tau);b=windows(g,tau,'no_peak')[1]
  assert a==f['share'] and s==f['S']
  for t,u in enumerate(s):
   record('all',x,t)
   if abs(f['r'][t])<=tau:record('small_r',x,t)
   else:record('large_r',x,t)
   if f['sigma']<tau:record('low_sigma',x,t)
   if maxr<=tau:record('whole_group_small',x,t)
   if u>tau and g[t+1]<g[0] and g[t]<g[0]:record('climbing_under_start',x,t)
   if u>tau and g[t+1]<=max(g[:t+1]):record('rising_below',x,t)
   if t+1>=len(s):continue
   record('pairs',x,t)
   if a[t]>0:record('share',x,t)
   if b[t]>0 and a[t]==0:record('no_peak_extra',x,t)
   if u < -tau and g[t+2]-g[t]>tau:
    if x['Y']:record('dip_net_up_on_success',x,t)
    assert s[t+1]>tau and b[t]==0
    record('dip_net_up',x,t);record('dip_net_up_second',x,t+1)
    if g[t+2]>max(g[:t+1])+tau:record('dip_new_peak',x,t)
    if g[t+2]<max(g[:t+1]):record('dip_below_peak',x,t)
   if u>tau and s[t+1]<-tau and g[t+2]<=g[t]:record('rise_erased',x,t)
   if t+2<len(s) and abs(u)<=tau and abs(s[t+1])<=tau and s[t+2]>tau and g[t+3]-g[t]>tau:record('flat_flat_up',x,t)
assert d['pairs']['n']==97155 and d['all']['n']==195389 and d['share']['n']==5174
for q in d.values():q['abs_z_mass']=round(q['abs_z_mass'],4)
print(json.dumps(d,indent=2))
