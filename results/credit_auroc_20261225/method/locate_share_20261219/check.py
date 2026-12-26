"""Count eligibility from archived trajectories only. No new inference or training."""
import sys,json,collections
from pathlib import Path
p=Path('../../ideaspark_run/condition-continue-credit/sg51_mentor_20261219')
sys.path.insert(0,str(p/'vlm-rl-signal-design/results/signed_gold_20261218'))
from credit import windows
root=next((p/'raw/formal_v1_grpo').glob('signed*/cost_rollouts.jsonl')).parent
steps=list(map(json.loads,open(root/'cost_steps.jsonl')))
c=collections.Counter()
for x in map(json.loads,open(root/'cost_rollouts.jsonl')):
 c['paths']+=1
 f=x.get('fw')
 if not f:continue
 tau=steps[x['step']-1]['bands'][x['kind']];g=f['gold']
 a=windows(g,tau)[1];b=windows(g,tau,'no_peak')[1]
 assert a==f['share'] and all(y>=z for z,y in zip(a,b))
 c['pairs']+=len(g)-2;c['added_paths']+=any(y>0 and z==0 for z,y in zip(a,b))
 for j,(z,y) in enumerate(zip(a,b)):
  c['old']+=z>0;c['new']+=y>0;c['existing_changed']+=0<z<y
  if z==0 and y>0:
   c['added']+=1;c['below_prior_peak']+=g[j+2]<max(g[:j+2]);c[x['kind']]+=1;c['on_success']+=int(x['Y'])
assert c['paths']==103936 and c['old']+c['added']==c['new']
print(json.dumps(c,indent=2))
