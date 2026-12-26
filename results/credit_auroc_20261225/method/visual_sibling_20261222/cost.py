from pathlib import Path
import json,numpy as np, re
def load(name):return json.loads(Path('receipts',name).read_text())
t=load('training.json')
T=t['timing'];S=t['steps']
cost={}
for key in ['step','gen','old','reward','adv','update_actor','save_checkpoint']:
 cost[key]=sum(x.get(key,0.) for x in T)/8
for key in ['train_correct','mean_crops','requested','eligible','h_rows','raw_all_groups','active_groups','transfers','mixed_priced_success','mixed_priced_error']:
 cost[key]=sum(x[key] for x in S)
cost['train_correct']/=16384;cost['mean_crops']/=8
for k in ['old','actor']:
 a=t['cache'][k];cost[k+'_hit_rate']=a['hit_views']/a['views']
files=[load('meta%d.json'%i)for i in range(4)]
rows=sum((x['stats'] for x in files),[])
assert sorted(x['index'] for x in rows)==list(range(950))
cost['total_crops']=sum(len(r['tokens'])for r in rows)
cost['total_tokens']=sum(sum(r['tokens']) for r in rows)
cost['peak_GiB']=max(x['peak'] for x in files)/2**30
m=sum((x['micro'] for x in files),[])
for key in ['pool_cpu','pool_gpu','copy']:
 cost[key+'_ms_p50_p95']=(np.quantile([r[key] for r in m],[.5,.95])*1e3).tolist()
cost['forward_ms']=float(1000*np.median([r['vis'] for r in rows]))
cost['all_real_ms_p50_p95']=(np.quantile([r['pool_cpu'] for r in rows],[.5,.95])*1e3).tolist()
data=[json.loads(j) for j in re.findall(r'\{"rank": [0-3], "collect": .*?\]\}',open('receipts/comm.log').read())]
assert len(data)==8
for name,x in [('nccl',True),('gram',False)]:
 a=np.array([r['times'] for r in data if r['collect']==x]);assert a.shape==(4,50)
 cost[name+'_ms_p50_p95']=(np.quantile(a.max(0),[.5,.95])*1000).tolist()
cost['component_ms']=[64*i+j+k for i,j,k in zip(cost['pool_gpu_ms_p50_p95'],cost['nccl_ms_p50_p95'],cost['gram_ms_p50_p95'])]
Path('receipts/cost.json').write_text(json.dumps(cost,indent=2));print(cost)
