from pack.protocol import *
import sys,uuid,base64,threading,inspect
from concurrent.futures import ThreadPoolExecutor,as_completed
sys.path.insert(0,'../../ideaspark_run/condition-continue-credit/behavior_testbed/formal_20261130')
import run_testbed as old
old.SYS=SYS;old.CAP=4096
src=inspect.getsource(old.call);assert src.count('range(2)')==1
exec(src.replace('range(2)','range(1)'),old.__dict__)
lock=threading.Lock()
def run(r,k,route):
 blocks=[old.text_block(v) if isinstance(v,str) else old.image_block(base64.b64encode((base/v['file']).read_bytes()).decode()) for v in msg(r,k)]
 result=old.call(route,blocks,str(uuid.uuid4()))
 result.update(id=r['id'],mode=k,route=route,sig=signature(r,k))
 with lock:
  with open('api.jsonl','a') as f:print(json.dumps(result,ensure_ascii=False),file=f)
 print(route,r['id'],k,result['status'],flush=True)
xs=data()
assert not Path('api.jsonl').exists()
assert all(old.ENV.get(r[2]) for r in old.ROUTES.values())
pools={k:ThreadPoolExecutor(max_workers=2) for k in ['glm','ds1','ds2']}
jobs=[]
for r in xs:
 for k in sorted(modes[:4],key=lambda z:sha((str(r['id'])+z).encode())):
  for rt in ['glm','ds1' if r['id']%2==0 else 'ds2']:
   jobs.append(pools[rt].submit(run,r,k,rt))
for j in as_completed(jobs):j.result()
assert len(jobs)==192
