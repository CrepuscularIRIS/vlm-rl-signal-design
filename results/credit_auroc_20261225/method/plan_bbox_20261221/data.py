from pathlib import Path
import json,glob,hashlib,sys,gzip,re
O=Path(__file__).resolve().parent
E=O.parent/'hybrid_k0_eval_20261220'
D=O.parents[1]/'ideaspark_run/condition-continue-credit'
T=D/'three_questions_20261213'
ev=next((E/'raw').glob('eval*'))
sys.path.insert(0,str(ev/'evaluator'))
from present import present_size,present
def sha(b):return hashlib.sha256(b).hexdigest()
def read(f):return json.loads(f.read_bytes())
assert sha((ev/'cases.jsonl').read_bytes())==read(ev/'plan.json')['cases_sha256']
q={x['uid']:x['question'] for x in map(json.loads,open(ev/'cases.jsonl'))}
panel={x['uid']:x for x in read(T/'panel.json')}
B=read(D/'sg51_mentor_20261219/raw/B51.json')
z=json.load(gzip.open(E/'paths.json.gz'))
ps=read(O.parent/'premise_audit_20261219/paths.json')
def fam(u):h,=B[u]['imgs'];return h
def rank(u):return sha(('plan20261221/'+u).encode())
sample=[u for b in ['vstar','treebench'] for u in sorted([v for v,x in panel.items() if x['bench']==b and len(x['refs'])==1 and x['nat'] and v not in ('vstar:0','treebench:0')],key=rank)[:24]]
def caption(u):
 s=z[u]['B51']['t'][0]; assert '<grounding>' in s
 return s.split('</think>')[0].split('|',1)[1].strip().split('\n',1)[-1].strip()
if __name__=='__main__':
 blind='\n'.join(f"{i+1:02d} {q[u].split('(A)')[0].strip()} | {caption(u)}" for i,u in enumerate(sample))
 (O/'plan_only.txt').write_text(blind+'\n')
 print(blind)
