from pathlib import Path
import json,hashlib,os,collections
import pyarrow.parquet as pq
from PIL import Image
from transformers import AutoTokenizer
from reward_caption import compute_score
p=Path(os.environ['p'])
pool={x['uid']:x for x in pq.read_table('SCRATCH_ROOT/datasets/rl_pool_v2_c5_20261112/train.parquet').to_pylist()}
t=AutoTokenizer.from_pretrained(os.environ['model'])
groups=[];meta=collections.Counter()
def ledger(tag):
 out=collections.defaultdict(list)
 for r in map(json.loads,open(p/f'evidence/formal_v1_grpo/{tag}/cost_rollouts.jsonl')):
    out[r['step'],r['qid']].append(r)
 return out
def add(panel,step,q,ys,bb):
 path=Path(pool[q]['images'][0]);fam=hashlib.sha256(path.read_bytes()).hexdigest()
 with Image.open(path) as im:W,H=im.size
 assert len(bb)==len(ys)==8
 for box in bb:
    l,u,r,b=box;assert 0<=l<r<=W and 0<=u<b<=H
 groups.append(dict(panel=panel,step=step,q=q,src=q.split(':')[1],fam=fam,path=str(path),y=ys,box=bb,size=[W,H]))
 meta[panel+'_selected']+=1
def eligible(panel,rows):
 meta[panel+'_all']+=1
 assert len(rows)==8
 if not 0<sum(r['Y'] for r in rows)<8:return False
 meta[panel+'_mixed']+=1
 valid=[r for r in rows if not r['excluded'] and r['terminal']=='answer' and r['C']>=1]
 if not 0<sum(r['Y'] for r in valid)<len(valid):return False
 meta[panel+'_one_each']+=1
 if not 2<=sum(r['Y'] for r in valid)<=len(valid)-2:return False
 meta[panel+'_two_each']+=1
 return True
for (step,q),rows in ledger(os.environ['tag']).items():
 if step!=1 or not eligible('im',rows):continue
 y=[int(r['Y']) if not r['excluded'] and r['terminal']=='answer' and r['C']>=1 else -1 for r in rows]
 assert all(len(r['delivered_boxes'])==r['C'] for r in rows)
 add('im',step,q,y,[r['delivered_boxes'][0] if r['C'] else [0,0,1,1] for r in rows])
sg=ledger('signed_gold_q4b_20261218_v1')
for rank in range(4):
 lines=(p/f'evidence/signed_gold_8_20261218_v1/resume51/train_trace/rank{rank}.jsonl').read_text().splitlines()
 assert len(lines)==4224
 for j in range(0,4096,8):
    step=j//512+9;g=[json.loads(z) for z in lines[j:j+8]];q=g[0]['qid']
    assert all(x['qid']==q and x['sample_index']==i for i,x in enumerate(g))
    rows=sg[step,q]
    if not eligible('sg',rows):continue
    if any(r['excluded'] for r in rows):meta['sg_exclusion']+=1;continue
    keys=[];boxes=[];ys=[]
    for x in g:
        ids=[k for s in x['segments'] if s['policy'] for k in s['token_ids']]
        done=x['terminal']=='answer'
        resp=t.decode(ids,skip_special_tokens=True).strip() if done else ''
        y=int(compute_score([dict(response=resp,ground_truth=pool[q]['reward_model'])])[0])
        crops=len(x['delivered_boxes_abs'])-1
        keys.append((len(ids),crops,x['terminal'],y))
        boxes.append(x['delivered_boxes_abs'][1] if crops else [0,0,1,1]);ys.append(y if done and crops else -1)
    if sorted(keys)!=sorted((r['policy_tokens'],r['C'],r['terminal'],r['Y']) for r in rows):
        meta['sg_bad_match']+=1;continue
    add('sg',step,q,ys,boxes)
for i,g in enumerate(groups):g['index']=i
assert len(set((x['panel'],x['step'],x['q']) for x in groups))==len(groups)
Path('panel.jsonl').write_text(''.join(json.dumps(g)+'\n' for g in groups))
print(json.dumps(meta,indent=2))
