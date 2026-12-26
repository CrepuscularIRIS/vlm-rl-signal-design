from pathlib import Path
import sys,os,json,pickle,time,itertools,hashlib,re
from collections import Counter
from transformers import AutoProcessor
import pyarrow.parquet as pq
import easyr1_caption as cap
from verl.utils.dataset import process_image
from g0 import grounding_span
from fw_rollout import plan
from caption_contracts import validate_images
from neutral import rewrite
q=Path(os.environ['q']);d=Path(os.environ['d'])
proc=AutoProcessor.from_pretrained(os.environ['MODEL'],local_files_only=True)
tok=proc.tokenizer
pool={x['uid']:x for x in pq.read_table('SCRATCH_ROOT/datasets/rl_pool_v2_c5_20261112/train.parquet').to_pylist()}
def first(path,n,i=0):
 with open(path) as f:return [json.loads(x) for x in itertools.islice(f,i,i+n)]
ledger=first(d/'cost_rollouts.jsonl',2048,16*2048)
assert len(ledger)==2048 and all(x['step']==17 for x in ledger)
def chunk(rank):
 start=time.monotonic()
 trace=first(q/f'train_trace/rank{rank}.jsonl',128)
 hist=first(d/f'gold_rank{rank}.jsonl',1,64)[0]
 assert len(trace)==128
 states=[];mm=[];refs=[];uids=[];infos=[]
 for i,t in enumerate(trace):
  u=t['qid'];a=pool[u];target=a['reward_model'];path=a['images'][0]
  if i%8==0:
   uids.append(u);env0=cap.CENV.CropEnv(path)
   ids0,im0,grid0=cap.encode_initial(proc,env0,a['env_head'],a['env_tail'],65536,2000000)
   refs=[e for e in ledger if e['qid']==u]
   assert len(refs)==8 and a['system']==cap.proto.SYSTEM
   infos.append([u,hashlib.sha256(Path(path).read_bytes()).hexdigest()])
  assert u==uids[-1] and t['sample_index']%8==i%8
  delivered=t['delivered_boxes_abs'][1:]
  env=cap._fresh_env(env0);ids=list(ids0);images=list(im0);grid=list(grid0);segs=[];spans=[]
  for j,v in enumerate(t['segments']):
   x=v['token_ids'];assert v['policy']==(j%2==0)
   if j%2==0 and j+1<len(t['segments']):
    parsed=cap.proto.parse_step(tok.decode(x,skip_special_tokens=True).strip())
    rec=env.step(parsed);assert list(env.boxes[-1])==delivered[j//2]
    spans.append(grounding_span(tok.convert_ids_to_tokens(x),parsed,len(ids)-len(ids0)))
    im=process_image(rec['image'],65536,2000000)
    enc=proc(images=[im],text=[cap.receipt_chunk(proc,rec,x[-1])],add_special_tokens=False,return_tensors='pt')
    assert enc.input_ids[0].tolist()==t['segments'][j+1]['token_ids']
    images.append(im);grid.extend(enc.image_grid_thw.tolist())
   ids+=x;segs.append((x,v['policy']))
  validate_images(ids,grid,proc)
  states.append(dict(env=env,ids=ids,images=images,grid=grid,initial_length=len(ids0),segments=segs,g0_spans=spans,terminal=t['terminal'],cap=min(32768,len(ids0)+28672),last_round_grounding=False))
  mm.append(dict(env=dict(qid=u,joint_target=target),images=[path]))
  if i%32==31:print('rebuild',rank,i+1,round(time.monotonic()-start,2))
 rows,req=plan(states,mm,tok,cap.proto,cap.exclude_trajectory)
 assert len(req)==hist['requests'] and sum(x['logical'] for x in rows)==hist['logical'],(len(req),hist)
 assert sum(t[4]['group']=='G2' for t in req)==hist['mc']
 refs=[r for u in uids for r in ledger if r['qid']==u]
 assert Counter((r['qid'],r['Y'],r['C'],r['terminal'],r['fw_status']=='ready') for r in refs)==Counter((x['qid'],x['Y'],len(s['images'])-1,s['terminal'],x['status']=='pending') for x,s in zip(rows,states))
 alt=rewrite(req,tok)
 assert len(alt)==len(req)
 for (x,g,ims,k,_,_), (y,g2,ims2,_,_,_) in zip(req,alt):
  assert g==g2 and ims is ims2 and (x==y)==(k==0)
  validate_images(y,g,proc)
 for s in states:s["env"].full=None
 # The G8 raw planner uses boxes only after replay. Drop the large source pixels.
 print('ready',rank,len(req),hist['mc'],len(req)-hist['mc'],round(time.monotonic()-start,2))
 Path(f'panel{rank}.json').write_text(json.dumps(dict(history=hist,sources=infos,n=len(req),raw=sum(len(v[0])for v in req),neutral=sum(len(v[0])for v in alt))))
 with open(f'pack{rank}.pkl','wb') as f:pickle.dump((states,mm,refs,hist),f,protocol=5)
for rank in map(int,sys.argv[1:]):chunk(rank)
