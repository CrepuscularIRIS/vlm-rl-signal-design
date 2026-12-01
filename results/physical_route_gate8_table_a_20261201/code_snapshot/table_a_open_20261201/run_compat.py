"""Secondary protocol sensitivity: deterministic [0,1] float dialect only.
Replay original rejected first actions, never resample them or change the strict main table."""
import json,os,argparse,collections
from pathlib import Path
from decimal import Decimal
from run_model import start,payload,process
D=Path(__file__).resolve().parent
def adapt(raw,finish):
 if finish in ('length','max_tokens'):return None
 s=raw.strip();f=chr(96)*3
 if s.startswith(f):s=s.removeprefix(f+'json').removeprefix(f).removesuffix(f).strip()
 try:a=json.loads(s,parse_float=Decimal)
 except (ValueError,TypeError):return None
 if not isinstance(a,dict) or set(a)!={'source_view','bbox_2d'} or type(a['source_view']) is not int:return None
 z=a['bbox_2d']
 if not isinstance(z,list) or len(z)!=4 or not any(type(x) is Decimal for x in z) or not all(type(x) in (int,Decimal) and 0<=x<=1 and x*1000==int(x*1000) for x in z):return None
 c=[int(x*1000) for x in z]
 if c[0]>=c[2] or c[1]>=c[3]:return None
 return json.dumps({'source_view':a['source_view'],'bbox_2d':c},separators=(',',':'))
def apply(j,raw,finish,tokens,tag):
 new=adapt(raw,finish)
 r=process(j,new if new is not None else raw,finish,tokens,tag)
 if new is not None:r.update(raw=raw,coordinate_adapter=True,canonical_action=json.loads(new))
 else:r['coordinate_adapter']=False
 return r
def main():
 p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--allow-gpu0',action='store_true');a=p.parse_args()
 assert os.environ.get('CUDA_VISIBLE_DEVICES')=='1' or (a.allow_gpu0 and os.environ.get('CUDA_VISIBLE_DEVICES')=='0')
 base=D/f'{a.tag}.jsonl';out=D/f'{a.tag}_compat.jsonl';assert not out.exists()
 rows=[json.loads(l) for l in base.open()];g=collections.defaultdict(list)
 for r in rows:g[r['uid'],r['state'],r['arm']].append(r)
 assert len(g)==168 and all(v[-1]['status']!='crop' for v in g.values())
 todo=[]
 with out.open('a') as f:
  for k,rs in g.items():
   t=rs[-1];is_bad=t['status']=='invalid_action' and t.get('error')=='bbox' and adapt(t['raw'],t['finish_reason']) is not None
   if not is_bad:
    for r in rs:f.write(json.dumps(dict(r,model=a.tag+'_compat',provenance='unchanged_strict'),ensure_ascii=False)+'\n')
    continue
   assert all(v['status']=='crop' for v in rs[:-1]);todo.append((k,rs))
 print('REPLAY',a.tag,len(todo),flush=True)
 if not todo:print('END COMPAT',a.tag,0,flush=True);return
 from transformers import AutoProcessor
 from vllm import LLM,SamplingParams
 proc=AutoProcessor.from_pretrained(a.checkpoint,local_files_only=True)
 e=LLM(model=a.checkpoint,tensor_parallel_size=1,dtype='bfloat16',max_model_len=24576,max_num_seqs=8,limit_mm_per_prompt={'image':8},gpu_memory_utilization=.75 if a.allow_gpu0 else .82,enforce_eager=True,trust_remote_code=False)
 prm=SamplingParams(temperature=0,max_tokens=4096)
 for i in range(0,len(todo),8):
  jobs=[]
  with out.open('a') as f:
   for k,rs in todo[i:i+8]:
    t=rs[-1];j=start(*k);assert j['initial_sha']==t['initial_sha']
    for prev in rs[:-1]:
     check=process(j,prev['raw'],prev['finish_reason'],prev['gen_tokens'],a.tag+'_compat');assert check['status']=='crop' and check['actual_box']==prev['actual_box'] and check['crop_sha']==prev['crop_sha']
     f.write(json.dumps(dict(prev,model=a.tag+'_compat',provenance='unchanged_strict_prefix'),ensure_ascii=False)+'\n')
    r=apply(j,t['raw'],t['finish_reason'],t['gen_tokens'],a.tag+'_compat');assert r['status']=='crop';r['provenance']='replayed_rejected_strict_action';f.write(json.dumps(r,ensure_ascii=False)+'\n');jobs.append(j)
  while jobs:
   pp=[]
   for j in jobs:
    c=payload(j);x=proc.apply_chat_template([{'role':'system','content':j['sys']},{'role':'user','content':c}],tokenize=False,add_generation_prompt=True);pp.append({'prompt':x,'multi_modal_data':{'image':[r['image'] for r in c if r['type']=='image']}})
   oo=e.generate(pp,prm,use_tqdm=False);nxt=[]
   with out.open('a') as f:
    for j,o in zip(jobs,oo,strict=True):
     v=o.outputs[0];r=apply(j,v.text,v.finish_reason,len(v.token_ids),a.tag+'_compat');r['provenance']='new_continuation_after_replayed_action';f.write(json.dumps(r,ensure_ascii=False)+'\n')
     if r['status']=='crop':nxt.append(j)
     else:print('DONE',a.tag,j['uid'],j['state'],j['arm'],r['status'],r.get('Y'),flush=True)
   jobs=nxt
 print('END COMPAT',a.tag,len(todo),flush=True)
if __name__=='__main__':main()
