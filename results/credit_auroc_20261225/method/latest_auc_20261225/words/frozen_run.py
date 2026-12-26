import hashlib,json,os,sys,time,re,copy
from pathlib import Path
import numpy as np
from PIL import Image
from code_grpo.caption_env import CropEnv
from code_grpo.forced_answer import caption_zero_tail,prefix
from code_grpo.caption_contracts import raw_image_prompt
from eval_caption_benchmark import Trajectory,encode_prompt
from present import proto,present
proto.MAX_CROPS=11
from cls12_answers import score
from transformers import AutoProcessor
arm=sys.argv[1];phase=sys.argv[2]
root=Path('PROJECT_ROOT')
tag={'A51':'sc_ab_20261204T164351Z_A','B51':'sc_ab_20261204T164351Z_B','SG51':'signed_gold_q4b_20261218_v1'}[arm]
model=root/('outputs/grpo_fv1_'+tag+'/ckpt/global_step_51/actor/huggingface')
model=Path("DATA_ROOT/icml/latest_auc_20261225" if arm=="SG51" else "DATA_ROOT/icml-checkpoint-backups/20261206_c2c_router")/arm
assert len(list(model.glob('*.safetensors')))==2
rows=json.load(open(arm+'.json'));assert len(rows)==32
paths=json.load(open("../../premise_audit_20261219/paths.json"))
for a in rows:a["case"]["images"][0]=paths[a["sha"]]
def digest(b):return hashlib.sha256(b).hexdigest()
def pic(im):return digest(str(im.size).encode()+im.tobytes())
def inputs(a,p,verify):
 c=a['case'];u=c['uid'];fn=c['images'][0];assert a['sha']==digest(Path(fn).read_bytes())
 env=CropEnv(fn);st=Trajectory(c,0,env,11,equal_budget=True)
 def rendered():
  return p.apply_chat_template(st.msgs,add_generation_prompt=True,tokenize=False)
 assert digest(rendered().encode())==a['initial'],(u,'init')
 for i,t in enumerate(a['t']):
  parsed=proto.parse_step(t['s']);rec=env.step(parsed)
  assert list(env.boxes[-1])==t['box'] and rec['head']==t['receipt']['head'] and rec['tail']==t['receipt']['tail'],(u,i)
  st.images.append(rec['image'])
  st.msgs.extend([dict(role='assistant',content=t['s']),dict(role='user',content=[dict(type='text',text=rec['head']+'\n'),dict(type='image'),dict(type='text',text=rec['tail'])])])
 assert [list(im.size) for im in st.images]==a['sizes'],u
 def token():
  ids=p.tokenizer.encode(rendered(),add_special_tokens=False)
  assert ids.count(p.image_token_id)==len(st.images)
  n=len(ids)+sum((z.width//32)*(z.height//32)-1 for z in st.images)
  if verify:
   actual,count=encode_prompt(st,p,'qwen',raw_image_prompt)
   assert actual['prompt_token_ids']==ids and count==n,(u,n,count)
  return ids,n
 ids,n=token();assert n==a['prompt'],(u,n,a['prompt'])
 st.msgs[-1]['content'][-1]['text']=caption_zero_tail(st.msgs[-1]['content'][-1]['text'],proto)
 insert=p.tokenizer.encode(prefix(len(a['t'])+1,'commit')+'\n',add_special_tokens=False)
 assert len(st.images)==len(a['t'])+1
 seen=0
 for msg in st.msgs:
    if not isinstance(msg['content'],list):continue
    work=[]
    for bit in msg['content']:
        if bit['type']=='image':
            seen+=1
            if seen not in (1,len(st.images)):continue
        work.append(bit)
    msg['content']=work
 assert seen==len(st.images)
 if len(st.images)>2:st.images=[st.images[0],st.images[-1]]
 origpix=[pic(z) for z in st.images]
 for variant in ('raw','neutral','supplement'):
  if variant=='neutral':
   for m in st.msgs:
    if m['role']!='assistant':continue
    z=re.match(r'^(<think>\s*Step \d+ \| \w+\s*\n)(.*?)(\s*</think>.*)$',m['content'],re.S);assert z
    m['content']=z[1]+'I will inspect this region of the image for the question.'+z[3]
  elif variant=='supplement':
   # sorted by geometry, no target names, coordinates, ground truth or correctness cues in prompt
   for box in sorted(a['gs']):
    x,y,r,b=box;dx=max(12,round((r-x)*.12));dy=max(12,round((b-y)*.12))
    region=(max(x-dx,0),max(y-dy,0),min(r+dx,env.W),min(b+dy,env.H))
    im=present(env.full.crop(region))
    st.msgs[-1]['content'][-1:-1]=[dict(type='text',text='\nAdditional detail from the original image:\n'),dict(type='image')]
    st.images.append(im)
  ids,n=token();n+=len(insert);ids+=insert
  assert n<=32768-640 and len(st.images)<=18
  pix=[pic(im) for im in st.images];assert pix[:len(origpix)]==origpix
  check={'uid':u,'arm':arm,'variant':variant,'n':n,'pixel':pix,'ids':digest(json.dumps(ids).encode())}
  yield dict(prompt_token_ids=ids,multi_modal_data={'image':list(st.images)}),check,insert
def main():
 p=AutoProcessor.from_pretrained(str(model),trust_remote_code=True,local_files_only=True)
 pf=Path(arm+'_pf.json')
 if phase=='pf':
  checks=[]
  for a in rows:
   checks.extend([z for req,z,ins in inputs(a,p,True)])
  pf.write_text(json.dumps(checks));print('preflight ok',arm,len(checks),max(r['n'] for r in checks));return
 from vllm import LLM,SamplingParams
 engine=LLM(model=str(model),dtype='bfloat16',trust_remote_code=True,max_model_len=32768,tensor_parallel_size=1,gpu_memory_utilization=.75,enable_prefix_caching=True,enforce_eager=True,max_num_seqs=24,max_num_batched_tokens=16384,limit_mm_per_prompt={'image':18},mm_processor_cache_gb=0,seed=20261219,disable_log_stats=True,disable_custom_all_reduce=True)
 checks=json.load(open(pf));assert len(checks)==96
 out=Path(arm+'_results.jsonl')
 done={ (a['uid'],a['variant'],a['rep']) for a in map(json.loads,out.open()) } if out.exists() else set()
 with out.open('a') as f:
  for start in range(0,len(rows),3):
   reqs=[];pars=[];jobs=[]
   for a in rows[start:start+3]:
    u=a['case']['uid']
    for req,ch,ins in inputs(a,p,False):
     assert ch in checks
     for rep in range(4):
      if (u,ch['variant'],rep) in done:continue
      seed=int(digest(('f4|20261219|'+u+'|'+str(rep)).encode())[:7],16)
      jobs.append((a,ch,ins,rep,seed));reqs.append(req);pars.append(SamplingParams(n=1,seed=seed,temperature=.7,top_p=1.,top_k=-1,max_tokens=640-len(ins),detokenize=False,logit_bias={int(p.image_token_id):-100}))
   if not jobs:continue
   for (a,ch,ins,rep,seed),z in zip(jobs,engine.generate(reqs,pars,use_tqdm=False),strict=True):
    v=z.outputs[0]
    txt=p.tokenizer.decode(ins+list(v.token_ids),skip_special_tokens=False).replace('<|im_end|>','').replace('<|endoftext|>','').strip()
    q=proto.parse_step(txt);n=len(a['t']);err=proto.check_step(q,expected_step=n+1,crops_used=n,available=['original_image']+['observation_'+str(k+1) for k in range(n)],budget=n)
    valid=v.finish_reason!='length' and not err and q.get('kind')=='answer'
    pred=score(txt,a['case'])['strict']
    hit=int(valid and pred['correct'])
    f.write(json.dumps(dict(uid=ch['uid'],arm=arm,variant=ch['variant'],rep=rep,seed=seed,legal=valid,y=hit,ans=pred['answer'],errors=err,finish=v.finish_reason,text=txt),ensure_ascii=False)+'\n')
   f.flush();print(arm,start,len(jobs),flush=True)
 assert len(out.read_text().splitlines())==384
if __name__=='__main__':main()
