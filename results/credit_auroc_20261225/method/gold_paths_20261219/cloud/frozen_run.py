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
assert len(list(model.glob('*.safetensors')))==2
rows=json.load(open(arm+'.json'));assert len(rows)==32
def digest(b):return hashlib.sha256(b).hexdigest()
def pic(im):return digest(str(im.size).encode()+im.tobytes())
def inputs(a,p,verify):
 c=a['case'];u=c['uid'];fn=c['images'][0];assert a['sha']==digest(Path(fn).read_bytes())
 env=CropEnv(fn);st=Trajectory(c,0,env,11,equal_budget=True)
 def render(msgs):return p.apply_chat_template(msgs,add_generation_prompt=True,tokenize=False)
 assert digest(render(st.msgs).encode())==a['initial']
 enc=lambda v:p.tokenizer.encode(v,add_special_tokens=False)
 pix=[pic(im) for im in st.images];T=len(a['t'])
 for k in range(T+1):
  if k:
   t=a['t'][k-1];r=env.step(proto.parse_step(t['s']))
   assert list(env.boxes[-1])==t['box'] and r['head']==t['receipt']['head'] and r['tail']==t['receipt']['tail']
   st.images.append(r['image']);pix.append(pic(r['image']))
   st.msgs.extend([dict(role='assistant',content=t['s']),dict(role='user',content=[dict(type='text',text=r['head']+'\n'),dict(type='image'),dict(type='text',text=r['tail'])])])
  assert [list(z.size) for z in st.images]==a['sizes'][:k+1]
  vis=sum((z.width//32)*(z.height//32)-1 for z in st.images)
  if k==T:assert len(enc(render(st.msgs)))+vis==a['prompt']
  msgs=copy.deepcopy(st.msgs);tail=msgs[-1]['content'][-1]['text']
  msgs[-1]['content'][-1]['text']=caption_zero_tail(tail,proto)
  ins=enc(prefix(k+1,'commit')+'\n')
  for variant in (('raw','neutral') if k else ('raw',)):
   if variant=='neutral':
    for m in msgs:
     if m['role']=='assistant':
      z=re.match(r'^(<think>\s*Step \d+ \| \w+\s*\n)(.*?)(\s*</think>.*)$',m['content'],re.S);assert z
      m['content']=z[1]+'I will inspect this region of the image for the question.'+z[3]
   ids=enc(render(msgs))+ins
   assert ids.count(p.image_token_id)==len(pix)==k+1
   ch=dict(arm=arm,uid=u,variant=variant,n=len(ids)+vis,pixel=pix.copy(),ids=digest(json.dumps(ids).encode()))
   yield k,dict(prompt_token_ids=ids,multi_modal_data={'image':list(st.images)}),ch,ins
