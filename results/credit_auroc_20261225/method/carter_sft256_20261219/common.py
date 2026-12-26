import os,sys,json,time,hashlib
from pathlib import Path
import pyarrow.parquet as pq
from transformers import AutoProcessor
import caption_env as env
from forced_answer import caption_zero_tail,prefix,score_training
from reward_caption import compute_score
from verl.utils.dataset import process_image
from depth_body import suffix
model=os.environ['model']
pool={r['uid']:r for r in pq.read_table('SCRATCH_ROOT/datasets/rl_pool_v2_c5_20261112/train.parquet').to_pylist()}
assert len(pool)==13000
proc=AutoProcessor.from_pretrained(model,local_files_only=True)
tok=proc.tokenizer
def enc(s):return tok.encode(s,add_special_tokens=False)
ins=enc(prefix(1,'commit')+'\n')
def dig(x):return hashlib.sha256(x).hexdigest()
def prompt(a,zero=False):
 tail=caption_zero_tail(a['env_tail'],env.proto) if zero else a['env_tail']
 msg=[dict(role='system',content=env.proto.SYSTEM),dict(role='user',content=[dict(type='text',text=a['env_head']+'\n'),dict(type='image'),dict(type='text',text=tail)])]
 return proc.apply_chat_template(msg,tokenize=False,add_generation_prompt=True)
def getim(row):
 src=pool[row['uid']]['images'][0]
 assert dig(Path(src).read_bytes())==row['family']
 return process_image(env.CropEnv(src).images[0],65536,2000000)
def request(row):
 im=getim(row);a=pool[row['uid']]
 ids=enc(prompt(a,True))+ins
 assert ids.count(proc.image_token_id)==1
 return dict(prompt_token_ids=ids,multi_modal_data={'image':[im]})
def panel():return json.loads(Path('panel.json').read_text())
def pre():
 data=[];seen=set()
 for uid in sorted(pool,key=lambda u:dig(('CARTER256v1/'+u).encode())):
  a=pool[uid];assert a['system']==env.proto.SYSTEM
  family=dig(Path(a['images'][0]).read_bytes())
  if family in seen:continue
  seen.add(family)
  r=dict(uid=uid,family=family,source=uid.split(':')[1],kind=a['reward_model']['group'])
  x=request(r);im=x['multi_modal_data']['image'][0]
  nat=enc(prompt(a));assert nat.count(proc.image_token_id)==1
  pre,body,j=suffix(tok,0,a['reward_model'])
  r.update(size=im.size,pixels=dig(im.tobytes()),prompt=dig(prompt(a).encode()),label_prompt=dig(prompt(a,True).encode()))
  assert max(len(nat)+len(pre)+len(body),len(x['prompt_token_ids']))+im.width*im.height//1024+640<32768
  data.append(r)
  if len(data)==256:break
 assert len(data)==256 and len(seen)==256
 Path('panel.json').write_text(json.dumps(data,indent=1))
 print('PREFLIGHT',len(data))
if __name__=='__main__':pre()
