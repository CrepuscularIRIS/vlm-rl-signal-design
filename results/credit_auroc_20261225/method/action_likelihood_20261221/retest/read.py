import sys,time,json,gzip,torch,transformers
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import processor,images,B,S,gold
from transformers import Qwen3VLForConditionalGeneration
torch.set_num_threads(3)
def main(tag):
 start=time.monotonic()
 path=S if tag.startswith('S') else B
 p=processor(path);tok=p.tokenizer
 print('device',torch.cuda.get_device_name(),torch.__version__,transformers.__version__,path,tag)
 model=Qwen3VLForConditionalGeneration.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').eval().requires_grad_(False).to('cuda')
 patch=model.model.visual.patch_embed
 proj=patch.proj
 assert proj.kernel_size==proj.stride==(2,16,16) and proj.padding==(0,0,0) and proj.groups==1 and proj.dilation==(1,1,1)
 def linear_patch(x):return torch.nn.functional.linear(x.reshape(-1,1536).to(proj.weight.dtype),proj.weight.flatten(1),proj.bias)
 patch.forward=linear_patch
 rows=list(map(json.loads,gzip.open(tag+'.gz')))
 f=Path(tag+'.jsonl')
 have={r['key'] for r in map(json.loads,f.open())} if f.exists() else set()
 rows=[r for r in rows if r['key'] not in have]
 def prepare(r):
  ims=images(r)
  x=p(images=ims,text=[r['text']],return_tensors='pt',add_special_tokens=False)
  assert x.input_ids.shape[-1]==r['n']
  g=gold(tok,r['k'],r['case']);assert 'mc' in g
  tail=g['ids'][:g['mc']]
  return x,g,tail
 @torch.inference_mode()
 def evaluate(r,job):
  x,g,tail=job
  torch.cuda.synchronize();t0=time.monotonic()
  ids=torch.cat([x.input_ids.to('cuda'),torch.tensor([tail],device='cuda')],1)
  mm=torch.nn.functional.pad(x.mm_token_type_ids.to('cuda'),(0,len(tail)))
  z=model(input_ids=ids,mm_token_type_ids=mm,pixel_values=x.pixel_values.to('cuda'),image_grid_thw=x.image_grid_thw.to('cuda'),use_cache=False,logits_to_keep=1).logits[0,0].float()
  v=z[g['options']];probs=v.softmax(0)
  y=g['target'];real=probs[y].item()
  u=dict(key=r['key'],options=list(r['case']['choices']),ids=g['options'],target=y,logits=v.tolist(),probs=probs.tolist(),gold=real,vocab_lp=z.log_softmax(0)[g['options'][y]].item(),error=max(abs(real-o[2]) for o in r['uses']))
  torch.cuda.synchronize();u['sec']=time.monotonic()-t0
  return u
 with ThreadPoolExecutor(1) as pool,f.open('a',buffering=1) as fp:
  if rows:fut=pool.submit(prepare,rows[0])
  for j,r in enumerate(rows):
   job=fut.result()
   if j+1<len(rows):fut=pool.submit(prepare,rows[j+1])
   v=evaluate(r,job)
   if j==0:assert abs(evaluate(r,job)['gold']-v['gold'])<1e-5
   print(json.dumps(v,allow_nan=False),file=fp)
   if j%25==0:print(tag,j+1,'/',len(rows),'abs error',v['error'],'seconds',round(time.monotonic()-start,2),'peak MiB',torch.cuda.max_memory_allocated()//2**20)
 print('DONE',tag,len(rows),time.monotonic()-start,torch.cuda.max_memory_allocated()//2**20)
for tag in sys.argv[1:]:
 main(tag)
 import gc
 gc.collect();torch.cuda.empty_cache()
