import sys
sys.path.insert(0,"../action_likelihood_20261221")
from common import *
import time,torch,transformers,math
from transformers import Qwen3VLForConditionalGeneration
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
tag=sys.argv[1];path=S if tag=='S' else B
torch.set_num_threads(3)
tick=time.monotonic()
p=processor(path);t=p.tokenizer
print('device',torch.cuda.get_device_name(),torch.__version__,transformers.__version__,path,flush=True)
model=Qwen3VLForConditionalGeneration.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').eval().requires_grad_(False).to('cuda')
import faulthandler
faulthandler.dump_traceback_later(30,repeat=True)
patch=model.model.visual.patch_embed
proj=patch.proj
assert proj.kernel_size==proj.stride==(2,16,16) and proj.padding==(0,0,0) and proj.groups==1 and proj.dilation==(1,1,1)
def linear_patch(hidden_states):
 return torch.nn.functional.linear(hidden_states.reshape(-1,1536).to(proj.weight.dtype),proj.weight.flatten(1),proj.bias)
patch.forward=linear_patch
data=list(map(json.loads,gzip.open(tag+'.jsonl.gz')))
done=set()
dest=Path(tag+'.jsonl')
if dest.exists():done={r['i'] for r in map(json.loads,open(dest))}
chunk=os.environ.get('CHUNK')
if chunk:
 assert tag=='B'
 data=data[:235] if chunk=='first' else data[235:]
 dest=Path('B.'+chunk+'.jsonl')
 if dest.exists():done.update(r['i'] for r in map(json.loads,open(dest)))
data=[r for r in data if r['i'] not in done]
print('remaining',len(data),time.monotonic()-tick)
def prepare(r):
 start=time.monotonic()
 ims=images(r);ims=[ims[0],ims[-1]];last=ims[-1]
 post=source(r['path'],r['sha']).crop(r['boxes'][-1]).resize(r['postsize'],Image.Resampling.LANCZOS)
 a=time.monotonic()
 blurry=last.resize(tuple(max(2,round(n/16)) for n in last.size),Image.Resampling.BOX).resize(last.size,Image.Resampling.BILINEAR)
 b=time.monotonic()
 x=p(images=ims,text=[r['prompt']],return_tensors='pt',add_special_tokens=False)
 y=p(images=[blurry],text=['<|vision_start|><|image_pad|><|vision_end|>'],return_tensors='pt',add_special_tokens=False)
 n=x.input_ids.shape[-1]
 assert n==r.get('n',n) and x.image_grid_thw[-1].tolist()==y.image_grid_thw[0].tolist()
 c=time.monotonic()
 z=p(images=[ims[0],post],text=[r['post']],return_tensors='pt',add_special_tokens=False)
 ids,parts0=parts(t,r['action'])
 assert t.eos_token_id==151645
 ids.append(151645)
 return r,x,y,z,ids,parts0,gold(t,r['k']-1,r['case']),gold(t,r['k'],r['case']),[a-start,b-a,c-b,time.monotonic()-c]
@torch.inference_mode()
def run(job,order):
 r,x,y,z,ids,fields,g,g2,times=job
 result=dict(i=r['i'],k=r['k'],uid=r['uid'],n=x.input_ids.shape[-1],npost=z.input_ids.shape[-1],cpu=times,mc=int('mc' in g))
 costs={};probs={}
 for name in order:
  torch.cuda.synchronize();start=time.monotonic()
  xx=z if name=='post' else x
  tok=xx.input_ids.to('cuda')
  pixels=xx.pixel_values.to('cuda')
  grid=xx.image_grid_thw.to('cuda')
  if name=='blur':
   pixels[-len(y.pixel_values):]=y.pixel_values.to('cuda')
  label=g2 if name=='post' else g
  act=name in ('real','blur')
  if act:
   tail=ids;length=len(ids)
  else:
   pos=label.get('mc',label.get('short'))
   length=label.get('length',1)
   tail=label['ids'][:pos+length]
  seq=torch.cat([tok,torch.tensor([tail[:-1]],device='cuda')],1)
  assert seq.shape[1]<32768
  mm=torch.nn.functional.pad(xx.mm_token_type_ids.to('cuda'),(0,len(tail)-1))
  logits=model(input_ids=seq,mm_token_type_ids=mm,pixel_values=pixels,image_grid_thw=grid,use_cache=False,logits_to_keep=length).logits[0].float()
  if act:
   probs[name]=(-torch.nn.functional.cross_entropy(logits,torch.tensor(tail,device='cuda'),reduction='none')).tolist()
  elif result['mc']:
   result[name+'_logits']=logits[0,label['options']].tolist()
   result['target']=label['target']
   result[name+'_vocab']=logits[0].log_softmax(0)[label['options'][label['target']]].item()
   result[name]=logits[0,label['options']].softmax(0)[label['target']].item()
  else:
   result[name]=(-torch.nn.functional.cross_entropy(logits,torch.tensor(tail[-length:],device='cuda'))).exp().item()
  del logits,pixels,seq
  torch.cuda.synchronize();costs[name]=time.monotonic()-start
 result['costs']=costs
 fields['eos']=fields['full']+[len(ids)-1]
 for name,js in fields.items():
  for cond in probs:
   result[name+'_'+cond]=math.fsum(probs[cond][i] for i in js)/len(js)
  result[name]=result[name+'_real']-result[name+'_blur']
  result['n_'+name]=len(js)
 return result
if data:
 names=['real','blur','pre','post']
 job=prepare(data[0])
 v=job[1].pixel_values[:32].to(torch.bfloat16).float()
 w=proj.weight.detach().cpu().float()
 bias=proj.bias.detach().cpu().float()
 ref=torch.nn.functional.conv3d(v.view(-1,3,2,16,16),w,bias,stride=proj.stride).flatten(1)
 actual=torch.nn.functional.linear(v,w.flatten(1),bias)
 torch.testing.assert_close(ref,actual,atol=2e-5,rtol=2e-5)
 print('patch fp32 max error',(actual-ref).abs().max().item())
 warm=run(job,names)
 faulthandler.cancel_dump_traceback_later()
 print('warm',warm['costs'],warm['n'],time.monotonic()-tick)
 with dest.open('a',buffering=1) as f, ThreadPoolExecutor(max_workers=1) as pool:
  it=iter(data[1:])
  for j,r in enumerate(data):
   nex=next(it,None)
   fut=pool.submit(prepare,nex) if nex else None
   k=j%4
   out=run(job,names[k:]+names[:k])
   if j==0:
    assert all(abs(warm[x]-out[x])<1e-5 for x in ['cap','full','box','pre','post'])
   print(json.dumps(out,allow_nan=False),file=f)
   if j%20==0:print(j,out['n'],out['costs'],round(time.monotonic()-tick,2),torch.cuda.max_memory_allocated()//2**20)
   if fut:job=fut.result()
print('DONE',len(data),time.monotonic()-tick,torch.cuda.max_memory_allocated()//2**20)
