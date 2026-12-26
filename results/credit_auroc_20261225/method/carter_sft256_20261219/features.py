from common import *
from transformers import Qwen3VLForConditionalGeneration
import torch,numpy as np
from caption_contracts import validate_images,positions_for_sequence
from depth_body import combine
torch.set_grad_enabled(False)
data=panel()
assert len(data)==256
hdr=enc(prefix(1));words=['locate','re_examine','fallback','commit','abstain']
wi=[enc(prefix(1,w)+'\n')[len(hdr)] for w in words]
assert wi==[24523,312,32772,5266,62844],wi
net=Qwen3VLForConditionalGeneration.from_pretrained(model,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='flash_attention_2').eval().requires_grad_(False).cuda()
assert not any(param.requires_grad for param in net.parameters())
@torch.inference_mode()
def read(row):
 a=pool[row['uid']];im=getim(row)
 assert row['pixels']==dig(im.tobytes()) and row['prompt']==dig(prompt(a).encode())
 features=proc(images=[im],text=[prompt(a)],add_special_tokens=False,return_tensors='pt')
 ids=features.input_ids[0].tolist()
 grid=features.image_grid_thw.tolist()
 spans=validate_images(ids,grid,proc);assert len(spans)==1
 vis={k:features[k].cuda() for k in ['pixel_values','image_grid_thw']}
 def forward(text,all_layers=False):
  x=torch.tensor([text],device='cuda')
  xyz=positions_for_sequence(proc,text,grid,3).unsqueeze(1).cuda()
  return net.model(input_ids=x,position_ids=xyz,attention_mask=torch.ones_like(x),use_cache=False,**vis,return_dict=True,output_hidden_states=all_layers)
 # Natural prompt only. This call is completed before touching the reference.
 res=forward(ids,True)
 assert len(res.hidden_states)==37
 h=torch.stack([a[0,-1] for a in res.hidden_states[1:]]).float()
 assert h.shape==(36,2560) and torch.isfinite(h).all()
 del res
 pre,body,j=suffix(tok,0,a['reward_model'])
 assert pre[:len(hdr)]==hdr and len(body)>0
 check=forward(ids+pre+([] if j is not None else body)).last_hidden_state[0]
 cos=torch.nn.functional.cosine_similarity(h[-1],check[len(ids)-1].float(),dim=0).item()
 assert cos>.98
 lp=net.lm_head(check[len(ids)+len(hdr)-1:len(ids)+len(hdr)]).float()[0,wi]
 if j is not None:
  vals=net.lm_head(check[-1:]).float()[0,body].softmax(-1)
  g=vals[j].item();p=vals.max().item()
 else:
  vals=net.lm_head(check[-1-len(body):-1]).float().log_softmax(-1)
  g=vals[torch.arange(len(body)),body].mean().exp().item();p=None
 return h.cpu().numpy(),dict(uid=row['uid'],cos=cos,g=g,p=p,lp=lp.tolist(),length=len(ids))
H=[];meta=[];t=time.monotonic()
for i,r in enumerate(data):
 h,m=read(r);H.append(h);meta.append(m)
 if i==0 or (i+1)%16==0: print('feature',i+1,time.monotonic()-t,torch.cuda.max_memory_allocated()/2**30,flush=True)
np.savez_compressed('features.npz',H=np.stack(H).astype('float16'),meta=json.dumps(meta,allow_nan=False))
print('done',min(m['cos'] for m in meta))
