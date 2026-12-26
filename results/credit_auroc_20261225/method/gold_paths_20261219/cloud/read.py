from frozen_run import arm,phase,model,rows,inputs,AutoProcessor,Path,json,time,digest
import torch,os
import runpy
rope_fn=runpy.run_path('ROOT_ROOT/EasyR1/verl/models/transformers/qwen3_vl.py')['get_rope_index']
from code_grpo.caption_contracts import raw_image_prompt,positions_for_sequence,vision_contract
from transformers import Qwen3VLForConditionalGeneration
p=AutoProcessor.from_pretrained(str(model),trust_remote_code=True,local_files_only=True)
enc=lambda x:p.tokenizer.encode(x,add_special_tokens=False)
pf=json.load(open(arm+'_pf.json'))
assert len(pf)==96
def prepare(a,req,ch,ins,depth):
 c=a['case'];labels=list(c['choices'])
 assert ''.join(labels) in ('ABCD','ABCDE','ABCDEF') and c['answer'] in labels
 opts=[enc('>'+l) for l in labels]
 assert all(len(x)==1 for x in opts) and len(set(map(tuple,opts)))==len(opts)
 head=f"<think>\nStep {depth+1} | commit\nI will answer.\n</think>\n<answer"
 pre=enc(head)
 assert pre[:len(ins)]==ins
 for l,opt in zip(labels,opts):assert pre+opt+enc('</answer>')==enc(head+'>'+l+'</answer>')
 r=req['prompt_token_ids'];assert r[-len(ins):]==ins
 images=req['multi_modal_data']['image']
 v=p.image_processor(images=images,return_tensors='pt')
 grid=v.image_grid_thw.tolist();assert len(grid)==len(images)
 merge=vision_contract(p)['merge_size']
 it=iter(grid);ids=[]
 for i in r:
  if i==p.image_token_id:
   t,h,w=next(it);ids.extend([i]*(t*h*w//(merge**2)))
  else:ids.append(i)
 assert len(ids)==ch['n'] and raw_image_prompt(ids,grid,p)==r
 x=ids+pre[len(ins):];assert len(x)<=32768
 pos=positions_for_sequence(p,x,grid,3,rope_fn=rope_fn).unsqueeze(1)
 return x,v,pos,labels,[t[0] for t in opts]
@torch.inference_mode()
def main():
 tic=time.monotonic();count=0
 if phase=='read':
  assert torch.cuda.device_count()==1
  net=Qwen3VLForConditionalGeneration.from_pretrained(str(model),local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='flash_attention_2').eval().requires_grad_(False).cuda()
  vision_contract(p,net.config)
  assert not any(t.requires_grad for t in net.parameters())
  f=open(arm+'.jsonl','x')
 for i,a in enumerate(rows):
  for k,req,ch,ins in inputs(a,p,False):
   j=int(ch['variant']=='neutral')
   assert ch['pixel']==pf[3*i+j]['pixel'][:k+1]
   if k==len(a['t']):
    assert ch==pf[3*i+j]
    if i or j:continue
   ch.update(k=k,T=len(a['t']))
   if phase=='cpu' and i not in (0,16,31):continue
   x,v,pos,labels,opts=prepare(a,req,ch,ins,k)
   if phase=='cpu':continue
   ids=torch.tensor([x],device='cuda')
   with open(arm+'.issued','a') as g:print(arm,ch['uid'],k,ch['variant'],file=g)
   out=net.model(input_ids=ids,attention_mask=torch.ones_like(ids),position_ids=pos.cuda(),pixel_values=v.pixel_values.cuda(),image_grid_thw=v.image_grid_thw.cuda(),use_cache=False,return_dict=True)
   logits=net.lm_head(out.last_hidden_state[:,-1:]).float()[0,0,opts].cpu().double();del out
   assert torch.isfinite(logits).all()
   z=logits.softmax(-1)
   f.write(json.dumps(dict(**ch,options=labels,optids=opts,logits=logits.tolist(),probs=z.tolist(),length=len(x),tokens=digest(json.dumps(x).encode())),allow_nan=False)+'\n');f.flush();count+=1
  if i%4==3:print(arm,i+1,count,round(time.monotonic()-tic,1),flush=True)
 if phase=='read':
  assert count==sum(2*len(a["t"])-1 for a in rows)+1;f.close();print('peak_GiB',torch.cuda.max_memory_allocated()/2**30)
 print('done',arm,phase,count,round(time.monotonic()-tic,2))
main()
