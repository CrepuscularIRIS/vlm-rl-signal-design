import os,time,pickle,json
assert os.environ['CUDA_VISIBLE_DEVICES']==''
import torch
torch.set_num_threads(2)
from transformers import AutoProcessor
import easyr1_caption as cap
from fw_rollout import plan
from neutral import rewrite,collapse
from image_cache import ImageCache
from pathlib import Path
proc=AutoProcessor.from_pretrained(os.environ['MODEL'],local_files_only=True)
for q in range(4):
 with open(f'pack{q}.pkl','rb') as f:states,mm,refs,hist=pickle.load(f)
 rows,req=plan(states,mm,proc.tokenizer,cap.proto,cap.exclude_trajectory)
 req=collapse(rewrite(req,proc.tokenizer),rows,states)
 todo=[r for r in sorted(req,key=lambda r:-len(r[0])) if r[4]['group']=='G4']
 cache=ImageCache(proc.image_processor)
 seconds=[0.,0.]
 for j,(ids,g,ims,k,t,limit) in enumerate(todo):
  got={}
  for mode in ((0,1) if j%2==0 else (1,0)):
   s=time.perf_counter()
   got[mode]=proc.image_processor(images=ims,return_tensors='pt') if mode==0 else cache(ims)
   seconds[mode]+=time.perf_counter()-s
  assert set(got[0])==set(got[1])
  assert all(torch.equal(got[0][key],got[1][key]) for key in got[0])
 print('CHECK',q,len(todo),cache.hits,cache.misses,cache.peak,*seconds,flush=True)
 del states,mm,refs,req,cache,todo
