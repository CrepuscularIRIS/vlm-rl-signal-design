import os,json
from pathlib import Path
from transformers import AutoProcessor
from PIL import Image
from caption_env import render_view
import torch
q=Path(os.environ['model']);s=Path(os.environ['p'])/'outputs/sft_fv2beh4kch_q3vl4b'
a,b=[AutoProcessor.from_pretrained(k,local_files_only=True) for k in (q,s)]
x,y=a.image_processor.to_dict(),b.image_processor.to_dict()
common={k:str(x[k])==str(y[k]) for k in x.keys() & y.keys()}
d={}
for i in range(4):
 g=json.loads(next(open(f'panel{i}.jsonl')))
 ims=[render_view(g['path'],v,65536,2000000) for v in [None,*g['box']]]
 def process(z):return z.image_processor(images=ims,return_tensors='pt')
 v,w=process(a),process(b)
 assert torch.equal(v.image_grid_thw,w.image_grid_thw) and torch.equal(v.pixel_values,w.pixel_values)
 d[g['q']]=len(ims)
print(json.dumps(dict(a=type(a.image_processor).__name__,b=type(b.image_processor).__name__,different=[k for k,same in common.items() if not same],onlyA=sorted(x.keys()-y.keys()),onlyB=sorted(y.keys()-x.keys()),pixel_equal=d)))
