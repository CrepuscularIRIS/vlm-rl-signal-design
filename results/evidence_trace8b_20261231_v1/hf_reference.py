"""Numerical reference for the first rollout only, no gradient or generation."""
import json,sys,os
from pathlib import Path
from collections import Counter
sys.path.insert(0,'runtime/formal_v1/code_grpo')
import torch,pyarrow.parquet as pq
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
from caption_contracts import positions_for_sequence
from depth_body import suffix
base=Path('parity_inputs')
p=json.loads((base/'histories.json').read_text())
model=p['model']
assert model=='@DATA_ROOT@/myproject/evidence/Qwen3-VL-8B-SFT-GRPO-B5-20261123/sft_hf'
proc=AutoProcessor.from_pretrained(model,local_files_only=True)
pool=pq.read_table('@DATA_ROOT@/datasets/rl_pool_v2_c5_20261112/train.parquet',columns=['uid','reward_model'])
targets={r['uid']:r['reward_model'] for r in pool.to_pylist()}
counts=Counter()
for target in targets.values():
    pre,b,j=suffix(proc.tokenizer,0,target)
    assert len(b)>0
    counts[target['group']]+=1
print('pool',counts,flush=True)
m=AutoModelForImageTextToText.from_pretrained(model,torch_dtype=torch.bfloat16,attn_implementation='flash_attention_2',local_files_only=True).to('cuda').eval()
refs=[]
with torch.inference_mode():
    for r in p['rows']:
        t=targets[r['uid']]
        assert r['gold']==str(t['ground_truth']).strip()
        pre,body,j=suffix(proc.tokenizer,r['depth'],t)
        ids=r['ids']+pre+(body if j is None else [])
        images=[Image.open(base/name).convert('RGB') for name in r['images']]
        f=proc.image_processor(images=images,return_tensors='pt')
        assert f['image_grid_thw'].tolist()==r['grid']
        pos=positions_for_sequence(proc,ids,r['grid'],3).unsqueeze(1).cuda()
        x=torch.tensor([ids],device='cuda')
        idx=torch.arange(len(ids)-len(body)-1,len(ids)-1,device='cuda') if j is None else torch.tensor([len(ids)-1],device='cuda')
        logits=m(input_ids=x,attention_mask=torch.ones_like(x),position_ids=pos,**f.to('cuda'),use_cache=False,logits_to_keep=idx).logits[0].float()
        value=(logits.log_softmax(-1).gather(1,torch.tensor(body,device='cuda')[:,None]).mean() if j is None else logits[0,body].softmax(-1)[j]).item()
        refs.append(dict(uid=r['uid'],depth=r['depth'],target=t,hf=value))
assert len(refs)==29
Path('reference.json').write_text(json.dumps(dict(rows=refs,counts=counts),allow_nan=False))
print('HF reference ready',len(refs))
