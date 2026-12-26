"""Extend the archived SG16 replay to G8. No generation and no model updates."""
import os,sys,json,hashlib,time
from pathlib import Path
from collections import Counter
import torch,numpy as np,pyarrow.parquet as pq
from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
import caption_env as env
from caption_contracts import validate_images,positions_for_sequence
from verl.utils.dataset import process_image

q=Path(os.environ['q']);model=os.environ['model']
rank=int(sys.argv[1]); check=rank<0
proc=AutoProcessor.from_pretrained(model,local_files_only=True)
tok=proc.tokenizer
def enc(s):return tok.encode(s,add_special_tokens=False)
words=['locate','re_examine','fallback','commit','abstain']
hdr=[enc(f'<think>\nStep {t} |') for t in (1,2)]
wi=[enc('<think>\nStep 1 | '+w+'\n')[len(hdr[0])] for w in words]
assert wi==[24523,312,32772,5266,62844]
for k in range(2):
    for w,i in zip(words,wi):
        assert enc(f'<think>\nStep {k+1} | '+w+'\n')[:len(hdr[k])+1]==hdr[k]+[i]
pool={x['uid']:x for x in pq.read_table('SCRATCH_ROOT/datasets/rl_pool_v2_c5_20261112/train.parquet').to_pylist()}
old={}
for s in (Path(os.environ['p'])/'evidence/formal_v1_grpo/signed_gold_q4b_20261218_v1/cost_rollouts.jsonl').open():
    v=json.loads(s)
    if v['step'] in (15,16):old.setdefault(v['qid'],[]).append(v['C'])
assert len(old)==512 and all(len(v)==8 for v in old.values())
def groups(r):
    f=q/f'resume51/train_trace/rank{r}.jsonl'
    with f.open() as inp:
        for j in range(3072):next(inp)
        for j in range(144):
            rows=[json.loads(next(inp)) for _ in range(8)]
            uid=rows[0]['qid'];step=15+j//64
            assert all(x['sample_index']==i and x['qid']==uid for i,x in enumerate(rows))
            counts=[len(x['delivered_boxes_abs'])-1 for x in rows]
            assert all(0<=n<=5 for n in counts)
            if step<17:assert sorted(counts)==sorted(old[uid]),(uid,counts,old[uid])
            else:assert uid not in old
            yield step,uid,counts,rows
def cases():
    seen=set()
    for r in (range(4) if check else [rank]):
        for step,uid,counts,rows in groups(r):
            assert uid not in seen;seen.add(uid)
            take=[]
            if step<17:
                for i,x in enumerate(rows):
                    if counts[i]<=1 or i<2:continue
                    seg=x['segments']
                    assert [s['policy'] for s in seg[:3]]==[True,False,True]
                    a=seg[2]['token_ids'];k=len(hdr[1])
                    if a[:k]!=hdr[1] or len(a)<=k or a[k] not in wi:
                        drops['noncanonical']+=1
                    else:take.append(i)
            drops['eligible']+=len(take)
            if check and (r,step,bool(take)) in tested:continue
            tested.add((r,step,bool(take)))
            src=pool[uid];img=src['images'][0];e=env.CropEnv(img)
            assert src['system']==env.proto.SYSTEM
            msg=[dict(role='system',content=env.proto.SYSTEM),dict(role='user',content=[dict(type='text',text=src['env_head']+'\n'),dict(type='image'),dict(type='text',text=src['env_tail'])])]
            base=proc.apply_chat_template(msg,add_generation_prompt=True,tokenize=False)
            im=process_image(e.images[0],65536,2000000)
            ids=proc(images=[im],text=[base],add_special_tokens=False,return_tensors='pt').input_ids[0].tolist()
            meta=dict(uid=uid,step=step,family=hashlib.sha256(Path(img).read_bytes()).hexdigest(),counts=counts)
            yield dict(meta,i=-1),[im],ids+hdr[0]
            for i in take:
                e=env.CropEnv(img);x=rows[i];seg=x['segments'];first=seg[0]['token_ids']
                receipt=e.step(env.proto.parse_step(tok.decode(first,skip_special_tokens=True).strip()))
                assert receipt and list(e.boxes[1])==x['delivered_boxes_abs'][1]
                crop=process_image(e.images[1],65536,2000000)
                yield dict(meta,i=i),[im,crop],ids+first+seg[1]['token_ids']+hdr[1]
    print('groups',len(seen),flush=True)
    assert len(seen)==(576 if check else 144)
tested=set();drops=Counter()
if not check:
    net=Qwen3VLForConditionalGeneration.from_pretrained(model,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='flash_attention_2').eval().requires_grad_(False).cuda()
    assert not any(x.requires_grad for x in net.parameters())
    print('frozen',True,flush=True)
@torch.inference_mode()
def run():
    tic=time.monotonic();hs=[];meta=[]
    for m,ims,ids in cases():
        vis=proc.image_processor(images=ims,return_tensors='pt')
        grid=vis.image_grid_thw.tolist()
        spans=validate_images(ids,grid,proc)
        assert len(spans)==len(ims) and len(ids)<32768
        if check:continue
        inputs=torch.tensor([ids],device='cuda')
        xyz=positions_for_sequence(proc,ids,grid,3).unsqueeze(1).cuda()
        h=net.model(input_ids=inputs,position_ids=xyz,attention_mask=torch.ones_like(inputs),use_cache=False,**vis.to('cuda'),return_dict=True).last_hidden_state[0,-1:]
        lp=net.lm_head(h).float().log_softmax(-1)[0,wi]
        m.update(lp=lp.tolist(),length=len(ids),vis=[b-a for a,b in spans])
        assert torch.isfinite(h).all()
        hs.append(h[0].float().cpu().numpy());meta.append(m)
        del h
        if len(hs)%100==0:print('progress',len(hs),round(time.monotonic()-tic,1),flush=True)
    print('end',len(hs),drops,round(time.monotonic()-tic,1),flush=True)
    if not check:
        np.savez_compressed(f'r{rank}.npz',h=np.stack(hs),meta=json.dumps(meta,allow_nan=False),drops=json.dumps(drops),seconds=time.monotonic()-tic,peak=torch.cuda.max_memory_allocated())
run()
