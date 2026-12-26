"""Frozen replay on existing samples only. Two attention rows, no decoding."""
import json,sys,os,time,hashlib,re
from pathlib import Path
import torch,numpy as np,pyarrow.parquet as pq
from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
from transformers.models.qwen3_vl import modeling_qwen3_vl as mod
import caption_env as env
from caption_contracts import validate_images,positions_for_sequence
from depth_body import suffix
from reward_caption import compute_score
from verl.utils.dataset import process_image
rank=int(sys.argv[1]);check=rank<0
model=os.environ['model'];q=Path(os.environ['q'])
proc=AutoProcessor.from_pretrained(model,local_files_only=True)
tok=proc.tokenizer
def enc(x):return tok.encode(x,add_special_tokens=False)
hdr=enc('<think>\nStep 2 |')
wi=[enc('<think>\nStep 2 | '+w+'\n')[len(hdr)] for w in ['locate','re_examine','fallback','commit','abstain']]
assert wi==[24523,312,32772,5266,62844]
pool={x['uid']:x for x in pq.read_table('SCRATCH_ROOT/datasets/rl_pool_v2_c5_20261112/train.parquet').to_pylist()}
def cases():
    tested=set()
    for r in (range(4) if check else [rank]):
        for j,line in enumerate((q/f'resume51/train_trace/rank{r}.jsonl').open()):
            if j<3072:continue
            if j>=4608:break
            x=json.loads(line);step=9+j//512;uid=x['qid'];i=x['sample_index']
            assert i==j%8
            a=pool[uid];target=a['reward_model'];mc=target['group']=='G2'
            T=len(x['delivered_boxes_abs'])-1;seg=x['segments']
            if step<17 and T<=1:continue
            if not T and not (mc and step==17):continue
            match=T>=1 and len(seg)>=3 and seg[2]['token_ids'][:len(hdr)]==hdr and seg[2]['token_ids'][len(hdr):len(hdr)+1] in [[w] for w in wi]
            if not match and not (mc and step==17):continue
            sig=(r,step,mc,T)
            if check and sig in tested:continue
            tested.add(sig)
            resp=tok.decode([v for s in seg if s['policy'] for v in s['token_ids']],skip_special_tokens=True).strip() if x['terminal']=='answer' else ''
            y=float(compute_score([dict(response=resp,ground_truth=target)])[0])
            ans=re.findall(r'<answer>(.*?)</answer>',resp,re.S)
            final=ans[0].strip() if len(ans)==1 else None
            src=a['images'][0];e=env.CropEnv(src)
            meta=dict(uid=uid,step=step,i=i,T=T,Y=y,mc=mc,match=match,final=final if mc else None,
                      family=hashlib.sha256(Path(src).read_bytes()).hexdigest())
            # First included slot need not be zero.
            if not hasattr(cases,'uid') or cases.uid!=uid:
                msg=[dict(role='system',content=env.proto.SYSTEM),dict(role='user',content=[dict(type='text',text=a['env_head']+'\n'),dict(type='image'),dict(type='text',text=a['env_tail'])])]
                text=proc.apply_chat_template(msg,add_generation_prompt=True,tokenize=False)
                im=process_image(e.images[0],65536,2000000)
                base=proc(images=[im],text=[text],add_special_tokens=False,return_tensors='pt').input_ids[0].tolist()
                cases.uid=uid
            ids=base.copy();images=[im]
            if step==17 and mc and (i==0 or check):yield dict(meta,t=0),images,ids,target
            for t in range(1,(T if step==17 and mc else 1)+1):
                first,receipt=seg[2*t-2:2*t]
                assert first['policy'] and not receipt['policy']
                value=e.step(env.proto.parse_step(tok.decode(first['token_ids'],skip_special_tokens=True).strip()))
                assert value and list(e.boxes[t])==x['delivered_boxes_abs'][t]
                images.append(process_image(e.images[t],65536,2000000))
                ids+=first['token_ids']+receipt['token_ids']
                yield dict(meta,t=t),images,ids,target
def run():
    global query,spans
    tic=time.monotonic();rows=[];features=[];hidden=[]
    for m,images,ids,target in cases():
        t=m['t'];pre,body,j=suffix(tok,t,target)
        x=ids+pre
        grid=proc.image_processor(images=images,return_tensors='pt')
        shape=grid.image_grid_thw.tolist()
        spans=validate_images(x,shape,proc)
        assert len(spans)==t+1 and len(x)<32768
        if check:
            rows.append(1);continue
        pos=len(ids)+len(hdr)-1
        query=[pos,len(x)-1] if t==1 and m['match'] else []
        if query:assert pre[:len(hdr)]==hdr
        features_this.clear()
        inputs=torch.tensor([x],device='cuda')
        xyz=positions_for_sequence(proc,x,shape,3).unsqueeze(1).cuda()
        h=net.model(input_ids=inputs,position_ids=xyz,attention_mask=torch.ones_like(inputs),use_cache=False,**grid.to('cuda'),return_dict=True).last_hidden_state[0]
        if j is not None:
            pp=net.lm_head(h[-1:]).float()[0,body].softmax(0)
            m.update(probs=pp.tolist(),gold=j)
        if query:
            assert len(features_this)==net.config.text_config.num_hidden_layers
            m.update(idx=len(features),length=len(ids),vis=[b-a for a,b in spans])
            hidden.append(h[pos].float().cpu().numpy())
            features.append(torch.stack(features_this).cpu().numpy())
        rows.append(m)
        if len(rows)%100==0: print('progress',len(rows),len(features),round(time.monotonic()-tic,1),flush=True)
        del h
    print('end',len(rows),len(features),round(time.monotonic()-tic,1),flush=True)
    if not check:
        np.savez_compressed(f'r{rank}.npz',meta=json.dumps(rows,allow_nan=False),att=np.stack(features),H=np.stack(hidden),seconds=time.monotonic()-tic,peak=torch.cuda.max_memory_allocated())
if check:run()
else:
    net=Qwen3VLForConditionalGeneration.from_pretrained(model,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='flash_attention_2').eval().requires_grad_(False).cuda()
    assert not any(z.requires_grad for z in net.parameters())
    print('frozen',True,flush=True)
    original=mod.apply_rotary_pos_emb
    features_this=[]
    def wrap(*args,**kw):
        Q,K=original(*args,**kw)
        if query:
            groups=Q.shape[1]//K.shape[1]
            z=Q[0,:,query,:].reshape(K.shape[1],groups*2,Q.shape[-1])
            score=(z.float()@K[0].float().transpose(-1,-2)).reshape(Q.shape[1],2,-1)*Q.shape[-1]**-.5
            score[:,0,query[0]+1:]=-torch.inf
            p=score.softmax(-1)
            features_this.append(torch.stack([p[:,:,a:b].sum(-1) for a,b in spans],-1))
        return Q,K
    mod.apply_rotary_pos_emb=wrap
    with torch.inference_mode():run()
