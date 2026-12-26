"""Frozen SG16 teacher-forced diagnostic. Inputs: saved traces only."""
import os,sys,json,hashlib,time,math
from pathlib import Path
from collections import Counter
import torch,numpy as np,pyarrow.parquet as pq
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
import caption_env as env
from caption_contracts import validate_images,positions_for_sequence
from reward_caption import compute_score
from depth_body import suffix
from verl.utils.dataset import process_image
from freeze_panel import BASE,WORK,K,replay,signature
q=Path(os.environ['q']); model=os.environ['model']
rank=int(sys.argv[1]); check=rank<0
proc=AutoProcessor.from_pretrained(model,local_files_only=True)
tok=proc.tokenizer
words=['locate','re_examine','fallback','commit','abstain']
def enc(s):return tok.encode(s,add_special_tokens=False)
stem='<think>\nStep 2 |'
hdr=enc(stem)
wi=[]
for w in words:
    a=enc(stem+' '+w+'\n')
    assert a[:len(hdr)]==hdr
    wi.append(a[len(hdr)])
assert len(set(wi))==5
print('word ids',wi,flush=True)
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def rows(path):return map(json.loads,Path(path).open())
def training():
    pool={x['uid']:x for x in pq.read_table('SCRATCH_ROOT/datasets/rl_pool_v2_c5_20261112/train.parquet').to_pylist()}
    cost=Path(os.environ['p'])/'evidence/formal_v1_grpo/signed_gold_q4b_20261218_v1/cost_rollouts.jsonl'
    saved={}
    for x in rows(cost):
        if x['step'] in (15,16):
            saved.setdefault(x['qid'],[]).append(x)
    for r in ([0] if check else [rank]):
        seen=Counter()
        for j,line in enumerate((q/f'resume51/train_trace/rank{r}.jsonl').open()):
            if j<6*512: continue
            x=json.loads(line)
            step=9+j//512
            assert step<=17 and x['sample_index']==j%8
            uid=x['qid']; a=pool[uid]; i=x['sample_index']
            assert (uid not in saved)==(step==17)
            if step<17 and i>1:continue
            if check and seen[step]>=2:continue
            seg=x['segments']
            if len(seg)<3 or len(x['delivered_boxes_abs'])<2:
                drops['no_h1_'+str(step)]+=1
                continue
            assert [s['policy'] for s in seg[:3]]==[True,False,True]
            ids2=seg[2]['token_ids']
            if ids2[:len(hdr)]!=hdr or len(ids2)<=len(hdr) or ids2[len(hdr)] not in wi:
                drops['noncanonical_'+str(step)]+=1
                continue
            target=a['reward_model']
            resp=tok.decode([v for s in seg if s['policy'] for v in s['token_ids']],skip_special_tokens=True).strip() if x['terminal']=='answer' else ''
            y=float(compute_score([dict(response=resp,ground_truth=target)])[0])
            n=len(x['delivered_boxes_abs'])-2
            if step<17:
                old=saved[uid]
                assert len(old)==8 and old[0]['step']==step
                assert any(o['Y']==y and o['C']==n+1 and o['terminal']==x['terminal'] and
                           (not o.get('delivered_boxes') or o['delivered_boxes']==x['delivered_boxes_abs'][1:]) for o in old),(uid,i)
            src=a['images'][0]; e=env.CropEnv(src)
            msg=[dict(role='system',content=env.proto.SYSTEM),dict(role='user',content=[dict(type='text',text=a['env_head']+'\n'),dict(type='image'),dict(type='text',text=a['env_tail'])])]
            assert a['system']==env.proto.SYSTEM
            base=proc.apply_chat_template(msg,add_generation_prompt=True,tokenize=False)
            first=seg[0]['token_ids']
            receipt=e.step(env.proto.parse_step(tok.decode(first,skip_special_tokens=True).strip()))
            assert receipt and list(e.boxes[1])==x['delivered_boxes_abs'][1]
            images=[process_image(im,65536,2000000) for im in e.images]
            b=proc(images=[images[0]],text=[base],add_special_tokens=False,return_tensors='pt')
            ids=b.input_ids[0].tolist()+first+seg[1]['token_ids']
            meta=dict(uid=uid,i=i,family=digest(src),bench=uid.split(':')[1],step=step,Y=y,N=n,S=float(n==0 and x['terminal']=='answer'),word=words[wi.index(ids2[len(hdr)])])
            seen[step]+=1
            yield meta,images,ids,suffix(tok,1,target)
def fixed():
    pf={r['uid']:r['prefix'] for r in json.loads((BASE/'results/B_preflight.json').read_text()) if r['arm']=='K'}
    for idx,c in enumerate(sorted(json.loads((BASE/'panel.json').read_text()),key=lambda c:c['uid'])):
        if check and idx>=2:break
        if not check and idx%4!=rank:continue
        uid=c['uid'];case=c['case']
        assert digest(c['source'])==c['sha']
        st=replay(c,[],proc)
        sig=signature(st,proc)
        assert sig['prefix_sha']==pf[uid] and st.env.crops==1
        data=json.loads((WORK/f'eval16/SGStep16/{idx:03d}.json').read_text())
        ds=data['draws']
        assert data['uid']==uid and data['model']==model and len(ds)==8 and all(d['prefix']==pf[uid] for d in ds)
        ids=proc(images=st.images,text=[proc.apply_chat_template(st.msgs,add_generation_prompt=True,tokenize=False)],add_special_tokens=False,return_tensors='pt').input_ids[0].tolist()
        assert len(ids)==sig['context_tokens']
        meta=dict(uid=uid,i=0,family=c['sha'],bench=c['benchmark'],step=0,Y=np.mean([d['Y'] for d in ds]),N=np.mean([d['new_crops'] for d in ds]),S=np.mean([d['new_crops']==0 and d['end']=='answer' for d in ds]),prefix=pf[uid])
        if case['answer_kind']=='mcq':
            letters=list(case['choices'])
            assert case['answer'] in letters
            pre=enc(stem+' commit\nI will answer.\n</think>\n<answer')
            body=[enc('>'+l) for l in letters]
            assert all(len(z)==1 for z in body)
            inp=pre,[z[0] for z in body],letters.index(case['answer'])
        else:inp=suffix(tok,1,dict(group='G4',ground_truth=case['answer']))
        yield meta,st.images,ids,inp
drops=Counter()
if not check:
    net=Qwen3VLForConditionalGeneration.from_pretrained(model,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='flash_attention_2').eval().requires_grad_(False).cuda()
    print('frozen',not any(z.requires_grad for z in net.parameters()),flush=True)
@torch.inference_mode()
def run():
    meta_rows=[]; hs=[]; tic=time.monotonic();checked=set()
    for src in (fixed,training):
        for m,images,ids,(pre,body,j) in src():
            assert pre[:len(hdr)]==hdr and len(body)>0
            x=ids+pre+([] if j is not None else body)
            vis=proc.image_processor(images=images,return_tensors='pt')
            grid=vis.image_grid_thw.tolist()
            spans=validate_images(x,grid,proc)
            assert len(spans)==2
            root=len(ids)-1; pos=root+len(hdr)
            m.update(length=len(ids),vis=[b-a for a,b in spans],mc=int(j is not None))
            if check:
                print('cpu',m['uid'],m['step'],len(x),grid,flush=True)
                continue
            def call(a):
                inputs=torch.tensor([a],device='cuda')
                xyz=positions_for_sequence(proc,a,grid,3).unsqueeze(1).cuda()
                h=net.model(input_ids=inputs,position_ids=xyz,attention_mask=torch.ones_like(inputs),use_cache=False,**vis.to('cuda'),return_dict=True).last_hidden_state[0]
                return h
            h=call(x)
            v=h[[root,pos]].float()
            z=net.lm_head(h[pos:pos+1]).float().log_softmax(-1)[0,wi]
            if (m['step'],m['mc']) not in checked:
                h2=call(x[:pos+1])
                delta=(h2[[root,pos]].float()-v).abs()
                m['control']=[float(delta.max()),float(torch.nn.functional.cosine_similarity(v,h2[[root,pos]].float()).min()),float((net.lm_head(h2[pos:pos+1]).float().log_softmax(-1)[0,wi].softmax(0)-z.softmax(0)).abs().max())]
                checked.add((m['step'],m['mc']))
                del h2
            if j is not None:
                zz=net.lm_head(h[-1:]).float()[0,body]
                gold=zz.softmax(0)[j]
            else:
                zz=net.lm_head(h[-1-len(body):-1]).float().log_softmax(-1)
                gold=zz[torch.arange(len(body)),body].mean().exp()
            m.update(G=float(gold),lp=z.tolist(),mass=float(z.exp().sum()))
            assert torch.isfinite(v).all() and 0<=m['G']<=1
            hs.append(v.cpu().numpy());meta_rows.append(m)
            del h
            if len(hs)%50==0:print('progress',len(hs),round(time.monotonic()-tic,1),flush=True)
    print('end',len(hs),drops,round(time.monotonic()-tic,1),flush=True)
    if not check:
        np.savez(f'r{rank}.npz',h=np.stack(hs),meta=json.dumps(meta_rows,allow_nan=False),drops=json.dumps(drops),
                 seconds=time.monotonic()-tic,peak=torch.cuda.max_memory_allocated())
run()
