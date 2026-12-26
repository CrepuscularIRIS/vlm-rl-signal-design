import os,sys,json,time,fcntl,subprocess,multiprocessing as mp,copy
from pathlib import Path
from bridge.heads import make,templates,commit
E=Path('PROJECT_ROOT/evidence')
b=E/'sc_ab_20261204T164351Z/eval16'
w=E/'eh_fixed_16_20261215_v1'
sys.path.insert(0,str(w/'eval16/lib'))
read=lambda p:json.loads(Path(p).read_text())
def worker(rank,check):
    os.environ['CUDA_VISIBLE_DEVICES']='' if check else str(rank)
    from freeze_panel import K, signature, replay, WORK
    import torch
    from transformers import Qwen3VLForConditionalGeneration
    tick=time.time()
    path=E.parent/'outputs/sft_fv2beh4kch_q3vl4b'
    import history
    panel={c['uid']:c for c in read(b/'panel.json')}
    lines=lambda f: {(r['uid'],r['rep']):r for r in map(json.loads,open(f)) if r['arm']=='K'}
    old=lines(b/'results/B.jsonl')
    new=lines('results/B.jsonl')
    assert len(new)==len(old)==1216 and new.keys()==old.keys()
    proc=K.AutoProcessor.from_pretrained(path,local_files_only=True,trust_remote_code=True)
    print(path,K.sha(path/'tokenizer.json'),flush=True)
    if not check:
        model=Qwen3VLForConditionalGeneration.from_pretrained(path,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').eval().to('cuda')
        model.requires_grad_(False)
        assert model.config.image_token_id==151655
    count=0
    if not check:
        from bridge.patch import patch_to_linear
        patch_to_linear(model)
    @torch.inference_mode()
    def score(st,k,heads):
        nonlocal count
        text,req,n,grid=K.R.render_fast(st,proc)
        x=proc(images=st.images,text=[text],add_special_tokens=False,return_tensors='pt')
        assert x.image_grid_thw.tolist()==grid and x.input_ids.shape[1]==n
        assert K.R.raw_image_prompt(x.input_ids[0].tolist(),grid,proc)==req['prompt_token_ids']
        items=list(make(proc.tokenizer,k,c['case'],heads))
        assert n+max(len(a['ids']) for a in items)<32768
        count+=len(items)
        if check:return {}
        x=x.to('cuda')
        def run(items):
            out={}
            m=len(items)
            size=max(len(a['ids']) for a in items)
            # Right padding after all queried positions, causal, no KV reuse.
            ids=torch.cat([x.input_ids.expand(m,-1),torch.tensor([a['ids']+[0]*(size-len(a['ids'])) for a in items],device='cuda')],1)
            z=model(input_ids=ids,attention_mask=torch.ones_like(ids),pixel_values=x.pixel_values.repeat(m,1),image_grid_thw=x.image_grid_thw.repeat(m,1),use_cache=False,logits_to_keep=size+1).logits.float()
            for a,l in zip(items,z):
                d=out.setdefault(a['name'],{})
                def val(j,num):
                    ids=torch.tensor(a['ids'][j:j+num],device='cuda')
                    return (-torch.nn.functional.cross_entropy(l[j:j+num],ids)).exp().item()
                if 'wrapped' in a:d['wrap']=val(a['wrapped'],len(a['ids'])-a['wrapped'])
                if 'mc' in a:
                    v=l[a['mc']][a['options']]
                    d['body']=v.softmax(0)[a['target']].item()
                    d['top']=int(v.argmax().item()==a['target'])
                if 'short' in a:
                    d['body']=val(a['short'],a['length'])
                    d['seg']=a['segmented']
                if 'action' in a:
                    r=l[a['action']].clone()
                    r[151655]-=100
                    probs=(r/.7).softmax(0)[a['words']]
                    d.update(action=probs.tolist(),A0=probs[3].item(),A5=(probs[3]/probs.sum()).item(),A1=r.softmax(0)[5266].item())
            return out
        result={}
        bsz=max(1,min(8,24000//n))
        for j in range(0,len(items),bsz):
            for name,d in run(items[j:j+bsz]).items():result.setdefault(name,{}).update(d)
        assert all('body' in d and 'wrap' in d for d in result.values())
        if k==1 and idx in (0,1,2,3,32,64,96,128):
            singleton=run([a for a in items if a['name']=='G0'])['G0']
            print('parity',idx,{name:result['G0'][name]-singleton[name] for name in ['A0','wrap','body']},flush=True)
        return result
    def neutral(st,k):
        h=copy.copy(st)
        h.msgs=copy.deepcopy(st.msgs)
        ix=0
        for msg in h.msgs:
            if msg['role']!='assistant':continue
            ix+=1
            a=K.R.proto.parse_step(msg['content'])
            assert a['kind']=='grounding'
            src=a['source']
            payload=json.dumps(dict(bbox_2d=a['bbox'],source=src),separators=(',',':'))
            msg['content']=f'<think>\nStep {ix} | locate\nI will inspect this region for the requested detail [{src}].\n</think>\n<grounding>'+payload+'</grounding>'
        assert ix==k
        return h
    for idx,u in enumerate(sorted(panel)):
        if check and idx not in (0,32,64,96,128):continue
        if not check and idx%4!=rank:continue
        file=Path(f'kread/{idx:03}.json')
        if not check and file.exists():continue
        c=panel[u];assert K.sha(c['source'])==c['sha']
        base=replay(c,[],proc)
        assert signature(base,proc)['prefix_sha']==new[u,0]['prefix']
        data=[];cache={}
        for stage,archive in [('fresh',new),('fixed',old)]:
            for i in range(8):
                r=archive[u,i]
                n=r['new_crops']+1
                assert n==len(r['turns']) and r['prefix']==new[u,0]['prefix']
                if n<2:continue
                st=K.clone(base)
                for k in range(2,n+1):
                        turn=r['turns'][k-2]
                        parsed=turn['parsed']
                        rec=st.env.step(parsed)
                        assert rec and list(st.env.boxes[-1])==turn['box_abs']==r['boxes'][k-1]
                        assert rec['head']==turn['receipt']['head'] and rec['tail']==turn['receipt']['tail']
                        st.msgs.extend([dict(role='assistant',content=parsed['text']),dict(role='user',content=[dict(type='text',text=rec['head']+'\n'),dict(type='image'),dict(type='text',text=rec['tail'])])])
                        st.images.append(rec['image'])
                        st.turns.append(turn)
                        h,keep=history.project(st,'latest')
                        assert list(keep)==[0,k]
                        rec=dict(uid=u,i=i,k=k,stage=stage,y=r['Y'],bbox=turn['box_abs'],fam=c['sha'],bench=c['benchmark'],mc=int(bool(c['case']['choices'])),prefix=r['prefix'])
                        for name,state in [('raw',h),('neutral',neutral(h,k))]:
                            text,_,_,_=K.R.render_fast(state,proc)
                            key=(text,tuple(rec['bbox']))
                            if key not in cache:cache[key]=score(state,k,{'G0':templates(k)['G0']})
                            rec[name]=cache[key].get('G0',{})
                        data.append(rec)
        if not check:
            file.with_suffix('.tmp').write_text(json.dumps(data,allow_nan=False))
            file.with_suffix('.tmp').replace(file)
        print(rank,idx,len(data),count,round(time.time()-tick,1),flush=True)
if __name__=='__main__':worker(int(sys.argv[1]),sys.argv[1]=='-1')
