import sys,os,time,gzip,json,hashlib,importlib.util
from pathlib import Path
import torch,pyarrow.parquet as pq
from transformers import AutoModelForImageTextToText,AutoProcessor
import run_train_sgr as R
from view import latest
from caption_contracts import positions_for_sequence
from pixels import rebuild
P=R.P
D=Path(__file__).resolve().parent;E=D.parent
load=lambda f:json.loads(f.read_text())
def getk():
    spec=importlib.util.spec_from_file_location('frozen_k8',E/'longitudinal_audit_20261210/frozen.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    k=mod.K;kd=mod.KDIR;receipt=load(kd/'results/B_receipt.json')
    assert receipt["model"]==os.environ["B16"] and k.sha(kd/'panel.json')==receipt['panel_sha']
    rows={(r['uid'],r['rep']):r for r in map(json.loads,(kd/'results/B.jsonl').open()) if r['arm']=='K'}
    assert len(rows)==1216
    return k,{x['uid']:x for x in load(kd/'panel.json')},rows
@torch.inference_mode()
def main(rank):
    path=os.environ['SFT'];proc=AutoProcessor.from_pretrained(path,local_files_only=True)
    enc=lambda x:proc.tokenizer.encode(x,add_special_tokens=False)
    assert R.sha(P.POOL)==load(Path(os.environ['ARCHIVE'])/'TRAIN_CONTRACT.json')['pool_sha']
    pool={r['uid']:r for r in pq.read_table(P.POOL).to_pylist()}
    model=AutoModelForImageTextToText.from_pretrained(path,torch_dtype=torch.bfloat16,attn_implementation='flash_attention_2',local_files_only=True).to('cuda').eval()
    K=None
    for j,q in list(enumerate(load(D/'manifest.json')))[rank::4]:
        out=D/'vis'/('%03d.json'%j)
        if out.exists():
            assert load(out)['job']==q;continue
        begin=time.monotonic();u=q['uid'];train=q['panel']=='train'
        f=E/('gold_condition_20261212_v1' if train else 'longitudinal_audit_20261210')/'rows'/q['filename']
        assert R.sha(f)==q['sha'] and load(f)['uid']==u
        ref=load(f);gold=ref['gold'] if train else str(ref['answer']).strip();target='<answer>'+gold+'</answer>'
        tail=enc(target);offsets=proc.tokenizer(target,add_special_tokens=False,return_offsets_mapping=True)['offset_mapping']
        use=[p for p,(a,b) in enumerate(offsets) if a<8+len(gold) and b>8]
        assert len(tail)==len(offsets) and use
        ans=[]
        def score(h,mode='real',cap=''):
            h=latest(h)
            k=h['env'].crops
            prefix=enc(f'<think>\nStep {k+1} | commit\n'+(cap+'\n' if cap else '')+'I will answer.\n</think>\n')
            seq=h['ids']+prefix+tail
            assert len(seq)<=32768
            feat=proc.image_processor(images=h['images'],return_tensors='pt').to('cuda')
            assert feat.image_grid_thw.tolist()==h['grid']
            pos=positions_for_sequence(proc,seq,h['grid'],3).unsqueeze(1).cuda()
            logits_at=torch.arange(len(seq)-len(tail)-1,len(seq)-1,device='cuda')
            res={}
            controls=['real']
            if mode=='intervene':
                old,meta=rebuild(feat.pixel_values,h['grid'],[h['env'].boxes[0],h['env'].boxes[-1]])
                real=feat.pixel_values[-len(old):].clone()
                res['meta']=meta;controls+=['old','gray']
            for key in controls:
                if key!='real':
                    if key=='old' and meta['identical']:
                        res[key]=res['real'];continue
                    feat.pixel_values[-len(old):].copy_(old if key=='old' else torch.zeros_like(old))
                    assert torch.equal(feat['pixel_values'][-len(old):],old if key=='old' else torch.zeros_like(old))
                z=model(input_ids=torch.tensor([seq],device='cuda'),attention_mask=torch.ones(1,len(seq),dtype=torch.long,device='cuda'),position_ids=pos,**feat,use_cache=False,logits_to_keep=logits_at).logits[0].float()
                a=z.log_softmax(-1).gather(1,torch.tensor(tail,device='cuda')[:,None]).squeeze(1)
                t=dict(wrap=a.mean().item(),content=a[use].mean().item())
                if train and ref['options']:
                    col,=[p for p in range(len(tail)) if tail[p] in ref['ids']]
                    t['p']=float(z[col,ref['ids']].double().softmax(0)[ref['options'].index(gold)])
                res[key]=t
            return res if mode=='intervene' else res['real']
        if train:
            idx={(x['rep'],x['k']):x for x in ref['records']};row=pool[u]
            f=E/'soft_anchor_s2_independent_20261208/traces'/ref['file']
            assert R.sha(f)==ref['trace_sha'] and R.sha(row['images'][0])==ref['sha']
            group=json.load(gzip.open(f))
            initial=R.init(proc,row)
            for tr in group:
                i=tr['rep'];h=P.fork(initial)
                if not any(a==i for a,b in q['sel']):continue
                ts=[v for v,a in tr['segments'] if a]
                for n,t in enumerate(ts):
                    P.advance(h,proc,t,'length' if n==len(ts)-1 and tr['end']=='length' else 'stop')
                    k=h['env'].crops
                    if h['end'] or [i,k] not in q['sel']:continue
                    assert P.digest(h['ids'])==idx[i,k]['state']
                    z=score(h,'intervene')
                    for key,m in [('pre',idx[i,k-1]),('caption',idx[i,k-1]['insert'])]:
                        z[key]=dict(wrap=m['wrap'],content=sum(m['per_token'][pos] for pos in use)/len(use))
                    ans.append(dict(i=i,k=k,Y=tr['Y'],check=z['real']['wrap']-idx[i,k]['wrap'],**z))
                assert json.loads(json.dumps(P.snapshot(h)))==tr['snapshot']
        else:
            if K is None:K,cases,ledger=getk()
            case=cases[u];assert K.sha(case['source'])==case['sha']==ref['family']
            data=dict(case=dict(case['case'],images=[case['source']]),trajectory=case['trajectory'])
            base=K.R.replay(data,proc,1);assert K.ph(base,proc)==ref['prefix']
            def state(st):
                text,_,plen,grid=K.R.render_fast(st,proc)
                a=proc(images=st.images,text=[text],add_special_tokens=False,return_tensors='pt')
                assert a.image_grid_thw.tolist()==grid and a.input_ids.shape[1]==plen
                return dict(ids=a.input_ids[0].tolist(),grid=grid,env=st.env,images=st.images)
            bh=state(base);pre=score(bh)
            for i,k in q['sel']:
                r=ledger[u,i];st=K.clone(base);t=r['turns'][0];a=t['parsed'];recv=st.env.step(a)
                assert k==2 and r['prefix']==ref['prefix'] and list(st.env.boxes[-1])==t['box_abs']
                assert all(recv[key]==t['receipt'][key] for key in ['head','tail'])
                st.images.append(recv['image']);st.turns.append(t)
                st.msgs.extend([dict(role='assistant',content=a['text']),dict(role='user',content=[dict(type='text',text=recv['head']+'\n'),dict(type='image'),dict(type='text',text=recv['tail'])])])
                cap=score(bh,cap=a.get('caption') or '')
                z=score(state(st),'intervene')
                exp,=[x for x in ref['records'] if x['rep']==i and x['depth']==2]
                ans.append(dict(i=i,k=k,Y=r['Y'],check=z['real']['wrap']-pre['wrap']-exp['g'],pre=pre,caption=cap,**z))
        assert sorted([x['i'],x['k']] for x in ans)==q['sel']
        tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(dict(job=q,rank=rank,seconds=time.monotonic()-begin,rows=ans),allow_nan=False));tmp.replace(out)
        print(j,u,len(ans),round(time.monotonic()-begin,1),flush=True)
if __name__=='__main__':main(int(sys.argv[1]))
