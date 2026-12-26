import gzip,json,os,sys,time
from pathlib import Path
import torch,pyarrow.parquet as pq
from transformers import AutoModelForImageTextToText,AutoProcessor
import run_train_sgr as R
from view import latest
from caption_contracts import positions_for_sequence
D=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text())
bank=D.parent/'soft_anchor_s2_independent_20261208'
P=R.P
@torch.inference_mode()
def main(rank):
    path=os.environ['SFT'];proc=AutoProcessor.from_pretrained(path,local_files_only=True)
    model=AutoModelForImageTextToText.from_pretrained(path,torch_dtype=torch.bfloat16,attn_implementation='flash_attention_2',local_files_only=True).to('cuda').eval()
    assert R.sha(P.POOL)==read(Path(os.environ['ARCHIVE'])/'TRAIN_CONTRACT.json')['pool_sha']
    pool={r['uid']:r for r in pq.read_table(P.POOL).to_pylist()}
    enc=lambda x:proc.tokenizer.encode(x,add_special_tokens=False)
    heads=[enc(' '+w)[0] for w in ['locate','re_examine','fallback','commit','abstain']]
    assert len(set(heads))==5
    for q in read(D/'panel.json')[rank::4]:
        begin=time.monotonic(); out=D/'rows'/q['file'].replace('.gz','')
        if out.exists():
            assert read(out)['trace_sha']==q['trace_sha'];continue
        f=bank/'traces'/q['file'];row=pool[q['uid']]
        assert R.sha(f)==q['trace_sha'] and R.sha(row['images'][0])==q['sha']
        group=json.load(gzip.open(f))
        target=str(row['reward_model']['ground_truth']).strip()
        assert target==q['gold']
        tail=enc('<answer>'+target+'</answer>')
        labels=q['options']
        if labels:
            tails=[enc('<answer>'+x+'</answer>') for x in labels]
            at,=[i for i,v in enumerate(zip(*tails)) if len(set(v))>1]
            ids=[t[at] for t in tails]
            assert len(set(ids))==len(labels) and all(len(t)==len(tail) for t in tails)
        else:ids=[]
        cache={};records=[]
        def score(h,cap=''):
            h=latest(h)
            key=(P.digest(h['ids']),cap)
            if key in cache:return cache[key]
            k=h['env'].crops
            header=f'<think>\nStep {k+1} |'
            prefix=enc(header+' commit\n'+(cap+'\n' if cap else '')+'I will answer.\n</think>\n')
            assert prefix[:len(enc(header))+1]==enc(header)+[heads[3]]
            seq=h['ids']+prefix+tail
            assert len(seq)<=h['cap']
            features=proc.image_processor(images=h['images'],return_tensors='pt').to('cuda')
            assert features.image_grid_thw.tolist()==h['grid']
            pos=positions_for_sequence(proc,seq,h['grid'],3).unsqueeze(1).cuda()
            idx=[len(h['ids'])+len(enc(header))-1]+list(range(len(seq)-len(tail)-1,len(seq)-1))
            logits=model(input_ids=torch.tensor([seq],device='cuda'),attention_mask=torch.ones(1,len(seq),dtype=torch.long,device='cuda'),position_ids=pos,**features,use_cache=False,logits_to_keep=torch.tensor(idx,device='cuda')).logits[0].float()
            lp=logits.log_softmax(-1)
            g=lp[1:].gather(1,torch.tensor(tail,device='cuda')[:,None]).squeeze(1)
            ans=dict(nimg=len(h["images"]),nt=len(h["ids"]),state=key[0],wrap=g.mean().item(),per_token=g.tolist(),opt=logits[at+1,ids].tolist() if labels else [],heads=lp[0,heads].tolist())
            cache[key]=ans;return ans
        initial=R.init(proc,row)
        for tr in group:
            i=tr['rep'];h=P.fork(initial)
            ts=[v for v,a in tr['segments'] if a]
            for j,t in enumerate(ts):
                k=h['env'].crops
                fields=P.train.proto.parse_step(proc.tokenizer.decode(t,skip_special_tokens=True).strip())
                cap=fields.get('caption') or ''
                z=dict(rep=i,k=k,Y=tr['Y'],turn=j,act=fields.get('behavior'),**score(h))
                if i in q['chosen'] and k<len(q['valid'][str(i)]) and q['valid'][str(i)][k] and cap:
                    z['insert']=score(h,cap)
                P.advance(h,proc,t,'length' if j==len(ts)-1 and tr['end']=='length' else 'stop')
                z['delivered']=h['env'].crops>k
                records.append(z)
            assert P.digest(h['ids'])==tr['snapshot']['ids_hash']
            assert json.loads(json.dumps(P.snapshot(h)))==tr['snapshot']
            assert P.reward(h,row,proc)==tr['Y']
        doc=dict(**q,records=records,model=path,rank=rank,heads=heads,ids=ids,tail=tail,calls=len(cache),seconds=time.monotonic()-begin)
        tmp=out.with_suffix('.tmp')
        tmp.write_text(json.dumps(doc,allow_nan=False));tmp.replace(out)
        print(q['uid'],len(records),len(cache),round(doc['seconds'],2),flush=True)
if __name__=='__main__':main(int(sys.argv[1]))
