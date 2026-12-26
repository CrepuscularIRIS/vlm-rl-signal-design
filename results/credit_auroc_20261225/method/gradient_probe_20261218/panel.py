import os,json,hashlib,random,collections
from pathlib import Path
from transformers import AutoProcessor
import pyarrow.parquet as pq
from reward_caption import compute_score
import caption_env as env
import fw_layout,g0
from itertools import accumulate
import re
proc=AutoProcessor.from_pretrained(os.environ['model'],local_files_only=True)
tok=proc.tokenizer
pool={x['uid']:x for x in pq.read_table('SCRATCH_ROOT/datasets/rl_pool_v2_c5_20261112/train.parquet').to_pylist()}
words=['locate','re_examine','fallback','commit','abstain']
def enc(t):return tok.encode(t,add_special_tokens=False)
wi=[enc(' '+w)[0] for w in words]
assert wi==[24523,312,32772,5266,62844]
def read(x):
    a=pool[x['qid']]
    ids=[v for s in x['segments'] if s['policy'] for v in s['token_ids']]
    resp=tok.decode(ids,skip_special_tokens=True).strip() if x['terminal']=='answer' else ''
    y=int(compute_score([dict(response=resp,ground_truth=a['reward_model'])])[0])
    return (len(ids),len(x['delivered_boxes_abs'])-1,x['terminal'],y)
def fields(x):
    seg=x['segments'];T=len(x['delivered_boxes_abs'])-1
    assert len(seg)==2*T+1
    fs=[];offset=0
    for j,s in enumerate(seg):
        ids=s['token_ids'];t=j//2+1
        assert s['policy']==(j%2==0)
        if s['policy']:
            parsed=env.proto.parse_step(tok.decode(ids,skip_special_tokens=True).strip())
            pieces=tok.convert_ids_to_tokens(ids)
            chunks=[u.encode() if u.startswith('<') and u.endswith('>') else bytes(g0.BYTE[c] for c in u) for u in pieces]
            raw=b''.join(chunks);edges=[0,*accumulate(map(len,chunks))]
            m=re.match(rb'\s*<think>\s*Step (\d+) \| (locate|re_examine|fallback|commit|abstain)\s*\n',raw)
            if not m or int(m[1])!=t:raise ValueError('head')
            w=m[2].decode();lo,hi=m.span(2)
            act=[offset+i for i,(l,h) in enumerate(zip(edges,edges[1:])) if l<hi and h>lo]
            assert ids[act[0]-offset]==wi[words.index(w)]
            f=dict(t=t,word=w,act=act)
            if t<=T:
                span=g0.grounding_span(pieces,parsed,offset)
                win=fw_layout.window(tok,ids,offset,t,parsed,span)
                f.update(caption=win['caption'],box=win['box'])
            else:
                hit=list(re.finditer(rb'<answer>(.*?)</answer>',raw,re.S))
                if len(hit)!=1:raise ValueError('answer')
                lo,hi=hit[0].span(1)
                f['answer']=[offset+i for i,(l,h) in enumerate(zip(edges,edges[1:])) if l<hi and h>lo and raw[max(l,lo):min(h,hi)].strip()]
                if not f['answer']:raise ValueError('empty_answer')
                f['boundary']=any(l<hi and h>lo and (l<lo or h>hi) for l,h in zip(edges,edges[1:]))
            fs.append(f)
        offset+=len(ids)
    return fs
def build():
    ledger=collections.defaultdict(list)
    for line in open(os.environ['ledger']):
        r=json.loads(line)
        if 9<=r['step']<=16:ledger[r['step'],r['qid']].append(r)
    stats=collections.Counter();rng=random.Random(20261218)
    for rank in range(4):
        lines=(Path(os.environ['q'])/f'resume51/train_trace/rank{rank}.jsonl').read_text().splitlines()
        assert len(lines)==4224
        with open(f'panel{rank}.jsonl','w') as out:
            for step in range(9,18):
                for gi in sorted(rng.sample(range(64 if step<17 else 16),2 if step<17 else 4)):
                    j=512*(step-9)+gi*8
                    group=[json.loads(s) for s in lines[j:j+8]];uid=group[0]['qid']
                    assert all(x['qid']==uid and x['sample_index']==i for i,x in enumerate(group))
                    keys=[read(x) for x in group];rows=ledger[step,uid]
                    lk=[(r['policy_tokens'],r['C'],r['terminal'],r['Y']) for r in rows]
                    stats['groups']+=1
                    if step<17 and sorted(lk)!=sorted(keys):
                        print('mismatch',step,uid,keys,lk);stats['bad_group']+=8;continue
                    stats['reordered']+=int(step<17 and lk!=keys)
                    family=hashlib.sha256(Path(pool[uid]['images'][0]).read_bytes()).hexdigest()
                    for i,(x,k) in enumerate(zip(group,keys)):
                        if k[2]!='answer':stats[k[2]]+=1;continue
                        cand=[r for r,v in zip(rows,lk) if v==k]
                        base=None;d=None
                        if cand:
                            if any(r['excluded'] for r in cand):stats['excluded']+=1;continue
                            vals={(r['fw']['base'],tuple(r['fw']['actual_delta'])) if 'fw' in r else (r['advantage'],(0.,)*r['C']) for r in cand}
                            if len(vals)==1:
                                base,d=vals.pop();assert len(d)==k[1]
                                if len(cand)>1:stats['equivalent']+=1
                            else:stats['ambiguous']+=1
                        try:fs=fields(x)
                        except ValueError as err:stats[str(err)]+=1;continue
                        stats['boundary']+=int(fs[-1]['boundary'])
                        m=dict(step=step,rank=rank,uid=uid,i=i,family=family,Y=k[3],T=k[1],ntok=k[0],base=base,delta=d,kind=pool[uid]['reward_model']['group'],fs=fs)
                        stats['kept']+=1
                        print(json.dumps([m,x],separators=(',',':')),file=out)
    print(stats)
if __name__=='__main__':build()
