import os,sys,hashlib,random,json,gzip
from pathlib import Path
def sha(b):return hashlib.sha256(b).hexdigest()
def controls(size,box,i):
 W,H=size;x,y,r,b=box;w,h=r-x,b-y;m=W-w+1;n=m*(H-h+1)
 gen=random.Random('20261224/'+i)
 assert n>1
 for j in range(4):
    k=gen.randrange(n-1);k+=k>=y*m+x;u=k%m;v=k//m
    yield [u,v,u+w,v+h]
def run():
 import run_train_sgr as R
 from caption_contracts import raw_image_prompt
 import pyarrow.parquet as pq
 from transformers import AutoProcessor
 P=R.P
 a=json.load(open('cf_panel.json'))
 bank={r['uid']:r for r in pq.read_table(P.POOL).to_pylist() if r['uid'] in {v['uid'] for v in a}}
 proc=AutoProcessor.from_pretrained(os.environ['SFT'],local_files_only=True)
 for uid in sorted(bank):
    r=bank[uid];items=[v for v in a if v['uid']==uid]
    v=items[0];f=Path(os.environ['TRACE'])/v['file']
    assert R.sha(f)==v['trace'] and R.sha(r['images'][0])==v['fam']
    traj=json.load(gzip.open(f))
    h=R.init(proc,r)
    for v in items:
        t=traj[v['rep']];k=v['k'];env=P.fork(h)['env']
        assert t['rep']==v['rep'] and t['boxes'][k]==v['box']
        raw=h['ids'][:]
        for j in range(k):
            seq,rec=t['segments'][2*j:2*j+2]
            assert seq[1] and not rec[1]
            act=P.train.proto.parse_step(proc.tokenizer.decode(seq[0],skip_special_tokens=True).strip())
            assert env.step(act) and list(env.boxes[-1])==t['boxes'][j+1]
            raw+=seq[0]+rec[0]
        assert P.digest(raw)==v['state']
        imgs=env.images
        for im,(size,dig) in zip(imgs,t['snapshot']['views']):
            assert list(im.size)==size and sha(im.tobytes())==dig
        ids=raw_image_prompt(raw,t['snapshot']['grid'][:k+1],proc)
        ctr=list(controls(env.full.size,v['box'],v['id']))
        v.update(ids=ids,path=r['images'][0],boxes=t['boxes'][1:k+1],controls=ctr,views=t['snapshot']['views'][:k+1])
    print(uid,len(items),flush=True)
 assert len(a)==287 and all('ids' in v for v in a)
 Path('cf_inputs.json').write_text(json.dumps(a))
 print('OK',len(a),sha(Path('cf_inputs.json').read_bytes()))
if __name__=='__main__':run()
