from pathlib import Path
from view import ids_view
import json,os,sys,hashlib,copy,random,re,time
from concurrent.futures import ThreadPoolExecutor
import caption_env
from caption_env import proto,CropEnv
from present import present
from tokenizers import Tokenizer
def sha(b):return hashlib.sha256(b).hexdigest()
def seed(i,j,k):return 1000000*int(i)+1000*j+k*10+20261224
def save(f,d):
 t=f.with_suffix('.tmp');t.write_text(json.dumps(d,ensure_ascii=False));t.replace(f)
def env(a):
 e=CropEnv(a['path'])
 for b in a['boxes']:
    e.boxes.append(b);e.available.append('observation_'+str(len(e.images)));e.images.append(present(e.full.crop(b)));e.crops+=1
 assert len(e.images)==len(a['views'])==a['k']+1
 assert all(list(im.size)==s and sha(im.tobytes())==h for im,(s,h) in zip(e.images,a['views']))
 return e
def req(ids,images):
 ids,images,_=ids_view(ids,images)
 assert len(images)==ids.count(151655)==2
 return dict(prompt_token_ids=ids,multi_modal_data={'image':images})
def propose(a,e):
 out=[('r',req(a['ids'],e.images),4)]
 for j,b in enumerate(a['controls']):
    im=present(e.full.crop(b));assert im.size==e.images[-1].size
    out.append(('c'+str(j),req(a['ids'],e.images[:-1]+[im]),1))
 return out
def txt(z):return tok.decode(z['ids'],skip_special_tokens=False).removesuffix('<|im_end|>').removesuffix('<|endoftext|>').strip()
def parse(st,n,avail,answer=False):
 try:
    p=proto.parse_step(st);err=proto.check_step(p,n+1,n,avail,n if answer else 5)
 except (KeyError,ValueError,TypeError):p={};err=['parse']
 return p,err
def ask(ids,ims):
 n=len(ims)
 suf='Remaining crop calls: '+str(6-n)+'.<|im_end|>\n<|im_start|>assistant\n'
 if n==6:suf='Remaining crop calls: 0.'+proto.FINAL_SUFFIX+'<|im_end|>\n<|im_start|>assistant\n'
 tail=enc(suf)
 assert ids[-len(tail):]==tail,(tok.decode(ids[-len(tail)-4:],skip_special_tokens=False),suf)
 ids=ids[:-len(tail)]+enc('Remaining crop calls: 0.'+proto.FINAL_SUFFIX+'<|im_end|>\n<|im_start|>assistant\n'+pref(n))
 return req(ids,ims)
def pref(n):return f'<think>\nStep {n} | commit\n'
def reader(a,e,z):
 jobs={'stop':ask(a['ids'],e.images)}
 meta=[]
 k=a['k']
 for v in z:
    p,err=parse(txt(v),k,e.available)
    if v['finish']!='stop':err.append(v['finish'])
    name='stop';kind='invalid' if err else 'stop'
    if not err and p.get('kind')=='grounding':
        ec=copy.copy(e)
        for q in ['images','available','boxes']:setattr(ec,q,list(getattr(e,q)))
        r=ec.step(p)
        if r is None:kind='invalid';err.append('execution')
        else:
            kind='crop';src=p['source']
            clean=f'<think>\nStep {k+1} | locate\nI inspect the selected region ['+src+'].\n</think>\n<grounding>'+json.dumps(dict(bbox_2d=p['bbox'],source=src))+'</grounding>'
            assert not parse(clean,k,e.available)[1]
            rec='<|im_end|>\n<|im_start|>user\n'+r['head']+'\n<|vision_start|><|image_pad|><|vision_end|>'+r['tail']+'<|im_end|>\n<|im_start|>assistant\n'
            ids=a['ids']+enc(clean+rec)
            name=sha((clean+rec).encode())
            if name not in jobs:jobs[name]=ask(ids,ec.images)
    meta.append(dict(kind=kind,err=err,key=name))
 return [(key,v,4) for key,v in jobs.items()],meta
def prep(batch):
 out=[]
 for i,a in batch:
    e=env(a)
    if mode=='prop':jobs=propose(a,e);meta=[]
    else:
        q=json.load(open('prop/'+a['id']+'.json'));assert q['id']==a['id']
        jobs,meta=reader(a,e,q['res'])
    out.append((i,a,jobs,meta))
 return out
def main():
 global tok,mode,enc
 part=int(sys.argv[2]);mode=sys.argv[1];path=os.environ['B16' if mode=='prop' else 'SFT']
 tok=Tokenizer.from_file(path+'/tokenizer.json')
 enc=lambda s:tok.encode(s,add_special_tokens=False).ids
 items=list(enumerate(json.load(open('local_inputs.json'))))[part::1]
 root=Path(mode);root.mkdir(exist_ok=True)
 todo=[(i,a) for i,a in items if not (root/(a['id']+'.json')).exists()]
 if not todo:return None
 if mode=='cpu':
    for i,a in todo:
        e=env(a)
        def stub(src):
            return dict(ids=enc(f'<think>\nStep {a["k"]+1} | locate\nI inspect the selected region ['+src+'].\n</think>\n<grounding>'+json.dumps(dict(bbox_2d=[0.1,0.1,0.9,0.9],source=src))+'</grounding>'),finish='stop')
        y,meta=reader(a,e,[stub('original_image'),stub('observation_1')])
        assert len(y)>=2,meta
        propose(a,e)
    print('cpu_ok',part,len(todo));return
 from vllm import LLM,SamplingParams
 eng=LLM(model=path,dtype='bfloat16',max_model_len=32768,max_num_seqs=128,max_num_batched_tokens=16384,gpu_memory_utilization=.82,limit_mm_per_prompt={'image':2,'video':0},enable_prefix_caching=True,disable_log_stats=True,seed=20261224,mm_processor_cache_gb=4,enforce_eager=False,generation_config='vllm')
 batches=[todo[i:i+4] for i in range(0,len(todo),4)]
 start=time.monotonic()
 with ThreadPoolExecutor(1) as pool:
    fut=pool.submit(prep,batches[0])
    for bi,b in enumerate(batches):
        data=fut.result()
        if bi+1<len(batches):fut=pool.submit(prep,batches[bi+1])
        reqs=[];params=[];indices=[]
        for i,a,jobs,meta in data:
            for j,(key,r,n) in enumerate(jobs):
                s=seed(i,int(mode=='read'),j)
                params.append(SamplingParams(seed=s,n=n,temperature=.7,top_p=1.,max_tokens=640,top_k=-1,detokenize=False))
                reqs.append(r);indices.append((i,key,s,n))
        outs=eng.generate(reqs,params,use_tqdm=False)
        assert len(outs)==len(reqs)
        for i,a,jobs,meta in data:
            rows=[]
            for (ii,key,s,n),o in zip(indices,outs):
                if ii!=i:continue
                if mode=='prop':
                    expected=ids_view(a['ids'],list(range(1+a['k'])))[0]
                    using=list(o.prompt_token_ids)
                    assert using.count(151652)==2
                    if a['k']==1:assert sha(json.dumps(using,separators=(',',':')).encode())==a['state']
                assert len(o.outputs)==n
                for v in sorted(o.outputs,key=lambda v:v.index):
                    rows.append(dict(key=key,seed=s+v.index,ids=list(v.token_ids),finish=v.finish_reason))
            assert len(rows)==(8 if mode=='prop' else len(jobs)*4)
            if mode=='prop':
                bad=sum(bool(parse(txt(v),a['k'],['original_image']+['observation_'+str(m+1) for m in range(a['k'])])[1]) for v in rows)
                print('verify_header',i,a['k'],bad,txt(rows[0])[:34].replace('\n','/'),flush=True)
                if bi<3 and bad>3:raise RuntimeError('invalid batch. '+str(i))
            if mode=='prop':
                _,derived=reader(a,env(a),rows)
                Path('metadata').mkdir(exist_ok=True)
                save(Path('metadata')/(a['id']+'.json'),dict(meta=derived))
            save(root/(a['id']+'.json'),dict(id=a['id'],meta=meta,res=rows))
        print(mode,part,bi+1,len(batches),round(time.monotonic()-start,1),flush=True)
 return eng
if __name__=='__main__':main()
