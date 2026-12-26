import os,sys,json,hashlib,time
from pathlib import Path
D=Path(__file__).resolve().parent
P=D.parents[1]/'ideaspark_run/condition-continue-credit/behavior_testbed/three_state_passk_pilot_20261203'
sys.path.insert(0,str(P))
import run as a
from rollout import receipt_chunk,grid_list,validate_images
from PIL import Image
def second(c,b,source,p):
    # Same native request and neutral caption for the same target box.
    env=b.env
    w,h=env.full.size
    x,y,r,s=box=source['box']
    coords=[v/d for v,d in zip(box,(w,h,w,h))]
    text='<think>\nStep 2 | locate\nI inspect a region of [original_image].\n</think>\n<grounding>'+json.dumps(dict(bbox_2d=coords,source='original_image'))+'</grounding>'
    q=a.proto.parse_step(text)
    assert not a.proto.check_step(q,expected_step=2,crops_used=1,available=env.available,budget=5)
    rec=env.step(q)
    assert list(env.boxes[-1])==box and env.crops==2
    im=Path(source['file'])
    assert hashlib.sha256(im.read_bytes()).hexdigest()==source['sha256']
    with Image.open(im) as ii:env.images[-1]=ii.convert('RGB')
    rec['head'],rec['tail']=a.proto.receipt_text(prev=2,k=2,source='original_image',fov=coords,src_wh=(r-x,s-y),shown_wh=env.images[-1].size,available=env.available,crops_used=2,budget=5)
    assistant=p.tokenizer.encode(text+'<|im_end|>',add_special_tokens=False)
    from rollout import process_image
    img=process_image(env.images[-1],a.cap.MIN_PX,a.cap.MAX_PX)
    enc=p(images=[img],text=[receipt_chunk(p,rec,assistant[-1])],add_special_tokens=False,return_tensors='pt')
    b.ids=b.ids+assistant+enc['input_ids'][0].tolist()
    b.grid=b.grid+grid_list(enc['image_grid_thw'])
    b.images=b.images+[img]
    validate_images(b.ids,b.grid,p)
    return b
def main():
    cases=json.load(open(P/'panel.json'))
    assert len(cases)==len({c['family'] for c in cases})==12
    proc=a.ref.AutoProcessor.from_pretrained(a.MODELS['SFT'],local_files_only=True,trust_remote_code=True)
    old={r['uid']:r['prefix'] for r in map(json.loads,open(P/'SFT.jsonl')) if r['arm']=='C_direct'}
    pf=Path('checked.json')
    if sys.argv[1]=='run':
        checks=json.load(open(pf))
        eng=a.LLM(model=a.MODELS['SFT'],trust_remote_code=True,dtype='bfloat16',max_model_len=a.ref.CONTEXT,tensor_parallel_size=1,seed=1,gpu_memory_utilization=.72,max_num_batched_tokens=32768,max_num_seqs=24,limit_mm_per_prompt={'image':10},mm_processor_cache_gb=0,enable_prefix_caching=True,disable_log_stats=True,disable_custom_all_reduce=True)
    else:checks={}
    seen=set()
    if Path('direct.jsonl').exists():seen={r['uid'] for r in map(json.loads,open('direct.jsonl'))}
    for c in cases:
        u=c['uid']
        if u in seen:continue
        vs=c['states']
        assert vs['B'][1]['box']==vs['C'][1]['box']
        group={};log={}
        for name in ['M','C','MC','MB','CM']:
            b=a.restore(c,vs[name[0]],P,proc,a.ref,a.cap)
            if len(name)>1:b=second(c,b,vs[name[1]][1],proc)
            ids=a.direct_ids(b,proc)
            assert len(ids)+a.ref.TURN<=b.cap and b.env.crops==len(name),(u,name,b.cap,len(ids))
            pix=[a.cap.pixel_sha(x) for x in b.images]
            log[name]=dict(tokens=len(ids),pix=pix,sha=a.ref.objsha(dict(ids=ids,grid=b.grid,images=pix)))
            group[name]=b
        assert log['C']['sha']==old[u]
        assert log['MC']['pix']==log['M']['pix']+log['C']['pix'][1:]
        assert log['CM']['pix']==log['C']['pix']+log['M']['pix'][1:]
        if sys.argv[1]=='run':
            assert log==checks[u]
            results=[]
            for keys in [('M','C'),('MC','MB','CM')]:
                results+=a.direct(eng,proc,c,{k:group[k] for k in keys})
            assert len(results)==40 and all(x['prefix']==log[x['arm']]['sha'] for x in results)
            with open('direct.jsonl','a') as f:f.writelines(json.dumps(x,ensure_ascii=False)+'\n' for x in results)
        else:checks[u]=log
        print(u,max(t['tokens'] for t in log.values()),flush=True)
    if sys.argv[1]!='run':pf.write_text(json.dumps(checks))
if __name__=='__main__':main()
