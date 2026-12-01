"""Run at most one alternative natural suffix per eligible mixed G8 group on the same vLLM snapshot."""
from __future__ import annotations
import copy,hashlib,json,os,time
from collections import Counter
from pathlib import Path
from pbrs_qs import turn_spans,quiet_probe_reward
from reward_caption import compute_score
from caption_contracts import raw_image_prompt,validate_images,grid_list,vllm_preflight,positions_for_sequence
from paired_credit import iou
def sha(x):return hashlib.sha256(json.dumps(x,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()

def pixel_sha(im):
    return hashlib.sha256(im.tobytes()).hexdigest()
def seed(key,t):
    return int(hashlib.sha256(f'paired-continue-v1:{key}:{t}'.encode()).hexdigest()[:8],16)%(2**31)
def prepare_jobs(proc,proto,states,source_mm,n,mask_truncated,mask_overturn,rank,call):
    from easyr1_caption import exclude_trajectory
    records=[];inputs=[];tok=proc.tokenizer
    for i,s in enumerate(states):
        sp=turn_spans(s['segments']);skip=exclude_trajectory(s['terminal'],s.get('last_round_grounding',False),mask_truncated,mask_overturn)
        valid=not skip and any(b>a for a,b,t in sp);label=source_mm[i]['env']['shadow_target']
        text=tok.decode([t for ids,flag in s['segments'] if flag for t in ids],skip_special_tokens=True) if valid and s['terminal']=='answer' else ''
        inputs.append(dict(response=text,ground_truth=label))
        records.append(dict(Y=0,valid=valid,spans=sp,pair=None,source=source_mm[i]['env']['qid'].split(':')[1]))
    with quiet_probe_reward():Y=compute_score(inputs)
    for r,y in zip(records,Y,strict=True):r['Y']=int(y)
    jobs=[];funnel=Counter()
    for off in range(0,len(states),n):
        members=[i for i in range(off,off+n) if records[i]['valid']]
        if len({Y[i] for i in members})<2:funnel['pure_or_empty']+=1;continue
        funnel['mixed_groups']+=1
        for i in members:
            s=states[i];r=records[i];sp=r['spans']
            if len(sp)<2 or len(s['images'])<2:continue
            a,b,t=sp[1];assert t==1
            text=tok.decode(s['ids'][s['initial_length']+a:s['initial_length']+b],skip_special_tokens=True).strip()
            try:parsed=proto.parse_step(text)
            except (ValueError,KeyError,TypeError):continue
            if parsed.get('behavior') not in ('re_examine','fallback'):continue
            if proto.check_step(parsed,expected_step=2,crops_used=1,available=s['env'].available[:2],budget=5):continue
            funnel['candidate']+=1
            key=f'{rank}:{call}:{i}';nat_delivered=len(s['images'])>=3 and parsed.get('kind')=='grounding'
            p=dict(key=key,qid=source_mm[i]['env']['qid'],natural_behavior=parsed['behavior'],alternative_behavior='fallback' if parsed['behavior']=='re_examine' else 're_examine',nat_second_delivered=nat_delivered,alt_second_delivered=False,nat_terminal_valid=s['terminal']=='answer',alt_terminal_valid=False,Y_nat=int(Y[i]),Y_alt=None,nat_box=list(s['env'].boxes[2]) if nat_delivered else None,alt_box=None,iou=None,nat_second_text=text,nat_terminal=s['terminal'])
            r['pair']=p
            # The selected slot is fixed before checking future terminal validity; no replacement.
            if not nat_delivered or not p['nat_terminal_valid']:p['skip']='natural_not_eligible';break
            h=copy.copy(s['env']);h.boxes=list(h.boxes[:2]);h.images=list(h.images[:2]);h.available=list(h.available[:2]);h.crops=1
            ids=list(s['ids'][:s['initial_length']+a]);imgs=list(s['images'][:2]);grid=copy.deepcopy(s['grid'][:2]);validate_images(ids,grid,proc)
            p.update(prefix_sha256=sha(ids),position_sha256=sha(positions_for_sequence(proc,ids,grid,axes=4).tolist()),grid=grid,view_hashes=[pixel_sha(im) for im in imgs],available=list(h.available),remaining=h.remaining,nat_box_source=parsed.get('source'),first_box=list(h.boxes[1]))
            assert h.remaining==4
            first=list(s['ids'][s['initial_length']+sp[0][0]:s['initial_length']+sp[0][1]])
            jobs.append(dict(i=i,key=key,p=p,env=h,ids=ids,images=imgs,grid=grid,cap=s['cap'],assistant=first,terminal=None,turns=[],proc_tokens=0))
            break
    return records,jobs,funnel,inputs

def post_rollout(engine,proc,proto,states,source_mm,n,mask_truncated,mask_overturn,rank,call,mm_processor,base_sampling,min_px,max_px):
    from easyr1_caption import receipt_chunk
    from verl.utils.dataset import process_image
    started=time.perf_counter();records,jobs,funnel,inputs=prepare_jobs(proc,proto,states,source_mm,n,mask_truncated,mask_overturn,rank,call)
    tok=proc.tokenizer;calls=0;output_tokens=0;processed_tokens=0
    for t in range(2,7):
        req=[];params=[];active=[];heads=[]
        for j in jobs:
            if j['terminal'] is not None:continue
            head=tok.encode(f"<think>\nStep {t} | {j['p']['alternative_behavior']}\n",add_special_tokens=False) if t==2 else []
            if head:assert tok.decode(head,skip_special_tokens=False,clean_up_tokenization_spaces=False)==f"<think>\nStep {t} | {j['p']['alternative_behavior']}\n"
            cap=min(640,j['cap']-len(j['ids']))-len(head)
            if cap<1:j['terminal']='context_limit';continue
            validate_images(j['ids'],j['grid'],proc);req.append(dict(prompt_token_ids=raw_image_prompt(j['ids'],j['grid'],proc)+head,multi_modal_data={'image':j['images']}))
            sp=copy.deepcopy(base_sampling);sp.n=1;sp.seed=seed(j['key'],t);sp.max_tokens=cap;params.append(sp);active.append(j);heads.append(head)
        if not req:break
        out=engine.generate(req,params,use_tqdm=False);calls+=1
        for j,o,head,sp in zip(active,out,heads,params,strict=True):
            assert list(o.prompt_token_ids)==j['ids']+head and len(o.outputs)==1
            if t==2:
                assert sha(list(o.prompt_token_ids)[:-len(head)])==j['p']['prefix_sha256'];j['p']['alt_prefix_sha256']=sha(list(o.prompt_token_ids)[:-len(head)])
            co=o.outputs[0];sampled=list(co.token_ids);assert len(sampled)<=sp.max_tokens;ids=head+sampled
            output_tokens+=len(sampled);processed_tokens+=len(j['ids'])+len(ids);j['proc_tokens']+=len(j['ids'])+len(ids)
            j['ids'].extend(ids);j['assistant'].extend(ids);text=tok.decode(ids,skip_special_tokens=True).strip()
            turn=dict(t=t,seed=sp.seed,text=text,finish=co.finish_reason,forced_ids=head,generated_tokens=len(sampled))
            j['turns'].append(turn)
            if not sampled or co.finish_reason=='length':j['terminal']='length';continue
            try:parsed=proto.parse_step(text);errors=proto.check_step(parsed,expected_step=t,crops_used=j['env'].crops,available=j['env'].available,budget=5)
            except (ValueError,KeyError,TypeError):parsed={};errors=['parse_error']
            turn.update(parsed=parsed,errors=errors)
            if t==2 and parsed.get('behavior')!=j['p']['alternative_behavior']:j['terminal']='invalid';continue
            if errors or parsed.get('kind') not in ('answer','grounding'):j['terminal']='invalid';continue
            if parsed['kind']=='answer':j['terminal']='answer';continue
            receipt=j['env'].step(parsed)
            if receipt is None:j['terminal']='invalid';continue
            images=[process_image(receipt['image'],min_px,max_px)]
            chunk=receipt_chunk(proc,receipt,ids[-1]);enc=proc(images=images,text=[chunk],add_special_tokens=False,return_tensors='pt')
            receipt_ids=enc['input_ids'][0].tolist();grid=grid_list(enc['image_grid_thw']);validate_images(receipt_ids,grid,proc);vllm_preflight(mm_processor,receipt_ids,images,grid,proc)
            if len(j['ids'])+len(receipt_ids)+1>j['cap']:j['terminal']='context_limit';continue
            j['ids'].extend(receipt_ids);j['images'].extend(images);j['grid'].extend(grid)
            turn.update(delivered=True,box=list(j['env'].boxes[-1]),source=parsed.get('source'),view_hash=pixel_sha(images[0]))
            if t==2:j['p'].update(alt_second_delivered=True,alt_box=list(j['env'].boxes[-1]),alt_box_source=parsed.get('source'))
    for j in jobs:
        p=j['p'];terminal=j['terminal'] or 'no_answer';p.update(alt_terminal=terminal,alt_terminal_valid=terminal=='answer',alt_turns=j['turns'],alt_proc_tokens=j['proc_tokens'])
        if terminal=='answer':
            with quiet_probe_reward():p['Y_alt']=int(compute_score([dict(response=tok.decode(j['assistant'],skip_special_tokens=True),ground_truth=inputs[j['i']]['ground_truth'])])[0])
        if p['alt_second_delivered'] and p['nat_second_delivered']:p['iou']=iou(p['nat_box'],p['alt_box'])
        funnel['aux_valid_terminal']+=int(p['alt_terminal_valid']);funnel['aux_second_delivered']+=int(p['alt_second_delivered'])
    D=Path(os.environ['SHADOW_EVIDENCE'])
    with (D/f'paired_rank{rank}.jsonl').open('a') as f:
        for r in records:
            if r['pair'] is not None:f.write(json.dumps(r['pair'],ensure_ascii=False)+'\n')
    timing=dict(seconds=time.perf_counter()-started,requests=len(jobs),counts=dict(funnel)|dict(engine_calls=calls,generated_tokens=output_tokens,processed_tokens=processed_tokens))
    with (D/f'paired_timing_rank{rank}.jsonl').open('a') as f:f.write(json.dumps(dict(call=call,**timing))+'\n')
    return records,timing
