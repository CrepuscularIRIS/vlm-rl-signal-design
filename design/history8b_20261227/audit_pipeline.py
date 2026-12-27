"""CPU integration exercise with synthetic reader and trainer statistics, plus real tensor writes."""
import json, math,sys
from pathlib import Path
from types import SimpleNamespace as NS
import torch,pytest
from PIL import Image
sys.path.insert(0,str(Path(__file__).parent/'runtime/formal_v1/code_grpo'))
import fw_rollout as fw, joint_credit as jc, path_credit as pc, success_cost as sc, stage_gate
@pytest.mark.parametrize('arm', ['full','immediate'])
@pytest.mark.parametrize('kind', ['G2','G4'])
def test_flow(monkeypatch,tmp_path,arm,kind):
    path=tmp_path
    for k,v in dict(CAPTION_TREE_CREDIT=0,CAPTION_MAX_CROPS=5,BG_BODY_READER=1,
        CAPTION_MASK_TRUNCATED=1,CAPTION_MASK_OVERTURN=1,CAPTION_EXCLUDE_GROUP_STATS=1,
        CAPTION_SUCCESS_COST=0,CAPTION_SUCCESS_COST_ALPHA=0,CAPTION_SUCCESS_COST_GATE='raw_all_correct',
        SHADOW_EVIDENCE=path,SHADOW_PASS_ORDER=path,CAPTION_VISION_CACHE_LOG_DIR=path,
        SHADOW_GATE_START_EPOCH=1,SC_RESUMED_STEP=0,SHADOW_GATE_STOP_STEP=51,
        CAPTION_UPDATE_LOG=path/'update',FW_VARIANT=arm,FW_RHO=.25 if arm=='full' else 0,
        FW_PLACEMENT='joint',FW_STRENGTH=.30,FW_TAU_V=.07).items():
        monkeypatch.setenv(k,str(v))
    for mod in [pc,stage_gate]:monkeypatch.setattr(mod,'__file__',str(path/'runtime/formal_v1/code_grpo/mod.py'))
    (path/'step1_parity.json').write_text('{"max_abs_diff":0.001,"histories":29}')
    imgs=[Image.new('RGB',(48,48)) for _ in range(4)]
    for i,img in enumerate(imgs):img.putpixel((0,0),(255,0,0))
    y=[1]*4+[0]*4
    def plan(*args):
        masks=[dict(lo=i*5,hi=i*5+5,caption=[5*i],box=[5*i+1],source=[5*i+2] if i else [],ids=list(range(5*i,5*i+(3 if i else 2)))) for i in range(3)]
        return ([dict(qid='q',kind=kind,excluded=False,Y=t,indices=[0,1,2,3],status='pending',masks=masks,logical=4) for t in y],
                [([1]*(i+1),[0]*(i+1),imgs[:i+1],i,dict(group=kind),0) for i in range(4)])
    def mock_reader(engine,proc,req,stats,**kw):
        stats['physical']+=len(req)
        stats['batches']+=1
        out=[]
        for _,_,im,k,_,_ in req:
            changed=[i for i,x in enumerate(im) if x.getpixel((0,0))[0]!=255]
            p=[.1,.3,.3,.9][k]
            if changed:
                assert len(changed)==1
                p={(3,3):.6,(2,1):.3,(3,1):.8,(2,2):.2,(3,2):.85}[k,changed[0]]
            out.append((p,math.log(p)))
        return out
    monkeypatch.setattr(fw,'plan',plan);monkeypatch.setattr(jc,'score_batch',mock_reader)
    monkeypatch.setattr(torch.distributed,'get_rank',lambda:0)
    rows,_=fw.prepare(None,NS(tokenizer=None,image_processor=None),None,[],[],8,exclude=None)
    assert all('indices_hd' not in r and '_slots' not in r for r in rows)
    s=torch.tensor(y,dtype=torch.float32)
    base=((s-s.mean())/(s.std()+1e-6))[:,None].repeat(1,18)
    data=NS(batch=dict(advantages=base.clone(),responses=torch.arange(18).repeat(8,1),response_mask=torch.ones_like(base,dtype=torch.bool)),non_tensor_batch={'uid':['q']*8})
    mm=[dict(caption_qid='q',caption_recipe=dict(boxes=[0]*3),caption_grid=[0]*4,caption_excluded=False,caption_terminal='answer',caption_last_round_grounding=False,caption_gen_tokens=18,excluded_last_ids=None,joint=row) for row in rows]
    sc.apply(data,mm,y,1)
    diff=data.batch['advantages']-base
    torch.testing.assert_close(diff.sum(1),.9*base[:,0].abs())
    assert (diff[:,5:10]==0).all()
    rate=1./12 if arm=='full' else 0.
    torch.testing.assert_close(diff[:,:5].sum(1),rate*.9*base[:,0].abs())
    gold=json.loads((path/'gold_rank0.jsonl').read_text())
    cost=json.loads((path/'cost_steps.jsonl').read_text())
    assert gold['history_logical']==cost['history_logical']==(32 if arm=='full' else 0)
    assert cost['transfers']==(8 if arm=='full' else 0)
    qids=[str(i) for i in range(256)]
    (path/'pass1_uids.txt').write_text('\n'.join(qids))
    (path/'update').write_text(json.dumps(dict(qids=qids,n_groups=256,adv_nonzero_token_share=.5)))
    for i in range(4):
        (path/f'step01_rank{i}_actor.json').write_text(json.dumps(dict(lr=[0.],grad_norm=[.2],optimizer_steps=8,visual_weights_changed=False,trainable_probe_max_delta=0.)))
        (path/f'step01_rank{i}_old.json').write_text('{"audit":{"max_abs":0}}')
        (path/f'gold_rank{i}.jsonl').write_text((json.dumps(dict(gold,rank=i))+'\n')*4)
    cost.update(groups=256,groups_by_kind={kind:256})
    for key in ['history_logical','requested','h_rows']:cost[key]*=16
    def gate():
        (path/'cost_steps.jsonl').write_text(json.dumps(cost)+'\n')
        stage_gate.after_step(NS(global_step=1,actor_rollout_ref_wg=NS(world_size=4),config=NS(worker=NS(actor=NS(global_batch_size=32)))),dict(step=2500.))
    cost['history_logical']+=1
    with pytest.raises(AssertionError):gate()
    cost['history_logical']-=1;gate()
    assert json.loads((path/'stage_gate.jsonl').read_text())['history_physical']==cost['history_logical']
