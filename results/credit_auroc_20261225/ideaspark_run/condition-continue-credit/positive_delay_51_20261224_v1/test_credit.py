import sys,math,json
from pathlib import Path
from types import SimpleNamespace
import pytest,torch
sys.path.insert(0,str(Path(__file__).parent/'runtime/formal_v1/code_grpo'))
import path_credit as pc
import success_cost as sc
import fw_rollout

@pytest.mark.parametrize('gold,expected',[
    ([.2,.21,.8],[.1575,.4425]),
    ([.2,.1,.9],[.2,.6]),
    ([.2,.201,.201],[.001,0]),
    ([.6,.6,.1],[0,0]),
    ([.1,.9,.1,.9],[.8,.2,.6]),
    ([.1,.1,.1,.9],[0,.2,.6]),
    ([.5,.7,.8,.9,.6,.8],[.225,.1,.075,.05,.15]),
])
def test_raw(gold,expected):
    lengths=[3,71,89,45,111][:len(expected)]
    a=pc.allocate(gold,lengths,normalize=False)
    assert a.delayed==pytest.approx(expected)
    assert sum(a.delayed)==pytest.approx(sum(a.gain))
    assert [x*n for x,n in zip(a.per_token_d,lengths)]==pytest.approx(expected)


def fake(i,status):
    j=dict(qid='q',Y=int(i<4),kind='G2',status=status,excluded=False,logical=0)
    if status=='ready':
        p=[.2,.21,.9] if i!=1 else [.2,.3,.4]
        j.update(gold=p,log_gold=list(map(math.log,p)),logical=3,masks=[
            dict(lo=0,hi=4,caption=[1],box=[2],source=[],ids=[1,2]),
            dict(lo=6,hi=12,caption=[7,8],box=[9],source=[10],ids=[7,8,9,10])])
    return j

@pytest.mark.parametrize('tiny',[False,True])
def test_tokens(tiny):
    rho=.25
    idx=torch.arange(14).repeat(8,1)
    mask=torch.ones_like(idx,dtype=torch.bool)
    mask[:,4:6]=False
    initial=torch.where(mask,torch.tensor([1.]*4+[-1.]*4)[:,None],0.)
    data=SimpleNamespace(batch=dict(advantages=initial.clone(),response_mask=mask,responses=idx))
    mm=[{'joint':fake(i,'ready' if i<2 else 'missing_gold' if i==2 else 'baseline')} for i in range(8)]
    rows=[dict(uid='u',i=i,stock=float(initial[i,0]),C=1 if i==3 else 2,policy_tokens=12,gate=0,raw_all=0,
               delta=0,qid='q',Y=int(i<4),excluded=False) for i in range(8)]
    if tiny:
        p=[.2,.20000000001,.1]
        mm[1]['joint'].update(gold=p,log_gold=list(map(math.log,p)))
    report=pc.apply_pairs(data,mm,rows,rho=rho)
    assert report['h_rows']==2 and report['mass']==pytest.approx(.7 if tiny else .9,abs=1e-6)
    assert report['rounded_requests']==int(tiny)
    diff=data.batch['advantages']-initial
    expected=torch.zeros_like(diff)
    expected[0,[1,2]]=.1825/2
    expected[0,[7,8,9,10]]=.5175/4
    if not tiny:
        expected[1,[1,2]]=.125/2
        expected[1,[7,8,9,10]]=.075/4
    assert torch.equal(expected+initial,data.batch['advantages'])
    mm[0]['joint']['masks'][1]['ids'][1]=999
    data.batch['advantages']=initial.clone()
    with pytest.raises(AssertionError):
        pc.apply_pairs(data,mm,rows,rho=rho)

@pytest.mark.parametrize('wins',[0,4,8])
def test_driver(wins,tmp_path,monkeypatch):
    for k,v in dict(CAPTION_SUCCESS_COST='0',CAPTION_SUCCESS_COST_GATE='raw_all_correct',
                   CAPTION_SUCCESS_COST_ALPHA='0',CAPTION_MASK_OVERTURN='0',
                   CAPTION_MASK_TRUNCATED='1',CAPTION_EXCLUDE_GROUP_STATS='1',SHADOW_EVIDENCE=str(tmp_path)).items():
        monkeypatch.setenv(k,v)
    monkeypatch.setenv("FW_VARIANT","positive_delay")
    monkeypatch.setenv("FW_RHO","0.25")
    monkeypatch.setenv("FW_PLACEMENT","joint")
    monkeypatch.setenv("FW_STRENGTH","1.0")
    monkeypatch.setattr(pc,'__file__',str(tmp_path/'runtime/formal_v1/code_grpo/path_credit.py'))
    (tmp_path/'step1_parity.json').write_text('{"max_abs_diff":0.0,"histories":29}')
    scores=[int(i<wins) for i in range(8)]
    s=torch.tensor(scores,dtype=torch.float32)
    base=((s-s.mean())/(s.std()+1e-6))[:,None].repeat(1,14)
    data=SimpleNamespace(batch=dict(advantages=base.clone(),responses=torch.arange(14).repeat(8,1),
          response_mask=torch.ones_like(base,dtype=torch.bool)),non_tensor_batch={'uid':['q']*8})
    mm=[]
    for i,y in enumerate(scores):
        n=2 if i%2==0 else 1
        j=fake(i,'ready' if y and wins==4 and n==2 else 'baseline')
        j['Y']=y
        mm.append(dict(caption_qid='q',caption_recipe=dict(boxes=[0]*n),caption_grid=[1]*(n+1),
             caption_excluded=False,caption_terminal='answer' if y else 'overturn',caption_last_round_grounding=not y,
             caption_gen_tokens=14,excluded_last_ids=None,joint=j))
    sc.apply(data,mm,scores,1)
    out=data.batch['advantages']
    diff=out-base
    report=json.loads((tmp_path/'cost_steps.jsonl').read_text())
    assert report['mixed_priced_error']==report['mixed_priced_success']==0
    if wins==8:
        assert not out.any() and not report['active_rows']
        assert report['h_rows']==0
    if wins==4:
        assert report['variant']=='positive_delay' and report['transfers']==2 and report['rho']==.25
        assert diff[0,[1,2]].sum().item()==pytest.approx(.1825,abs=1e-6)
        assert diff[0,[7,8,9,10]].sum().item()==pytest.approx(.5175,abs=1e-6)
        assert not diff[4:].any() and report['h_rows']==2 and report['mass']==pytest.approx(1.4,abs=1e-5)
    if not wins:
        assert not out.any()

def test_read_filter(monkeypatch):
    import reward_caption
    flags=[]
    monkeypatch.setattr(reward_caption,'compute_score',lambda x:[1,1,1,1,0,0,0,0])
    def layout(s,*args):
        flags.append(s['i'])
        return [1,2,3],[{},{}]
    monkeypatch.setattr(fw_rollout,'layout',layout)
    monkeypatch.setattr(fw_rollout,'suffix',lambda *a:(None,[2],None))
    states=[dict(i=i,terminal='length' if i==2 else 'answer',segments=[([1],True)],
             images=[0,1] if i==1 else [0,1,2],ids=[1,2,3],grid=[[1]]*3,cap=42,
             env=SimpleNamespace(boxes=[[0]]*3)) for i in range(8)]
    meta=[dict(env=dict(qid='q',joint_target=dict(group='G2')),images=[0])]*8
    args=states,meta,SimpleNamespace(decode=lambda *a,**kw:'ok'),None,lambda t,*a:t=='length'
    rows,req=fw_rollout.plan(*args)
    assert flags==[0,3] and len(req)==3 and sum(r['logical'] for r in rows)==6
    monkeypatch.setattr(reward_caption,'compute_score',lambda x:[1]*8)
    assert not fw_rollout.plan(*args)[1]
