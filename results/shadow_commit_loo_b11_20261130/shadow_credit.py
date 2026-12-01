"""Action-before shadow-commit correction, no changes to rewards or sampled trajectories."""
import os,json,math
from pathlib import Path
from collections import defaultdict,Counter
import torch

def apply_credit(stock,mask,uids,outcomes,excluded,records,coefficient=1.0):
    assert coefficient in (0.,1.)
    mask=mask.bool();out=stock.clone()
    groups=defaultdict(list);funnel=Counter();deltas=[];cuts=defaultdict(Counter)
    assert len(uids)==len(outcomes)==len(excluded)==len(records)==stock.shape[0]
    for i,(u,y,skip,r) in enumerate(zip(uids,outcomes,excluded,records)):
        assert y in (0,1) and r['Y']==y
        expected=not skip and bool(mask[i].any())
        assert expected==r['valid'],(i,expected,r['valid'])
        groups[u].append(i);spans=r['spans'];deltas.append([0.]*len(spans))
        assert len(spans)==len(r['S']) and (not spans or r['S'][0]==0)
        width=0;covered=0
        for t,(a,b,k) in enumerate(spans):
            assert k==t and width<=a<=b<=mask.shape[1]
            assert r['S'][t] in (None,0,1)
            width=b
            if expected:
                assert bool(mask[i,a:b].all())
                covered+=b-a
        assert covered==int(mask[i].sum()),(i,covered)
    funnel['groups']=len(groups);funnel['total_policy_tokens']=int(mask.sum())
    for g,members in groups.items():
        valid=[i for i in members if records[i]['valid']]
        if len({outcomes[i] for i in valid})<2:
            funnel['pure_or_empty']+=1
            assert not bool(stock[members].any())
            continue
        funnel['mixed_groups']+=1
        sigma=float(torch.tensor([outcomes[i] for i in valid],dtype=torch.float32).std())
        assert sigma>0
        for i in valid:
            z=(outcomes[i]-sum(outcomes[j] for j in valid)/len(valid))/(sigma+1e-6)
            assert torch.allclose(stock[i][mask[i]],torch.full_like(stock[i][mask[i]],z),atol=1e-6,rtol=1e-6)
        for t in range(max(len(records[i]['spans']) for i in valid)):
            reached=[i for i in valid if len(records[i]['spans'])>t and records[i]['spans'][t][1]>records[i]['spans'][t][0]]
            if not reached:continue
            funnel['reached_group_turns']+=1;funnel['reached_members']+=len(reached)
            values=[records[i]['S'][t] for i in reached]
            funnel['legal_members']+=sum(s is not None for s in values)
            if any(s is None for s in values):
                funnel['missing_group_turns']+=1;continue
            if len(reached)==1:
                funnel['singleton_group_turns']+=1;continue
            m = len(reached)
            xs = [outcomes[i] - s for i, s in zip(reached, values)]
            sum_x = sum(xs)
            funnel['root_group_turns' if t == 0 else 'eligible_deep_group_turns'] += 1
            for i, s, x in zip(reached, values, xs):
                a, b, _ = records[i]['spans'][t]
                old = stock[i, a].item()
                if coefficient:
                    out[i, a:b] = (m*x - sum_x) / ((m-1)*(sigma+1e-6))
                d = out[i, a].item() - old
                deltas[i][t] = d
                if d:
                    funnel['changed_tokens']+=b-a;funnel['changed_turns']+=1
                    funnel['positive_tokens' if d>0 else 'negative_tokens']+=b-a
                    key=f"t{t+1}|{records[i].get('source','unknown')}|S{s}Y{outcomes[i]}|{records[i].get('behavior',['unknown']*len(records[i]['spans']))[t]}"
                    cuts[key].update(turns=1,tokens=b-a,abs_delta_sum=abs(d)*(b-a))
    assert torch.equal(stock[~mask],out[~mask]) and bool(torch.isfinite(out).all())
    funnel['changed_routes']=sum(any(d!=0 for d in row) for row in deltas)
    assert funnel['changed_tokens']==int(((stock!=out)&mask).sum())
    return out,deltas,dict(funnel),dict(cuts)

def apply_live(data,mm,scores,excluded):
    records=[m['caption_shadow'] for m in mm];uids=[str(x) for x in data.non_tensor_batch['uid']]
    by_group=defaultdict(list)
    for i,u in enumerate(uids):by_group[u].append(i)
    assert all(len(v)==8 and len({mm[i]['caption_qid'] for i in v})==1 for v in by_group.values())
    call=getattr(apply_live,'_call',0)
    expected=(Path(os.environ['SHADOW_PASS_ORDER'])/'pass1_uids.txt').read_text().splitlines()[call*256:call*256+256]
    actual=[mm[rows[0]]['caption_qid'] for rows in by_group.values()]
    assert Counter(expected)==Counter(actual),f'pass order mismatch at {call+1}'
    stock=data.batch['advantages'];mask=data.batch['response_mask']
    out,deltas,funnel,cuts=apply_credit(stock,mask,uids,scores,excluded,records)
    if call==0 and not funnel.get('changed_tokens'):raise RuntimeError('no shadow credit in the actual first batch')
    data.batch['advantages']=out  # intentionally leave stock returns and rewards unchanged
    D=Path(os.environ['SHADOW_EVIDENCE'])
    with (D/'live_credit.jsonl').open('a') as f:f.write(json.dumps(dict(step=call+1,funnel=funnel,cuts=cuts))+'\n')
    with (D/f'credit_rows_{call+1:02d}.jsonl').open('x') as f:
        for i,r in enumerate(records):
            f.write(json.dumps(dict(uid=uids[i],qid=mm[i]['caption_qid'],excluded=excluded[i],stock=float(stock[i][mask[i].bool()][0]) if r['valid'] else 0.,deltas=deltas[i],**r))+'\n')
    if call==0:
        torch.save(dict(stock=stock.cpu(),out=out.cpu(),mask=mask.bool().cpu(),uids=uids,outcomes=scores,excluded=excluded,records=records),D/'first_credit.pt')
    apply_live._call=call+1
    print('[shadow-credit]',call+1,funnel,flush=True)
