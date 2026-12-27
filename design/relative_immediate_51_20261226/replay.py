"""Replay only existing Delay logs, replacing unknown token indices with contiguous spans."""
import sys,json,math,torch
from types import SimpleNamespace
from pathlib import Path
from itertools import islice
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent/'runtime/formal_v1/code_grpo'))
from path_credit import apply_pairs

def audit(folder):
    torch.set_num_threads(2)
    assert not torch.cuda.is_available()
    counts=Counter()
    peak=0
    err=0
    budgets=0
    immediate=0
    with (folder/'cost_rollouts.jsonl').open() as stream:
        steps=[json.loads(s) for s in (folder/'cost_steps.jsonl').read_text().splitlines()]
        assert len(steps)==51
        for step,old in enumerate(steps,1):
            size=2048 if step<51 else 1536
            rows=[json.loads(line) for line in islice(stream,size)]
            assert sorted(r['i'] for r in rows)==list(range(size))
            n=max(r['policy_tokens'] for r in rows)
            ids=torch.arange(n).expand(size,-1)
            mask=torch.zeros_like(ids,dtype=torch.bool)
            adv=torch.zeros_like(ids,dtype=torch.float32)
            mm=[None]*size
            ref={}
            for r in rows:
                assert r['step']==step
                i=r['i']
                j=dict(qid=r['qid'],Y=r['Y'],excluded=r['excluded'],status=r['fw_status'],kind=r['kind'],logical=0)
                mm[i]={'joint':j}
                mask[i,:r['policy_tokens']]=True
                adv[i,mask[i]]=r['stock']+r['delta']
                t=r.pop('fw',None)
                if t is None:continue
                j.update(gold=t['gold'],log_gold=t['log_gold'],logical=len(t['gold']),lowres=t['lowres'],masks=[])
                start=0
                for k,l in enumerate(t['lengths']):
                    end=start+l
                    span=dict(lo=start,hi=end,ids=list(range(start,end)))
                    for f in ('caption','box','source'):
                        span[f]=list(range(start,start+t[f+'_tokens'][k]))
                        start+=len(span[f])
                    assert start==end<=r['policy_tokens']
                    j['masks'].append(span)
                if t.get('requested_mass',0)>0:
                    k=t['second_turns'][0]-1
                    ref[i]=(k,t['requested_mass'],sum(a*b for a,b in zip(t['lengths'],t['actual_delta'])))
            target=adv.clone()
            data=SimpleNamespace(batch=dict(advantages=adv,response_mask=mask,responses=ids))
            out=apply_pairs(data,mm,rows,rho=0.)
            assert out['transfers']==out['actual_transfers']==0
            for name in ('h_rows','requested','coverage','eligible'):
                assert out[name]==old[name],(step,name,out[name],old[name])
            assert math.isclose(old['intended_mass'],out['intended_mass'],rel_tol=1e-11)
            for r in rows:
                i=r['i']
                if i not in ref:continue
                k,mass,old_actual=ref[i]
                t=r['fw']
                length=t['lengths'][k]
                amount=mass/length
                peak=max(peak,amount/abs(r['stock']))
                assert math.isclose(t['requested_mass'],mass,rel_tol=1e-12)
                assert all(d==0 for l,d in enumerate(t['actual_delta']) if l!=k)
                actual=t['actual_delta'][k]*length
                err=max(err,abs(actual-mass))
                budgets+=old_actual/r['policy_tokens']
                immediate+=actual/r['policy_tokens']
                counts['success' if r['Y'] else 'failure']+=1
                counts['actual_changes']+=int(actual>0)
                counts['above_30pct']+=int(amount>abs(r['stock'])*.3000001)
                span=mm[i]['joint']['masks'][k]
                target[i,span['lo']:span['hi']]=r['stock']+amount
            assert torch.allclose(target,adv,rtol=0,atol=5e-7)
            counts['rows']+=size
            counts['windows']+=out['h_rows']
        assert not stream.readline()
    assert counts['rows']==103936 and err<4e-4
    print(json.dumps(dict(counts,steps=51,max_delta_relative=peak,max_mass_roundoff=err,
          delay_seq_l1=budgets,immediate_seq_l1=immediate),indent=2))
if __name__=='__main__':audit(Path(sys.argv[1]))
