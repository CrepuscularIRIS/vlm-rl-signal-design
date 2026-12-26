"""CPU input and algebra audit only. No weights, new Gold scores or training updates."""
import json,math,statistics,sys
from collections import Counter
from pathlib import Path
from tokenizers import Tokenizer
O=Path(__file__).resolve().parent
D=O.parents[1]/'ideaspark_run/condition-continue-credit'
sys.path.insert(0,str(D/'action_gold_b0_20261221_v1/runtime/formal_v1/code_grpo'))
from depth_body import suffix
class Tok:
    def __init__(self):
        self.raw=Tokenizer.from_file(str(D/'history_conditioned_credit_20261209/acquisition_ranking_audit/inputs/tokenizer.json'))
    def encode(self,s,add_special_tokens=False):return self.raw.encode(s,add_special_tokens=False).ids
    def decode(self,ids):return self.raw.decode(ids,skip_special_tokens=False)
tok=Tok()
def mid_request(turn,previous_views,target):
    """Return a diagnostic branch after the real assistant head and body.
    Append input IDs to the original pre-turn history, with its images/grid unchanged.
    This intentionally breaks the normal continuation grammar. Do not sample from it.
    """
    ids=turn['token_ids']
    stop=tok.raw.token_to_id('</think>')
    assert stop is not None and ids.count(stop)==1
    cut=ids.index(stop)+1
    assert tok.decode(ids[cut:]).lstrip().startswith('<grounding>')
    assert tok.decode(ids[:cut]).endswith('</think>')
    pre,body,j=suffix(tok,previous_views,target)
    assert pre.count(stop)==1
    tail=pre[pre.index(stop)+1:]
    assert tok.decode(tail)==('\n<answer' if j is not None else '\n<answer>')
    # G2: one next-token distribution over the same fused ">A", ">B", ... labels.
    # G4: teacher-force only the same short answer content as depth_body.
    context=ids[:cut]+tail
    if j is not None:
        assert tok.decode(context+[body[j]]).endswith('\n<answer>'+target['ground_truth'])
    else:
        assert tok.decode(context+body).endswith('\n<answer>'+target['ground_truth'])
    return cut,context,body,j

def audit():
    c=Counter()
    lens=[]
    # Artificial labels for tokenizer boundary checks only.
    targets=[dict(group='G2',question='(A) blue\n(B) green\n(C) red\n(D) yellow',ground_truth='C'),
             dict(group='G4',ground_truth='dark blue')]
    for f in sorted((D/'stop_fork_care_audit_20261204').glob('mask[0-3].jsonl')):
        for group in map(json.loads,f.open()):
            c['groups']+=1
            assert len(group['root'])==8
            for row in group['root']:
                c['traces']+=1
                for i,t in enumerate(row['turns']):
                    if not t.get('executed_view'):continue
                    assert not t['forced_ids'] and not t['forced_tokens']
                    assert t['executed_view']=='observation_'+str(i+1)
                    ids=t['token_ids']
                    c['delivered']+=1
                    c[t['parsed']['behavior']]+=1
                    for sample in targets:
                        n,ctx,body,j=mid_request(t,i,sample)
                        assert ctx[:n]==ids[:n]
                        assert ctx!=ids[:len(ctx)]
                        c[sample['group']+'_boundary_checked']+=1
                    lens.append(n)
    assert c['delivered']==818
    print(dict(c),'median tokens incl. behavior and think tags',statistics.median(lens))
    # Counterfactual request count on a separate archived uncentered-K0 first batch.
    a=list(map(json.loads,(D/'sg_hybrid_k0_uncentered_20261220_v1/receipts/first_gold.jsonl').open()))
    assert {r['rank'] for r in a}==set(range(4)) and len(a)==4 and all(r['skipped']==0 for r in a)
    logical=sum(r['logical'] for r in a)
    ready=sum(r['coverage']['ready'] for r in a)
    cache=sum(r['cached_tokens'] for r in a)
    print('logical',logical,'ready paths',ready,'extra if one per delivered turn',logical-ready,'new logical',2*logical-ready)
    print('cached / all input',cache/sum(r['input_tokens'] for r in a))
    print('cached / MC input',cache/sum(r['mc_input_tokens'] for r in a))
    print('G4 sum of rank seconds / sum of forward rank seconds',sum(r.get('body_seconds',0) for r in a)/sum(r['seconds_forward'] for r in a))
    for pre,m,post in [(.30,.48,.42),(.3,.3,.42),(.30,.10,.42),(.3,.6,.3)]:
        r=m-pre
        s=post-m
        assert math.isclose(r+s,post-pre,abs_tol=1.e-12)
        print('toy G2',pre,m,post,'C',round(r+s,4),'A',round(s,4))
if __name__=='__main__':audit()

