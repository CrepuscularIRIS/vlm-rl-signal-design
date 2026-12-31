import json,os
from pathlib import Path
from collections import defaultdict,Counter
import torch
from paired_credit import apply_credit
def apply_live(data,mm,scores,excluded):
    records=[m['caption_pair'] for m in mm]
    uids=[str(u) for u in data.non_tensor_batch['uid']];groups=defaultdict(list)
    for i,u in enumerate(uids):groups[u].append(i)
    assert all(len(v)==8 and len({mm[i]['caption_qid'] for i in v})==1 for v in groups.values())
    call=getattr(apply_live,'_call',0)
    expected=(Path(os.environ['SHADOW_PASS_ORDER'])/'pass1_uids.txt').read_text().splitlines()[call*256:call*256+256]
    actual=[mm[v[0]]['caption_qid'] for v in groups.values()];assert Counter(expected)==Counter(actual)
    stock=data.batch['advantages'];mask=data.batch['response_mask'];out,deltas,counts=apply_credit(stock,mask,uids,scores,excluded,records)
    # Independent exact target-mask/stock check on the actual actor batch.
    expected_out=stock.clone();second_tokens=0;changed_second=0;weighted_abs=0.
    for i,r in enumerate(records):
        if r['valid'] and len(r['spans'])>1:
            a,b,_=r['spans'][1];second_tokens+=b-a
        if not deltas[i]:continue
        a,b,_=r['spans'][1];expected_out[i,a:b]+=deltas[i];changed_second+=b-a
        weighted_abs+=abs(deltas[i])*(b-a)/int(mask[i].sum())
    assert torch.equal(expected_out,out)
    counts.update(total_policy_tokens=int(mask.sum()),groups=len(groups),all_natural_second_tokens=second_tokens,changed_second_tokens=changed_second,seq_outer_abs_addon=weighted_abs/len(records))
    assert changed_second==counts['changed_tokens']
    data.batch['advantages']=out
    D=Path(os.environ['SHADOW_EVIDENCE'])
    with (D/'live_credit.jsonl').open('a') as f:f.write(json.dumps(dict(step=call+1,funnel=counts))+'\n')
    with (D/f'credit_rows_{call+1:02d}.jsonl').open('x') as f:
        for i,r in enumerate(records):f.write(json.dumps(dict(uid=uids[i],qid=mm[i]['caption_qid'],excluded=excluded[i],delta=deltas[i],**r),ensure_ascii=False)+'\n')
    if call==0:torch.save(dict(stock=stock.cpu(),out=out.cpu(),mask=mask.bool().cpu(),uids=uids,outcomes=scores,excluded=excluded,records=records),D/'first_credit.pt')
    apply_live._call=call+1
    print('[paired-credit]',call+1,counts,flush=True)
