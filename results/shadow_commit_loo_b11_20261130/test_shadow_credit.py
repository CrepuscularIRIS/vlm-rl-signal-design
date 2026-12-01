"""CPU synthetic regression on the archived actual advantage implementation."""
import torch
from shadow_credit import apply_credit

def main():
    specs = [
        ("g", 1, [0, 0, 1]),
        ("g", 0, [0, 1]),
        ("g", 1, [0]),
        ("g", 0, [0, 1]),
        ("missing", 1, [0, None]),
        ("missing", 0, [0, 0]),
        ("pure", 1, [0, 0]),
        ("pure", 1, [0, 1]),
    ]
    uids, outcomes, values = zip(*specs)
    mask = torch.zeros((len(specs), 8), dtype=torch.bool)
    stock = torch.zeros_like(mask, dtype=torch.float32)
    records = []
    for i, (uid, y, ss) in enumerate(specs):
        spans = [(3*t, 3*t+2, t) for t in range(len(ss))]
        records.append(dict(Y=y, valid=True, spans=spans, S=ss))
        members = [outcomes[j] for j, g in enumerate(uids) if g == uid]
        sigma = torch.tensor(members, dtype=torch.float32).std()
        a = (y - sum(members)/len(members))/(sigma+1e-6) if sigma > 0 else 0.
        for start, end, t in spans:
            mask[i, start:end] = True
            stock[i, start:end] = a
    zero,*_=apply_credit(stock,mask,uids,outcomes,[False]*len(specs),records,coefficient=0.)
    assert torch.equal(zero,stock)
    out,_,funnel,_=apply_credit(stock,mask,uids,outcomes,[False]*len(specs),records,coefficient=1.)
    sigma=float(torch.tensor([1,0,1,0],dtype=torch.float32).std())+1e-6
    assert torch.allclose(out[:4,0],stock[:4,0]*4/3)
    assert torch.allclose(out[[0,1,3],3],torch.tensor([2/sigma,-1/sigma,-1/sigma]))
    assert torch.equal(out[0,6:8],stock[0,6:8])  # singleton
    assert torch.equal(out[4:6,3:5],stock[4:6,3:5])  # missing shadow
    assert torch.equal(out[6:],stock[6:])  # pure root
    assert torch.equal(out[~mask],stock[~mask])
    assert funnel['missing_group_turns']==1 and funnel['singleton_group_turns']==1
    print("PASS: coefficient-zero stock; full-delta LOO; root scaling; missing, singleton, pure, mask handling")

if __name__=="__main__":
    main()
