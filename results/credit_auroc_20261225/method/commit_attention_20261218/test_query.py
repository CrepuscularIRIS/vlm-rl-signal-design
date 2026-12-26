"""Compare production two-query calculation with full causal attention on synthetic tensors."""
import ast,torch
from pathlib import Path
tree=ast.parse(Path('read.py').read_text())
f=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='wrap')
exec(compile(ast.Module(body=[f],type_ignores=[]),'read.py','exec'))
torch.manual_seed(20261218)
def original(q,k):return q,k
for nh,nk in [(32,8),(20,4),(32,32)]:
    query=[31,50]
    spans=[(3,13),(20,27)]
    q=torch.randn(1,nh,51,128).bfloat16()
    k=torch.randn(1,nk,51,128).bfloat16()
    features_this=[]
    qr,kr=wrap(q,k)
    assert qr is q and kr is k
    score=q[0].float()@k[0].float().repeat_interleave(nh//nk,dim=0).transpose(-2,-1)/128**.5
    p=score.masked_fill(torch.ones(51,51,dtype=bool).triu(1),-torch.inf).softmax(-1)
    expected=torch.stack([p[:,query,a:b].sum(-1) for a,b in spans],-1)
    assert torch.allclose(expected,features_this[0],atol=1e-6)
    print(nh,nk,'max error',float((expected-features_this[0]).abs().max()))
print('PASS')
