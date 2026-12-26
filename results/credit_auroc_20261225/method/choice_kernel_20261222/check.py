import replay as r
import glob
from collections import Counter
d={g['index']:g for g in map(r.json.loads,open('../visual_sibling_20261222/receipts/kernels.jsonl')) if g['panel']=='sg' and min(g['y'])>=0}
groups=[g for f in (r.home/'panel').glob('panel?.jsonl') for g in map(r.json.loads,f.open())]
assert len(d)==len(groups)==len(set(g['index'] for g in groups))==787
for g in groups:
    assert all(g[key]==d[g['index']][key] for key in ['y','q','step','fam','box','src'])
    for row in g['rows']:
        both=row['c']+row['b']
        assert min(both)>0 and max(both)<len(row['req']) and len(set(both))==len(both)
print(len(d),Counter(g['step'] for g in groups))
p=r.AutoProcessor.from_pretrained(r.os.environ['MODEL'],local_files_only=True)
paths=r.json.loads((r.home/'sources.json').read_text())
r.torch.Tensor.cuda=lambda x:x
original=r.torch.tensor
def cpu(*args,**kwargs):
    kwargs.pop('device',None)
    return original(*args,**kwargs)
r.torch.tensor=cpu
for g in groups[::110]:
    root,x,xyz,k=r.prepare(g,paths[g['fam']],p)
    print(g['q'],root['input_ids'].shape,x.shape,k.shape)
