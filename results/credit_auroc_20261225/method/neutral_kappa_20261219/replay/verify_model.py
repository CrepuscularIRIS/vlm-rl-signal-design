import json,hashlib
from pathlib import Path
from safetensors.torch import safe_open, save
from contextlib import ExitStack
p=Path('localcopy/huggingface')
old=Path('../sg_neutral_speed_20261219')/p
a,b=[json.loads((s/'model.safetensors.index.json').read_text()) for s in [p,old]]
assert a['metadata']==b['metadata'] and a['weight_map'].keys()==b['weight_map'].keys()
a,b=a['weight_map'],b['weight_map']
print(len(a),sum(a[k]!=b[k] for k in a))
with ExitStack() as stack:
 stock={f:stack.enter_context(safe_open(p/f,framework='pt',device='cpu')) for f in set(a.values())}
 for line in Path('expected.sha256').read_text().splitlines():
  ref,file=line.split()
  ten={k:stock[a[k]].get_tensor(k) for k in b if b[k]==Path(file).name}
  h=hashlib.sha256(save(ten,metadata={'format':'pt'})).hexdigest()
  print(file,len(ten),h,ref,h==ref)
  assert h==ref
Path('verified').write_text(Path('model.sha256').read_text())
