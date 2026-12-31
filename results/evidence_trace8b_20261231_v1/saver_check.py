import os,json,tempfile,torch
from pathlib import Path
import staged_io as io
assert not torch.cuda.is_available()
io.install()
from verl.utils.checkpoint.fsdp_checkpoint_manager import FSDPCheckpointManager
assert 'staged' in FSDPCheckpointManager.save_checkpoint.__code__.co_names
with tempfile.TemporaryDirectory(dir='.') as tmp:
    os.environ['SHADOW_EVIDENCE']=tmp
    d=Path(tmp)
    io.mem(0,'start',d)
    io.write_one(dict(x=torch.arange(20)),d/'test.pt')
    assert torch.equal(torch.load(d/'test.pt',weights_only=True)['x'],torch.arange(20))
    io.mem(0,'done',d)
    records=[json.loads(l) for l in (d/'save_rank0.jsonl').read_text().splitlines()]
    assert all(r['file']>=0 for r in records) and [r['phase'] for r in records]==['start','done']
    print(json.dumps(dict(hook=True,cpu_roundtrip=True,mem_receipt=True)))
