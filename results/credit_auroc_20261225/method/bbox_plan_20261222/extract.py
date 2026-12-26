"""Read-only, CPU only: retrieve first two absolute boxes and match the original token hashes."""
import json,hashlib
from pathlib import Path
folder=Path('PROJECT_ROOT/evidence/signed_gold_8_20261218_v1/resume51/train_trace')
for rank in range(4):
    with (folder/f'rank{rank}.jsonl').open() as f:
        for i in range(4096):
            r=json.loads(next(f))
            x=r['segments'][0]['token_ids']
            print(json.dumps([9+i//512,r['qid'],r['sample_index'],(r.get('delivered_boxes_abs') or [])[:3],hashlib.sha256(json.dumps(x).encode()).hexdigest()]))
