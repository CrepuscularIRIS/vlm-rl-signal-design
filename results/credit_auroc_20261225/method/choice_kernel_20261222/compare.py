"""Backend comparison to archived flash-attention run, using identical cohorts."""
import json
from pathlib import Path
p=Path('receipts')
current=json.loads((p/'stats.json').read_text())
old=json.loads(Path('../hidden_sibling_20261222/receipts/stats.json').read_text())
matches={'joint_X':'words','joint_U':'res_request','joint_G':'head','end':'request','caption_U':'res_caption','bbox_U':'res_box','vision':'vision','iou':'iou'}
out={}
for tag in ['sg9','sg10_16']:
    out[tag]={}
    for name,key in matches.items():
        a=current[tag]['scores'][name][0]
        b=old[tag]['scores'][key][0]
        out[tag][name]=[a,b,round(a-b,6)]
        if name in ('joint_X','vision','iou'):assert a==b
(p/'backend.json').write_text(json.dumps(out,indent=2))
print(out)
