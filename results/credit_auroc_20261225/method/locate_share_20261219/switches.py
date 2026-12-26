"""Descriptive counts only. Fixed training ledger, nonzero learning rate steps."""
from pathlib import Path
from itertools import groupby
from collections import Counter
import json

root = Path(__file__).resolve().parents[2] / "ideaspark_run/condition-continue-credit"
hist = root / "sg51_mentor_20261219/raw/formal_v1_grpo"
paths = {
    "B": hist / "sc_ab_20261204T164351Z_B/cost_rollouts.jsonl",
    "SG": hist / "signed_gold_q4b_20261218_v1/cost_rollouts.jsonl",
    "SG-Log": root / "sg_log8_20261219_v1/receipts/final/training/cost_rollouts.jsonl",
}
result = {}
for arm, file in paths.items():
    ends = [8] if arm=="SG-Log" else [8,51]
    counts = {end: Counter() for end in ends}
    with file.open() as stream:
        for (s,q), group in groupby(map(json.loads,stream),lambda x:(x["step"],x["qid"])):
            g = list(group)
            assert len(g)==8 and len({x['uid'] for x in g})==1
            if s==1: continue
            over = [x for x in g if x['last_grounding'] and not x['excluded']]
            assert all(x['Y']==0 and x['C']==5 for x in over)
            b0 = any(x['delta']!=0 for x in g)
            assert not b0 or all(x['Y']==1 for x in g)
            share = any(any((x.get("fw") or {}).get('share',[])) for x in g)
            for end, c in counts.items():
                if s>end: continue
                c.update(groups=1, trajectories=8, over_groups=int(bool(over)),over_rows=len(over),
                         over_negative_stock=sum(x['stock']<0 for x in over),
                         answered_after_five=sum(x['C']==5 and x['terminal']=='answer' for x in g),
                         b0_nonzero_groups=int(b0))
                if arm!='B':
                    c.update(share_groups=int(share),both_b0_and_share=int(b0 and share))
    for end,c in counts.items():
        assert c['groups']==(1792 if end==8 else 12736)
        result[f'{arm}:2-{end}']=dict(c)
print(json.dumps(result,indent=2))
