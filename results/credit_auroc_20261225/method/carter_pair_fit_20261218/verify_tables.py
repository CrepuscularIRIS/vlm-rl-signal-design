"""Recompute descriptive summaries from CARTER Table 5 and optionally inspect PAIR GTA pairs."""
import csv
from collections import Counter
import json
from pathlib import Path
from statistics import mean, median
import sys

with Path(__file__).with_name('table5.csv').open() as f:
    rows = list(csv.DictReader(f))
for subset in (rows, [r for r in rows if int(r['ablation_subset'])]):
    values = [mean(float(r[k]) for r in subset)
              for k in ('grpo_acc','carter_acc','grpo_calls','carter_calls')]
    print(len(subset), 'accuracy GRPO/CARTER, calls GRPO/CARTER', *[round(v, 5) for v in values])
    expected = {12:[60.47,62.79,2.036,.185],4:[52.78,53.52,3.363,.409]}[len(subset)]
    assert [round(v, n) for v,n in zip(values,(2,2,3,3))] == expected
deltas = [float(r['carter_acc']) - float(r['grpo_acc']) for r in rows]
print('wins', sum(d>0 for d in deltas), 'median pp', round(median(deltas), 4),
      'top two share', round(sum(sorted(deltas)[-2:])/sum(deltas), 4))
if len(sys.argv) == 3:
    a, b = [json.loads(Path(p).read_text()) for p in sys.argv[1:]]
    assert len(a) == len(b)
    assert all(all(x[k] == y[k] for k in ('episode_id','turn_idx','label'))
               and x['dialogs'][-1] == y['dialogs'][-1] for x,y in zip(a,b))
    print('matched records',len(a),'labels', Counter(x['label'] for x in a),
          'different dialogs',sum(x['dialogs']!=y['dialogs'] for x,y in zip(a,b)))
