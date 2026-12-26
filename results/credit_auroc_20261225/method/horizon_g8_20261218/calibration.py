"""Descriptive only. Equal-size bins, no decision thresholds or checkpoint selection."""
import numpy as np,json
from pathlib import Path
home=Path(__file__).resolve().parent
rows=[x for x in map(json.loads,(home/'predictions.jsonl').open()) if x['split']=='root']
groups=json.loads((home.parent/'sg16_internal_readout_20261218/source_g8.json').read_text())
assert len(rows)==len(groups)==64 and all(len(groups[r['key']])==8 for r in rows)
rows.sort(key=lambda r:(r['g8'],r['key']))
data=np.array([[r['g8'],r['target'],np.mean(groups[r['key']])] for r in rows])
print('16 questions each: predicted crops, observed crops, Y')
print(data.reshape(4,16,3).mean(1).round(5))
print('rmse mae',np.sqrt(np.mean((data[:,0]-data[:,1])**2)),np.mean(abs(data[:,0]-data[:,1])))
