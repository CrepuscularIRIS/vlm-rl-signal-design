"""Collect only SFT rows already rerun under latest in the same campaign."""
from pathlib import Path
import pandas as pd,json,hashlib
D=Path('../latest_auc_20261225')
R=Path('reuse');R.mkdir(exist_ok=True)
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
entries=[]
for f,k,v in [('S_auc','tag','S'),('S_geo','tag','S'),('k8_auc','tag','SFT'),('k8_noise','tag','SFT'),('k8_counts','model','SFT'),('metrics','panel','SFT'),('clarity_auc','sample','clarity_SFT')]:
 p=D/(f+'.csv')
 a=pd.read_csv(p,float_precision='round_trip')
 x=a[a[k]==v].copy()
 assert len(x)>0
 x.insert(0,'parent_line',x.index+2)
 x.to_csv(R/p.name,index=False)
 entries.append(dict(source=str(p),columns=k,value=v,rows=len(x),sha=sha(p)))
p=D/'records/results/SFT.jsonl';r=json.load(open(D/'records/results/SFT_receipt.json'))
assert r['model'].endswith('sft_fv2beh4kch_q3vl4b') and r['rows']==1216 and sum(json.loads(l)['arm']=='K' for l in p.open())==1216
entries.append(dict(source=str(p),rows=1216,sha=sha(p)))
pd.DataFrame(entries).to_csv(R/'manifest.csv',index=False);print([(u['source'],u['rows']) for u in entries])
