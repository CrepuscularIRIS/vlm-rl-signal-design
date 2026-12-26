"""Paired contrasts on published rounded seed values and local step-1 calibration."""
from pathlib import Path
import subprocess,re,json
import scipy.stats as st
import pandas as pd
import numpy as np
D=Path(__file__).resolve().parent
repo=D.parents[2]
src=next((repo/'pdf/credit_constructions_20261217').glob('Beyond_Pixels*.pdf'))
text=subprocess.check_output(['pdftotext','-layout',src,'-']).decode()
out=[]
for j,label in enumerate(['V*','HR-4K'],1):
    block=text.split('Table F.%d:'%j)[-1]
    scores={}
    for method in ['Outcome-only','Raw-Turn','Ans-Turn','Opt-Turn']:
        line=next(v for v in block.splitlines() if re.match(r'^\s*(?:\d+\s+)?'+method+r'\s+\d',v))
        x=np.array([float(v) for v in line.split(method)[1].split('±')[0].split()])
        assert x.size==11 and abs(x[:-1].mean()-x[-1])<.01
        scores[method]=x[:-1]
    for a,b in [('Raw-Turn','Outcome-only'),('Ans-Turn','Raw-Turn'),('Opt-Turn','Ans-Turn'),('Opt-Turn','Raw-Turn')]:
        diff=scores[a]-scores[b]
        h=st.t.ppf(.975,9)*st.sem(diff)
        out.append(dict(bench=label,left=a,right=b,paired_diff=diff.mean(),lo=diff.mean()-h,hi=diff.mean()+h))
df=pd.DataFrame(out)
print(df.round(4))
df.to_csv(D/'paper_pairs.csv',index=False)
f=repo/'ideaspark_run/condition-continue-credit/action_gold_b0_20261221_v1/resume51/step1_parity.json'
a=pd.DataFrame(json.loads(f.read_text())['rows']).query('kind=="G2"').sort_values(['uid','depth'])
assert not a.duplicated(['uid','depth']).any()
d=a.groupby('uid')[['hf','online','depth']].diff()
assert (d.depth.dropna()==1).all()
for k in ['hf','online']:
    a['delta_'+k]=d[k]
    a['delta_log_'+k]=np.log(a[k]).groupby(a.uid).diff()
a.to_csv(D/'parity.csv',index=False)
print(a[a.delta_hf*a.delta_online<0].to_string(index=False))
print((d.hf-d.online).abs().max())
