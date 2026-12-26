"""Descriptive sensitivity analyses. Preserve the primary frozen panels."""
import pandas as pd,numpy as np,json
from sklearn.metrics import roc_auc_score as auc
s=pd.read_csv('bench_summary.csv');s=s[s.bench!='MACRO']
s['t_gain']=s.matched_delay-s.matched_immediate
keys=['state_auc','instant_auc','sensitive_auc','direction_auc','t_gain','mis_fail_auc']
d=pd.DataFrame([dict(omitted=r.bench,**s[s.bench!=r.bench][keys].mean().to_dict()) for r in s.itertuples()])
d.to_csv('omit.csv',index=False)
print(d[keys].agg(['min','max']).round(4))
q=pd.read_csv('dev152/sft_half.csv')
m=pd.read_json('dev152/sft.jsonl',lines=True)
out=[]
for kind,t in [('all',q),('without_outlier',q[~q.uid.isin(m[m.check>=.06].uid)]),('without_checked',q[~q.uid.isin(m[m.check.notna()].uid)])]:
 for group,x in [('positive',t),('non_tie',t[t.L!=0])]:
    out.append(dict(kind=kind,target=group,families=x.fam.nunique(),n=len(x),**{k:auc(x.L>0,x[k]) for k in ['raw_positive','clean_positive','raw_gate','depend']}))
pd.DataFrame(out).to_csv('cache_sensitivity.csv',index=False)
print(pd.DataFrame(out).round(4).to_string(index=False))
