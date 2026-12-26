"""Side-by-side descriptive comparison with arXiv 2612.16930v1, Table 3."""
import pandas as pd
from pathlib import Path
D=Path(__file__).resolve().parent
s=pd.read_csv(D/'metrics.csv')
s=s[(s['mode']=='valid8')&(s.subset=='all')&(s.model=='all_layers')].copy()
p=pd.DataFrame(dict(m=[4,5,6,7,8],paper_n_pos=[6285]*5,paper_n_neg=[9354,7184,5211,3388,1584],
                    paper_auc=[.8624,.8735,.8833,.8939,.9036],paper_ba=[.8106,.8178,.8215,.8250,.8261]))
a=s.merge(p,how='left',on='m',validate='1:1')
a.to_csv(D/'comparison.csv',index=False,float_format='%.8f')
print(a[['m','n_pos','n_neg','paper_auc','auroc','lo','hi','paper_ba','balanced_acc','within_source','wlo','whi']].round(4).to_string(index=False))
for m in (1,4):
 q=pd.read_csv(D/'predictions.csv')
 q=q[(q['mode']=='valid8')&((q.k==0)|(q.k>=m))]
 print(pd.crosstab(q.k==0,q.all_layers>=.5))
 print(pd.crosstab(q.source,q.k==0))
 print('cross origin comparisons fraction',1-int(a.loc[a.m==m,'pairs'].iloc[0])/((q.k==0).sum()*(q.k>=m).sum()))
print('main controls')
print(pd.read_csv(D/'metrics.csv').query("mode=='valid8' and m==4 and (subset in ['mc','all'] or model=='all_layers')")[['subset','model','auroc','lo','hi','within_source','wlo','whi','all_minus_this_lo','all_minus_this_hi']].round(4).to_string(index=False))
# Fixed format indicator is a diagnostic of sample composition, not a trained feature.
from sklearn.metrics import roc_auc_score
for m in (1,4,8):
 q=pd.read_csv(D/'predictions.csv')
 q=q[(q['mode']=='valid8')&((q.k==0)|(q.k>=m))]
 print('m',m,'fixed format indicator',roc_auc_score(q.k==0,q.source=='vp'))
