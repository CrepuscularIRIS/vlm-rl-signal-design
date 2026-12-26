from dataset import P
import pandas as pd, numpy as np, json,re
from sklearn.metrics import roc_auc_score
tables=[pd.read_csv(P/(n+'_auc.csv')) for n in ['B','S','F4','delay']]
tables.extend(pd.read_csv(P/(f+'.csv')) for f in ['contrasts','checks'])
res=pd.concat(tables,ignore_index=True)
assert not res.duplicated(['tag','scope','label','signal']).any()
assert np.isfinite(res[['auc','lo','hi','diff','dlo','dhi']]).all().all()
res.to_csv(P/'all_auc.csv',index=False)
print('AUC rows',list(map(len,tables)),len(res),'min valid',res.valid.min())
