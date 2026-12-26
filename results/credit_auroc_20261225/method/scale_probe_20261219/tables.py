import pandas as pd,numpy as np
m=pd.read_csv('metrics.csv');d=pd.read_csv('paired.csv')
def table(typ='G2',model='B'):
 q=m[(m.type==typ)&(m.model==model)]
 print(typ,model)
 print(q.pivot(index='target',columns='features',values='mse').reindex(columns='mean zero unchanged src L H R G G+H N N+H G+N G+N+H'.split()).round(4).to_string())
table();table('G4')
print(d.query("type=='G2' and model=='B' and target in ['value','N','cost','gap','futureN','conditional'] and ((features in ['N+H','G+H','H','G+N','N','G'] and baseline in ['N','G','mean','unchanged']) or (features=='SFT->H' and baseline=='SFT->mean'))").round(5).to_string(index=False))
print(d.query("type=='G2' and model!='B' and target in ['value','cost'] and ((features in ['H','N','deltaH'] and baseline=='mean') or (features in ['N+H','N+deltaH'] and baseline=='N'))").round(4).to_string(index=False))
