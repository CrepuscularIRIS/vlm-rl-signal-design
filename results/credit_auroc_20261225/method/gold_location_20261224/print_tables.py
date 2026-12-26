from stats_loc import *
m=pd.read_csv('moves.csv')
print(m.query('label=="L"').to_string(index=False))
q=pd.read_csv('selection.csv')
print(q.query('label=="L" and baseline=="gate" and metric in ["mis","conditional","L","change"]')[['y','rule','metric','value','lo','hi','diff','dlo','dhi']].round(3).to_string(index=False))
x=pd.read_csv('auroc.csv')
for k in ['success','failure']:
 a=x.query('scope==@k and match=="all"').pivot(index='score',columns='target',values='auc')
 a['direction']=x[(x.scope==k+'_direction')&(x.target=='mis')&(x['match']=='all')].set_index('score').auc
 a['path']=x[(x.scope==k)&(x.target=='mis')&(x['match']=='path')].set_index('score').auc
 print(k,a.round(3).to_string())
print(pd.read_csv('reliability.csv').round(3).to_string(index=False))
