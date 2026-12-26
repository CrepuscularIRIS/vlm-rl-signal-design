import json,numpy as np
r=json.load(open('metrics.json'))
for k in ('all','wrong'):
 a=r[k];print(k,a['train'],a['test'])
 for t in ['Y','risk','N','long']:
    z=a[t]
    print(t,'truth',round(z['truth'][0],3),'scores',[(s,round(v['error'][0],4),round(v['auc']['auc'][0],3) if v['auc'] else '') for s,v in z['metrics'].items()])
    for s in ['R-mean','GRD-GR','GRM-GR','ctrlD-ctrl']:print(s,np.round(z['diff'][s],4),end=' ')
    print()
a=r['transitions']
for k,d in a.items():
 if k=='depth_control':print(k,d);continue
 print(k,d['rows'],d['families'],d['sources'],[(s,round(d[s]['rate'][0],3),round(d[s]['sum'],1)) for s in ['D','N','Y','changed','corrected','locked','risk']])
for k,d in a['first']['auc'].items():
 print(k,[(s,round(v['all']['auc'][0],3)) for s,v in d.items()], 'match', list(d.values())[0]['matched'])
