from data import base
import json,numpy as np
p=json.loads((base/'paired.json').read_text())
s=json.loads((base/'commitment.json').read_text())
def f(x):return ' '.join(f'{v:.4f}' for v in x) if x else '-'
for k in ['H','A','HA','HA-H','HBA-HB','RA-R','B','T','M','G','rowA','rowHA-rowH']:
    t=p['holdout'][k]
    print(k,f(t['paired']),f(t['all']),round(t.get('pooled_pairs',0),4),f(p['oof'][k]['paired']))
print('holdout',p['holdout']['sources'],'OOF',p['oof']['sources'])
print('ties',s['ties_post'],'questions',s['questions'],'reads',s['states'])
for k,v in s['cohorts'].items():
    print(k,v['n'],v['families'],v['sources'])
    for item in {'delivered':['ever','early','direct0','directT','ratio','Y','revert'],'early':['extra','revert','lost','Y'],
        'correct1_cont':['loss1','Y','stable1','tie1'],'wrong1_cont':['recover1','stable1','Y'],'continued':['stable1','agree1','Y']}.get(k,['Y','wrong1']):
        t=v[item]
        print(' ',item,t['total'],t['count'],f(t['avg']))
for k,v in s['auc'].items():print(k,{t:f(z) for t,z in v.items()})
