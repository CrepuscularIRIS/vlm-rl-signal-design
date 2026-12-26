import numpy as np,json
r=json.load(open('metrics.json'))['tests']
def fmt(v):
    return ' '.join('%.3f'%t for t in v)
for tag,groups in r.items():
 for name,o in groups.items():
    v=o['metrics']
    if name in ['all','forecast','observed']:
        print(tag,name,*[o[k] for k in ('states','draws','families')],round(o['rate'],3),o['sources'])
        if tag not in ['natural','SG16'] or name!='all':
            print('F/mean',fmt(o['diff']['F-mean']), 'AUC',fmt(v['F']['auc']), 'stack-base',fmt(o['diff']['stack-base']))
            if name=='observed':print('long',fmt(o['diff']['given_long-long_mean']),fmt(v['given_long']['auc']))
            continue
        for k,t in v.items():print(k,fmt([t['pred'],t['brier'][0],t['mse'],*t['auc'],t['within_src']]),'wq',fmt(t['within_question'] or []))
        for k,val in o['diff'].items():print(k,fmt(val))
    else:
        print(name,fmt([o['rate'],v['head']['auc'][0],v['head']['within_src'],v['length']['auc'][0],v['head']['brier'][0]]),fmt(o['diff']['head-mean']),fmt(o['diff']['head-length']))
