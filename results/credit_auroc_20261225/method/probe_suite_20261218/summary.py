import json,numpy as np
r=json.load(open('metrics.json'))
print(r['constants'])
for name in r['results']['B']:
 print(name)
 for k,d in r['results'].items():
    if name not in d:continue
    t=d[name];m=next(iter(t['metrics'].values()))
    print(k,t['families'],np.round([t['truth'][0],m['pred'],(m.get('auc') or [0])[0],m['loss'][0],m['macro_loss']],4),list(t['diff'])[0],np.round(next(iter(t['diff'].values())),4))
    if name in ['recovery','gain','permission','horizon','miss2']:
        print(' ',{a:np.round(b,4).tolist() for a,b in list(t['diff'].items())[1:3]},np.round(t['truth'],4),t.get('Fmean',''),t.get('retrymean',''))
