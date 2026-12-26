from nine_table import *
from estimate import draw,run,save
rows=[]
for i,q in enumerate(j('control.json')):
 d=get('contrast',i);c=q['c']
 assert d['miss']['nt']>0 and d['target']['nt']>0
 for k,z in d.items():
    o=softmax(z['opt']);r=softmax(z['route'])
    dd=state(dict(G0=z))
    rows.append(dict(i=i,uid=c['uid'],fam=q['sha'],bench=c['benchmark'],seen=int(c['sft_image_exact']),hit=int(k=='target'),commit4=r[0],high=o.max(),lowH=xlogy(o,o).sum(),**{key:v for key,v in dd.items() if key!='vector'}))
d=pd.DataFrame(rows);d.to_csv('control_states.csv',index=False)
cols='commit4 high lowH G lg odds negH maxp stop cont locate reexamine actU U'.split()
for name,x in [('all',d),('unseen',d[d.seen==0])]:
 run(x,'hit',cols,name,draw(x),cols,cols,'commit4')
 p=x.assign(bench='pooled')
 run(p,'hit',cols,name+'_pool',draw(p),cols,cols,'commit4')
save('control_auc.csv')
