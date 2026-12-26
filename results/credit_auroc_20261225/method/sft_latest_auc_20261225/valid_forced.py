from nine_table import *
rows=[]
for i,c in enumerate(j('nine.json')):
    for rec in get('episodes',i)['rows'][:2]:
        for k in range(1,rec['n']+1):
            r=rec['rep']
            p=[a for a in get('pairs' if k>1 else 'forced',i) if a['k']==k-1 and a['rep']==(r if k>1 else 0)]
            q=[a for a in get('forced',i) if a['k']==k and a['rep']==r]
            assert len(p)==len(q)==4
            if all(a['valid'] for a in p+q):rows.append((i,r,k))
s=pd.read_csv('states.csv',float_precision='round_trip')
v=s.merge(pd.DataFrame(rows,columns=['i','rep','k']),validate='1:1')
from estimate import run,draw,save
base=draw(s)
for scope,x in [('F_valid',v),('F_valid_removed',v[v.k>=2])]:
 run(x,'rise',['dG','dlg','dodds','dnegH','U'],scope,base,['dG','dlg','dodds','dnegH','U'],['dG','dlg'],'dG')
save('forced_valid_auc.csv')
