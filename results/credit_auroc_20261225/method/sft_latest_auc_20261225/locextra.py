from locgrade import *
from stats_loc import add,auc,outcomes
from itertools import combinations
import re
x=add(pd.read_csv('labels.csv',float_precision='round_trip'))
vals=[];errors=Counter()
for r in x.itertuples():
 data=json.load(open('records/read/'+r.id+'.json'))
 vmap={}
 for v in data['res']:
    n=r.k+int(v['key']!='stop');av=['original_image']+['observation_'+str(k+1) for k in range(n)]
    txt=g.pref(n+1)+g.txt(v)
    z,err=g.parse(txt,n,av,True)
    if z.get('kind')!='answer' or v['finish']!='stop':err.append('bad_ans')
    ans=re.findall(r'<answer>(.*?)</answer>',txt,flags=re.S)
    errors['|'.join(err) if err else 'ok']+=1
    y=int(not err and judge('G2',z.get('answer'),r.gold))
    vmap.setdefault(v['key'],[]).append([y,int(bool(err)),int(y or (err and len(ans)==1 and judge('G2',ans[0].strip(),r.gold)) or 0)])
 a=np.array([vmap[t['key']] for t in data['meta']]).mean(1)
 real,swap=a[:4].mean(0),a[4:].mean(0)
 assert real[0]-swap[0]==r.L
 j=np.array(list(combinations(range(8),4)))
 fake=2*(a[j,0].mean(1)-a[:,0].mean())
 assert fake[0]==r.L
 vals.append([r.id,real[1],swap[1],real[2]-swap[2],(fake!=0).mean(),np.mean(abs(fake)),abs(fake[0]),np.mean(abs(fake)>=abs(fake[0])),(fake**2).mean(),fake[0]**2,a[:2,0].mean()-a[2:4,0].mean(),a[4:6,0].mean()-a[6:,0].mean()])
q=pd.DataFrame(vals,columns=['id','bad_real','bad_swap','relaxed','shuffle_change','shuffle_abs','observed_abs','shuffle_tail','shuffle_sq','observed_sq','real_gap','swap_gap'])
q.to_csv('control.csv',index=False)
print(errors.most_common(7))
z=x.merge(q,on='id')
z['detected']=z.L!=0
print(z.groupby('y')[list(q.columns[1:])+['detected']].mean().round(4).T)
print(z.shuffle_change.mean(),(z.shuffle_tail<=.05).sum())
out=[]
for y,v in z.groupby('y'):
 key=['failure','success'][y]
 print(key)
 for m in ['gate','pos','s']:
    t=v[v[m+'_pick']]
    print(m,'strict/relaxed error',sum((2*y-1)*t.L<0),sum((2*y-1)*t.relaxed<0),'real/swap bad',t.bad_real.mean(),t.bad_swap.mean())
 for col in ['relaxed','pa','pb','real_gap','swap_gap','ha','hb']:
    a=outcomes(v,v[col])
    for metric in ['mis','change']:
        out+=auc(a,key+'_'+col,metric,['u','s','pos','b','abs','odds','gate_pick','loss','recover'])
 a=outcomes(v,v.L)
 for m in ['all','k','source','pbin']:
    out+=auc(a,key,'mis',['u','s','pos','b','abs','odds','gate_pick','loss','recover'],m)
 for th in [0.0625,0.125,0.1875,0.25]:
    a=outcomes(v,v.L)
    a['big']=abs(a.L)>=th
    out+=auc(a,key+'_threshold_'+str(th),'big',['u','s','pos','b','abs','odds','gate_pick','loss','recover'])
pd.DataFrame(out).to_csv('controls_auc.csv',index=False)
u=pd.DataFrame(out)
print(u.pivot_table(index=['scope','target'],columns='score',values='auc',aggfunc='first').round(3).to_string())
