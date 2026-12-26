from k8 import *
out=[]
for m,f in [('full','../delay_credit_auc_20261222/f4_scores.csv'),('latest','f4_scores.csv'),('full_repeat','local_full_labels.csv'),('latest_repeat','local_latest_labels.csv')]:
 x=pd.read_csv(f,float_precision='round_trip').query('mc==1 and nextF==nextF').copy()
 assert len(x)==541
 x['fam']=x.sha
 for tag,ev in [('after_to_after',x.nextF>x.after),('next_rise',x.later)]:
    for r in fast(x,ev.to_numpy(),['dp','odds','dlog']):
        out.append(dict(protocol=m,label=tag,**r))
pd.DataFrame(out).to_csv('lookahead.csv',index=False)
