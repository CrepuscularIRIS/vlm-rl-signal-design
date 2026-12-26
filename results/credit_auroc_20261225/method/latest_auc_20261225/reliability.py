from audit import *
f=read(D/'f4_scores.csv')
x=f[(f.mc==1)&f.nxt.notna()].copy()
x['Net2']=x.s+x.nxt
x['drop']=(-x.nxt).clip(lower=0)
x['harm']=(x.nextF<x.before)&(x.nextF<x.prevF)&(x.after>=x.before)
x['first']=x.end&(x.after<=x.before)
x['second']=x.end&(x.prevF<=x.before)
x['both']=x['first']&x['second']
x['strong']=x.late_only&(x.nextF>=x.before+2)
x['reverse']=x['second']&(x.nextF>x.after)
sel=['inPositive','inGate','inSoft']
for label in ['first','second','both','strong','reverse','late_only']:
 auc('repeat',label,x,sel)
for label in ['end','late_only','harm']:
 cols=['K0','Signed','Positive','Gate','Soft','Net2'] if label=='end' else (sel if label=='late_only' else ['drop'])
 for tag,key in [('same_start',['uid','before']),('same_step',['uid','k']),('same_question',['uid'])]:
  rows=[]
  for _,group in x.groupby(key):
   high=group.loc[group[label],cols].to_numpy()
   low=group.loc[~group[label],cols].to_numpy()
   if len(high)*len(low)==0:continue
   for row in (.5+.5*np.sign(high[:,None,:]-low)).reshape(-1,len(cols)):
    rows.append(dict(sha=group.sha.iloc[0],bench=group.bench.iloc[0],**dict(zip(cols,row))))
  macro(tag,label,pd.DataFrame(rows),cols)
for bench,r in x.groupby('bench'):
 auc(bench,'late_only',r,sel)
w=weights(x.sha.nunique()); i=pd.factorize(x.sha)[0]
for tag,num,den in [
 ('exact',x.after==x.prevF,x.mc),('off2',abs(x.after-x.prevF)>=2,x.mc),
 ('overlap',x.both,x['first']|x['second']),('repeat_given_first',x.both,x['first']),
 ('repeat_strict',x.late_only&x.reverse,x.late_only),
 ('gate_hit',x.gate&x.both,x.gate),('soft_hit',(x.inSoft>0)&x.both,x.inSoft>0)]:
 a=np.bincount(i,weights=num);b=np.bincount(i,weights=den)
 with np.errstate(invalid='ignore'):bs=w@a/(w@b)
 out.append(dict(panel='reliability',target=tag,n=den.sum(),positive=num.sum(),auc=num.sum()/den.sum(),lo=CI(bs)[0],hi=CI(bs)[1]))
pd.DataFrame(out).to_csv(D/'reliability.csv',index=False)
