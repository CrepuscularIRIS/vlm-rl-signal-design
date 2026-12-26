from estimate import draw,run,save,pd,np
from pathlib import Path
d=pd.read_csv('states.csv',float_precision='round_trip')
base=draw(d)
def compare(x,y,cols,t,ci='',within='',ref=None):
 run(x,y,cols.split(),t,base,ci.split(),within.split(),ref)
ss='G lg odds lowG U top margin logmargin brier maxp negH wrap commit commit1 stop cont locate reexamine fallback abstain actH actU G1 G2 GC GD grey neutral k'
dd='dG dlg dodds trace dmargin dlogmargin dtop dnegH dmaxp dbrier binB dstop dwrap tv kl js absG pre G U preU dG1 dG2 dGC dGD dneutral text detail dual area k'
pp='dG dlg dodds U s us abs_next pos nextG nextLG nextOdds nextJS gate fixed donation positive_I positive_D fixed_I fixed_D signed_D soft room net k'
state_ci='G stop cont U negH'
delta_ci='dG dlg dodds dnegH detail'
delay_ci='donation fixed positive_I positive_D U s dG nextLG abs_next'
f=d[d.F.notna()]
a=d[d.k>0];v=f[f.k>0]
for t,x in [('observed',f),('start',f[f.k==0]),('first',v[v.k==1]),('later',v[v.k>1]),('budget',v[v.k==5]),('mc',v[v.mc==1]),('short',v[v.mc==0])]:
 for y in ['anyF','majF','allF']:compare(x,y,ss,t,state_ci,state_ci)
for t,x in [('crop',a),('history_removed',a[a.k>=2]),('first',a[a.k==1]),('last',a[a.k==a.n]),('clean_only',a[a.clean]),('mixed',a[a.mixed==1]),('mid',a[a.k<a.n])]:
 compare(x,'Y',ss+' '+dd.split(' pre ')[0],t,state_ci+' dG dlg dodds',state_ci+' dG dlg dodds')
 if t not in ('last','mid'):compare(x[x.k<5],'more',ss,t,state_ci,state_ci)
for t,x in [('all',v),('first',v[v.k==1]),('history_removed',v[v.k>=2]),('clean_only',v[v.clean]),('mc',v[v.mc==1]),('short',v[v.mc==0]),('success',v[v.Y==1]),('failure',v[v.Y==0]),('mixed_success',v[(v.Y==1)&(v.mixed==1)])]:
 for y in ['rise','fall','moved']:compare(x,y,dd,t,delta_ci,delta_ci,'dG')
 if 'late' not in x.columns:continue
 for y in ['late','later','gain2']:compare(x,y,pp,t,delay_ci,delay_ci,'fixed')
 for y in ['rise','gain2']:compare(x,y,'positive_I positive_D fixed_I fixed_D signed_D',t+'_total','positive_I positive_D fixed_I fixed_D signed_D','','positive_I')
save('nine_auc.csv')
