import pandas as pd,numpy as np
d=pd.read_csv('replay_turns.csv',float_precision='round_trip')
a,b=[d[d.reader==s].reset_index(drop=True) for s in ('raw','neutral')]
assert a[['uid','t','rep','base']].equals(b[['uid','t','rep','base']])
o=[]
def test(label,ra,rb,x,y,sub='all'):
 for sl,iz in [('all',a.t>0),('first',a.t==1),('later',a.t>1),('mixed_failure',(a.base<0)&(a.y==0)),('large_both',(a.raw_diff.abs()>.05)&(b.raw_diff.abs()>.05))]:
  p,q=x[iz],y[iz];base=a.base[iz]
  sx,sy=np.sign(p),np.sign(q)
  f,g=np.sign(base+p),np.sign(base+q)
  o.append(dict(arm=label,scope=sl,n=len(p),same=sum(sx*sy>0),opposite=sum(sx*sy<0),anyzero=sum(sx*sy==0),same_total=sum(f==g),pos_left=sum(f>0),pos_right=sum(g>0),both_positive=sum((f>0)&(g>0)),lost=sum((f>0)&(g<=0)),gained=sum((f<=0)&(g>0)),corr=p.corr(q),mad=abs(p-q).mean()))
test('only_reader_sg',a,b,a.SG,b.SG)
test('only_reader_k',a,b,a.kappa*.4,b.kappa*.4)
test('both',a,b,a.SG,b.kappa*.4)
test('sg_vs_neutral_k1',a,b,a.SG,b.kappa)
x=pd.DataFrame(o);x.to_csv('paired.csv',index=False);print(x.round(4).to_string(index=False))
for g in (a,b):
 for m,k in [('SG',1.),('SG',.4),('kappa',.4),('kappa',1.)]:
  f=g[(g.y==0)&(g.base<0)]
  print(g.reader.iloc[0],m,k,'mixed failure flips one/multi',[(int(sum(r.base+k*r[m]>0)),len(r)) for r in (f[f.n==1],f[f.n>1])])
print('raw/neutral M levels',a.after.corr(b.after), (a.after-b.after).abs().median(), (a.after-b.after).abs().mean())
