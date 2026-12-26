from common import *
rng=np.random.default_rng(20261219)
tab=[]
for pol in ['B','SFT','A']:
 ix=getindices(pol,1)
 for alpha in [.1,1,10]:
  methods=['R','R+H','R+L','R+src','R+L+H','R+src+H','G','G+H','R+G','R+G+H']
  for key in ['N','ngain','value']:
   y=p[key].values
   pr={}
   for m in methods:
    pp=np.empty(len(ix))
    for f in range(5):
     tr=ix[p.fold.values[ix]!=f];ind=p.fold.values[ix]==f;te=ix[ind]
     pp[ind]=ridge(tr,te,[blocks[b] for b in m.split('+')],y,alpha)
    pr[m]=pp
   for skip in ['none']+(list(p.bench[ix].unique()) if alpha==1 and pol=='B' else []):
    ok=p.bench.values[ix]!=skip
    z=y[ix][ok];ids=rng.integers(len(z),size=(3000,len(z)))
    for m,base in [('R+H','R'),('R+H','R+L'),('R+H','R+src'),('R+L+H','R+L'),('R+src+H','R+src'),('R+H','G'),('R+G+H','R+G')]:
     err=(z-pr[m][ok])**2
     gain=(z-pr[base][ok])**2-err
     tab.append([pol,key,alpha,skip,m,base,len(z),err.mean(),gain.mean(),*np.quantile(gain[ids].mean(1),[.025,.975])])
d=pd.DataFrame(tab,columns='model target alpha omit features base n mse gain lo hi'.split());d.to_csv('sensitivity.csv',index=False)
print(d.query("model=='B' and target=='N' and ((omit=='none' and alpha==1) or (features=='R+H' and base=='R'))").round(5).to_string(index=False))
