import pandas as pd,numpy as np
from scipy.stats import binom
d=pd.read_csv('../sparse_fork_20261222/receipts/pairs.csv',dtype=str)
assert len(d)==d.q.nunique()==105
def arr(k):
 a=np.array([list(map(int,v)) for v in d[k]])
 assert a.shape==(105,3)
 return a
rng=np.random.default_rng(20261224)
w=np.vstack([np.ones(105),rng.multinomial(105,np.ones(105)/105,20000)])/105
rows=[]
for which in ['BH','PH','BP']:
 a,b=map(arr,which)
 v=a.var(1,ddof=1)+b.var(1,ddof=1)
 sq=(a.mean(1)-b.mean(1))**2-v/3
 assert np.allclose(sq,(a.sum(1)*(a.sum(1)-1)+b.sum(1)*(b.sum(1)-1))/6-2*a.mean(1)*b.mean(1))
 for sub,mask in [('all',np.ones(len(d),bool)),('win',d.old=='1'),('loss',d.old=='0')]:
    m=w@mask;sig=w@(sq*mask)/m;nv=w@(v*mask)/m
    for k in [1,2,3,4,8,16,32,64,128]:
        r=np.maximum(0,sig)/(np.maximum(0,sig)+nv/k)
        lo,hi=np.quantile(sig[1:],[.025,.975])
        rows.append(dict(arms=which,sub=sub,n=sum(mask),signal2=sig[0],lo=lo,hi=hi,noise=nv[0],K=k,rmsnoise=np.sqrt(nv[0]/k),rel=r[0],Rlo=np.quantile(r[1:],.025),Rhi=np.quantile(r[1:],.975),K50=np.ceil(nv[0]/sig[0]) if sig[0]>0 else np.inf,K80=np.ceil(4*nv[0]/sig[0]) if sig[0]>0 else np.inf))
u=pd.DataFrame(rows);u.to_csv('noise.csv',index=False)
print(u[u.K==8].round(4).to_string(index=False))
s=[]
for delta in [.05,.10,.15,.20,.25,.30]:
 for k in range(1,1001):
    p=.5+delta/2
    i=np.arange(k+1)
    good=binom.pmf(i,k,p)@binom.cdf(i-1,k,1-p)
    tie=binom.pmf(i,k,p)@binom.pmf(i,k,1-p)
    bad=1-good-tie
    s.append(dict(gap=delta,K=k,gt=good,tie=tie,lt=bad,correct=good+tie/2,reproduce=good**2+bad**2+.5*(2*tie-tie**2),bothcorrect=good**2))
    if good**2>.91 and k>128:break
s=pd.DataFrame(s);s.to_csv('scenarios.csv',index=False)
print(s[s.K==8].round(3))
for c in ['correct','reproduce','bothcorrect']:
 print(c,s[s[c]>=.8].groupby('gap').K.min().to_dict())
