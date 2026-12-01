# Minimal world: one binary gate at h', p=pi(L), Q_L, Q_S Bernoulli continuations.
# Coefficient on d/dz (gate logit). s(L)=1-p, s(S)=-p. Exact enumeration.
import itertools, math
p,QL,QS=0.5,0.7,0.5
true=p*(1-p)*(QL-QS)
def bern(q): return [(1,q),(0,1-q)]
def moments(f):  # f(A,R,qs_hat) ; qs_hat from K forced draws
    out={}
    for K in (None,1,2):
        m=v=0.0
        qsd=[(QS,1.0)] if K is None else [(sum(c)/K,math.prod(QS if x else 1-QS for x in c)) for c in itertools.product((1,0),repeat=K)]
        for A,pa,QA in (('L',p,QL),('S',1-p,QS)):
            for R,pr in bern(QA):
                for qh,pq in qsd:
                    x=f(A,R,qh); w=pa*pr*pq; m+=w*x; v+=w*x*x
        out[K]=(round(m,5),round(v-m*m,6))
    return out
s={'L':1-p,'S':-p}
d=QL-QS
E={
 'E_R  no baseline': lambda A,R,q: s[A]*R,
 'E1   baseline Q_S (keep STOP term)': lambda A,R,q: s[A]*(R-q),
 'E1+d G07 frozen d=Delta': lambda A,R,q: s[A]*(R-q-d*(A=='L'))+p*(1-p)*d,
 'E2   LOOK-only (drop STOP term)': lambda A,R,q: (A=='L')*s['L']*(R-q),
 'E2+d LOOK-only + frozen d': lambda A,R,q: (A=='L')*s['L']*(R-q-d)+p*(1-p)*d,
}
print('true gate grad',round(true,5))
for k,f in E.items(): print(k, moments(f))
# all-action with both branches one sample each: p(1-p)(RL-RS)
var_aa=(p*(1-p))**2*(QL*(1-QL)+QS*(1-QS)); print('all-action both forks (1 sample each) mean',round(true,5),'var',round(var_aa,6))
# GRPO-LOO at shared prefix, G=8: coefficient for sample i: s(A_i)(R_i-mean_{-i}R)
G=8; m=v=0.0
V=p*QL+(1-p)*QS
# exact via enumeration over (A,R) for i and distribution of mean of others (each other R ~ Bern(V))
from math import comb
for A,pa,QA in (('L',p,QL),('S',1-p,QS)):
    for R,pr in bern(QA):
        for k in range(G):
            pk=comb(G-1,k)*V**k*(1-V)**(G-1-k)
            x=s[A]*(R-k/(G-1)); w=pa*pr*pk; m+=w*x; v+=w*x*x
print('GRPO-LOO G=8 mean',round(m,5),'var',round(v-m*m,6))
print('P(all 8 LOOK)',round(p**8,3))
# 3-way support bias check: pi(O)>0 with mixed baselines
