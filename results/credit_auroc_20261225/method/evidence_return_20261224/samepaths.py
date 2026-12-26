from stats import *
from replay import vals,C,methods
from collections import defaultdict
from math import log
o=[]
for tag in ['immediate','delay']:
    g=defaultdict(list)
    for x in map(json.loads,next((C/'pair_credit_log_20261224/raw/formal_v1_grpo').glob('*'+tag+'/cost_rollouts.jsonl')).open()):
        z=x.get('fw')
        if not z or not z['second_turns']:continue
        p=z['gold'];mc=x['kind']=='G2';s=vals(p,z['log_gold'],mc)
        k=z['second_turns'][0];n=x['policy_tokens'];assert n>0
        for m in methods:
            j=int(np.argmax([v[m] for v in s]))+2
            assert s[j-2][m]>0
            g[m].append((j==k,j<k,j>k,j==2,p[j]>max(p[:j]),p[j]-p[j-1],mc and p[j]-p[j-1]<.01,1/n,abs(p[j-1]-p[j-2])<=(.06209738914294238 if mc else .01)))
    for m,d in g.items():
        same,earlier,later,first,record,dp,small,mass,flat=map(np.array,zip(*d))
        o.append(dict(tag=tag,method=m,n=len(d),same=sum(same),earlier=sum(earlier),later=sum(later),first=sum(first),record=sum(record),median_dp=np.median(dp),mc_small=sum(small),seq_mass=mass.sum(),flat=sum(flat)))
t=pd.DataFrame(o);t.to_csv('samepaths.csv',index=False);print(t.to_string(index=False))
