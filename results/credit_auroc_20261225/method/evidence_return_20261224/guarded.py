from stats import *
from offline_rule import allocation
from replay import C
def select(p,lp,kind,lengths,rho):
    return allocation(p,lp,kind,lengths,rho,'guarded')[0]
q=pd.read_csv('deep.csv',float_precision='round_trip')
out=[]
for path,g in q.groupby('path'):
    g=g.sort_values('k')
    if not g.gate.max():continue
    p=[g.level.iloc[0]-g.net.iloc[0],g.level.iloc[0]-g.signed.iloc[0]]+list(g.level)
    kind='G2' if g.mc.iloc[0] else 'G4'
    j=select(p,np.log(p),kind,[1]*(len(p)-1),.25)
    b=g[g.gate==1].iloc[0];r=g.iloc[j-2]
    out.append(dict(path=path,fam=r.fam,mc=r.mc,y=r.y,bench=r.bench,old=b.k+1,new=r.k+1,hit=r.later,base=b.later,end=r.end,base_end=b.end,proxy=r.late_only,base_proxy=b.late_only))
t=pd.DataFrame(out)
t.to_csv('guarded_paths.csv',index=False)
for key,h in t.groupby(['mc','y']):
    k=h[h.old!=h.new];print(key,len(h),len(k),k.fam.nunique(),h[['hit','base','end','base_end','proxy','base_proxy']].sum().to_dict(),(h.hit&~h.base).sum(),(~h.hit&h.base).sum())
out=[]
for arm in ['immediate','delay']:
    f=next((C/'pair_credit_log_20261224/raw/formal_v1_grpo').glob('*'+arm+'/cost_rollouts.jsonl'))
    for n,r in enumerate(map(json.loads,f.open())):
        w=r.get('fw')
        if not w or not w['second_turns']:continue
        p=w['gold'];j=select(p,w['log_gold'],r['kind'],w['lengths'],0 if arm=='immediate' else .25)
        b=w['second_turns'][0];tau=.01 if r['kind']=='G4' else .06209738914294238
        if j!=b:assert p[j]-p[j-1]>p[b]-p[b-1]+tau
        out.append(dict(arm=arm,index=n,kind=r['kind'],old=b,new=j,step=r['step'],shift=int(j!=b),earlier=int(j<b),later=int(j>b),first=int(j==2),mass=1/r['policy_tokens']))
t=pd.DataFrame(out)
t.to_csv('guarded_ledger.csv.gz',index=False)
print(t.groupby('arm')[['shift','earlier','later','first','mass']].sum())
