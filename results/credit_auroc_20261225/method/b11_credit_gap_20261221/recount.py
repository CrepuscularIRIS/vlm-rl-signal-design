"""Local read-only inputs. Run python3 -B recount.py from any directory."""
from pathlib import Path
import gzip,json
import pandas as pd
import numpy as np
O=Path(__file__).resolve().parent
P=O.parent/'premise_audit_20261219'
E=O.parent/'hybrid_k0_eval_20261220'
T=O.parents[1]/'ideaspark_run/condition-continue-credit/three_questions_20261213'
x=pd.read_csv(E/'vs_B51.csv',keep_default_na=False).set_index('uid')
a=pd.read_csv(P/'trajectories.csv',keep_default_na=False)
z=json.load(gzip.open(E/'paths.json.gz'))
assert x.index.is_unique and len(x)==8296 and set(x.index)==set(z)
for arm,k in [('B51','B'),('SG51','S'),('A51','A'),('K','K')]:
    if arm!='K':
        q=a[a.arm.eq(arm)].set_index('uid').loc[x.index]
        for j,i in [('benchmark','bench'),('y',k+'y'),('crops',k+'n'),('end',k+'end')]:
            assert (q[j]==x[i]).all(),j
        x[k+'label']=q.primary
    for u in x.index:
        p=z[u][arm]
        assert p['y']==x.at[u,k+'y'] and p['n']==x.at[u,k+'n']
    if k in 'BK':
        x[k+'sub']=[int(any(t!='original_image' for t in z[u][arm]['src'])) for u in x.index]
        x[k+'missing']=x[k+'ans'].eq('').astype(int)
        x[k+'full']=x[k+'n'].eq(11).astype(int)
        x[k+'wrong']=1-x[k+'y']
assert x.By.sum()==4506 and x.Ky.sum()==4470
x['none4']=x[['By','Sy','Ay','Ky']].sum(axis=1).eq(0)
x['none2']=x.By.eq(0)&x.Ky.eq(0)
x['same_label']=x.none4&x.Blabel.eq(x.Alabel)&x.Blabel.eq(x.Slabel)
x['both_root']=x.Bsub.eq(0)&x.Ksub.eq(0)
x['no_choice']=x[['Bn','Kn']].max(axis=1).lt(2)
x['tag']=np.select([x.Bans.eq('')|x.Kans.eq(''),x.Bn.eq(11)|x.Kn.eq(11)],['missing','cap'],'rest')
assert x.tag.eq(x.status).all()
x['small']=x[['Bn','Kn']].max(axis=1).le(5)
for f in ['missing','cap','rest']:
    x['net_'+f]=x.dy*x.tag.eq(f)
for f in ['both_root','no_choice','small']:
    x['net_'+f]=x.dy*x[f]
def table(df,group,keys,file):
    g=df.groupby(group)
    t=g[keys.split()].sum()
    t.insert(0,'n',g.size())
    t.insert(1,'families',g.family.nunique())
    t.to_csv(O/(file+'.csv'))
    print('\n',file,'\n',t.to_string())
    return t
def miss(key):
    return pd.crosstab(x.loc[x[key+'y'].eq(0),'bench'],x.loc[x[key+'y'].eq(0),key+'label'])
e=miss('B')
e['V+B']=e.V+e.B
e['wrong']=x.groupby('bench').Bwrong.sum()
e.to_csv(O/'B0_error.csv')
print(e.to_string(),e.sum())
table(x,'bench','By Ky gain loss dy net_missing net_cap net_rest Bmissing Kmissing Bfull Kfull dc Bsub Ksub net_both_root net_no_choice net_small none2 none4','results')
table(x[x.By==0],'Blabel','Ky none2 none4 same_label','shared_errors')
table(x,['bench','tag'],'By Ky dy gain loss dc pp','endpoints')
table(x[x.bench.isin(['hrbench_8k','hrbench_4k'])],['bench','category'],'By Ky dy net_missing net_cap net_rest net_both_root net_no_choice net_small','HR')
table(x,'tag','By Ky dy gain loss dc pp','total')
print('4-arm joint errors by B51 primary')
print(pd.crosstab(x.loc[x.none4,'bench'],x.loc[x.none4,'Blabel']))
tri=[]
for q in json.loads((T/'panel.json').read_text()):
    u=q['uid']
    r=json.loads((T/'receipt/rows'/f'{u}.json').read_text())
    assert r['uid']==u and x.at[u,'bench']==q['bench'] and x.at[u,'By']==q['Y'] and x.at[u,'Bn']==q['C']
    assert all(r['boxes'].get(k)==q[k] for k in ['target','nat','miss'])
    if q['nat']:assert q['nat']==z[u]['B51']['b'][0]
    t=r['answers']['target']
    n=r['answers'].get('nat')
    assert bool(n)==bool(q['nat'])
    tri.append(dict(uid=u,ref=int(t['Y']),direct=int(n['Y']) if n else None,valid_ref=int(t['legal']),
                    valid_nat=int(n['legal']) if n else None))
v=x.join(pd.DataFrame(tri).set_index('uid'),how='inner')
assert len(v)==941 and v.ref.sum()==480 and v.direct.sum()==446 and v.direct.count()==940
for k in 'BK':
    v[k+'covered']=v[k+'hit'].astype(float).le(11)
    v[k+'cover_wrong']=v[k+'covered']&v[k+'wrong'].eq(1)
    v[k+'early']=v[k+'hit'].astype(float).le(2)
v['neither']=~v.Bcovered&~v.Kcovered
v['cover_state']=np.select([v.neither,v.Bcovered&v.Kcovered,v.Kcovered],['neither','both','K_only'],'B_only')
table(v,'bench','By Ky Bearly Kearly Bcovered Kcovered Bcover_wrong Kcover_wrong direct ref','cover')
table(v,['bench','cover_state'],'By Ky dy dc','cover_state')
v['joint_error']=v.none4&v.ref.eq(0)&v.direct.eq(0)
v['ref_only']=v.direct.eq(0)&v.ref.eq(1)
v['nat_only']=v.direct.eq(1)&v.ref.eq(0)
table(v[v.By==0],'bench','Bcovered ref direct ref_only nat_only joint_error','base_wrong')
table(v[v.By==0],'Blabel','Bcovered ref direct ref_only nat_only joint_error','class_reference')
table(v[v.direct.notna()],'bench','joint_error none4 ref_only nat_only','joint')
table(v[v.Bcovered&v.By.eq(0)],'bench','ref direct ref_only nat_only','covered_wrong')
print('strict common valid')
table(v[v.valid_ref.eq(1)&v.valid_nat.eq(1)],'bench','ref direct ref_only nat_only','both_valid')
print('joint errors',v.joint_error.sum())
x[['bench','family','By','Blabel','Ky','Ay','Sy','Bsub','Ksub','Bn','Kn','tag','none4','dy']].join(v[['cover_state','direct','ref','valid_ref','valid_nat']]).to_csv(O/'items.csv')

table(v[v.direct.notna()&v.By.eq(0)],['direct','ref'],'valid_ref valid_nat Ky none4','wrong_pair')
table(v[v.direct.notna()&v.By.eq(0)&v.valid_nat.eq(1)&v.valid_ref.eq(1)],['direct','ref'],'Ky none4','wrong_pair_valid')
table(v[v.direct.notna()&v.By.eq(0)],['bench','direct','ref'],'valid_ref valid_nat Ky none4','wrong_pair_bench')
m=pd.read_csv(P/'probe/paired.csv')
for r in m.itertuples():
    assert x.at[r.uid,'bench']==r.bench and (x.loc[r.uid,['By','Ay','Sy']]==0).all()
table(m,['bench','arm'],'raw neutral supplement','words')
assert x.none4.sum()==2241 and x.dy.sum()==-36
assert x.loc[x.none4,'Blabel'].value_counts().sum()==2241
print('B0 classifications of persistent misses')
print(pd.crosstab(x.loc[x.none4,'bench'],x.loc[x.none4,'Blabel']).sum())
for b in ['hrbench_8k','hrbench_4k']:
    h=pd.read_csv(E/'hr_rotations.csv')
    q=h[(h.bench==b)&h.category.eq('cross')&h.Bend.eq(1)&h.Kend.eq(1)]
    print(b,len(q),q.Ball.sum(),q.Kall.sum(),(q.Bstable.eq(1)&q.Bnum.eq(0)).sum(),(q.Kstable.eq(1)&q.Knum.eq(0)).sum())
print(x[['net_both_root','net_no_choice','net_small']].sum())
