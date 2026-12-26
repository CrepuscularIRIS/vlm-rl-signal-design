from audit import *
from sklearn.metrics import roc_auc_score
s=read(C/'commit_retest_20261215/trajectory.csv.gz')
s=s.sort_values(['uid','rep','k']).reset_index(drop=True)
idx=s[s.k==1].set_index(['uid','rep'])
rows=[]
for p in sorted((D/'records/kread').glob('*.json')):
 for r in json.load(p.open()):
    rows.append(dict(stage=r['stage'],uid=r['uid'],rep=r['i'],k=r['k'],y=r['y'],sha=r['fam'],mc=r['mc'],bench=r['bench'],prefix=r['prefix'],rawG0_body=r['raw']['body'],neutralG0_body=r['neutral']['body']))
d=pd.DataFrame(rows)
assert len(list((D/'records/kread').glob('*.json')))==152
assert d.query('stage=="fresh"').shape[0]==2140
for stage,g in d.groupby('stage'):
 x=g.sort_values(['uid','rep','k']).reset_index(drop=True).copy()
 if stage=='fixed':
    b=s[s.k>1].reset_index(drop=True)
    assert b[['uid','rep','k']].equals(x[['uid','rep','k']]) and np.array_equal(b.Y,x.y)
    y=s.copy()
    for col in ['raw','neutral']:y.loc[y.k>1,col+'G0_body']=x[col+'G0_body'].values
    y.to_csv('trajectory_latest.csv.gz',index=False)
 for col in ['raw','neutral']:
    field=col+'G0_body'
    x['pre']=x.groupby(['uid','rep'])[field].shift()
    j=x.k==2
    a=idx.loc[list(zip(x.uid[j],x.rep[j]))]
    assert np.array_equal(a.sig,x.prefix[j])
    x.loc[j,'pre']=a[field].values
    x['post']=x[field];q=make(x)
    a=q[q.k==2].copy();assert a.groupby('uid').pre.nunique().max()==1
    a.to_csv(stage+'_'+col+'_first.csv',index=False)
    for tag,sub in [('all',a),('two',a[a.nxt.notna()]),('sameT',a[a.nxt.notna()]),('three',a[a['T']>=4])]:
       p=pairs(sub,tag=='sameT')
       cols=methods+['mix'+k for k in base[1:]]
       p.to_csv(f'pairs_{stage}_{col}_{tag}.csv',index=False)
       macro('K8_'+col,tag,p,cols,dict(population=len(sub),eligible=sub.sha.nunique()))
 res=pd.DataFrame(out)
 res.to_csv('k8_'+stage+'.csv',index=False);out.clear()
 print(res[(res.panel=='K8_raw')&(res.target=='two')][['method','auc','n','families']])
