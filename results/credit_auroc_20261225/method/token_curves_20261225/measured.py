from data import P,H,pd,np,json,hashlib
from draw import *
def measured():
    z=pd.read_csv(H/'h5_verified.csv')
    cells={'T640':640,'T1024':1024,'Base5':8192}
    panel=pd.DataFrame(json.load(open(H/'panel5.json'))['panel']).set_index('uid')
    assert panel.family.nunique()==104 and (panel[panel.stratum=='core'].groupby('bench').size()==8).all()
    rows=[]
    for r in z.itertuples():
        if r.cell not in cells:continue
        p=H/'formal5'/r.arm/r.cell
        blob=(p/'trajectories.jsonl').read_bytes()
        assert hashlib.sha256(blob).hexdigest()==r.sha256
        assert json.load(open(p/'summary.json'))['complete'] and r.n==104
        cap=cells[r.cell]
        assert json.load(open(p.parent/'config.json'))['configs'][r.cell]==[5,cap,False,2000000]
        for d in map(json.loads,blob.splitlines()):
            u=d['uid'];n=0
            assert d['condition']==r.cell and panel.loc[u,'bench']==d['benchmark']
            for t in d['turns']:
                assert t['n_tokens']<=t['generation_cap']==min(8192-n,cap,32768-t['prompt_length'])
                n+=t['n_tokens']
            assert n==d['gen_tokens']
            w=t['text'].split()
            grams=[tuple(w[i:i+10]) for i in range(len(w)-9)] if len(w)>=20 else []
            rows.append(dict(arm=r.arm,uid=u,bench=d['benchmark'],scope='core' if panel.loc[u,'stratum']=='core' else 'stress',cap=cap,correct=d['strict']['correct'],submit=int(d['end']=='answer'),cut=int(d['end']=='truncated'),crops=d['n_crops'],tokens=n,rep=int(bool(grams) and len(set(grams))*2<len(grams)),mx=max(t['n_tokens'] for t in d['turns'])))
    x=pd.DataFrame(rows)
    assert not x.duplicated(['uid','arm','cap']).any()
    good=[k for k in sorted(cells.values()) if len(x[x.cap==k])==416]
    print('Verified',good)
    if len(good)<2 or 8192 not in good:return
    x=x[x.cap.isin(good)].copy()
    x.to_csv(P/'panel.csv',index=False)
    old=pd.read_csv(P/'lengths.csv.gz').set_index(['arm','uid'])
    base=x[x.cap==8192].set_index(['arm','uid'])
    stats=[]
    for scope,t in x.groupby('scope'):
        for a,g in [('ALL',t),*t.groupby('arm')]:
            for k,q in g.groupby('cap'):
                q=q.set_index(['arm','uid']);b=base.loc[q.index];diff=q.correct-b.correct
                exposed=b.mx>k
                v=diff.groupby('uid').mean().to_frame('d').join(panel)
                rng=np.random.default_rng(251225)
                nums=[r.d.values for _,r in v.groupby('bench')]
                sims=sum(rng.choice(w,size=(10000,len(w)),replace=True).sum(1) for w in nums)/len(v)*100
                stats.append(dict(scope=scope,arm=a,cap=k,n=len(q),correct=q.correct.sum(),accuracy=100*q.correct.mean(),submitted=q.submit.sum(),submit=100*q.submit.mean(),cut=q.cut.sum(),cut_pct=100*q.cut.mean(),tokens=q.tokens.mean(),crops=q.crops.mean(),repeat=q.rep.sum(),wins=sum(diff>0),losses=sum(diff<0),diff_pp=diff.mean()*100,low=np.quantile(sims,.025),high=np.quantile(sims,.975),exposed=exposed.sum(),net_exposed=diff[exposed].sum(),flip_unexposed=(diff[~exposed]!=0).sum(),base_old_flips=(b.correct!=old.loc[q.index].y).sum()))
    s=pd.DataFrame(stats);s.to_csv(P/'measured.csv',index=False,float_format='%.6f')
    print(s[s.arm=='ALL'].round(3).to_string(index=False))
    return s
if __name__=='__main__':measured()
