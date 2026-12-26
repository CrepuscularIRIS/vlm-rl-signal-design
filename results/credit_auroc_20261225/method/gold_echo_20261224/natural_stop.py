from k8 import *
E=C/'behavior_testbed/next_action_20261222/expand152'
raw=Path('../evidence_return_20261224')
panel={t['uid']:t for t in map(json.loads,(E/'panel.jsonl').open())}
rows=[];out=[]
for tag in ['A51','B51']:
    scores=list(map(json.loads,(raw/(tag.lower()+'.jsonl')).open()))
    endings=list(map(json.loads,(C/'c2c_router_stage2_20261206/results'/(tag+'.jsonl')).open()))
    assert len(endings)==1216 and len(scores)==152
    for v in scores:
        uid=v['uid'];z=panel[uid]
        group=[r for r in endings if r['uid']==uid]
        assert len({r['rep'] for r in group})==8 and all(r['prefix']==r['natural_prefix']==z['prefix'] for r in group)
        if v['g1']['p'] is None:continue
        p=v['g1']['g'];a=v['g0']['g']
        c=[r['Y'] for r in group if r['new_crops']>0]
        s=[r['Y'] for r in group if r['new_crops']==0 and r['terminal']=='answer' and r['legal']]
        rows.append(dict(tag=tag,uid=uid,fam=z['sha'],G=p,lowG=1-p,U=4*p*(1-p),delta=p-a,dlog=np.log(p/a),odds=logit(p)-logit(a),commit=v['g1']['commit'],nC=len(c),nStop=len(s),QC=np.mean(c) if c else np.nan,QStop=np.mean(s) if s else np.nan,Y=np.mean([r['Y'] for r in group])))
d=pd.DataFrame(rows);d['gain']=d.QC-d.QStop
d.to_csv('natural51.csv',index=False)
for tag,q in d.groupby('tag'):
    v=q.dropna()
    for label,z,e in [('harm',v,v.gain<0),('gain',v,v.gain>0),('direction',v[v.gain!=0],v[v.gain!=0].gain>0),('qc50',q[q.nC>0],q[q.nC>0].QC>=.5),('natural50',q,q.Y>=.5)]:
        out+=[dict(tag=tag,target=label,**r) for r in fast(z,e.values,['G','lowG','U','delta','dlog','odds','commit'])]
t=pd.DataFrame(out);t.to_csv('natural51_auc.csv',index=False)
print(t.query('target in ["harm","gain","direction"] and score in ["G","U","commit"]').iloc[:,:10].round(3).to_string(index=False))
