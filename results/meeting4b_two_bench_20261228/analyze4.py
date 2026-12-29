"""Reproduce all tables from the de-identified binary outcomes. No GPU or model needed."""
from pathlib import Path
import csv,collections,itertools,sys,hashlib,json
import numpy as np
D=Path(__file__).resolve().parent
names=['A51','B51','I51','D51','PD51','RelativeDelay51']
contrasts=[('B51','RelativeDelay51'),('I51','D51'),('A51','RelativeDelay51'),('B51','D51'),('B51','PD51'),('A51','B51'),('D51','RelativeDelay51'),('B51','I51')]
def save(file,rows):
    with (D/file).open('w',encoding='utf-8',newline='') as s:
        w=csv.DictWriter(s,fieldnames=list(rows[0]),lineterminator=chr(10));w.writeheader();w.writerows(rows)
def ci(x,keys):
    units,idx=np.unique(keys,return_inverse=True)
    size=np.bincount(idx);tot=np.bincount(idx,weights=x)
    rng=np.random.default_rng(20261017)
    samples=[]
    for _ in range(20):
        draw=rng.integers(len(size),size=(500,len(size)))
        samples.extend(100*tot[draw].sum(1)/size[draw].sum(1))
    return [round(q,3) for q in np.quantile(samples,[.025,.975])]
def main(rows):
    tables=[];pairs=[];reasons=[];changes=[];strata=[]
    matrix=collections.defaultdict(dict);category=collections.defaultdict(set)
    for r in rows:
        m,b,u=r['model'],r['bench'],r['uid']
        assert m in names and m not in matrix[b,u]
        matrix[b,u][m]=r
        for k in ('strict','content','submitted','tokens','repeat','crops'):r[k]=int(r[k])
        assert {r['strict'],r['content']}<={0,1}
        assert r['submitted'] or r['strict']==r['content']==0
        groups=['all','group/'+r['group'],'fine/'+r['fine']]
        if b=='aperture_zh':
            groups+=['min_calls/'+str(r['depth']),'max_useful/'+str(r['detail'])]
            if r['group']!='stop':groups+=['answerable']
        else:
            groups+=['hops/'+str(r['depth']),'fields/'+str(r['detail'])]
        for g in groups:category[b,g].add(u)
    for k,v in matrix.items():
        assert set(v)==(set(names) if k[0]=="aperture_zh" else set(names)-{"A51","PD51"}) and len(set((r['cluster'],r['group'],r['fine'],r['depth'],r['detail']) for r in v.values()))==1
    assert len(matrix)==673 and len(rows)==3852
    for g,n in [('all',580),('group/direct',162),('group/multi',101),('group/necessary',243),('group/stop',74),('answerable',506)]:
        assert len(category['aperture_zh',g])==n
    assert len(category['docgallery_tool93','all'])==93
    for (b,g),ids in sorted(category.items()):
        n=len(ids);rec=[matrix[b,i] for i in sorted(ids)]
        cluster=[a['B51']['cluster'] for a in rec]
        info=dict(bench=b,subset=g,n=n,units=len(set(cluster)))
        for m in names:
            if m not in rec[0]:continue
            rs=[a[m] for a in rec]
            def col(k):return np.array([r[k] for r in rs])
            strict,content,sub,c=map(col,['strict','content','submitted','crops'])
            causes=collections.Counter(r['cause'] for r in rs)
            tables.append(dict(**info,model=m,fast24_n=sum(x['engine']=='fast24' for x in rs),strict_n=strict.sum(),strict_pct=round(strict.mean()*100,3),
                content_n=content.sum(),content_pct=round(content.mean()*100,3),content_only=int(sum(content>strict)),
                strict_only=int(sum(strict>content)),submitted=sub.sum(),abstain=causes['abstain'],no_submit=n-sub.sum(),
                mean_crops=round(c.mean(),3),over5=sum(c>5),over11=sum(c>11),repeated=sum(col('repeat')>0),
                context=sum(causes[t] for t in ['context_guard','context_tokens']),mean_generated=round(col('tokens').mean(),2)))
            for why,freq in sorted(causes.items()):reasons.append(dict(**info,model=m,cause=why,count=freq))
        for a,h in contrasts:
            if a not in rec[0] or h not in rec[0]:continue
            for outcome in ('strict','content'):
                x=np.array([t[h][outcome]-t[a][outcome] for t in rec])
                lo,hi=ci(x,cluster) if len(set(cluster))>=2 else ('','')
                p=sum(t[h]['submitted'] and not t[a]['submitted'] and t[h][outcome] for t in rec)
                q=sum(t[a]['submitted'] and not t[h]['submitted'] and t[a][outcome] for t in rec)
                pairs.append(dict(**info,base=a,target=h,score=outcome,mixed_engine_n=sum(t[a]['engine']!=t[h]['engine'] for t in rec),up=sum(x==1),down=sum(x==-1),net=x.sum(),
                        delta_pp=round(x.mean()*100,3),lo95=lo,hi95=hi,from_no_submit=p,to_no_submit=q,both_submitted_net=x.sum()-p+q))
                by_engine=collections.defaultdict(list)
                for t in rec:
                    by_engine[t[a]['engine'],t[h]['engine']].append(t)
                for (ea,eh),part in sorted(by_engine.items()):
                    diff=[t[h][outcome]-t[a][outcome] for t in part]
                    strata.append(dict(bench=b,subset=g,base=a,target=h,score=outcome,
                       base_engine=ea,target_engine=eh,same_engine=int(ea==eh),n=len(part),
                       base_correct=sum(t[a][outcome] for t in part),target_correct=sum(t[h][outcome] for t in part),
                       up=diff.count(1),down=diff.count(-1),net=sum(diff),delta_pp=round(100*sum(diff)/len(part),3)))
                if g=='all':
                    for t,d in zip(rec,x):
                        if d:changes.append(dict(bench=b,uid=t[a]['uid'],group=t[a]['group'],base=a,target=h,score=outcome,delta=d,
                                base_end=t[a]['cause'],target_end=t[h]['cause'],base_crops=t[a]['crops'],target_crops=t[h]['crops']))
    for name,v in [('engine_pairs',strata),('scores',tables),('pairs',pairs),('termination',reasons),('changes',changes)]:save(name+'.csv',v)
if __name__=='__main__':
    assert hashlib.sha256((D/'outcomes.csv').read_bytes()).hexdigest()==json.loads((D/'receipts.json').read_text())['sha256']
    with (D/'outcomes.csv').open(encoding='utf-8') as f:main(list(csv.DictReader(f)))
