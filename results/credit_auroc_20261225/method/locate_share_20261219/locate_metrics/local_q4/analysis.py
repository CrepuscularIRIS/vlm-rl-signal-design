import json,gzip,sys,csv,os
from pathlib import Path
import numpy as np
from collections import defaultdict,Counter
from statistics import mean
H=Path(__file__).resolve().parent
C=H.parents[3]/'ideaspark_run/condition-continue-credit'
sys.path.insert(0,str(C/'wh_budget_16_20261215_v1/runtime/formal_v1/code_grpo'))
from reward_caption import judge,norm,_LETTER
d=json.load(open('blind.json'));qs,acts,pairs=d['qs'],d['calls'],d['pa']
gold={p['uid']:p['case'] for p in json.load(gzip.open(C/'commit_retest_20261215/panel.json.gz'))}
def load():
    rows=list(map(json.loads,open('answers.jsonl')))
    ds={tuple(r['key']):r for r in rows}
    assert len(rows)==len(ds) and all(len(r['draws'])==4 for r in rows)
    return ds
def save(file,rs):
    with open(file,'w') as f:
        w=csv.DictWriter(f,fieldnames=list(rs[0]),lineterminator='\n');w.writeheader();w.writerows(rs)
def pick(s,k):
    s=s.strip().upper()
    return float(('AB'.index(s)==k)) if s in ('A','B') else .5
def sensitivity(r,c):
    assert len(r)==len(c)==4
    return mean((int(r[i]!=c[j])+int(c[i]!=r[j])-int(r[i]!=r[j])-int(c[i]!=c[j]))/2 for i in range(4) for j in range(4) if i!=j)
def conf(rows,keys):
    rng=np.random.default_rng(20261219)
    a=np.array([[r[k] for k in keys] for r in rows])
    ids=rng.integers(len(rows),size=(10000,len(rows)))
    x=np.stack([a.mean(0),*np.quantile(a[ids].mean(1),[.025,.975],axis=0)],axis=1)
    return {k:[round(v,6) for v in vals] for k,vals in zip(keys,x)}
def evaluate(ds):
    ctrl=[]
    for (tag,j,k,z),r in [(k,v) for k,v in ds.items() if k[0]=='ctrl']:
        ctrl.append(dict(j=j,greedy=int(pick(r['greedy'],0)==z),draw=mean(int(pick(s,0)==z) for s in r['draws'])))
    print('ctrl',len(ctrl),[mean(i[k] for i in ctrl) for k in ['greedy','draw']],flush=True)
    assert len(ctrl)==74
    if len(ds)<1668:return
    assert len(ds)==1668
    rd={};detail=[]
    for key,r in ds.items():
        if key[0]!='read': continue
        _,j,x,name,m=key
        q=qs[j];g=gold[q['uid']];mc=q['kind']=='mcq'
        assert g['question']==q['q']
        def score(t):return int(judge('G2' if mc else 'G4',t.strip(),g['answer'],{},g['question']))
        assert score(g['answer'])==1
        v=mean(score(t) for t in r['draws'])
        rd[j,x,name,m]=v
        detail.append(dict(uid=q['uid'],cond=x,name=name,mode=m,truth=g['answer'],answers=json.dumps(r['draws'],ensure_ascii=False),rate=v))
    assert len(rd)==382
    save('reader.csv',detail)
    stats=[];ps=[]
    for idx,(j,a,b) in enumerate(pairs):
        p={};gr={};a_share=[];valid=[];sens=[]
        for x in ['real','blur']:
            tmp=[];grs=[]
            for k in [0,1]:
                r=ds['pick',idx,k,x]
                vals=[pick(s,k) for s in r['draws']]
                tmp+=vals;valid+=[int(v!=.5) for v in vals]
                grs.append(pick(r['greedy'],k))
                a_share+=[pick(s,0) for s in r['draws']]
            p[x]=mean(tmp);gr[x]=grs
        for k in [0,1]:
            r,c=[[pick(s,k) for s in ds['pick',idx,k,x]['draws']] for x in ['real','blur']]
            sens.append(sensitivity(r,c))
        r,c=p.values()
        gg=[mean(gr[x]) for x in ('real','blur')]
        t=dict(uid=qs[j]['uid'],j=j,idx=idx,a=a,b=b,pR=r,pC=c,first_label=mean(a_share),valid=mean(valid),all_valid=int(all(valid)),
               S=mean(sens),greedy_moved=int(gg[0]!=gg[1]),order_consistent=mean(int(x[0]==x[1] and x[0]!=.5) for x in gr.values()))
        for m,suffix in [('uniform',''),('orig','_orig')]:
            qa,qb=[rd[j,'real',name,m] for name in (a,b)]
            vr=r*qa+(1-r)*qb;vc=c*qa+(1-c)*qb
            assert abs(vr-vc-(r-c)*(qa-qb))<1e-10
            null=(qa+qb)/2
            for metric,value in dict(QA=qa,QB=qb,VR=vr,VC=vc,L=vr-vc,J=vr-rd[j,'real','none','now'],random=null,vs_random=vr-null,greedy_L=(gg[0]-gg[1])*(qa-qb),
                                     gain_room=abs(qa-qb)/2,non_tie=int(qa!=qb)).items():t[metric+suffix]=value
        ps.append(t)
    assert len(ps)==303;save('pairs.csv',ps)
    common=[k for k in ps[0] if k not in ('uid','j','idx','a','b','QA','QB','QA_orig','QB_orig')]
    for j,q in enumerate(qs):
        sub=[r for r in ps if r['j']==j]
        res=dict(uid=q['uid'],sha=q['sha'],kind=q['kind'],n=len(sub))
        for k in common:res[k]=mean(z[k] for z in sub)
        res['ctrl']=mean(i['draw'] for i in ctrl if i['j']==j)
        res['Q0']=rd[j,'real','none','now'];res['Qblur']=rd[j,'blur','none','now']
        res['immediate']=res['Q0']-res['Qblur']
        def conv(t):
            if q['kind']=='short':return norm(t)
            hit=_LETTER.match(t.strip().upper())
            return hit.group(1) if hit and hit.group(1) in gold[q['uid']]['choices'] else 'INVALID'
        sets=[[conv(t) for t in ds['read',j,x,'none','now']['draws']] for x in ['real','blur']]
        res['S_answer']=sensitivity(*sets)
        stats.append(res)
    assert len(stats)==len({r['sha'] for r in stats})==37
    save('families.csv',stats)
    keys=common+['ctrl','Q0','Qblur','immediate','S_answer']
    summary={g:conf([s for s in stats if g=='all' or s['kind']==g],keys) for g in ('all','mcq','short')}
    both=[[s for s in ps if s['j']==j and s['all_valid']] for j in range(len(qs))]
    summary['valid_only']={'families':sum(bool(x) for x in both),'pairs':sum(map(len,both)),**conf([dict(L=mean(y['L'] for y in x)) for x in both if x],['L'])}
    summary['count']={k:dict(pair_signs=dict(Counter(int(np.sign(p[k])) for p in ps)),family_signs=dict(Counter(int(np.sign(s[k])) for s in stats))) for k in ('L','L_orig','greedy_L')}
    summary['count']['calls']=len(ds)
    summary['count']['quality_diff']=sum(x['non_tie'] for x in ps)
    summary['count']['quality_diff_families']=sum(x['non_tie']>0 for x in stats)
    summary['count']['valid_pick_draws']=sum(int(x['valid']*16) for x in ps)
    Path('results.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(summary['all'],indent=2));print(summary['count'],summary['valid_only'])
if __name__=='__main__':evaluate(load())
