from pathlib import Path
import pandas as pd, numpy as np, gzip, json,hashlib
P=Path(__file__).resolve().parent
H=P.parent/'harness_b11_20261225'
C=P.parents[1]/'ideaspark_run/condition-continue-credit'
F=C/'positive_delay_51_20261224_v1/b5_audit'
def training():
    tr=[]
    for row in map(json.loads,gzip.open(P.parent/'action_gold_live_20261221/observation_audit/records.gz')):
        a,step,_,uid,_,y,c,t,n=row[:9]
        tr.append(('Action' if a=='A' else a,step,uid.split(':')[1],y,t=='length' and c==0,t=='length' and c>0))
    for arm,s in [('I','immediate'),('D','delay')]:
        file=C/f'pair_credit_log_20261224/raw/formal_v1_grpo/pair_credit_20261222_v1_{s}/cost_rollouts.jsonl'
        for r in map(json.loads,open(file)):
            k=r['C'];l=r['terminal']=='length'
            tr.append((arm,r['step'],r['qid'].split(':')[1],r['Y'],l and k==0,l and k>0))
    x=pd.DataFrame(tr,columns='arm step source y first later'.split())
    def ag(g):
        t=g.agg(n=('y','size'),correct=('y','sum'),early=('first','sum'),later=('later','sum')).reset_index()
        t['pct']=100*t.early/t.n
        return t
    t=ag(x.groupby(['arm','step']));t['source']='all'
    t=pd.concat([t,ag(x.groupby(['arm','step','source']))])
    print(t.query("33<=step<=42").groupby(['arm','source'])[['n','early','later']].sum())
    assert t.query("33<=step<=42 & arm=='Action' & source=='all'").early.sum()==2236
    t.to_csv(P/'train.csv',index=False)
def evaluation():
    src=pd.read_csv(H/'sources5.csv')
    fs=[(r.arm,H/r.file,r.sha256) for r in src.itertuples()]+[('P',f,None) for f in sorted((F/'raw/final/tasks').glob('*/trajectories.jsonl'))]
    assert len(fs)==385
    rows=[]
    for a,file,sh in fs:
        content=file.read_bytes()
        assert sh is None or hashlib.sha256(content).hexdigest()==sh
        for r in map(json.loads,content.splitlines()):
            t=r['turns'];n=[j['n_tokens'] for j in t];c=r['n_crops']
            assert len(t) in (c+1,c+2) and sum(n)==r['gen_tokens']<=8192 and c<=5
            assert all(j['generation_cap']==min(8192-sum(n[:u]),32768-j['prompt_length']) for u,j in enumerate(t))
            assert all(j.get('receipt') for j in t[:c])
            w=t[-1]['text'].split()
            repeat=0 if len(w)<20 else 1-len(set(tuple(w[i:i+10]) for i in range(len(w)-9)))/(len(w)-9)
            rows.append(dict(arm=a,uid=r['uid'],bench=r['benchmark'],c=c,y=r['strict']['correct'],submit=int(r['end']=='answer'),trunc=int(r['end']=='truncated'),total=sum(n),mx=max(n),last=n[-1],pre=max(n[:-1],default=0),tool=max(n[:c],default=0),first=n[0],turn_lengths="|".join(map(str,n)),repeat=repeat))
    x=pd.DataFrame(rows)
    assert len(x)==41480 and not x.duplicated(['uid','arm']).any() and x.uid.nunique()==8296
    assert x.groupby('arm').y.sum().to_dict()==dict(A=4413,B=4502,I=4466,D=4472,P=4383)
    assert x.groupby('arm').trunc.sum().to_dict()==dict(A=14,B=31,I=31,D=52,P=72)
    assert (x[x["trunc"]==1].total==8192).all()
    print(x[x["trunc"]==1].groupby("arm")["repeat"].describe());assert sum((x.arm=="P")&(x["trunc"]==1)&(x["repeat"]>0.5))==29
    x.to_csv(P/'lengths.csv.gz',index=False)
    rows=[]
    for bench,g in [('ALL',x),*x.groupby('bench')]:
        for a,r in g.groupby('arm'):
            for k in [128,192,256,384,512,640,768,1024,1536,2048,3072,4096,6144,8192]:
                t=r[r.mx>k];cut=r[r["last"]>k]
                rows.append(dict(bench=bench,arm=a,k=k,n=len(r),over=len(t),pct=100*len(t)/len(r),correct_over=t.y.sum(),over_trunc=t.trunc.sum(),submit_over=t.submit.sum(),pre_over=(r.pre>k).sum(),tool_over=(r.tool>k).sum(),last_over=len(cut),last_repeat=(cut["repeat"]>.5).sum(),tokens_over=t.total.sum(),tokens_all=r.total.sum(),excess=(r.mx-k).clip(lower=0).sum()))
    z=pd.DataFrame(rows);z.to_csv(P/'thresholds.csv',index=False)
    print(z.query("bench=='ALL' & k==640").to_string(index=False))
    print(z.query("bench=='ALL'").groupby('k')[['over','correct_over','pre_over','last_over','last_repeat','tokens_over']].sum())
    print(x[x["trunc"]==1].groupby('arm').agg(n=('uid','size'),med=('last','median'),rep=('repeat',lambda v:sum(v>.5))))
    print(x.query("mx>640").groupby('bench').agg(n=('uid','size'),correct=('y','sum'),trunc=('trunc','sum')))
if __name__=='__main__':training();evaluation()
