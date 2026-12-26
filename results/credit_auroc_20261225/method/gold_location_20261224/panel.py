from pathlib import Path
import json, gzip,hashlib
import numpy as np,pandas as pd
D=Path(__file__).resolve().parent
C=D.parents[1]/'ideaspark_run/condition-continue-credit'
def sha(b):return hashlib.sha256(b).hexdigest()
def build():
 out=[]
 for f in sorted((C/'gold_condition_20261212/data/rows').glob('*.json')):
    q=json.loads(f.read_text())
    if not q['options']:continue
    tr=C/'soft_anchor_s2_independent_20261208/traces'/q['file']
    assert sha(tr.read_bytes())==q['trace_sha']
    g=json.load(gzip.open(tr))
    assert len(g)==8 and 0<sum(r['Y'] for r in g)<8
    for t in g:
        rep=t['rep'];r=[a for a in q['records'] if a['rep']==rep]
        assert all(a['Y']==t['Y'] for a in r)
        if t['end']!='answer':continue
        if [a['k'] for a in r]!=list(range(len(r))) or not all(a['delivered'] for a in r[:-1]):continue
        opts=np.array([v['opt'] for v in r]);pr=np.exp(opts-opts.max(1,keepdims=True));pr/=pr.sum(1,keepdims=True)
        P=pr[:,q['options'].index(q['gold'])]
        for k in range(1,len(P)-1):
            a,p,b=P[k-1:k+2];d=b-p;u=4*p*(1-p);h=.06209738914294238
            z=dict(uid=q['uid'],fam=q['sha'],source=q['source'],rep=rep,path=q['uid']+'_'+str(rep),y=t['Y'],k=k,depth=len(P)-1,file=q['file'],state=r[k]['state'],gold=q['gold'],a=a,p=p,b=b,d=d,u=u,abs=abs(d),pos=max(0,d),s=u*max(0,d),gate=int(abs(p-a)<=h and b>max(a,p)+h),odds=np.log(b/(1-b))-np.log(p/(1-p)),net=b-a,front=p-a,room=1-p,fall=max(0,p-b),us=u*abs(d),bound=u*(1-p))
            out.append(z)
 x=pd.DataFrame(out)
 for m in ['gate','pos','s']:
    x[m+'_pick']=False;x.loc[x.groupby('path')[m].idxmax(),m+'_pick']=True
 x['hit']=x.groupby('path').gate.transform('max')
 x['chosen']=x.gate_pick|x.pos_pick|x.s_pick
 return x
if __name__=='__main__':
 x=build()
 for k,g in x.groupby(['y','hit']):
    print(k,len(g),g.path.nunique(),g.fam.nunique(),sum(g.chosen),g[g.chosen].state.nunique(),sum(g.gate_pick&~g.s_pick),sum(g.pos_pick&~g.s_pick))
 print(x.groupby(['source','hit','y']).size());print(x[x.hit==1].groupby('k').size())
def freeze():
 x=build().query('hit==1').copy()
 x['id']=[sha(f'loc24/{p}/{k}'.encode())[:16] for p,k in zip(x.path,x.k)]
 x['incl']=np.where(x.chosen,1.,.25)
 x['sample']=x.chosen
 x.loc[x[~x.chosen].sort_values('id').head(54).index,'sample']=True
 assert len(x)==362 and x['sample'].sum()==200 and sum(x.chosen)==146 and x.id.is_unique
 meta=[]
 for a in x[x['sample']].sort_values('id').itertuples():
    t=json.load(gzip.open(C/'soft_anchor_s2_independent_20261208/traces'/a.file))[a.rep]
    assert a.rep==t['rep']
    box=t['boxes'][a.k]; w,h=t['boxes'][0][2:];assert box[2]-box[0]<w or box[3]-box[1]<h
    meta.append(dict(id=a.id,uid=a.uid,rep=a.rep,k=a.k,fam=a.fam,file=a.file,state=a.state,box=box,trace=sha((C/'soft_anchor_s2_independent_20261208/traces'/a.file).read_bytes())))
 x.to_csv('frame.csv',index=False)
 Path('panel.json').write_text(json.dumps(meta))
 print(x[x['sample']].groupby(['y','source']).size())
if __name__=='__main__':freeze()
