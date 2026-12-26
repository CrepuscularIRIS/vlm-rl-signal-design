"""SFT only. One row for each observed history. F4 labels never use the selected policy action as a forced answer."""
from pathlib import Path
import numpy as np,pandas as pd,json
from scipy.special import softmax,logsumexp,xlogy
from collections import defaultdict
def j(path):return json.loads(Path(path).read_text())
def get(d,i):return j(Path('records')/d/f'{i:03d}.json')
def state(s):
 g=s['G0'];lp=g['lg'];p=np.exp(lp)
 d=dict(G=p,lg=lp,wrap=g['lwrap'],lowG=1-p,U=4*p*(1-p))
 if 'logits'in g:
    v=np.array(g['logits']);t=g['target'];w=softmax(v);m=w[t]
    assert abs(p-m)<1e-10
    d.update(vector=w,odds=v[t]-logsumexp(np.delete(v,t)),margin=m-np.delete(w,t).max(),logmargin=v[t]-np.delete(v,t).max(),top=int(w.argmax()==t),maxp=w.max(),negH=xlogy(w,w).sum(),brier=2*m-w@w)
 a=softmax(np.array(g['word'])/.7)
 d.update(commit=g['action'][3],commit1=g['a1'],stop=a[3],cont=a[:3].sum(),locate=a[0],reexamine=a[1],fallback=a[2],abstain=a[4],actH=-xlogy(a,a).sum(),actU=4*a[3]*(1-a[3]))
 for key in ['G1','G2','GC','GD','grey','neutral']:
    if key in s:d[key]=np.exp(s[key]['lg'])
 return d
def changes(a,b):
 d={}
 for key in 'G lg odds negH margin logmargin brier top maxp stop wrap G1 G2 GC GD neutral'.split():
    if key in a and key in b:d['d'+key]=b[key]-a[key]
 if 'vector'in a:
    w=a['vector'];v=b['vector'];m=(w+v)/2
    d.update(tv=abs(v-w).sum()*.5,js=.5*(v@np.log(v/m)+w@np.log(w/m)),kl=v@np.log(v/w))
 if 'grey'in b:
    d.update(detail=b['G']-b['grey'],text=b['G']-b['neutral'],dual=min(d['dG'],b['G']-b['grey']))
 d.update(pre=a['G'],preU=a['U'],absG=abs(d['dG']),trace=np.log((.1-a['lg'])/(.1-b['lg'])),binB=d['dG']*(2-b['G']-a['G']))
 return d
def checked(c,r,tset):
 b=len(c['images'])
 assert len(r['rows'])==8
 for v in r['rows']:
    assert v['n']<=5 and len(v['turns'])<=6 and len(v['boxes'])==v['n']
    for k,t in enumerate(v['turns']):
        assert t['keep']==list(range(b))+([b+k-1] if k else [])
        assert t['seed'] not in tset
        tset.add(t['seed'])
def force(arr,r):
 counts=defaultdict(list)
 for v in arr:
    k=v['k'];rep=v['rep'];q=r['rows'][rep]
    if k<len(q['turns']):assert v['nt']==q['turns'][k]['nt'] and v['keep']==q['turns'][k]['keep']
    counts[rep,k].append(v)
 assert all(sorted(x['j'] for x in g)==list(range(4)) for g in counts.values())
 return {i:sum(x['y'] for x in g) for i,g in counts.items()}
def panel():
 rec=[];states=[];tset=set();valid=[]
 for i,c in enumerate(j('nine.json')):
    r=get('episodes',i)
    assert r['uid']==c['uid'] and r['i']==i and len(r['families'])==len(c['images'])
    checked(c,r,tset)
    rows=r['rows'];z=sum(a['Y'] for a in rows);mc=int(c['answer_kind']=='mcq')
    basic=dict(i=i,uid=c['uid'],bench=c['benchmark'],mc=mc,fam=r['families'][0],norig=len(c['images']),right=z,mixed=int(0<z<8))
    for m,q in enumerate(rows):
        assert q['rep']==m
        rec.append(dict(**basic,rep=m,n=q['n'],end=q['end'],clean=q['clean'],Y=q['Y'],tokens=sum(len(t['ids']) for t in q['turns'])))
    if not Path('records/features/431.json').exists():continue
    fs={(s['rep'],s['k']):s for s in get('features',i)}
    f=get('forced',i)
    assert len(f)==4*(1+sum(q['n'] for q in rows[:2]))
    po=force(f,r)
    pre={}
    if Path('records/pairs/431.json').exists():
        pf=get('pairs',i)
        assert len(pf)==4*sum(max(0,q['n']-1) for q in rows[:2])
        pre=force(pf,r)
        f=f+pf
    assert len(set(t['seed'] for t in f))==len(f)
    valid.extend(dict(i=i,bench=c['benchmark'],valid=v['valid'],k=v['k'],y=v['y']) for v in f)
    for m,q in enumerate(rows):
        n=q['n'];path=[]
        for k in range(n+1):
            a=fs[m if k else 0,k];s=state(a)
            if not k and m<2:s['neutral']=s['G']
            if k:
                s.update(changes(path[-1],s))
                x,y,u,v=q['boxes'][k-1]
                s.update(area=(u-x)*(v-y))
            if m<2:
                s.update(F=po[m if k else 0,k],Fp=pre.get((m,k),np.nan) if k else po[0,0])
            s.update(basic,rep=m,k=k,Y=q['Y'],n=n,clean=q['clean'],more=int(k<n),answer=int(k==n and q['clean']),path=8*i+m)
            path.append(s)
        threshold=.06209738914294238 if mc else .01
        fixed=0
        for k in range(1,n):
            a,b,d=path[k-1:k+2]
            gate=int(abs(b['dG'])<=threshold and d['G']>max(a['G'],b['G'])+threshold)
            if gate and fixed==0:fixed=k
            b.update(nextG=d['dG'],nextLG=d['dlg'],abs_next=abs(d['dG']),pos=max(0,d['dG']),s=b['U']*max(0,d['dG']),us=b['U']*abs(d['dG']),room=1-b['G'],gate=gate,fixed=.25*int(k==fixed),donation=.25*max(0,d['dG']),net=d['G']-a['G'],soft=max(0,d['dG']-abs(b['dG'])))
            if mc:b.update(nextOdds=d['dodds'],nextJS=d['js'])
            if m<2 and pre:
                P,Q,R,S=a['Fp'],b['F'],b['Fp'],d['F']
                assert np.isfinite([P,Q,R,S]).all()
                b.update(late=int(Q<=P and S>R and S>P),later=int(S>R),gain2=int(S>P),repeat=int(Q==R))
        for k,b in enumerate(path):
            if m<2:b.update(anyF=int(b['F']>0),majF=int(b['F']>=3),allF=int(b['F']==4))
            if k:
                if m<2 and (k==1 or pre):
                    x=path[k-1]['Fp'];b.update(rise=int(b['F']>x),fall=int(b['F']<x),moved=int(b['F']!=x),before=x)
                pos=max(b['dG'],0)
                b.update(positive_I=pos,positive_D=pos*(1 if k==1 else .75)+b.get('donation',0),signed_D=b['dG']*(1 if k==1 else .75)+.25*b.get('nextG',0),fixed_I=int(bool(fixed and k==fixed+1)),fixed_D=.75*int(bool(fixed and k==fixed+1))+.25*int(k==fixed))
            b.pop('vector',None)
            if k or not m:states.append(b)
        assert abs(sum(b['positive_I']-b['positive_D'] for b in path[1:]))<1e-10
        assert abs(sum(b['fixed_I']-b['fixed_D'] for b in path[1:]))<1e-10
        assert abs(sum(b['signed_D'] for b in path[1:])-path[-1]['G']+path[0]['G'])<1e-10
 d=pd.DataFrame(rec);d.to_csv('episodes.csv',index=False)
 assert len(d)==3456 and d.uid.nunique()==432
 counts=d.assign(changed=d.n.ge(2),no_crop=d.n.eq(0),full=d.n.eq(5),late_states=(d.n-1).clip(lower=0)).groupby('bench').agg(q=('uid','nunique'),families=('fam','nunique'),traces=('Y','size'),success=('Y','mean'),valid=('clean','mean'),avg=('n','mean'),zero=('no_crop','sum'),at5=('full','sum'),multi=('changed','sum'),states_2plus=('late_states','sum'))
 counts.to_csv('bench_counts.csv');print(counts.round(3).to_string())
 print('families',d.fam.nunique(),'seeds',len(tset),'ends',d.end.value_counts().to_dict())
 if states:
    s=pd.DataFrame(states)
    assert len(s)==432+d.n.sum() and not s.duplicated(['i','rep','k']).any()
    s.to_csv('states.csv',index=False)
    v=pd.DataFrame(valid);print('valid F',len(v),v.valid.sum());v.to_csv('forced.csv',index=False)
if __name__=='__main__':panel()
