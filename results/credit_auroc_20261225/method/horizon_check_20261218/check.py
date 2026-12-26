from pathlib import Path
import json,itertools,math,csv
from collections import defaultdict,Counter
import numpy as np
base=Path(__file__).resolve().parent
bank=base.parent/'state_bank_20261218/bank'
tree=base.parents[1]/'ideaspark_run/condition-continue-credit/treebench_competing_explanations_audit_20261204'
def read(path):return [json.loads(x) for x in path.open()]
a,y,p=[read(bank/(k+'.jsonl')) for k in ['state','labels','probe']]
z=np.load(bank/'hidden.npz');D=z['D']
assert all(r['key']==s['key']==u['key']==k for r,s,u,k in zip(a,y,p,z['key'],strict=True))
def ci(arr):
    v=np.asarray(arr,float)
    idx=np.random.default_rng(20261218).integers(len(v),size=(10000,len(v)))
    return np.stack([v.mean(0),*np.quantile(v[idx].mean(1),[.025,.975],axis=0)],axis=-1)
def stats(data):
    if not data:return {'families':0,'n':0}
    groups=defaultdict(lambda:defaultdict(list))
    for d in data:groups[d['family']][d['uid']].append(d)
    ks=sorted(set(data[0])-{'uid','family'})
    v=[np.mean([np.mean([[r[k] for k in ks] for r in rows],axis=0) for rows in u.values()],axis=0) for u in groups.values()]
    return dict(n=len(data),families=len(groups),**dict(zip(ks,ci(v).tolist())))
def agreement(x,v):return float(.5+.5*np.sign(x*v))
def process(split):
    ids=[i for i,r in enumerate(a) if r['split']==split and y[i]['N']>0]
    u=defaultdict(list)
    for i in ids:
        assert a[i]['depth']==1 and a[i]['budget']==4 and a[i]['readout']=='SG16'
        u[a[i]['uid']].append(i)
    def row(i,**kwargs):return dict(uid=a[i]['uid'],family=a[i]['family'],**kwargs)
    record={}
    for tag,selected in [('all',ids),('short',[i for i in ids if y[i]['N']<3]),('long',[i for i in ids if y[i]['N']>=3])]:
        L=[row(i,correct=y[i]['Y'],N=y[i]['N']) for i in selected]
        record[tag]=dict(stats(L),rawY=sum(y[i]['Y'] for i in selected))
    pair=[]
    for same in u.values():
        for i,j in itertools.combinations(same,2):
            assert a[i]['family']==a[j]['family'] and a[i]['step']==a[j]['step'] and p[i]['fold']==p[j]['fold']
            def diff(m):return p[i]['more_cost__'+m]-p[j]['more_cost__'+m]
            n,m=y[i]['N'],y[j]['N'];v,w=y[i]['Y'],y[j]['Y']
            pair.append(dict(i=i,j=j,g=abs(a[i]['gold']-a[j]['gold']),tv=np.abs(np.subtract(a[i]['p'],a[j]['p'])).sum()/2,
                distinct=not np.array_equal(D[i],D[j]),d=n-m,b=diff('BGLP'),h=diff('BGLPH'),dl=int(n>=3)-int(m>=3),
                dy=v-w,bad=int(n>=3 and not v)-int(m>=3 and not w)))
    if split=='natural':
        with (base/'matched.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=['key1','key2','bench','N1','N2','Y1','Y2']+list(pair[0]));writer.writeheader()
            for e in pair:
                i,j=e['i'],e['j']
                if max(e['g'],e['tv'])<=.1:
                    writer.writerow(dict(key1=a[i]['key'],key2=a[j]['key'],bench=a[i]['bench'],N1=y[i]['N'],N2=y[j]['N'],Y1=y[i]['Y'],Y2=y[j]['Y'],**e))
    for tag,t in [('tight',.05),('main',.10),('distinct',.10),('loose',.20),('all_pairs',2)]:
        selected=[];unequal=[];filled=[];ls=[];lf=[];bench=Counter()
        for e in pair:
            i=e['i'];d=e['d'];b=e['b'];h=e['h']
            ok=max(e['g'],e['tv'])<=t and (tag!='distinct' or e['distinct'])
            filled.append(row(i,H=agreement(h,d) if ok else .5,B=agreement(b,d) if ok else .5))
            if not ok:continue
            bench[a[i]['bench']]+=1
            eb=(b-d)**2;eh=(h-d)**2
            selected.append(row(i,base=eb,hidden=eh,zero=d*d,h_b=eh-eb,h_zero=eh-d*d,B=agreement(b,d),H=agreement(h,d),
                gap=abs(d),ghat=abs(h),g=e['g'],tv=e['tv'],diff=d!=0,same_D=not e['distinct']))
            if d:unequal.append(row(i,B=agreement(b,d),H=agreement(h,d),gain=agreement(h,d)-agreement(b,d)))
            if e['dl']:
                ls.append(row(i,Ylong_Yshort=e['dy']*e['dl'],B=agreement(b,d),H=agreement(h,d)))
            if e['bad']:lf.append(row(i,B=agreement(b,e['bad']),H=agreement(h,e['bad']),gain=agreement(h,e['bad'])-agreement(b,e['bad'])))
        record[tag]=dict(pairs=stats(selected),by_bench=bench,unequal=stats(unequal),long_short=stats(ls),long_error=stats(lf),filled=stats(filled))
    return record
def sensitivity(rows):
    n=len(rows[0][1]);half=n//2
    def no(k,num):return math.comb(n-k,num)/math.comb(n,num)
    out=[];counts=Counter()
    for uid,vals in rows:
        k=sum(vals);counts[int(k)]+=1
        assert len(vals)==n and k==int(k)
        out.append(dict(uid=uid,family=uid,half_disagree=2*(no(k,half)-int(k==0)),once=k==1,single=k/n,
             **{'pass'+str(m):1-no(k,m) for m in [1,2,4,8] if m<=n}))
    return dict(stats(out),histogram=counts)
def labels():
    r=defaultdict(list)
    for f in ['F8.jsonl','F8_extension.jsonl']:
        for v in read(tree/f):r[v['uid'],v['k']].append(v)
    assert len(r)==162 and len({k[0] for k in r})==72
    for k,L in r.items():
        assert len(L)==8 and {v['rep'] for v in L}==set(range(8)) and len({v['prefix'] for v in L})==1
        assert all(v['legal'] and v['mode']=='F8' for v in L)
    ret={}
    for tag,match in [('all',lambda k,t:True),('first',lambda k,t:k==1),('last',lambda k,t:k==t)]:
        ret[tag]=sensitivity([(uid,[v['Y'] for v in L]) for (uid,k),L in r.items() if match(k,L[0]['T'])])
    for name in ['SFT','A','B']:
        ret[name]=sensitivity([(x['family'],v['force']) for x,v in zip(a,y) if x['readout']==name and x['split']=='panel'])
    return ret
if __name__=='__main__':
    result=dict(natural=process('natural'),fit=process('fit'),sensitivity=labels())
    (base/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for sp in ['natural','fit']:
        R=result[sp]
        for tag in ('tight','main','distinct','loose','all_pairs'):
            v=R[tag]['pairs']
            print(sp,tag,v['n'],v['families'],np.round([v[k][0] for k in ['base','hidden','zero']],4),np.round(v['h_b'],4),np.round(v['h_zero'],4))
        if sp=='natural':
            for name in ['long','short']:print(name,R[name])
            for k,v in R['main'].items():
                print(k,{d:np.round(x,4).tolist() for d,x in v.items()})
    for k,v in result['sensitivity'].items():print(k,v['histogram'],np.round([val[0] for key,val in v.items() if key.startswith('pass')],4),np.round(v['half_disagree'],4))
