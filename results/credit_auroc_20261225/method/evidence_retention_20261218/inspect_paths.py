"""Three separate, post hoc descriptions. Never pool policy/probe protocols."""
import csv,json,gzip,hashlib
import numpy as np
from collections import Counter,defaultdict
from pathlib import Path
p=Path(__file__).resolve().parent
d=p.parents[1]/'ideaspark_run/condition-continue-credit'
def group(bits):
    if bits[-1]:return 'end'
    if any(bits[1:-1]):return 'lost'
    return 'initial_only' if bits[0] else 'never'
def dump(name,rows):
    with (p/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def filt(rows,q):return [r for r in rows if q(r)]
def report(tag,rows):
    print(tag,len(rows),len(set(r['q'] for r in rows)),dict(Counter(r['group'] for r in rows)))
    for root in [False,True]:
        sel=[r for r in rows if r['root']==root]
        print('root',root,len(sel),dict(Counter(r['group'] for r in sel)))
# Paired training logs and strict terminal labels
fw=(x for x in map(json.loads,gzip.open(d/'sg16_mentor_20261218/fw.jsonl.gz')) if x[0]=='SG')
roll=(x for x in map(json.loads,gzip.open(d/'signed_gold_8_20261218_v1/review16/raw/rollouts.jsonl.gz')) if x[0]=='SG16')
sg=[]
for x,y in zip(fw,roll,strict=True):
    arm,t,q,n,success,base,kind,g,_,delta,_=x
    assert [t,q,success,n]==y[1:5] and (delta or [])==y[6]
    if g:
        assert len(g)==n+1
        assert np.allclose(np.diff(g),y[8])
    sg.append((q,t,n,success,kind,g,y[5]))
assert len(sg)==32768
print('SG errors by terminal',Counter((end,bool(g)) for q,t,n,y,k,g,end in sg if not y))
out=[]
for threshold in [.5,.7,.9]:
    z=[]
    for q,t,n,y,k,g,end in sg:
        if not g or end!='answer' or k!='G2':continue
        a=[v>=threshold for v in g]
        z.append(dict(q=q,step=t,T=n,Y=y,root=a[0],group=group(a),g0=g[0],peak=max(g[1:]),last=g[-1]))
    if threshold==.7:
        dump('sg_g2.csv',z)
        report('G2 all wrong',filt(z,lambda r:not r['Y']))
    for success in [0,1]:
        multi=filt(z,lambda r:r['Y']==success and r['T']>=2)
        report(('multi',threshold,success),multi)
        for depth in [0,2,3,4,5]:
            for init in ['any',True,False]:
                c=Counter(r['group'] for r in multi if (not depth or depth==r['T']) and (init=='any' or r['root']==init))
                out.append(dict(threshold=threshold,Y=success,T=depth or '2+',initial=init,n=sum(c.values()),**{k:c[k] for k in ['never','initial_only','lost','end']}))
dump('sg_summary.csv',out)
# Frozen SG16, choice top1
mc=[]
for x in map(json.loads,(p.parent/'commit_attention_20261218/paths.jsonl').open()):
    if not x['T']:continue
    bits=[v==x['gold'] for v in x['top']]
    mc.append(dict(q=x['uid'],root=bits[0],group=group(bits),Y=x['Y'],valid=x['valid'],tie=min(x['margin'])==0,T=x['T']))
assert len(mc)==427
for valid in [False,True]:
    report(('SG17 valid_only',valid),filt(mc,lambda r:not r['Y'] and (not valid or r['valid'])))
for ties in [True,False]:
    report(('SG17 valid multi ties',ties),filt(mc,lambda r:not r['Y'] and r['valid'] and r['T']>=2 and (ties or not r['tie'])))
# Frozen B16. Verify F4 scores against per-draw receipts and check seed disjointness.
events=defaultdict(list)
for v in json.load(open(d/'gold_path_hypothesis_20261212/events.json')):events[v['uid'],v['rep']].append(v)
s=d/'signal_search_within_20261210'
plan={r['id']:r for r in json.load(open(s/'design.json'))}
obs={}
for old,path in [(True,d/'signal_search_rank_20261210'),(False,s)]:
    for file in (path/'expanded').glob('*.json'):
        for r in json.load(file.open())['items']:
            if r['id'] not in plan:continue
            v=plan[r['id']]
            assert v['prior_receipt']==old
            key=(r['uid'],r['rep'],r['k'])
            assert key not in obs
            obs[key]=r
assert len(obs)==len(plan)==948
states=[];examples=[]
for (u,i),seq in events.items():
    T=len(seq)
    fs=[x['after'] for x in seq]; assert T>=3
    prev=[];valid=True
    for t in range(2,T+1):
        a=obs[u,i,t]['answers']
        for side in ('pre','post'):
            assert len(a[side])==4
            valid &= all(r['valid'] for r in a[side])
        assert sum(z['Y'] for z in a['post'])==fs[t-1]
        b=sum(z['Y'] for z in a['pre']);prev.append(b)
        assert b==seq[t-1]['before']
        if t==2:assert b==fs[0]
        else:assert set(r['seed'] for r in a['pre']).isdisjoint(r['seed'] for r in obs[u,i,t-1]['answers']['post'])
    post=fs[1:-1];rep=prev[1:]
    idx=next((j for j,num in enumerate(post) if num>=3),None)
    high=any(a>=3 and b>=3 for a,b in zip(post,rep))
    typ='end_high' if fs[-1]>=3 else 'end_mid' if fs[-1]==2 else 'confirmed_loss' if high else 'no_success' if max(fs+prev)==0 else 'other'
    states.append(dict(q=u,i=i,T=T,Y=seq[0]['Y'],first=fs[0],post=','.join(map(str,post)),repeat=','.join(map(str,rep)),end=fs[-1],confirmed=high,group=typ,valid=valid,screen=idx is not None,verify=rep[idx] if idx is not None else '',peak=seq[1+idx]['k'] if idx is not None else ''))
assert len(states)==300
dump('b16.csv',states)
for y in [0,1]:
    rr=[v for v in states if v['Y']==y]
    print('B16',y,len(rr),Counter(r['group'] for r in rr),Counter(r['valid'] for r in rr))
    for typ in sorted(set(r['group'] for r in rr)):
        f=[r for r in rr if r['group']==typ]
        print(typ,len(f),len(set(v['q'] for v in f)),sum(v['first']<=1 for v in f))
    print('any earlier low end',sum(max([r['first'],*map(int,r['post'].split(','))])>=3 and r['end']<=1 for r in rr))
    print('first high fixed',sum(r['first']>=3 and r['end']<=1 for r in rr))
for y in [None,0,1]:
    sel=[v for v in states if v['screen'] and (y is None or v['Y']==y)]
    fam=defaultdict(list)
    for r in sel:fam[r['q']].append([r['verify']/4,r['end']/4,(r['end']-r['verify'])/4])
    V=np.array([np.mean(z,axis=0) for z in fam.values()])
    bs=np.random.default_rng(20261218).integers(len(V),size=(10000,len(V)))
    print('first screened',y,len(sel),len(V),np.round(V.mean(0),4),np.round(np.quantile(V[bs].mean(1),[.025,.975],axis=0),4))
for success in (0,1):
    for cut in (.5,.7,.9):
        v=Counter()
        for q,t,n,y,k,g,end in sg:
            if not g or end!='answer' or k!='G2' or n<2 or y!=success or g[0]>=cut:continue
            prior=max(g[1:-1])>=cut
            v['remain' if prior and g[-1]>=cut else 'fell' if prior else 'last_only' if g[-1]>=cut else 'never']+=1
        print('SG low-start',success,cut,v)
for sel in [[v for v in states if v['valid'] and v['Y']==0],[v for v in states if v['Y']==0]]:
    print('B16 summary',len(sel),Counter(r['group'] for r in sel),Counter((r['first']>=3,r['end']<=1) for r in sel))
    ss=[v for v in sel if v['screen']]
    print('screened',len(ss),sum(v['verify']>=3 for v in ss),sum(v['verify']>=3 and v['end']<=1 for v in ss))
    print('strong at t1 or repeated',sum((r['first']>=3 or r['confirmed']) and r['end']<=1 for r in sel))
    print('strong repeat or t1 twice',sum((r['first']>=3 and r['confirmed']) and r['end']<=1 for r in sel))
dump('cases.csv',[dict(q=u,rep=i,cut=t,position=side,seed=v['seed'],correct=v['Y'],valid=v['valid'],answer=v['text'].split('<answer>')[-1].split('</answer>')[0]) for (u,i,t),row in sorted(obs.items()) if (u,i) in [('P2:zwz2:zwz2_9386',2),('P2:zwz2:zwz2_1825',7)] for side in ('pre','post') for v in row['answers'][side]])
