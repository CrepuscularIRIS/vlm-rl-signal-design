from audit import *
import numpy as np
d=pd.read_csv(out/'turns.csv')
d['fresh']=d.novel.gt(0).astype(int)
d['inside']=1-d.fresh
d['inside_root']=d.inside*(1-d.obs)
d['fresh_root']=d.fresh*(1-d.obs)
d['obs_post']=d.obs*d.zoom
d['actions']=1
d['unfinished']=((d.before!='full')&(d.t>1)).astype(int)
d['miss']=(d.unseen.gt(0)&(d.t>1)).astype(int)
fields=['actions','fresh','inside','inside_root','fresh_root','obs','newtouch','new90','gain','finish','improved','repeat','zoom','obs_post','switch_gain']
def group(f,keys,file):
    a=f.groupby(keys)
    z=a[fields].sum()
    z['families']=a.family.nunique()
    z['questions']=a.uid.nunique()
    z.to_csv(out/(file+'.csv'))
    print(z.to_string())
group(d[d.miss.eq(1)],['arm','stage'],'unseen')
group(d[d.unfinished.eq(1)],['arm','stage'],'incomplete')
group(d[d.miss.eq(1)],['arm','bench','stage'],'benchmark')
x=p.loc[list(refs)].copy()
x['common_fail']=(x.Bn.gt(0)&x.Kn.gt(0)&x.Bhit.gt(1)&x.Khit.gt(1))
for a in ['K','B']:
    x[a+'cont']=x[a+'n'].gt(1).astype(int)
    x[a+'extra']=x[a+'n']-1
    for h in (2,5,11):
        x[a+'h'+str(h)]=x[a+'hit'].le(h).astype(int)
x=x[x.common_fail]
print('paired subset',len(x),x.family.nunique())
def compare(x,cols,n):
    rng=np.random.default_rng(20261221)
    z=x.groupby('family')
    g=z.size().to_numpy()
    idx=rng.integers(0,len(g),size=(5000,len(g)))
    rows=[]
    for col in cols:
        delta=(x['K'+col]-x['B'+col]).groupby(x.family).sum().to_numpy()
        lo,hi=np.quantile(delta[idx].sum(1)/g[idx].sum(1),[.025,.975])
        rows.append(dict(metric=col,n=len(x),families=len(g),Btotal=x['B'+col].sum(),Ktotal=x['K'+col].sum(),
                         diff=delta.sum()/len(x),lo=lo,hi=hi))
    tab=pd.DataFrame(rows)
    tab.to_csv(out/(n+'.csv'),index=False)
    print(tab)
compare(x,['cont','extra','h2','h5','h11','y'],'paired_first')
# Only compare the same previously unseen targets, at the same time, when both selected another view.
rows=[]
for u,x in refs.items():
    b,k=paths[u]['B51']['b'],paths[u]['K']['b']
    for i in range(1,min(len(b),len(k))):
        left=[r for r in x['refs'] if not any(inter(z,r) for z in b[:i]+k[:i])]
        if not left:continue
        row=dict(uid=u,family=p.at[u,'family'],t=i+1,bench=x['benchmark'])
        for a,boxes in [('B',b),('K',k)]:
            W,H=x['image_size']
            box=boxes[i]
            row[a+'area']=area(box)/(W*H)
            row[a+'dist']=min(np.hypot((box[0]+box[2]-r[0]-r[2])/(2*W),
                                       (box[1]+box[3]-r[1]-r[3])/(2*H)) for r in left)
            row[a+'fresh']=int(novelty(boxes[i],boxes[:i])>0)
            row[a+'touch']=int(any(inter(boxes[i],r)>0 for r in left))
            row[a+'hit']=int(any(cover(boxes[i],r)>=.9 for r in left))
        rows.append(row)
w=pd.DataFrame(rows)
w.to_csv(out/'common.csv',index=False)
print(w.groupby(['t']).sum(numeric_only=True).assign(n=w.groupby('t').size()))
compare(w,['fresh','touch','hit','area','dist'],'paired_actions')
s=pd.read_csv(out/'suffix.csv')
z=s[s['first']!='full'].copy()
z['cont']=z.n.gt(0)
z['done']=z.hit.lt(99)
z['also']=z.done&z.y.eq(1)
q=z.groupby(['uid','arm'])[['cont','done','also','y']].sum().unstack(1)
q.to_csv(out/'k8_per_history.csv')
print(pd.crosstab(q.done.B16.gt(0),q.done.SG16.gt(0)))
f=q[(q.done==0).all(axis=1)]
print(f.sum(),len(f[(f.cont==8).all(axis=1)]),f[(f.cont==8).all(axis=1)].sum())
print(d.query('arm=="K" and unseen>0 and t>1').groupby('stage').agg({'uid':'nunique','family':'nunique'}))

# Raw last-turn references (only one annotated target, possibly other contextual objects).
mentions=[]
for u,x in refs.items():
    if len(x['refs'])!=1:continue
    r=x['refs'][0]
    for a in ['B51','K']:
        b=paths[u][a]
        if b['end']!='answer':continue
        nums=set(map(int,re.findall(r'\bobservation_(\d+)\b',b['t'][-1],re.I)))
        if not nums or min(nums)<1 or max(nums)>len(b['b']):continue
        mentions.append(dict(arm=a,uid=u,bench=x['benchmark'],family=p.at[u,'family'],n=b['n'],y=b['y'],
            cited=str(sorted(nums)),any_touch=int(any(inter(v,r)>0 for v in b['b'])),
            cite_touch=int(any(inter(b['b'][i-1],r)>0 for i in nums)),answer=b['t'][-1]))
m=pd.DataFrame(mentions)
m.to_csv(out/'cited.csv',index=False)
print(m.groupby(['arm','any_touch','cite_touch']).y.agg(['size','sum']))
for name,h in [('second',w[w.t==2]),('later',w[w.t>=3])]:
    compare(h,['fresh','touch','hit','area','dist'],'paired_'+name)
    print(h.bench.value_counts())
print(d.query('arm=="K" and t==2 and before=="zero"').groupby(['fresh','obs','touch'])[['actions','gain','finish','y']].sum())
print(d.query('arm=="K" and t>=2').groupby(['before','obs'])[['actions','older','prev_seen','mentions_parent','parent90','keep90','zoom','switch_gain','switch_touch']].sum().to_string())

a=D/'signed_gold_8_20261218_v1/recovery16'
bank={}
for x in lines(a/'refs/sc_ab_20261204T164351Z/eval16/results/B.jsonl'):
    if x['arm']=='K':bank['B16',x['uid'],x['rep']]=[t['text'] for t in x['turns']]
for f in (a/'eval16/eval16/SGStep16').glob('*.json'):
    x=read(f)
    for t in x['draws']:bank['SG16',x['uid'],t['draw']]=t['text']
rows=[]
for v in z.itertuples():
    if v.n==0:continue
    t=bank[v.arm,v.uid,v.draw][0]
    a0=re.search(r'Step\s+\d+\s*\|\s*(\w+)',t,re.I)[1].lower()
    src=json.loads(t.split('<grounding>')[-1].split('</grounding>')[0])['source']
    rows.append(dict(uid=v.uid,arm=v.arm,draw=v.draw,behavior=a0,source=src,y=v.y,
                    second_hit=int(v.hit==2),finish=int(v.hit<99),text=t))
u=pd.DataFrame(rows)
u.to_csv(out/'second.csv',index=False)
print(u.query('uid=="vstar:15"').groupby(['arm','behavior','source'])[['second_hit','finish','y']].agg(['sum','size']))
for arm,sub in u.groupby('arm'):
    g=sub.groupby(['uid','behavior','source'])
    b=g.agg(n=('y','size'),mixed=('y','nunique'),var=('finish','nunique'),two=('second_hit','nunique')).query('n>=2')
    print(arm,b.groupby('uid').max().gt(1).sum())

