"""Offline arithmetic, no optimizer. Only valid requests. B averages nonempty eligible paths."""
import math,itertools,gzip,json,struct
from statistics import mean
from collections import defaultdict,Counter
from pathlib import Path
f32=lambda v:struct.unpack('f',struct.pack('f',v))[0]
eps=1e-6
def norm(paths,mode):
    # 'B' assumes all paths in the input are nonempty.
    u=[v for p in paths for v in p]
    if not u:return [],[],0
    mu=math.fsum(u)/len(u)
    sigma=math.sqrt(math.fsum((v-mu)**2 for v in u)/len(u))
    den=sigma+eps
    if mode=='RMS':den=math.hypot(sigma,mu)+eps
    if mode in ['shared','RMS']:den=max(den,max(map(abs,u))/5)
    out=[]
    for p in paths:
        c={'K0':mu,'B':math.fsum(u)/len(paths)/len(p)}.get(mode,0.)
        a=[(v-c)/den if abs(v-c)>4*math.ulp(1.) else 0. for v in p]
        if mode=='guard' and min(u)==max(u):a=[0.]*len(p)
        out.append(a)
    clip=[[max(-5.,min(5.,v)) for v in p] for p in out]
    return clip,out,den
modes=['K0','A','guard','B','shared','RMS']
for mode in modes:
    assert norm([],mode)[0]==[]
    for paths in [[[0.]],[[.7],[0,.7]],[[.01],[.01]],[[.7],[.70001]],[[.1,-.4],[0,.02,.3]]]:
        a,b,d=norm(paths,mode)
        if mode in ('shared','RMS'):
            assert all(abs(sum(v)-sum(p)/d)<1e-8 for v,p in zip(a,paths))
        if mode=='B':assert abs(sum(map(sum,b)))<1e-8
def run(name,file,lo,hi):
    stats=defaultdict(Counter);gcnt=Counter();pairs=[]
    for (s,u),it in itertools.groupby(map(json.loads,file),key=lambda r:(r['step'],r['uid'])):
        group=list(it)
        if s<lo or s>hi: continue
        assert len(group)==8
        gcnt['groups']+=1
        if any(r['C']==0 for r in group):gcnt['contains_zero_crop']+=1
        rows=[r for r in group if r.get('fw')]
        if not rows:continue
        paths=[r['fw']['r'] for r in rows]
        assert all(len(p)>0 and p==r['fw']['progress'] for p,r in zip(paths,rows))
        values=sum(paths,[]);gcnt['scored']+=1;gcnt['n']+=len(values)
        gcnt['mu_pos']+=sum(values)>0
        gcnt['equal']+=min(values)==max(values)
        gcnt['equal_nonzero']+=min(values)==max(values)!=0
        gcnt['nearzero']+=sum(abs(v)<1e-9 for v in values)
        good=[[i for i,r in enumerate(rows) if r['terminal']=='answer' and r['Y']==1 and int(r['C']>1)==j] for j in [0,1]]
        def diff(a):
            return mean(a[i] for i in good[0])-mean(a[i] for i in good[1])
        for mode in modes:
            tab=stats[mode];clip,before,den=norm(paths,mode)
            actual=[]
            if mode=='RMS':
                assert all(abs(sum(y)-sum(p)/den)<1e-7 for y,p in zip(clip,paths))
            tab['scale_cap_groups']+=mode in ('RMS','shared') and max(map(abs,values))/5==den
            tab['clip_groups']+=any(abs(v)>5+1e-12 for p in before for v in p)
            for r,p,c,b in zip(rows,paths,clip,before):
                t=r['fw'];base=t['base']
                adj=[f32(base+v)-base for v in c]
                if mode=='K0':assert all(abs(v-w)<1e-6 for v,w in zip(adj,t['actual_delta']))
                actual.append(adj)
                tab['sum_distorted']+=abs(sum(b)-sum(c))>1e-6
                for inc,val,pre in zip(p,adj,b):
                    tab['newpos']+=base<=0 and base+val>0
                    tab['newneg']+=base>=0 and base+val<0
                    tab['positive']+=val>0.
                    tab['premax']=max(tab['premax'],abs(pre))
                    tab['clip']+=abs(pre)>5+1e-12
                    tab['zsum']+=val;tab['sq']+=val*val
                    tab['sign_reversal']+=abs(inc)>1e-9 and inc*val<0
                    tab['flatneg']+=abs(inc)<1e-9 and val<0
                    tab['flatpos']+=abs(inc)<1e-9 and val>0
            if all(good):
                rawdiff=diff([sum(p) for p in paths]);actualdiff=diff([sum(p) for p in actual])
                tab['pairs']+=1;tab['longbetter']+=rawdiff<-1e-9
                tab['sumreverse']+=rawdiff<-1e-9 and actualdiff>1e-7
                tab['sumgap']+=actualdiff;tab['firstgap']+=diff([v[0] for v in actual])
                tab['firstwin']+=diff([v[0] for v in actual])>0
    for m,t in stats.items():
        t['rms']=math.sqrt(t.pop('sq')/gcnt['n']);t['average']=t.pop('zsum')/gcnt['n']
        for j in ['sumgap','firstgap']:t[j]/=t['pairs']
    print(name,gcnt)
    for m,t in stats.items():print(m,{k:round(v,5) for k,v in t.items()})
    return dict(data=gcnt,by_mode=stats)
if __name__=='__main__':
 d={}
 with gzip.open('../k0_pure_audit_20261220/timing/pure14.jsonl.gz') as f:d['P11_14']=run('P11_14',f,11,14)
 with open('../../hybrid_k0_eval_20261220/greedy/cost_rollouts.jsonl') as f:d['K2_51']=run('K2_51',f,2,51)
 Path('metrics.json').write_text(json.dumps(d,indent=2))
