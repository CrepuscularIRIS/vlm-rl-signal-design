from echo import *
from grade import C,g,judge,tok,gzip,json,Counter
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
from datetime import datetime
from subprocess import run
old=Path('../gold_location_20261224/records')
import os
root=Path(os.environ.get('RECEIPT_ROOT','balanced/records'))
@lru_cache(maxsize=110)
def traj(f):
 return json.load(gzip.open(C/'soft_anchor_s2_independent_20261208/traces'/f))
def box(z,boxes):
 s=g.caption_env.resolve_source(z.get('source'),len(boxes))
 assert s>=0
 return list(g.caption_env.executed_box(z['bbox'],boxes[s],tuple(map(int,boxes[0][2:])),g.caption_env.MIN_CROP_PX))
def parse(v,n,force):
 pre=g.pref(n+1) if v.get('pre') else ''
 avail=['original_image']+['observation_'+str(k+1) for k in range(n)]
 z,err=g.parse(pre+g.txt(v),n,avail,force)
 return z,err
def process(mode,base=root):
 c=Counter();rows=[];out=[];seen=set()
 for a in read_l().itertuples():
    dest=base/mode/(a.id+'.json')
    if not dest.exists():continue
    t=traj(a.file)[a.rep];assert t['rep']==a.rep
    b=t['boxes'][:a.k+1]
    p=json.loads((old/'prop'/(a.id+'.json')).read_text())['res']
    orig=json.loads((old/'read'/(a.id+'.json')).read_text())['meta']
    d=json.loads(dest.read_text())
    assert d['id']==a.id and len(d['keys'])==len(p)==8
    bb={};done={}
    for j,(v,m,key) in enumerate(zip(p,orig,d['keys'])):
        z,err=parse(v,a.k,False);assert not err
        if mode=='sft':assert key==m['key']
        if z['kind']=='answer':
            assert m['kind']=='stop'
            if mode=='actor':
                assert key=='done'+str(j)
                done[key]=int(judge('G2',z.get('answer'),a.gold))
                continue
            bb[key]=b
        else:
            b0=b+[box(z,b)]
            if key in bb:assert bb[key]==b0
            bb[key]=b0
    seq={};count=Counter()
    for r in d['res']:
        k=r['key'];arm=r['arm'];rep=r['rep'];acts=r['trace']
        q=bb[k].copy();assert len(q)==r['base']+1 and 0<=rep<4
        assert len(acts)==len(r['boxes'])+1 and len(q)+len(r['boxes'])<=6
        flag=arm=='force'
        if flag:assert len(acts)==1
        assert (arm,k,rep) not in seq
        for step,v in enumerate(acts):
            n=len(q)-1
            assert v['pre']==(flag or n==5)
            assert (arm,v['seed']) not in seen
            seen.add((arm,v['seed']))
            z,err=parse(v,n,flag)
            c['steps']+=1;c['tokens']+=len(v['ids'])
            if step<len(acts)-1:
                assert not err and z['kind']=='grounding' and v['finish']=='stop'
                badd=box(z,q);assert badd==r['boxes'][step]
                q.append(badd)
        end='length' if v['finish']!='stop' else 'invalid' if err or z.get('kind')!='answer' else 'answer'
        assert end==r['end'],(a.id,r['end'],end,err)
        y=int(end=='answer' and judge('G2',z.get('answer'),a.gold))
        seq[arm,k,rep]=(y,len(acts)-1,int(end!='answer'),acts[0]['seed'])
        c[arm+'_'+end]+=1
    assert len(seq)==4*(len(bb)+sum(len(v)<6 and k!='stop' for k,v in bb.items()))
    A=np.zeros((2,8,4,3))
    for j,k in enumerate(d['keys']):
        for h,arm in enumerate(['force','free']):
            for rep in range(4):
                if k in done:v=(done[k],0,0,-1)
                else:
                    use='force' if k=='stop' or len(bb[k])==6 else arm
                    v=seq[use,k,rep]
                    assert v[3]==seq['force',k,rep][3]
                A[h,j,rep]=v[:3]
                out.append(dict(mode=mode,id=a.id,j=j,arm=arm,rep=rep,y=v[0],extra=v[1],invalid=v[2],seed=v[3],stop=orig[j]['kind']=='stop',k=a.k))
    if a.k==4:assert np.array_equal(A[0],A[1])
    row=dict(mode=mode,id=a.id)
    for h,arm in enumerate(['force','free']):
        y=A[h,:,:,0];gap=lambda ar:ar[:len(ar)//2].mean()-ar[len(ar)//2:].mean()
        row[arm]=gap(y)
        for name,arr in [('pa',y[[0,1,4,5]]),('pb',y[[2,3,6,7]]),('ra',y[:,:2]),('rb',y[:,2:]),('ha',y[[0,1,4,5],:2]),('hb',y[[2,3,6,7],2:])]:
            row[arm+'_'+name]=gap(arr)
        for side,z in [('real',A[h,:4]),('swap',A[h,4:])]:
            for metric,ar in [('y',z[:,:,0]),('more',z[:,:,1]>0),('steps',z[:,:,1]),('bad',z[:,:,2])]:
                row[arm+'_'+side+'_'+metric]=ar.mean()
    rows.append(row)
 print(mode,len(rows),c,flush=True)
 return pd.DataFrame(rows),pd.DataFrame(out)
def verify():
 run(['sha256sum','--quiet','-c','inputs.sha256'],check=True)
 for f in [root,old]:run(['sha256sum','--quiet','-c','hashes.sha256'],cwd=f,check=True)
 exits={p.stem:int(p.read_text().strip()) for p in root.glob('*.exit')}
 if 'repair' in exits:
    assert exits['repair']==0 and exits['actor2']==1 and exits['run']==1
    assert 'Expected a cached item' in (root/'actor2.log').read_text() and 'ok' in (root/'repair.log').read_text()
    assert all(exits[m+str(i)]==0 for m in ['actor','sft'] for i in range(4) if (m,i)!=('actor',2))
    assert (root/'prompt_check.exit').read_text().strip()=='0'
 else:assert len(exits)==9 and all(v==0 for v in exits.values())
 assert all(len(list((root/t).glob('*.json')))==200 for t in ['sft','actor'])
 log=(root/'run.log').read_text()
 for f in ('cont.py','env.sh','gpu.py','run.sh','PLAN.zh.md'):
    assert sha256((root.parent/f).read_bytes()).hexdigest() in log
 dt=lambda p:datetime.fromisoformat((root/('gpu.'+p)).read_text().strip())
 secs=(dt('end')-dt('start')).total_seconds()
 extra=0
 if 'repair' in exits:
    repair=lambda s:datetime.fromisoformat((root/('repair.'+s)).read_text().strip())
    extra=max(0,(repair('end')-dt('end')).total_seconds())
 print('wall',secs+extra,'gpu-hours upper bound',secs/900+extra/3600)
if __name__=='__main__':
 verify()
 z,r=zip(*(process(m) for m in ['sft','actor']))
 x=pd.concat(z);y=pd.concat(r)
 assert x.shape[0]==400 and len(y)==25600
 x.to_csv('endpoints.csv',index=False);y.to_csv('outcomes.csv.gz',index=False)
 print('verified')
