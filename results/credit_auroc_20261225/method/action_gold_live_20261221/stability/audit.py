from pathlib import Path
import json,gzip
from collections import defaultdict
import pandas as pd
import numpy as np
from guard import field_credit,rms_control
p=Path(__file__).resolve().parent
rows=[];groups=defaultdict(list)
for line in gzip.open(p.parent/'observation_audit/records.gz'):
    arm,s,i,q,kind,y,c,term,n,pol,proc,ex,turns,category,gold,ans,status,stock,delta,box,source,r,z,saved=json.loads(line)
    rows.append((arm,s,i,q,q.split(':')[1],term,c,n,pol,y))
    if arm!='A' or not z:continue
    assert pol>0 and not ex and len(z)==len(r)==len(box)==len(source)==c
    for t,(b,h,u,v) in enumerate(zip(box,source,r,z),1):
        bz,sz=field_credit(v,b,h,t)
        groups[q].append([s,i,q,q.split(':')[1],t,c,b,h,pol,u,v,bz,sz])
frame=pd.DataFrame(rows,columns='arm step i q b term c n pol y'.split())
assert len(frame)==42*2048*2 and (frame.groupby(['arm','q']).size()==8).all()
assert not frame.duplicated(['arm','step','i']).any()
failed=frame[(frame.term=='length')&(frame.c==0)]
assert (failed.n==640).all() and (failed.pol==0).all()
parts=[]
for vs in groups.values():
    alt=rms_control([v[9] for v in vs])
    parts.extend([v+[w] for v,w in zip(vs,alt)])
d=pd.DataFrame(parts,columns='step i q b t c box src pol r z cap sz rms'.split())
assert (d.cap.abs()*d.box<=20*d.z.abs()+1e-10).all()
assert (d.loc[d.src>0,'sz']==d.loc[d.src>0,'z']).all()
assert (d.loc[d.box<=20,'cap']==d.loc[d.box<=20,'z']).all()
d['both']=d.rms*np.minimum(1,20/d.box)
d['sharpo_factor']=(d.groupby(['step','i']).box.transform('mean')/d.box).clip(.25,4)
d['sharpo']=d.z*d.sharpo_factor
assert (d.loc[d.c==1,'sharpo']==d.loc[d.c==1,'z']).all()
d['nmask']=d.box+d.src
paths=d.groupby(['step','i'],sort=False)
assert (paths.cumcount()+1==d.t).all()
d['sent']=.25*d.z*np.minimum(d.nmask,paths.nmask.shift().fillna(0))
d['delay']=d.z+(paths.sent.shift(-1).fillna(0)-d.sent)/d.nmask
assert np.allclose((d.nmask*(d.delay-d.z)).groupby([d.step,d.i]).sum(),0,atol=1e-10)
assert np.allclose(d.loc[d.c==1,'z'],d.loc[d.c==1,'delay'])
summ=[];sim=[]
for source in ['mme+vp','zwz2','all']:
    b={'mme+vp':['mme','vp'],'zwz2':['zwz2'],'all':['mme','vp','zwz2']}[source]
    for lo,hi in [(1,8),(9,16),(17,19),(20,21),(22,24),(25,32),(33,42),(1,42)]:
        x=d[d.b.isin(b)&d.step.between(lo,hi)]
        a=x[x.t==1];l=a[a.box>20]
        ff=failed[failed.b.isin(b)&failed.step.between(lo,hi)]
        summ.append(dict(source=source,lo=lo,hi=hi,scored=len(a),long=len(l),single_long=sum(l.c==1),
                         first_p50=a.box.median(),first_p99=a.box.quantile(.99),
                         first_max=a.box.max(),saturated=sum(a.z.abs()>=5),
                         A_len0=sum(ff.arm=='A'),B0_len0=sum(ff.arm=='B0')))
        for scope,g in [('first',a),('first_long',l),('all',x)]:
            if not len(g):continue
            ratio=(abs(g.cap)*g.box/g.pol).sum()/(abs(g.z)*g.box/g.pol).sum()
            for mode in ['z','cap','rms','both','delay','equal_mean','sharpo']:
                vs=g.z*ratio if mode=='equal_mean' else g[mode];other=g.sz if mode in ('cap','equal_mean','sharpo') else g.rms if mode=='both' else vs
                h=vs.abs()*g.box/g.pol
                sim.append(dict(source=source,lo=lo,hi=hi,scope=scope,mode=mode,n=len(g),
                                sat=sum(abs(vs)>=5-1e-10),mean_box=h.mean(),coef=ratio if mode=='equal_mean' else 1.,p99_box=h.quantile(.99),max_box=h.max(),
                                sum_source=(other.abs()*g.src/g.pol).sum(),sum_box=h.sum()))
out=pd.DataFrame(summ);v=pd.DataFrame(sim)
out.to_csv(p/'windows.csv',index=False);v.to_csv(p/'variants.csv',index=False)
case=d[(d.step==31)&d.q.str.contains('18316')&(d.b=='mme')].copy()
assert len(case)==6 and (case.z==5).all() and (case.c==1).all()
for k in ['z','cap','rms','both','delay','sharpo']:case[k+'_mass']=case[k]*case.box/case.pol
case.to_csv(p/'case.csv',index=False)
step=[]
for k,g in d[(d.b!='zwz2')&(d.t==1)].groupby('step'):
    a=frame[(frame.arm=='A')&(frame.step==k)&(frame.b!='zwz2')]
    step.append(dict(step=k,n=len(a),scored=len(g),lt0=sum((a.term=='length')&(a.c==0)),long=sum(g.box>20),long_rate=(g.box>20).mean(),max_box=g.box.max(),sat=sum(abs(g.z)==5)))
pd.DataFrame(step).to_csv(p/'steps.csv',index=False)
print('all',len(frame),'turns',len(d))
print(out.query("source=='mme+vp'").to_string(index=False))
print(v.query("source=='mme+vp' and lo==33 and scope=='first'").round(5).to_string(index=False))
print(case[['i','box','z_mass','cap_mass','rms_mass','both_mass','delay_mass']].round(4).to_string(index=False))

a=frame[(frame.arm=='A')&(frame.step>=33)&(frame.b!='zwz2')].copy()
a['trunc0']=(a.term=='length')&(a.c==0)
t=a.groupby('q').agg(N=('y','size'),trunc0=('trunc0','sum'),success=('y','sum'))
assert (t.N==8).all()
print('late MME VP',len(a),'first_truncations',int(t.trunc0.sum()),'same_G8_has_success',int(t[t.success>0].trunc0.sum()),'entire_G8_zero_crop_length',int((t.trunc0==8).sum()))
print('late MME VP length-adjusted')
x=d[(d.step>=33)&(d.b!='zwz2')&(d.t==1)&(d.box>20)]
print('unchanged SHARPO factor',int((x.sharpo_factor==1).sum()),len(x),'larger',int((x.sharpo_factor>1).sum()))
print('first8 MME VP all turns above 20',sum((d.step<=8)&(d.b!='zwz2')&(d.box>20)))
