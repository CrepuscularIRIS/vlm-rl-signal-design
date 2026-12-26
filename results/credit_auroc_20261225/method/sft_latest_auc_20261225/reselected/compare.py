from echo import *
from mass import methods
from sklearn.metrics import roc_auc_score
from collections import defaultdict
from itertools import combinations
from datetime import datetime
import warnings
warnings.filterwarnings('ignore',message='All-NaN slice encountered')
scores0=methods+['G','Log','Odds','upLog','upOdds','p','k','riskG','riskOdds','riskLagOdds','riskLagUOdds','return','abs_dp']
def pairboot(x):
 idx,n,w=boot(x)
 return idx,n,w,lambda v:w@np.bincount(idx,weights=np.asarray(v,float),minlength=n)
def bounds(v):
 lo,hi=ci(v)
 return dict(est=v[0],lo=lo,hi=hi)
def stats(f,r):
 a=bounds(f);b=bounds(r);d=bounds(r-f)
 return dict(forced=a['est'],flo=a['lo'],fhi=a['hi'],free=b['est'],rlo=b['lo'],rhi=b['hi'],delta=d['est'],dlo=d['lo'],dhi=d['hi'])
def paired_auc(x,info,scope,wt=True,match='all'):
 idx,n,w,total=pairboot(x)
 z=x[scores0].to_numpy(dtype=float)
 out=[]
 for goal in ['mis','dec','help','nz','big','y_aligned']:
    if match!='all' and goal not in ['mis','dec','help']:continue
    arrays=[];pos=[];ns=[];npairs=[];validfam=[]
    for arm in ['force','free']:
        v=x[arm].to_numpy();sel=np.abs(v)>0 if goal=='dec' else np.ones(len(x),bool)
        signed=x.sign.to_numpy()*v
        event={'nz':v!=0,'big':np.abs(v)>=.125,'help':v>0,'mis':signed<0,'dec':signed<0,'y_aligned':signed>0}[goal]
        a,b=np.where(sel&event)[0],np.where(sel&~event)[0]
        ns.append(int(sel.sum()));pos.append(len(a))
        i,j=np.repeat(a,len(b)),np.tile(b,len(a))
        if match!='all':
            h=x[match].values;ok=h[i]==h[j];i,j=i[ok],j[ok]
        npairs.append(len(i));validfam.append(len(set(idx[i])|set(idx[j])))
        if not len(i):break
        incl=x.incl.values if wt else np.ones(len(x))
        pw=1/(incl[i]*incl[j]);pw[pw==16]=252*251/(63*62)
        key=idx[i]*n+idx[j]
        def num(v):
            mat=np.bincount(key,weights=pw*v,minlength=n*n).reshape(n,n)
            if match in ['fam','path']:return w@np.diag(mat)
            return ((w@mat)*w).sum(1)
        den=num(1.)
        mat=[]
        for l,s in enumerate(scores0):
            u=z[i,l]-z[j,l];wins=(u>0)+.5*(u==0)
            val=ratio(num(wins),den)
            if match=='all' and np.all(incl==1) and s in ['echoG','Odds','u']:
                assert np.isclose(val[0],roc_auc_score(event[sel],z[sel,l]))
            mat.append(val)
        arrays.append(np.array(mat))
    if len(arrays)<2:continue
    for l,s in enumerate(scores0):
        f,r=[a[l] for a in arrays]
        dd=r-arrays[1][scores0.index('amountG')]
        vs_odds=r-arrays[1][scores0.index('Odds')]
        out.append(dict(**info,scope=scope,match=match,target=goal,score=s,n_force=ns[0],n_free=ns[1],pos_force=pos[0],pos_free=pos[1],pairs_f=npairs[0],pairs_r=npairs[1],nfam_f=validfam[0],nfam_r=validfam[1],**stats(f,r),dG=dd[0],dGlo=ci(dd)[0],dGhi=ci(dd)[1],d_odds=vs_odds[0],valid=sum(np.isfinite((r-f)[1:]))))
 return out
def mass_stats(x,info,scope):
 idx,n,w,total=pairboot(x);out=[]
 wt=1/x.incl
 for target in ['L','mis','help','neg_mass','abs']:
    vals={}
    for s in methods:
        a=[]
        for arm in ['force','free']:
            v=x[arm]
            t={'L':v,'mis':x.sign*v<0,'help':v>0,'neg_mass':np.maximum(-x.sign*v,0),'abs':np.abs(v)}[target]
            a.append(ratio(total(wt*x[s]*t),total(wt*x[s])))
        vals[s]=np.array(a)
    for s,z in vals.items():
        for base in ['one','amountG','u']:
            t=z-vals[base]
            out.append(dict(**info,scope=scope,metric=target,n=len(x),fam=n,score=s,baseline=base,raw_f=z[0,0],raw_r=z[1,0],**stats(*t)))
 return out
def summarize(x,info,scope):
 idx,n,w,total=pairboot(x);out=[]
 for arm in ['force','free']:
    assert np.allclose(x[arm],x[arm+'_real_y']-x[arm+'_swap_y'])
    assert np.allclose(x[arm],(x[arm+'_pa']+x[arm+'_pb'])/2)
    assert np.allclose(x[arm],(x[arm+'_ra']+x[arm+'_rb'])/2)
 def avg(v):return ratio(total(v/x.incl),total(1/x.incl))
 for m in ['L','mis','help','harm','tie','big','Y_direction','invalid_gap']+[s+'_'+k for s in ['real','swap'] for k in ['y','steps','more','bad']]:
    a=[]
    for arm in ['force','free']:
        v=x[arm];t={'L':v,'mis':x.sign*v<0,'help':v>0,'harm':v<0,'tie':v==0,'big':v.abs()>=.125,'Y_direction':x.sign*v,'invalid_gap':x[arm+'_real_bad']-x[arm+'_swap_bad']}
        if m in t:t=t[m]
        else:t=x[arm+'_'+m]
        a.append(avg(t))
    out.append(dict(**info,scope=scope,n=len(x),fam=n,metric=m,**stats(*a)))
 return out
def stability(x,info,scope):
 out=[]
 for label,a,b in [('cross',x.force,x.free),('oldforce',x.L,x.force)]+[(arm+h, x[arm+'_'+h+'a'],x[arm+'_'+h+'b']) for arm in ['force','free'] for h in ['p','r','h']]:
    out.append(dict(**info,scope=scope,label=label,n=len(x),both_dec=sum((a*b)!=0),same=sum(a*b>0),flip=sum(a*b<0),both_tie=sum((a==0)&(b==0)),corr=a.corr(b),agree=(a*b>0).sum()/max(1,(a*b!=0).sum()),same_half=.5+.5*np.sign(a*b).mean()))
 return out
def sel(x,info):
 i,n,w,total=pairboot(x)
 out=[]
 for m in ['gate','pos','s']:
    q=x[x[m+'_pick']].sort_values('path')
    a=x[x.gate_pick].sort_values('path')
    assert list(q.path)==list(a.path)
    i,n,w,total=pairboot(a)
    for arm in ['force','free']:
        after=q.sign*q[arm];before=a.sign*a[arm]
        ma=after.to_numpy()<0;mb=before.to_numpy()<0
        den=total(np.ones(len(a)));base=total(mb)/den;curr=total(ma)/den;assert np.isclose(curr[0],ma.mean())
        out.append(dict(**info,score=m,arm=arm,n=len(a),pos=sum(q[arm]>0),neg=sum(q[arm]<0),tie=sum(q[arm]==0),L=q[arm].mean(),mis=ma.mean(),d_mis=(curr-base)[0],lo=ci(curr-base)[0],hi=ci(curr-base)[1],fix=sum(mb&~ma),hurt=sum(ma&~mb)))
 return out
def main():
 d=read_l();u=read('endpoints.csv');a=[];b=[];c=[];e=[];f=[]
 for model,g in u.groupby('mode'):
    q=d.merge(g,on='id',validate='1:1')
    assert len(q)==226 and np.all(q[q.k==4].force==q[q.k==4].free)
    for y,t in q.groupby('y'):
        info=dict(reader=model,y=y)
        f+=sel(t,info)
        for scope,x in [('old_open',t[t.gate_pick&(t.k<4)]),('old',t[t.gate_pick]),('open',t[t.k<4]),('all',t),('raw_open',t[t.k<4].assign(incl=1.)),('long',t[t.k<=2]),('zwz_open',t[(t.source=='ZwZ2')&(t.k<4)]),('more_orig',t[t.depth>t.k+1]),('old_long',t[t.gate_pick&(t.k<=2)])]:
            a+=paired_auc(x,info,scope)
            if scope=='open':
                for m in ['path','k']:a+=paired_auc(x,info,scope,match=m)
            b+=summarize(x,info,scope)
            c+=mass_stats(x,info,scope)
            e+=stability(x,info,scope)
 for name,rows in [('auc',a),('summary',b),('weights',c),('repeat',e),('picks',f)]:
    pd.DataFrame(rows).to_csv('paired_'+name+'.csv',index=False)
    print(name,len(rows),flush=True)
if __name__=='__main__':main()
