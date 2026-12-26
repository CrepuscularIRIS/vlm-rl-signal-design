"""Offline re-scoring only. No model calls."""
import sys
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'retest'))
from dataset import P,G,read,opts,changes
from stats import report,out
from tokenizers import Tokenizer
import numpy as np,pandas as pd
def logodds(lp):
    assert np.all(lp<0)
    return lp-np.log(-np.expm1(lp))
tk=Tokenizer.from_file('DATA_ROOT/icml/models_sft/sft_fv2beh4kch_q3vl4b/tokenizer.json')
states={};meta={}
for f in sorted((G/'rows').glob('*.json')):
    q=read(f);u=q['uid'];s=q['gold'];n=len(q['options'])
    t=tk.encode('<answer>'+s+'</answer>',add_special_tokens=False)
    assert q['tail']==t.ids
    ii=[i for i,(a,b) in enumerate(t.offsets) if a<8+len(s) and b>8]
    meta[u]=dict(choices=n,J=len(ii),merged=int(any(t.offsets[i][0]<8 or t.offsets[i][1]>8+len(s) for i in ii)))
    if not n:
        enc=lambda v:tk.encode(v,add_special_tokens=False).ids
        same=enc('<answer>')+enc(s)==t.ids[:ii[-1]+1] and enc(s)==[t.ids[i] for i in ii]
        meta[u]['train_tokens_ok']=int(same)
    for r in q['records']:
        lp=np.array(r['per_token']);x=lp[ii]
        if n:
            j=q['options'].index(s)
            a=opts(r['opt'],j)
            ll=np.array(r['opt'])
            other=np.delete(ll,j)
            assert np.isclose(a['odds'],ll[j]-np.logaddexp.reduce(other))
            v=dict(rest=a['odds'],best=a['logmargin'],rival=other.argmax(),mean=a['lp'])
        else:
            assert r['opt']==[]
            v=dict(mean=x.mean(),token=logodds(x).mean(),weak=x.min(),first=x[0],total=x.sum(),
                   body_joint=logodds(x.sum()),exact=logodds(lp.sum()),format_sum=lp.sum())
        states[u,r['rep'],r['k']]=v
df=pd.read_csv(P/'F4.csv',float_precision='round_trip').sort_values(['uid','rep','k'])
rows=[]
for r in df.itertuples():
    u=r.uid;k=r.k
    a,b=[states[u,r.rep,j] for j in (k-1,k)]
    delta={key:b[key]-a[key] for key in a}
    assert abs(delta['mean']-r.dlog)<1e-10
    if r.mc:
        assert abs(delta['rest']-r.odds)<1e-10 and abs(delta['best']-r.logmargin)<1e-10
        delta=dict(switch=int(a['rival']!=b['rival']))
    rows.append(dict(**meta[u],**delta))
df=pd.concat([df.reset_index(drop=True),pd.DataFrame(rows)],axis=1)
assert not df.duplicated(['uid','rep','k']).any()
df.to_csv(here/'events.csv',index=False)
for tag,d in df.groupby('mc'):
    name='mc' if tag else 'short'
    scores=['dp','dlog','odds','logmargin','margin','trace'] if tag else ['dlog','dp','token','weak','first','total','body_joint','exact','format_sum','trace']
    groups=[('all',d),('same',d),('before0',d[d.before==0])]
    if tag:
        groups+=[('options'+str(k),z) for k,z in d.groupby('choices')]+[('switch'+str(int(k)),z) for k,z in d.groupby('switch')]
    else:
        groups+=[('single',d[d.J==1]),('multi',d[d.J>1]),('no_merged',d[d.merged==0]),('train_tokens',d[d.train_tokens_ok==1])]
        assert np.allclose(d[d.J==1].body_joint,d[d.J==1].token)
    for label,z in groups:
        report(name,'score_'+label,z,'rise',scores,['uid'] if label=='same' else None)
    for s in (['dp','odds','logmargin','trace'] if tag else ['dlog','token','body_joint']):
        z=d.copy()
        g=z.groupby(['uid','rep'])
        assert (g.cumcount()+2==z.k).all()
        z['next1']=g[s].shift(-1)
        z['next2']=g[s].shift(-2)
        z['back']=.75*z[s]+.25*z.next1.fillna(0)
        # The k=1 readout is absent from F4. Compute it separately for the reverse-direction control.
        prev=g[s].shift()
        for i in z.index[z.k==2]:
            u=z.at[i,'uid'];rep=z.at[i,'rep']
            a,b=states[u,rep,0],states[u,rep,1]
            if s=='dp':v=np.exp(b['mean'])-np.exp(a['mean'])
            elif s=='trace':v=np.log((.1-a['mean'])/(.1-b['mean']))
            else:
                key={'odds':'rest','logmargin':'best','dlog':'mean'}.get(s,s)
                v=b[key]-a[key]
            prev.at[i]=v
        z['forward']=z[s]*(1-.25*z.next1.notna())+.25*prev
        # Symmetric local mixtures on an interior index with both neighbors.
        z['prev_mix']=.75*z[s]+.25*prev
        z['skip']=.75*z[s]+.25*z.next2
        z['net']=z[s]+z.next1
        z['end_gain']=(z.after1>z.before).astype(int)
        report(name,'time_'+s,z,'rise',[s,'back','forward'])
        m=z[z.next1.notna()]
        for label in ['rise','end_gain']:
            report(name,'interior_'+s,m,label,[s,'back','prev_mix','net','next1'])
            report(name,'adjacent_vs_prev_'+s,m,label,['prev_mix','back'])
        h=z[z.next2.notna()]
        report(name,'adjacent_vs_skip_'+s,h,'rise',['skip','back',s])
        if tag and s in ('dp','odds','trace'):
            assert np.allclose(z.next1,z[s+'1'],equal_nan=True)
headers='tag scope label signal n pos families pos_fam neg_fam pairs auc lo hi baseline diff dlo dhi valid'.split()
a=pd.DataFrame(out,columns=headers)
assert not a.duplicated(headers[:4]).any() and a.valid.min()>0
a.to_csv(here/'competition.csv',index=False)
old=pd.read_csv(P/'delay_auc.csv')
for r in a.query('scope.str.startswith("time_") and signal=="back"').itertuples():
    tag=r.tag;scope='credit_'+r.scope[5:]
    match=old.query('tag==@tag and scope==@scope and signal=="delay25"')
    if len(match):assert np.isclose(match.auc.item(),r.auc)
print(len(a),'results',a.valid.min(),'minimum valid')
for tag,d in a[a.scope.str.startswith('score_')].groupby('tag'):
    print(tag,d.pivot(index=['scope','n','pos','families'],columns='signal',values='auc').round(3).to_string())
print(a.query('scope.str.startswith("time_")').pivot(index=['tag','scope'],columns='signal',values='auc').round(3).fillna('').to_string())
