"""Same observed history. Compare two real proposals by scores fixed independently of the outcome."""
from k8 import *
def compare(dest):
 o=read(dest/'outcomes.csv.gz')
 o=o[(o.j<4)&~o.stop&(o.k<4)]
 raw=read('../gold_location_20261224/action_grades.csv').query('j<4 and kind=="crop"')[['id','j','key','y']].rename(columns={'y':'old_sft'})
 z=o.pivot(index=['id','j'],columns=['mode','arm','rep'],values='y').sort_index().sort_index(axis=1)
 a=raw.merge(z.index.to_frame(index=False),validate='1:1')
 a=a.sort_values(['id','j']).reset_index(drop=True)
 assert all(a.set_index(['id','j']).index==z.index)
 for mode in ['sft','actor']:
    for arm in ['force','free']:
        score=mode+'_'+arm
        m=z[mode,arm].values
        a[score]=m.mean(1)
        a[score+'_a']=m[:,:2].mean(1)
        a[score+'_b']=m[:,2:].mean(1)
 a=a.merge(read_l()[['id','fam','p','u','gate_pick','k']],validate='m:1')
 res=[]
 ab=a.merge(a,on=['id','fam'],suffixes=('_l','_r')).query("j_l<j_r & key_l!=key_r")
 for name,x in [('open',ab),('gate',ab[ab.gate_pick_l])]:
    for label,cols in [('actor_free',['p','u','old_sft','sft_force','sft_free','actor_force']),('actor_force',['p','u','old_sft','sft_force','sft_free']),('actor_free_b',['actor_free_a','actor_force_a']),('sft_free_b',['sft_free_a','sft_force_a'])]:
        t=x[x[label+'_l']!=x[label+'_r']];sg=np.sign(t[label+'_l']-t[label+'_r'])
        idx,n,w=boot(t)
        for key in cols:
            v=sg*(t[key+'_l']-t[key+'_r'])
            a0=.5+.5*np.sign(v)
            r=ratio(w@np.bincount(idx,weights=a0),w@np.bincount(idx))
            res.append(dict(name=name,label=label,score=key,windows=t.id.nunique(),families=n,possible=len(x),pairs=len(t),ties=(v==0).mean(),rank=r[0],lo=ci(r)[0],hi=ci(r)[1]))
 d=pd.DataFrame(res);d.to_csv(dest/'actions.csv',index=False)
 print(d.query("name=='open' and label=='actor_free'").round(3).to_string(index=False))
if __name__=='__main__':compare(Path(sys.argv[1]) if len(sys.argv)>1 else Path('.'))
