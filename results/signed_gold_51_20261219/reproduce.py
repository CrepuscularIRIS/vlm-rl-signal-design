"""Run from this folder. Requires NumPy and pandas. No network or GPU."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
out = Path(sys.argv[1]) if len(sys.argv)>1 else root/'recomputed'
out.mkdir(exist_ok=True, parents=True)
def read(name):
    return pd.read_csv(root/'data'/f'{name}.csv')
def save(name, rows):
    pd.DataFrame(rows).to_csv(out/f'{name}.csv',index=False,float_format='%.9f')

data = read('panel')
assert len(data)==data.item.nunique()==8296 and data.benchmark.nunique()==9
panel = data[data.panel1000==1]
assert len(panel)==1000
scores, changes, intervals = [], [], []
def summarize(d, name, step=51):
    keys = [f'{m}{step}_' for m in ('B','SG')]
    for key in keys:
        y, c = d[key+'correct'], d[key+'crops']
        assert y.isin([0,1]).all() and c.between(0,11).all()
        scores.append(dict(sample=name,arm=key[:-1],n=len(d),families=d.family.nunique(),
            correct=int(y.sum()),macro=100*y.groupby(d.benchmark).mean().mean(),micro=100*y.mean(),
            crops=c.mean(),total=int(c.sum()),zero=(c==0).sum(),one=(c==1).sum(),six_plus=(c>=6).sum(),
            full=(c==11).sum(),tokens=d[key+'gen_tokens'].mean(),nonanswer=(d[key+'end']!='answer').sum()))
    for (b,s), rows in d.groupby([k+'correct' for k in keys]):
        c, t = [rows[k+'crops'] for k in keys]
        changes.append(dict(sample=name,B=int(b),SG=int(s),n=len(rows),B_total=int(c.sum()),
            SG_total=int(t.sum()),saved=int(c.sum()-t.sum()),fewer=(t<c).sum(),same=(t==c).sum(),more=(t>c).sum()))
    return keys

def bootstrap(d, name, keys):
    # Keep the entire connected component of shared original images together.
    rng = np.random.default_rng(20261219)
    fam = pd.factorize(d.family)[0]
    indicators = pd.get_dummies(d.benchmark,dtype=float).to_numpy()
    diff_y,diff_c = [(d[keys[1]+k]-d[keys[0]+k]).to_numpy() for k in ('correct','crops')]
    rows = np.column_stack([indicators,indicators*diff_y[:,None],diff_c])
    p = indicators.shape[1]
    totals = np.zeros((fam.max()+1,rows.shape[1]))
    np.add.at(totals,fam,rows)
    def stats(v):
        n,y = v[:,:p],v[:,p:2*p]
        assert np.all(n>0)
        return np.column_stack([(y/n).mean(axis=1)*100, y.sum(axis=1)/n.sum(axis=1)*100,v[:,-1]/n.sum(axis=1)])
    obs = stats(totals.sum(axis=0,keepdims=True))[0]
    draws = []
    for _ in range(100):
        idx = rng.integers(len(totals),size=(100,len(totals)))
        draws.append(stats(totals[idx].sum(axis=1)))
    lo,hi = np.quantile(np.vstack(draws),[.025,.975],axis=0)
    for i,measure in enumerate(('macro_pp','micro_pp','crops')):
        intervals.append(dict(sample=name,measure=measure,delta=obs[i],lo=lo[i],hi=hi[i]))

for d,name,step in [(data,'full',51),(panel,'fixed16',16),(panel,'fixed51',51),
                    (data[data.sft_image_exact==0],'no_exact_sft_image',51),(data[data.sft_image_exact==1],'exact_sft_image',51)]:
    keys = summarize(d,name,step)
    if name in ['full','fixed16','fixed51']:
        bootstrap(d,name,keys)
for name,d in data.groupby('benchmark'):
    summarize(d,name)
save('scores',scores)
save('changes',changes)
save('intervals',intervals)

t = read('training')
assert (t[['n'+str(i) for i in range(6)]].sum(axis=1)==t.n).all()
assert np.allclose(t.reward,t.correct/t.n) and np.allclose(t.mean_crops,t.crops/t.n)
for arm,rows in t.groupby('arm'):
    assert rows.step.tolist()==list(range(1,52)) and rows.n.sum()==103936
    assert (rows.lr>0).sum()==50
    print(arm,'hours from step timers',rows.step_s.sum()/3600,'reward',rows.correct.sum()/rows.n.sum(),
          'mean crops',rows.crops.sum()/rows.n.sum())
o = read('overlap')
assert (o.oppose==o.gold_sign_wins+o.b_sign_wins+o.zero_after).all()
assert (o.sign_flips==o.gold_sign_wins+o.mix_flips).all()
print(o[o.step>1].sum().drop('step').to_string())
contrasts = []
for (g,y),l in read('length').groupby(['group','correct']):
    a,n = l.avg_z_diff,l.net_gold_diff
    assert l.start_diff.abs().max()==0
    contrasts.append(dict(group=g,correct=y,groups=len(l),short_higher=(a>0).sum(),z_gap=a.mean(),
        summed_z_gap=l.sum_z_diff.mean(),b0_gap=l.b0_diff.mean(),net_gap=n.mean(),
        short_higher_but_lower_net=((a>0)&(n<0)).sum(),lower_by_over_001=((a>0)&(n<-.01)).sum()))
save('contrast',contrasts)
dep = read('depth').groupby(['group','correct']).sum().reset_index()
for k in ('first_sum','later_avg_sum','b0_sum','first_gt_later'):
    dep[k] /= dep.paths
save('depth_means',dep.drop(columns='step').rename(columns={'first_sum':'first','later_avg_sum':'later','b0_sum':'b0'}))
print(pd.DataFrame(intervals).round(4).to_string(index=False))
