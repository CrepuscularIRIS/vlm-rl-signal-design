"""Recompute published tables. Requires Python 3, pandas and NumPy."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

base=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--write', action='store_true')
write=parser.parse_args().write
def check(name,frame):
    if write:
        frame.to_csv(base/name,index=False,float_format='%.8f')
    else:
        pd.testing.assert_frame_equal(frame.reset_index(drop=True),pd.read_csv(base/name),check_dtype=False,atol=1e-7,rtol=1e-9)

p=pd.read_csv(base/'pilot.csv')
assert len(p)==2560 and p.item.nunique()==p.family.nunique()==128
assert p.groupby('item').family.nunique().eq(1).all() and p.groupby('item').batch.nunique().eq(1).all()
assert set(p.model)=={'Q4sft','Q8sft','I4sft','I8sft','glm-5.4'}
assert p.n.between(2,5).all() and (p.Y<=p.letter).all() and (p.letter<=p.valid).all()
modes=['full','full_mask','latest','latest_mask']
assert set(p['mode'])==set(modes) and not p.duplicated(['item','model','mode']).any()
wide=p.pivot(index=['item','bench','model'],columns='mode',values=['Y','n'])
assert wide.notna().all().all()
wide=wide[[(s,t) for t in modes for s in ['Y','n']]]
wide.columns=[t+('_correct' if s=='Y' else '_crops') for s,t in wide.columns]
wide=wide.reset_index()
pd.testing.assert_frame_equal(wide,pd.read_csv(base/'by_question.csv'))
a=wide.merge(pd.read_csv(base/'full_mask_actions.csv'),on=['item','model'],validate='1:1')
assert len(a)==640 and a.Ydelta.eq(a.full_mask_correct-a.full_correct).all()
assert a[a.same_views.eq(1)].eval('full_crops == full_mask_crops').all()
assert {879,5793}.issubset(a.query('model=="glm-5.4" and Ydelta==1 and kind=="both_stop"').item)
summaries=[];effects=[]
for panel,d,count in [('shared128',p,16),('first16',p[p.batch.eq('first16')],2),('added112',p[p.batch.eq('added112')],14)]:
    assert len(d)==8*count*5*4
    for (model,k),v in d.groupby(['model','mode']):
        assert v.groupby('bench').size().eq(count).all() and v.bench.nunique()==8
        for b,h in [('all',v),*v.groupby('bench')]:
            summaries.append([panel,model,k,b,len(h),h.Y.sum(),100*h.Y.mean(),h.n.mean(),h.valid.sum(),h.letter.sum(),h.loose.sum(),h.n.ge(3).sum(),h.n.eq(5).sum()])
    for model,h in d.groupby('model'):
        u=h.pivot(index='item',columns='mode',values='Y')
        for k in modes[1:]:
            delta=u[k]-u.full
            low,high=np.quantile(np.random.default_rng(1225).choice(delta.to_numpy(),(10000,len(delta))).mean(1),[.025,.975])
            effects.append([panel,model,k,(delta>0).sum(),(delta<0).sum(),delta.sum(),delta.mean()*100,low*100,high*100])
check('scores.csv',pd.DataFrame(summaries,columns='panel model mode bench N correct pct mean_crops valid letter loose third cap5'.split()))
check('changes.csv',pd.DataFrame(effects,columns='panel model vs_full wins losses net delta_pp low_pp high_pp'.split()))
for size,hits,suffix in [(4,4069,'4'),(8,4274,'')]:
    q=pd.read_csv(base/f'qwen{size}b_full.csv')
    shards=pd.read_csv(base/f'shards{suffix}.csv')
    assert len(shards)==77 and shards.shard.nunique()==77
    assert len(q)==q.item.nunique()==8296 and q.correct.sum()==hits and q.bench.nunique()==9
    assert shards.groupby('bench').rows.sum().eq(q.groupby('bench').size()).all()
    assert q.crops.between(0,5).all() and q.correct.isin([0,1]).all()
    assert len(p.merge(q,on=['item','family','bench'],validate='m:1'))==len(p)
    if size==4:ref=q[['item','family','bench']]
    else:pd.testing.assert_frame_equal(ref,q[['item','family','bench']])
    full=[]
    for bench,d in [('all',q),*q.groupby('bench')]:
        full.append([bench,len(d),d.correct.sum(),100*d.correct.mean(),100*d.groupby('bench').correct.mean().mean(),d.crops.mean(),d.crops.ge(2).sum(),d.crops.eq(5).sum()])
    check(f'full9{suffix}.csv',pd.DataFrame(full,columns='bench N correct micro_pct macro_pct mean_crops at_least_two cap5'.split()))
print('OK: 5 models x 128 questions x 4 conditions, 2 separate Qwen Full baselines x 8296 questions.')
