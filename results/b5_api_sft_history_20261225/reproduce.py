"""Recompute the four conditions from anonymized scores (Python 3 + pandas, numpy)."""
from pathlib import Path
import argparse
import pandas as pd
import numpy as np

root = Path(__file__).resolve().parent
write = argparse.ArgumentParser()
write.add_argument('--write', action='store_true')
write = write.parse_args().write
p = pd.read_csv(root/'pilot.csv')
q = pd.read_csv(root/'qwen8b_full.csv')
actions = pd.read_csv(root/'full_mask_actions.csv')
shards = pd.read_csv(root/'shards.csv')
assert len(shards)==77 and shards.shard.nunique()==77
assert len(q)==q.item.nunique()==8296 and q.correct.sum()==4274 and q.bench.nunique()==9
assert shards.groupby('bench').rows.sum().eq(q.groupby('bench').size()).all()
assert q.crops.between(0,5).all() and q.correct.isin([0,1]).all()
assert len(p)==1088 and p.family.nunique()==p.item.nunique()==128
assert len(p.merge(q,on=['item','family','bench'],validate='m:1'))==len(p)
assert p.n.between(2,5).all() and (p.Y<=p.letter).all() and (p.letter<=p.valid).all()
modes = ['full','full_mask','latest','latest_mask']
assert set(p['mode'])==set(modes) and not p.duplicated(['item','model','mode']).any()
wide = p.pivot(index=['item','bench','model'],columns='mode',values=['Y','n'])
assert wide.notna().all().all()
wide = wide[[(s,t) for t in modes for s in ['Y','n']]]
wide.columns = [t+('_correct' if s=='Y' else '_crops') for s,t in wide.columns]
pd.testing.assert_frame_equal(wide.reset_index(),pd.read_csv(root/'by_question.csv'))
a=wide.reset_index().merge(actions,on=['item','model'],validate='1:1')
assert len(a)==272 and a.Ydelta.eq(a.full_mask_correct-a.full_correct).all()
assert set(a.query('model=="glm-5.4" and Ydelta!=0 and kind=="both_stop"').item)=={879,5793}
api=set(p.loc[p.model=='glm-5.4','item'])
assert len(api)==16
summaries=[]
effects=[]
for name,d in [('shared16',p[p.item.isin(api)]),('sft128',p[p.model!='glm-5.4'])]:
    for (m,k),v in d.groupby(['model','mode']):
        assert v.groupby('bench').size().eq(2 if name=='shared16' else 16).all()
        assert v.bench.nunique()==8
        for b,h in [('all',v),*v.groupby('bench')]:
            summaries.append([name,m,k,b,len(h),h.Y.sum(),100*h.Y.mean(),h.n.mean(),h.valid.sum(),h.letter.sum(),h.loose.sum(),h.n.ge(3).sum(),h.n.eq(5).sum()])
    for m,h in d.groupby('model'):
        u=h.pivot(index='item',columns='mode',values='Y')
        for k in modes[1:]:
            delta=u[k]-u.full
            effects.append([name,m,k,(delta>0).sum(),(delta<0).sum(),delta.sum()])
s=p.query('model!="glm-5.4"').groupby(['item','mode']).Y.mean().unstack()
for k in modes[1:]:
    x=(s[k]-s.full).to_numpy()*100
    interval=np.quantile(np.random.default_rng(1225).choice(x,(10000,128)).mean(1),[.025,.975])
    print(k, 'pp', x.mean(), interval)
full=[]
for bench,d in [('all',q),*q.groupby('bench')]:
    full.append([bench,len(d),d.correct.sum(),100*d.correct.mean(),100*d.groupby('bench').correct.mean().mean(),d.crops.mean(),d.crops.ge(2).sum(),d.crops.eq(5).sum()])
for file,rows,cols in [
 ('scores.csv',summaries,'panel model mode bench N correct pct mean_crops valid letter loose third cap5'),
 ('changes.csv',effects,'panel model vs_full wins losses net'),
 ('full9.csv',full,'bench N correct micro_pct macro_pct mean_crops at_least_two cap5')]:
    content=pd.DataFrame(rows,columns=cols.split()).to_csv(index=False,float_format='%.7f')
    if write:
        (root/file).write_text(content)
    else:
        assert (root/file).read_text()==content
print('OK: 1,088 pilot scores, 272 four-way comparisons, 8,296 separate Full baseline scores.')
