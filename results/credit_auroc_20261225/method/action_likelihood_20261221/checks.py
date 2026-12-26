from analyze import *
from sklearn.metrics import roc_auc_score
for tag in sys.argv[1:] or ['S','B']:
 d=pd.read_csv(tag+'_rows.csv')
 auc=pd.read_csv(tag+'_auc.csv')
 assert d.i.nunique()==len(d)==(383 if tag=='B' else 206)
 for a in auc.query("group=='all'").itertuples():
  assert abs(roc_auc_score(d[a.label],d[a.score])-a.auc)<1.e-12
 for name in ('full','box','cap'):
  assert (d['n_'+name]>0).all()
  assert np.allclose(d[name],d[name+'_real']-d[name+'_blur'])
 if tag=='S':
  for lbl,s0,s1 in [('touch',.580,.552),('shift',.530,.545)]:
   assert round(roc_auc_score(d[lbl],d.raw),3)==s0
   assert round(roc_auc_score(d[lbl],d.neutral),3)==s1
 if tag=='B':
  assert (d.touch.sum(),d.never.sum(),(d.never*d.touch).sum())==(157,156,46)
 dup=d[['uid','k','post','rep']].copy()
 dup.k+=1
 h=d.merge(dup,on=['uid','rep','k'],suffixes=('','_earlier'),validate='1:1')
 print(tag,'adjacent states reused',len(h),'max disagreement',(h.pre-h.post_earlier).abs().max())
 assert np.allclose(h.pre,h.post_earlier,atol=1e-5)
 print(tag,'checked roc',sum(auc.group=='all'),'summary rows',len(auc))
 print(auc[auc.score.isin(['cap','box','full','delta']) & (auc.label=='touch')].pivot(index='group',columns='score',values='auc').round(3))
 print(pd.crosstab(d.bench,d.touch))
