"""Descriptive resummary of logged A coefficients. No proposals, model calls or evaluation set."""
from read import a,base
import csv
with open(base/'saturation.csv','w') as out:
 w=csv.writer(out)
 w.writerow('steps source scored_turns at_bound pct signed_uniform_bound_groups groups_ge2 at_bound_abs_share_seq_pct bbox_long_pct first_length total_rollouts'.split())
 for i,j in [(1,8),(17,19),(20,21),(22,24),(33,42)]:
  for bench in [['mme','vp'],['mme'],['vp'],['zwz2']]:
   t=a[(a.s.between(i,j))&a.b.isin(bench)]
   x=t[t.bt.notna()].copy()
   z=x[['q','z','box','source','pol']].explode(['z','box','source']).astype({'z':float,'box':int,'source':int})
   assert len(z)==x.c.sum()
   f=z.z.abs().eq(5)
   mass=z.z.abs()*(z.box+z.source)/z.pol
   g=z.groupby('q').z.agg(['size','min','max'])
   u=g[(g['min']==g['max']) & (g['min'].abs()==5)& (g['size']>=2)]
   w.writerow([f'{i}-{j}','+'.join(bench),len(z),f.sum(),round(100*f.mean(),2),len(u),sum(g['size']>=2),round(100*mass[f].sum()/mass.sum(),2),round(100*(x.bt>20).mean(),2),t.f.sum(),len(t)])
