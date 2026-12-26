from stats import *
d=pd.read_csv(O/'deep.csv')
a=pd.read_csv(O/'deep_auc.csv')
b=pd.read_csv(O.parent/'delay_credit_auc_20261222/selection.csv')
v=a.query('panel=="mc" and match=="all" and target=="late_only"').set_index('signal')
z=b.query('panel=="MC" and target=="strict"').set_index('method')
for m0,m1 in [('positive','inPositive'),('gate_amp','inGate'),('soft','inSoft')]:
    assert np.isclose(v.loc[m0].auc,z.loc[m1].auc)
w=pd.read_csv(O/'samepaths.csv')
for tag in ['delay','immediate']:
 h=w[w.tag==tag]
 assert h.seq_mass.max()-h.seq_mass.min()<1e-8
 assert (h.n==h.same+h.earlier+h.later).all()
for tag in ['b51','a51','ia51','da51','ib51','db51']:
 data=pd.read_csv(tag+'_slots.csv');half=pd.read_csv(tag+'_half.csv')
 assert np.allclose(half.L.groupby(half.uid).mean().sort_index(),(data.R-data.C).groupby(data.uid).mean().sort_index())
 assert np.allclose(half.J.groupby(half.uid).mean().sort_index(),(data.R-data.U).groupby(data.uid).mean().sort_index())
 assert half.fam.nunique()==152 and (half.groupby('fam').size()==2).all()
 for f in ['auc','robust']:
    results=pd.read_csv(tag+'_'+f+'.csv')
    assert np.isfinite(results.auc).all() and (results.auc<=1).all()
 print(tag,'verified',len(data),'slots',sum(data.crop),'crops',len(half),'half-rows')
print('Verified prior AUROCs, same-path mass and 152-family archive for all readers')
