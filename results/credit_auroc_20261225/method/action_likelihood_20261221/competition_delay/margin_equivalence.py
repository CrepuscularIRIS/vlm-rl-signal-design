"""CPU identity check, using the existing action-only ledger replay."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parents[1]/'locate_share_20261219/gold_delay_write_20261221'))
from reference import uncentered
x=pd.read_csv(P/'turns.csv',float_precision='round_trip').query('kind=="G2"').copy()
x['s']=x.post-x.pre
x['m']=(2*x.post-1)-(2*x.pre-1)
def scale(a):
    return np.array(uncentered(a.to_list()))
x['z']=x.groupby('qid').s.transform(scale)
x['mz']=x.groupby('qid').m.transform(scale)
assert len(x)==5961 and (x.z==x.orig).all()
assert np.allclose(x.m,2*x.s,atol=3e-16,rtol=0)
print('turns',len(x),'max_raw_error',max(abs(x.m-2*x.s)),'max_scaled_difference',max(abs(x.mz-x.z)))
for name,b in [('process',0),('local_total',x.base)]:
    print(name,'sign_changes',sum(np.sign((x.mz+b).astype('float32'))!=np.sign((x.z+b).astype('float32'))))
print('pre post probability aggregate_margin log_odds trace')
for u,v in [(.02,.04),(.49,.51),(.96,.98)]:
    print(u,v,round(v-u,5),round(2*(v-u),5),np.log(v*(1-u)/(u*(1-v))),np.log((.1-np.log(u))/(.1-np.log(v))))
