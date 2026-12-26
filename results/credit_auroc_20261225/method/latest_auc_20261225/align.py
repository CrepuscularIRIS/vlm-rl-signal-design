from frame import build,C
import pandas as pd,numpy as np
x=build()
x['gate_pick']&=x.hit.eq(1)
orig=pd.read_csv('../gold_location_20261224/frame.csv')
keys=['uid','rep','k','path','y','file','fam','depth','gold','source']
h=orig[keys+['id','incl','sample','gate_pick','pos_pick','s_pick','hit','chosen']].merge(x,on=keys,suffixes=('_archive',''),validate='1:1')
assert len(h)==362
print(h.groupby('y')[['hit','sample','gate_pick','pos_pick','s_pick']].sum())
print('unobserved new picks',h[~h['sample']][['gate_pick','pos_pick','s_pick']].sum())
h.to_csv('frame.csv',index=False)
