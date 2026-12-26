from common import *
from pathlib import Path
import json
l=Path(__file__).resolve().parent
d=pd.read_csv(l/'testbed_rows.csv').query("state=='M'").copy()
d['retry']=(d['first']==0)&(d.n>=2)
d['late']=d.ever-d['first']
d['late_y']=d.late*d.y
assert (d.late<=d.retry).all()
def centered(row):
 t=json.loads(row.focus)
 return any(cover(b,t)>=.9 and all(t[j]<=.5*(b[j]+b[j+2])<=t[j+2] for j in (0,1)) for b in json.loads(row.boxes))
d['center_hit']=d.apply(centered,axis=1)
for k in range(2,5):d[f'n{k}']=d.n>=k
out=d.groupby('model')[['new','n2','n3','n4','first','retry','late','late_y','center_hit','both','outside','y']].sum()
print(out.to_string())
out.to_csv(l/'late.csv')
x=pd.read_csv(l/'cases.csv')
assert ((x.bp=='Y').sum(),(x.pfr=='Y').sum(),(x.pfr=='N').sum())==(44,42,1)
print(x.groupby('both')[['y','By','first','Bfirst']].sum(),x[['pfr','bp','target','bt']].apply(pd.Series.value_counts))
