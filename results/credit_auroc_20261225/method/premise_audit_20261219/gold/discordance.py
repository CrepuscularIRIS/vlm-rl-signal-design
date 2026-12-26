"""Post-hoc readout disagreement, strict letter correctness only."""
import pandas as pd,numpy as np
from pathlib import Path
D=Path(__file__).resolve().parent
d=pd.read_csv(D/'histories.csv')
records=[]
for c in ('raw','neutral','supplement'):
 z=pd.DataFrame({'uid':d.uid,'arm':d.arm,'variant':c,'hits':d[c],'prob':d['G_'+c],'ref':d.ref,'top':d['top_'+c],'answers':d['answers_'+c]})
 z['top_correct']=z.ref==z.top;records.append(z)
 print(c)
 print(pd.crosstab(z.hits,z.top_correct))
 for k in (1,3,4):
  a=z[z.hits>=k]
  print('at least',k,len(a),'wrong top',sum(~a.top_correct),'G<1%',sum(a.prob<.01))
 print('total wrong top with Y=4',z[(z.hits==4)&~z.top_correct].uid.tolist())
 print('top right all draws wrong',sum((z.hits==0)&z.top_correct))
pd.concat(records).to_csv(D/'discordance.csv',index=False)
print('improved states')
w=d[d.Y_caption>0]
print(w[['uid','arm','raw','neutral','G_raw','G_neutral','D_caption','top_neutral','ref']].round(6).to_string(index=False))
print('strongest D among zero',d[(d.neutral==0)&(d.raw==0)].nlargest(4,'D_caption')[['arm','uid','G_raw','G_neutral','D_caption']])
