"""Descriptive paired changes. Use only on the fixed pilot."""
import pandas as pd
df=pd.read_csv('panel_rows.csv')
df=df[df.temp==.7]
for m,rows in df.groupby('model'):
 print(m)
 w=rows[rows.arm=='W']
 t=w[w.level=='high'].pivot(index=['uid','rep'],columns='mode',values=['A','B','joint','copy'])
 print('by family, paired successes in 4 draws')
 print(t.joint.groupby(level=0).sum())
 for f in ['A','B','joint','copy']:
  a=t[f]['raw'];b=t[f]['check']
  print(f,'gain/loss',sum(b>a),sum(a>b))
 for md,g in rows.groupby('mode'):
  wide=g.pivot(index=['uid','rep'],columns=['arm','level'],values=['joint','B','copy'])
  print(md,'joint W/Clean/K on high',wide.joint.xs('high',level=1,axis=1).prod(axis=1).sum(),'cleanB=>Wcopy',(wide.B['clean','high']*wide['copy']['W','high']).sum())
 print('B answered correctly vs incorrect note repeated')
 print(rows[rows.arm=='W'].groupby(['level','mode'])[['B','copy','joint']].sum())
print('K low and excess UNCLEAR responses')
t=df[(df.arm=='K')&(df.level=='low')].copy()
import json
t['unknownB']=t.raw.apply(lambda s:'UNCLEAR' in str(json.loads(s)['B']))
print(t.groupby(['model','mode'])[['A','B','joint','unknownB']].sum())
print('SG51 high B observations, three families where W high raw did not solve')
t=df[(df.model=='SG51')&(df.level=='high')&(df.uid.str.endswith(('208','214','237')))].copy()
t['readB']=t.raw.apply(lambda s:str(json.loads(s)['B']))
print(t.groupby(['uid','arm','mode']).readB.value_counts())
print('token counts by resolution')
print(df.query("model=='SG51' and mode=='raw'").groupby('level').nvis.describe())
