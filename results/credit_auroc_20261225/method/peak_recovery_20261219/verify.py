from pathlib import Path
import json,sys,hashlib
import pandas as pd
p=Path('../../ideaspark_run/condition-continue-credit/behavior_testbed/three_state_passk_pilot_20261203')
panel=json.load(open(p/'panel.json'))
assert hashlib.sha256((p/'panel.json').read_bytes()).hexdigest()==json.load(open(p/'contract.json'))['panel_sha']
assert Path('run.exit').read_text().strip()=='0'
assert len(open('direct.jsonl').readlines())==480
d=pd.read_csv('direct.csv',keep_default_na=False)
assert d.Y.sum()==pd.read_csv('direct_summary.csv').query('scope=="all"').right.sum()
assert not d.duplicated(['uid','arm','rep']).any() and d.groupby('uid').size().eq(40).all()
assert not ((d.finish=='length')&(d.Y==1)).any()
f=pd.read_csv('behavior.csv')
assert len(f)==1536
assert f.groupby(['model','state','uid']).size().eq(8).all()
assert not f.duplicated(['model','state','uid','rep']).any()
assert sorted(f.uid.unique())==sorted(d.uid.unique())
t=pd.read_csv('supply.csv')
for name,n in [('SG-raw',97654),('B16-raw',1197),('B16-neutral',1197)]:
 a=t[t.panel==name].groupby('event').sum(numeric_only=True)
 assert a.loc['all','paths']==n
q=pd.read_csv('sg_rebounds.csv.gz')
assert (q.post-q.pre>q.tau).all() and (q.peak-q.pre>q.tau).all()
assert q.k.min()>=2
assert len(q)==t.query("panel=='SG-raw' and event=='rebound'").calls.sum()
print('12 families, 480 local draws, 1536 historical suffixes, trajectory counts and peak conditions verified')
