import json,pandas as pd,numpy as np
from pathlib import Path
O=Path('records/words')
assert (O/'run.exit').read_text().strip()=='0'
d=pd.read_csv('../premise_audit_20261219/gold/histories.csv')
for arm in ['A51','B51','SG51']:
 scores={ (i['uid'],i['variant']):i for i in map(json.loads,open(O/(arm+'.jsonl')))}
 r=pd.DataFrame(map(json.loads,open(O/(arm+'_results.jsonl'))))
 assert len(scores)==96 and len(r)==384
 for x in d[d.arm==arm].itertuples():
    for m in ('raw','neutral','supplement'):
        s=scores[x.uid,m];assert s['arm']==arm
        assert len(s['pixel'])<=2 or m=='supplement'
        g=r[(r.uid==x.uid)&(r.variant==m)]
        assert len(g)==4 and set(g.rep)==set(range(4))
        d.at[x.Index,'G_'+m]=s['probs'][s['options'].index(x.ref)]
        d.at[x.Index,m]=g.y.sum()
for k,a,b in [('caption','raw','neutral'),('detail','neutral','supplement')]:
 d['D_'+k]=d['G_'+b]-d['G_'+a]
d[['arm','uid','sha','bench','raw','neutral','supplement','G_raw','G_neutral','G_supplement','D_caption','D_detail']].to_csv('words_scores.csv',index=False)
