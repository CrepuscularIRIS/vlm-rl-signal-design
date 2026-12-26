"""Paired registry of additional tables published after the first 11,286 rows."""
import pandas as pd,numpy as np
from pathlib import Path
schema={
 'paired_auc':'reader y scope match target score',
 'guide':'scope target match score',
 'f4':'scope target match score',
 'f4_pairs':'target match score',
 'k8_auc':'tag kind target match score',
 'natural51_auc':'tag target score',
 'deep_auc':'group match available score',
 'valid_deep':'score',
 'bridge_auc':'scope target match score goal',
 'same_side':'tag threshold split method k',
 'comparison_auc':'scope target match score'
}
def sheet(fn,pfx):
 d=pd.read_csv(fn,float_precision='round_trip')
 d[pfx+'file']=str(fn);d[pfx+'line']=d.index+2
 if name=='paired_auc':
    pieces=[]
    for s,e in [('forced','f'),('free','r')]:
        x=d.copy();x['arm']=s;x['auc']=x[s];x['lo']=x[e+'lo'];x['hi']=x[e+'hi']
        x['n']=x['n_'+('force' if s=='forced' else s)];pieces.append(x)
    d=pd.concat(pieces)
 if name=='same_side':d['n']=d.fam
 assert not d.duplicated(key).any(),(name,d[d.duplicated(key)][key].head())
 cols=['n','auc','lo','hi']
 return d[key+cols+[pfx+'file',pfx+'line']].rename(columns={k:pfx+k for k in cols})
blocks=[]
for name,signature in schema.items():
 key=signature.split()+(['arm'] if name=='paired_auc' else [])
 old=Path('..')/('positive_evidence_20261224' if name=='comparison_auc' else 'gold_echo_20261224')/(name+'.csv')
 new=Path('echo_f4.csv' if name=='f4' else name+'.csv')
 d=sheet(old,'old_').merge(sheet(new,'latest_'),on=key,how='outer',validate='1:1',indicator='where')
 if name in ['paired_auc','guide','comparison_auc','deep_auc']:
    d=d.merge(sheet('reselected/'+str(new),'reselected_'),on=key,how='left',validate='1:1')
 d['source']=name;d['diff']=d.latest_auc-d.old_auc
 print(name,d['where'].value_counts().to_dict(),d.latest_auc.notna().sum(),flush=True)
 blocks.append(d)
out=pd.concat(blocks,ignore_index=True)
out.to_csv('supplement.csv',index=False)
pd.crosstab(out.source,out['where']).to_csv('supplement_counts.csv')
