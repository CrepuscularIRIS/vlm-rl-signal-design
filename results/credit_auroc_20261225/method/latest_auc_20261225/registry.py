"""Row-level audit of the previous AUROC catalogue. Never backfill a missing readout with a historical value."""
import json,pandas as pd,numpy as np
from pathlib import Path
from collections import Counter
old=pd.read_csv('../gold_echo_20261224/historical.csv',keep_default_na=False,float_precision='round_trip')
assert len(old)==11286
def source_table(src):
 n=Path(src).stem
 if src.endswith('.json'):
    path=Path('fixed_y')/src[3:]
    vals=[]
    for a,b in json.load(path.open()).items():
        if a not in ['sg9','sg10_16','sg_full','sg_all','im_all','im_full']:continue
        for key,v in b.get('scores',b.get('stats')).items():
            if '-' in key or any(t in key for t in ['_loss','raw_','ratioGT','cosTP']):continue
            vals.append(dict(setting=a,score=key,comparison='same_question',target='Y',auc=v[0],lo=v[1],hi=v[2],n=b.get('groups',b.get('questions')),line2=''))
    return [(str(path),pd.DataFrame(vals),'locked')]
 a='action_likelihood' in src
 cols=['panel'];score='method';label='target';unit=None;names=[(n+'.csv','latest')]
 if n=='all_auc':cols=['tag'];score='signal';label='label';unit='scope'
 elif a:cols=['tag'];label='label';score='score';unit='group';names=[(n[0]+'_geo.csv','latest')]
 elif n=='metrics':score='probe';label='task';names+=[('locked_metrics.csv','locked')]
 elif n=='auc':cols=['sample'];score='score';unit='method';names=[('caption_auc.csv','latest'),('words_auc.csv','latest'),('clarity_auc.csv','latest')]
 elif n=='g8':cols=['run','arm','sub','ref'];label=None;names=[('g8.csv','locked')]
 elif n=='token':names=[('token.csv','locked')]
 elif n=='results':names+=[('k8_fresh.csv','latest'),('k8_fixed.csv','fixed')]
 elif 'evidence_return' in src:
    names=[('dev152/'+n+'.csv','latest')];score='signal';unit='match'
    if n=='all_results':cols+=['tag','trial']
 elif 'gold_location' in src:
    cols=['scope'];score='score';unit='match'
    if n in ('auroc','controls_auc'):names+=[('reselected/'+n+'.csv','reselected')]
 result=[]
 for name,kind in names:
    if not Path(name).is_file():continue
    d=pd.read_csv(name,float_precision='round_trip');d.columns=d.columns.str.lower();d=d.rename(columns={'auroc':'auc'})
    d['setting']=d[cols].fillna('').astype(str).agg('/'.join,axis=1)
    d['score']=d[score]
    d['comparison']=d[unit] if unit else 'source';d['target']=d[label] if label else 'Y'
    d['line2']=d.index+2
    d['n']=next((d[k]for k in ['n','states','rows'] if k in d),np.nan)
    result.append((name,d[d.auc.between(0,1)],kind))
 return result
key=['setting','target','comparison','score']
blocks=[]
for src,g in old.groupby('source',sort=False):
 g=g.copy();g['status']='unavailable'
 for name,d,kind in source_table(src):
    t=d[key+['auc','lo','hi','n','line2']].copy()
    t['file']=name
    if kind=='locked':kind='archive'
    cols=[k for k in t if k not in key]
    for k in cols:
        if kind+'_'+k not in g:g[kind+'_'+k]=np.nan if k not in ['line2','file'] else ''
    assert not t.duplicated(key).any(),(name,t[t.duplicated(key)].head())
    a=g[key].merge(t,on=key,how='left',validate='m:1');a.index=g.index
    hit=a.auc.notna()
    for k in cols:g.loc[hit,kind+'_'+k]=a.loc[hit,k].values
    if kind in ['latest','archive']:g.loc[hit,'status']=kind
    if kind=='archive':assert np.allclose(g.loc[hit,'auc'].astype(float),a.loc[hit,'auc'],atol=1e-9)
 blocks.append(g)
z=pd.concat(blocks).sort_index()
y=(z.target.isin(['y','Y'])) & ~z.setting.str.startswith('K8_') & z.status.eq('latest')
z.loc[y,'status']='fixed_terminal'
z.loc[(z.setting.isin(['shared','shared_drop'])) & z.status.eq('latest'),'status']='fixed_terminal'
z.loc[(z.block=='state') & (z.target=='evidence') & z.status.eq('latest'),'status']='same_input'
z['difference']=z.latest_auc-pd.to_numeric(z.auc)
z.to_csv('coverage.csv',index=False)
q=pd.crosstab(z.source,z.status);q['total']=q.sum(axis=1);q.to_csv('coverage_counts.csv')
print(z.status.value_counts());print(z[z.status=='unavailable'].groupby('source').size())
