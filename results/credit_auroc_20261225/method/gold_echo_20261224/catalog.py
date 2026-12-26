from echo import *
import hashlib
catalog=[]
def add(directory,file,score,target,unit,context,tag,keep=None):
 path=Path('..')/directory/(file+'.csv')
 d=read(path);d.columns=d.columns.str.lower();d=d.rename(columns={'auroc':'auc'})
 if keep is not None:d=d[keep(d)]
 d=d[d.auc.between(0,1)]
 def field(*cols):
    return next((d[x] for x in cols if x in d.columns),np.nan)
 t=pd.DataFrame(dict(source=str(path),line=d.index+2,block=tag,setting=d[context].fillna('').astype(str).agg('/'.join,axis=1),target=d[target] if target else 'Y',comparison=d[unit] if unit else 'source',score=d[score],n=field('n','states','rows'),families=field('families','nfam'),pairs=field('pairs'),auc=d.auc,lo=field('lo'),hi=field('hi')))
 catalog.append(t)
f='action_likelihood_20261221'
add(f+'/retest','all_auc','signal','label','scope',['tag'],'geometry_or_F4')
for s in ['B','S']:add(f,s+'_auc','score','label','group',['tag'],'geometry')
add('probe_suite_20261218','metrics','probe','task',None,['panel'],'state')
add('caption_auc_20261221','auc','score','target','method',['sample'],'caption')
f='delay_credit_auc_20261222'
add(f,'g8','method',None,None,['run','arm','sub','ref'],'trajectory')
add(f,'results','method','target',None,['panel'],'delay',lambda d:d.panel.str.startswith(('MC','SA','K8')))
add(f,'token','method','target',None,['panel'],'trajectory')
add(f,'placement','method','target',None,['panel'],'timing')
add(f,'reliability','method','target',None,['panel'],'repeat',lambda d:d.panel!='reliability')
add(f,'selection','method','target',None,['panel'],'timing',lambda d:d.target.isin(['strict','end','later']))
add(f,'stress','method','target',None,['panel'],'delay',lambda d:(d.panel.isin(['MC','SA'])) & (d.target.isin(['now','end','late_only','y'])))
for f in ['all_results','deep_extended','deep_auc']:
 add('evidence_return_20261224',f,'signal','target','match',['panel']+(['tag','trial'] if f=='all_results' else []),'evidence')
for f in ['auroc','controls_auc','original120','f4']:
 add('gold_location_20261224',f,'score','target','match',['scope'],'location')
import json
for name in ['hidden_sibling','visual_sibling','choice_kernel','bbox_plan']:
 path=Path('..')/(name+'_20261222')/'receipts'/('results.json' if name=='visual_sibling' else 'stats.json')
 rows=[]
 for tag,x in json.loads(path.read_text()).items():
    if tag not in ['sg9','sg10_16','sg_full','sg_all','im_all','im_full']:continue
    for key,v in x.get('scores',x.get('stats')).items():
        if '-' in key or any(k in key for k in ['_loss','raw_','ratioGT','cosTP']):continue
        rows.append(dict(source=str(path),line=None,block=name,setting=tag,target='Y',comparison='same_question',score=key,n=x.get('groups',x.get('questions')),families=x.get('family',x.get('families')),pairs=x['pairs'],auc=v[0],lo=v[1],hi=v[2]))
 catalog.append(pd.DataFrame(rows))
t=pd.concat(catalog)
assert t.auc.between(0,1).all()
t[['block','score']].drop_duplicates().sort_values(['block','score']).to_csv('score_names.csv',index=False)
print(len(t[['block','score']].drop_duplicates()));t.to_csv('historical.csv',index=False)
print(len(t),t.source.nunique(),t.score.nunique())
print(t.groupby('block').agg({'target':'nunique','score':'nunique','auc':'size'}))
with open('sources.sha256','w') as f:
 for p in t.source.unique():print(hashlib.sha256(Path(p).read_bytes()).hexdigest(),p,sep='  ',file=f)
