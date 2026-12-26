from locgrade import *
import hashlib
rows=[]
for i,a in enumerate(json.load(open('local_inputs.json'))):
 rid=a['id'];fname=rid+'.json'
 vs=json.load(open('prop/'+fname))['res']
 meta=json.load(open('metadata/'+fname))['meta']
 assert len(meta)==len(vs)==8
 hist=json.load(open('../gold_location_20261224/records/prop/'+fname))['res'] if i<200 else [None]*8
 for j,(v,m,o) in enumerate(zip(vs,meta,hist)):
    t=g.txt(v)
    p,e=g.parse(t,a['k'],['original_image']+['observation_'+str(k+1)for k in range(a['k'])])
    if v['finish']!='stop':e.append(v['finish'])
    assert bool(e)==(m['kind']=='invalid')
    if o:assert o['key']==v['key'] and o['seed']==v['seed']
    rows.append([rid,i<200,a['k'],j,len(v['ids']),bool(e),m['kind'],(v['ids']==o['ids']) if o else None])
d=pd.DataFrame(rows,columns='id fixed k j length invalid kind same_text'.split())
d.to_csv('valid_proposals.csv',index=False)
print(d.groupby(['fixed','k']).agg(n=('id','size'),invalid=('invalid','sum'),same=('same_text','sum')))
print(d.kind.value_counts())
