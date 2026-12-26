"""Post-hoc field interaction and source concentration."""
import numpy as np, csv,json
from analysis import boot,family_mean,base
o={}
for tag in ['sg9','sg10_16']:
    data=list(csv.DictReader((base/(tag+'_group.csv')).open()))
    o[tag]={}
    for subset in ['all','zwz2','other']:
        part=[r for r in data if subset=='all' or (subset=='zwz2')==(r['source']=='zwz2')]
        fam,fi,cnt=np.unique([r['family'] for r in part],return_inverse=True,return_counts=True)
        v=np.array([[float(r['bbox_T-G']),float(r['caption_T-G']),float(r['bbox_P-G'])] for r in part])
        t=family_mean(np.c_[v,v[:,0]-v[:,1]],fi,cnt)
        o[tag][subset]=dict(families=len(fam),scores=dict(zip(['bbox_T-G','caption_T-G','bbox_P-G','interaction'],boot(t))))
        print(tag,subset,len(fam),o[tag][subset]['scores'])
(base/'contrast.json').write_text(json.dumps(o,indent=2))
