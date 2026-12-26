"""Post-hoc descriptive interpolation from identical raw Grams; no new model calls."""
from analysis import family_mean, arrays, scores, win, cosine, root, base, boot, fields
import json, numpy as np, csv

def main():
    vis={r['index']:r for r in map(json.loads,(root.parent/'visual_sibling_20261222/receipts/kernels.jsonl').open()) if r['panel']=='sg' and min(r['y'])>=0}
    rows=sorted([r for f in base.glob('data?.jsonl') for r in map(json.loads,f.open())],key=lambda r:r['index'])
    assert len(rows)==787
    cvals=[0,.25,.5,.75,1]
    results={}
    for tag in ['sg9','sg10_16']:
        selected=[r for r in rows if (r['step']==9)==(tag=='sg9')]
        fam,fi,cnt=np.unique([vis[r['index']]['fam'] for r in selected],return_counts=True,return_inverse=True)
        data=[]
        for r in selected:
            raw=np.array(r['raw'])
            t,p,g,tp=raw[:,3],raw[:,4],raw[:,5],raw[:,6]
            ks=[t-c*(tp+tp.transpose(0,2,1))+c*c*p if c!=1 else g for c in cvals]
            k=cosine(np.stack(ks).reshape(-1,8,8))
            y,extra=arrays(vis[r['index']])
            d,_,_=scores(y,np.concatenate([k,extra[:1]]))
            data.append(win(d[:-1]).mean(1))
        means=family_mean(np.array(data),fi,cnt)
        ci=np.array(boot(means)).reshape(len(cvals),len(fields),3)
        results[tag]={f:{str(c):ci[j,i].tolist() for j,c in enumerate(cvals)} for i,f in enumerate(fields)}
        ref=json.loads((base/'stats.json').read_text())[tag]['scores']
        for i,f in enumerate(fields):
            assert np.allclose(ci[0,i],ref[f+'_T']) and np.allclose(ci[-1,i],ref[f+'_G'])
        print(tag,ci[:,:,0].T)
    (base/'attenuation.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':main()
