"""Exploratory: does the original plan predict its own box better, and does this track success?"""
from analysis_ab import *
def one(sub):
    mat=[];fi=[];n=0;rawdiff=[]
    for r,g,_ in sub:
        y,ks=raw(g,r)
        ids=np.arange(2,8)
        if min(sum(y[ids]),sum(1-y[ids]))<2:continue
        d,i,j=margins(y[ids],{k:u[2:,2:] for k,u in ks.items()})
        orig,a,b=(np.array(r['lp'][str(k)])[ids] for k in range(3))
        mean=(a+b)*.5
        compat=orig-mean
        arr=[orig,mean,compat,orig-a,orig-b]
        mat.append(np.array([d['pre'],*[z[i]-z[j] for z in arr]]).T)
        fi.append(g['fam']);n+=len(i)
        rawdiff.append([compat.mean(),np.mean(compat>0)])
    fam,inv,c=np.unique(fi,return_inverse=True,return_counts=True)
    idx=np.repeat(np.arange(len(mat)),list(map(len,mat)))
    w=1/(c[inv[idx]]*np.bincount(idx)[idx])
    x=np.concatenate(mat);fs=np.array([fold(k) for k in fi])[idx]
    qmean=lambda a:np.bincount(idx,weights=a)/np.bincount(idx)
    res={k:qmean(win(v)) for k,v in zip(['pre','own','other','gain','gain0','gain1'],x.T)}
    res['avg_gain'],res['positive_rate']=np.array(rawdiff).T
    m=crossfit(x[:,:1],fs,w)
    z=crossfit(x[:,[0,3]],fs,w)
    res['inc_auc']=qmean(win(z)-win(m))
    res['inc_loss']=qmean(np.logaddexp(0,-m)-np.logaddexp(0,-z))
    return dict(groups=len(fi),pairs=n,families=len(fam),stats=dict(zip(res,boot(family_mean(np.stack(list(res.values()),1),inv,c)))))
if __name__=='__main__':
    rows=list(data_rows())
    out={k:one([r for r in rows if (r[0]['step']==9)==(k=='sg9')]) for k in ('sg9','sg10_16')}
    print(out)
    (base/'compatibility.json').write_text(json.dumps(out,indent=2))
