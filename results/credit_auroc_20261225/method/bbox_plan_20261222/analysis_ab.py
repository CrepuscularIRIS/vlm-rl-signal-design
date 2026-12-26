"""Paired ranking, calibrating only on other image families."""
import sys,json,csv,os,hashlib
from pathlib import Path
import numpy as np
from scipy.special import expit
from collections import Counter
from build import variants
parent=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(parent/'choice_kernel_20261222'))
from analysis import boot,win,scores,arrays,cosine,family_mean,shuffle
base=Path('receipts')
data=Path(os.environ['home'])
def data_rows():
    panels={g['index']:g for f in (data/'panel').glob('panel?.jsonl') for g in map(json.loads,f.open())}
    prior={g['index']:g for f in (parent/'choice_kernel_20261222/receipts').glob('data?.jsonl') for g in map(json.loads,f.open())}
    rows=sorted([r for f in base.glob('data?.jsonl') for r in map(json.loads,f.open())],key=lambda a:a['index'])
    assert len(rows)==len(prior)==len(panels)==len(set(r['index'] for r in rows))==787
    for r in rows:
        i=r['index']
        assert r['q']==prior[i]['q']==panels[i]['q'] and r['step']==panels[i]['step']==prior[i]['step']
        yield r,panels[i],prior[i]
def raw(g,d):
    y=np.array(g['y'])
    b=np.array(g['box'],float)
    a=np.prod(b[:,2:]-b[:,:2],1)
    c=np.maximum(0,np.minimum(b[:,None,2:],b[None,:,2:])-np.maximum(b[:,None,:2],b[None,:,:2])).prod(-1)
    iou=c/(a[:,None]+a[None,:]-c)
    v={k:np.array(r) for k,r in d['K'].items()}
    assert max(d['same'])==0
    ks={k:v['0'+k] for k in ['pre','zero','y1','x2','y2','post','H','X','U','T','P','G']}
    ks.update(cap=v['cap'],iou=iou,host0=v['1T'],host1=v['2T'])
    for k in ['T','P','G','H','post']:
        ks['shared'+k]=(v['1'+k]+v['2'+k])*.5
        ks['fixed'+k]=v['3'+k]
    lens=np.array([len(r['b']) for r in g['rows']])
    style=np.array([r['req'][min(r['b'])-1] for r in g['rows']])
    ks.update(length=np.minimum.outer(lens,lens)/np.maximum.outer(lens,lens),
        style=(style[:,None]==style[None,:]).astype(float))
    ks['cross']=ks['pre']*ks['sharedT']
    return y,ks
def margins(y,ks):
    k=np.stack([*ks.values(),ks['pre']])
    d,i,j=scores(y,k)
    return dict(zip(ks,d[:-1])),i,j
def fit(x,w):
    s=np.maximum(np.sqrt(w@(x*x)),1e-9)
    a=x/s
    beta=np.zeros(x.shape[1])
    for _ in range(40):
        f=expit(-a@beta)
        grad=.02*beta-a.T@(w*f)
        hes=.02*np.eye(len(beta))+a.T@((w*f*(1-f))[:,None]*a)
        step=np.linalg.solve(hes,grad)
        beta-=step
        if np.linalg.norm(step)<1e-10:break
    assert np.linalg.norm(grad)<1e-6
    return beta/s
def fold(h):return int(h[:12],16)%5
models=dict(plan=['pre'],add=['pre','sharedT'],coords=['sharedT'],fixed=['pre','fixedT'],
    geom=['pre','iou'],mix=['pre','sharedT','cross'],styleonly=['length','style'],
    fullplan=['pre','cap','length','style'],fulladd=['pre','cap','length','style','sharedT'],
    fullfixed=['pre','cap','length','style','fixedT'],joint=['pre','T'])
def crossfit(x,folds,w):
    v=np.zeros(len(x))
    for k in range(5):
        a=folds!=k
        assert a.any() and not a.all()
        v[~a]=x[~a]@fit(x[a],w[a]/w[a].sum())
    return v
def estimate(items,tag):
    meta=[];mat=[];yK=[];lead=[];pair=[];unique=[];ctrl=[];err=[]
    for n,(r,g,old) in enumerate(items):
        y,ks=raw(g,r)
        oldks=cosine(np.array(old['raw'])[1,:6])
        err.append(np.max(np.abs(oldks-np.stack([ks[k] for k in 'HXUTPG'])),(1,2)))
        m,i,j=margins(y,ks)
        meta.append(g)
        yK.append((y,ks))
        mat.append(np.stack(list(m.values()),1))
        lead.append([g['index'],g['step'],g['q'],g['src'],g['fam'],fold(g['fam']),len(i)])
        pair.extend([[g['index'],a,b] for a,b in zip(i,j)])
        valid=(i>=2)&(j>=2)
        unique.append(valid)
        keep=np.arange(2,8)
        if min(sum(y[keep]),6-sum(y[keep]))>=2:
            z={k:v[2:,2:] for k,v in ks.items()}
            dd,*_=margins(y[keep],z)
            ctrl.append([g['fam'],len(dd['pre']),*[win(dd[k]).mean() for k in ['pre','T','sharedT','fixedT','sharedG','iou']]])
    fam,fi,cnt=np.unique([r['fam'] for r in meta],return_inverse=True,return_counts=True)
    foldq=np.array([a[-2] for a in lead])
    idx=np.repeat(np.arange(len(meta)),[len(a) for a in mat])
    x=dict(zip(m,np.concatenate(mat).T))
    w=1/(cnt[fi[idx]]*np.bincount(idx)[idx])
    pred={label:crossfit(np.stack([x[k] for k in cols],1),foldq[idx],w) for label,cols in models.items()}
    def qmean(z):return np.bincount(idx,weights=z)/np.bincount(idx)
    results={k:qmean(win(v)) for k,v in x.items()}
    for k,z in pred.items():
        results[k+'_auc']=qmean(win(z))
        results[k+'_loss']=qmean(np.logaddexp(0,-z))
    for a,b in [('T','pre'),('T','sharedT'),('sharedT','fixedT'),('sharedT','sharedG'),('fixedT','fixedG'),('T','G'),('post','pre'),('zero','pre'),('sharedT','pre'),('fixedT','iou'),('P','pre'),('sharedP','sharedG')]:
        results[a+'-'+b]=results[a]-results[b]
    for a,b in [('add','plan'),('fixed','plan'),('geom','plan'),('mix','add'),('joint','plan'),('fulladd','fullplan'),('fullfixed','fullplan')]:
        for key,sign in [('auc',1),('loss',-1)]:
            results[a+'-'+b+'_'+key]=sign*(results[a+'_'+key]-results[b+'_'+key])
    values=np.stack(list(results.values()),1)
    def agg(sel,allcols=False):
        f,l,c=np.unique(fi[sel],return_inverse=True,return_counts=True)
        Z=family_mean(values[sel],l,c)
        keys=list(results) if allcols else ['pre','T','G','sharedT','fixedT','iou','add-plan_auc','add-plan_loss','fixed-plan_auc','fixed-plan_loss','T-sharedT','sharedT-sharedG','fixedT-fixedG','geom-plan_auc','fullfixed-fullplan_auc']
        Z=Z[:,[list(results).index(k) for k in keys]]
        ci=sum([boot(Z[:,i:i+12]) for i in range(0,len(keys),12)],[])
        return dict(families=len(f),groups=int(sel.sum()),pairs=int(sel[idx].sum()),stats=dict(zip(keys,ci)))
    out=agg(np.ones(len(fi),bool),True)
    src=np.array([g['src'] for g in meta])
    out['by_src']={k:agg(src==k) for k in np.unique(src)}
    out['other']=agg(src!='zwz2')
    out['folds']=[int((foldq==i).sum()) for i in range(5)]
    out['max_kernel_diff']=dict(zip('HXUTPG',np.max(err,0).tolist()))
    if ctrl:
        f,l,c=np.unique([r[0] for r in ctrl],return_inverse=True,return_counts=True)
        vv=np.array([r[2:] for r in ctrl])
        out['exclude_donors']=dict(groups=len(ctrl),families=len(f),pairs=sum(z[1] for z in ctrl),scores=dict(zip(['pre','T','sharedT','fixedT','sharedG','iou'],boot(family_mean(vv,l,c)))))
    ref=np.random.default_rng(20261222)
    nulls=np.zeros((4,2000))
    for t,(y,ks) in enumerate(yK):
        z=np.stack([shuffle(y,ks[k][None]) for k in ['pre','sharedT','fixedT','iou']])
        nulls+=z[:,ref.integers(z.shape[1],size=2000)]/cnt[fi[t]]/len(fam)
    out['null']=dict(zip(['pre','sharedT','fixedT','iou'],np.c_[nulls.mean(1),np.quantile(nulls,[.025,.975],axis=1).T].tolist()))
    with (base/(tag+'_group.csv')).open('w') as f:
        wr=csv.writer(f);wr.writerow(['index','step','q','src','fam','fold','pairs',*results])
        for r,v in zip(lead,values):wr.writerow([*r,*v])
    with (base/(tag+'_pair.csv')).open('w') as f:
        wr=csv.writer(f);wr.writerow(['index','pos','neg',*x,*pred])
        for r,v in zip(pair,zip(*x.values(),*pred.values())):wr.writerow([*r,*v])
    return out
def main():
    rows=list(data_rows())
    out={}
    for tag,part in [('sg9',[t for t in rows if t[0]['step']==9]),('sg10_16',[t for t in rows if t[0]['step']!=9])]:
        out[tag]=estimate(part,tag)
        print(tag,{k:v for k,v in out[tag]['stats'].items() if k in ['pre','sharedT','fixedT','add-plan_auc','add-plan_loss','geom-plan_auc','geom-plan_loss']})
    out['checks']=[r['check'] for r,g,o in rows if r['check']]
    out['sec']=np.median([r['sec'] for r,g,o in rows],0).tolist()
    (base/'stats.json').write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
