"""Accounting identity for natural vs forced, split by actual first word, no new labels."""
from pair import *
def summary(q,cy,v,f,g,src,tag):
    cont=cy-q*f;stop=(v-cy)-(1-q)*f
    assert np.allclose(cont+stop,v-f)
    rng=np.random.default_rng(20261218)
    bins=np.zeros(len(g),int)
    for s in sorted(set(src)):
        i=np.flatnonzero(src==s)
        bins[i]=np.argsort(np.argsort(g[i]))*3//len(i)
    out={}
    for group in (['source'] if '51' in tag else ['raw','source']):
        t=bins if group=='source' else np.minimum(2,(g*3).astype(int))
        report={}; vals=[]
        for j,k in enumerate(('low','mid','high')):
            i=t==j
            a=np.column_stack([v-f,cont,stop,q,v,f])[i];vals.append(a)
            report[k]=dict(n=len(a),mean=ci(a))
        def sample(x):return x[rng.integers(len(x),size=(10000,len(x)))].mean(1)
        contrast=sample(vals[0])-sample(vals[2])
        report['diff']=np.stack([vals[0].mean(0)-vals[2].mean(0),*np.quantile(contrast,[.025,.975],axis=0)],axis=-1).tolist()
        out[group]=report
        print(tag,group, np.round(np.array([report[k]['mean'] for k in ['low','mid','high']])[:,:4,0]*100,2).tolist(),np.round(np.array(report['diff'][0])*100,2))
    return out
out={}
for k in ['SFT','A','B']:
    a=list(csv.DictReader((base/f'gate_{k}.csv').open()))
    q,cy,v,f,g=[np.array([float(r[s]) for r in a]) for s in ('q','cy','V','F4','G')]
    out[k]=summary(q,cy,v,f/4,g,np.array([r['src'] for r in a]),k)
tab=list(csv.DictReader((cc/'condition_gold_probe_20261213/conditions.csv').open()))
raw=json.load((cc/'bh51_swap_20261213/natural.json').open())
panel={r['uid']:r for r in json.load((cc/'bh51_swap_20261213/panel.json').open())}
for k in ('B','H'):
    rec=sorted([x for x in tab if x['arm']==k],key=lambda x:x['sha'])
    assert len(rec)==len({x['sha'] for x in rec})==152
    z=[]
    for x in rec:
        u=x['uid'];v=list(raw[u][k].values())
        assert len(v)==8 and all(t['prefix']==panel[u]['prefix'] for t in v)
        assert sum(t['Y'] for t in v)==8*float(x['Y']) and panel[u]['sha']==x['sha']
        more=[t for t in v if t['C']>0]
        z.append([len(more)/8,sum(t['Y'] for t in more)/8,float(x['Y']),float(x['F']),float(x['S'])])
    out[k+'51']=summary(*np.array(z).T,np.array([x['bench'] for x in rec]),k+'51')
dump('decomposition.json',out)
