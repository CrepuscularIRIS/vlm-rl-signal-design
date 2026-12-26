"""Only re-tabulate historical outcomes. Never use the resulting directions to train."""
from pathlib import Path
import numpy as np, json, csv,hashlib
from collections import Counter,defaultdict
base=Path('receipts')
cc=Path('../../ideaspark_run/condition-continue-credit')
p=cc/'bh51_swap_20261213'
s=cc/'sibling_value_20261213'
def endpoints():
    nat=json.loads((p/'natural.json').read_text())
    hist={(v['uid'],v['actor']):v for v in csv.DictReader((s/'pairs.csv').open())}
    for v in json.loads((s/'sealed.json').read_text()):
        u=v['uid'];a=v['actor'];b='B' if a=='H' else 'H'
        q=hist[u,a]
        r=dict(uid=u,actor=a,fam=v['sha'],bench=v['bench'],D=v['D'])
        assert q['sha']==v['sha'] and int(q['D'])==v['D']
        pool=nat[u][a];assert len({z['prefix'] for z in pool.values()})==1
        for j,i in enumerate(v['ids']):
            z=pool[str(i)];assert z['C']>0
            r['y'+str(j)]=int(z['Y']);r['box'+str(j)]=str(z['box'])
        for who,reader in [('self',a),('other',b)]:
            t=json.loads((p/'receipt/rows'/(reader+hashlib.sha256(u.encode()).hexdigest()+'.json')).read_text())
            assert t['reader']==reader and t['uid']==u and t['pre']==z['prefix']
            for field in ['std','raw']:
                for j in [0,1]:
                    rows=[w for w in t['results'] if w['prefix']==t['links'][a+str(j)+field]]
                    assert sorted(w['rep'] for w in rows)==[0,1,2,3]
                    assert all(not w['new_crops'] and w['natural_prefix']==t['pre'] for w in rows)
                    r[who+field+str(j)]=sum(w['Y'] for w in rows)/4
                    if who=='other':assert r[who+field+str(j)]==float(q[field+str(j)])
        for name in ['y','selfstd','selfraw','otherstd','otherraw']:
            r[name]=r[name+'0']-r[name+'1']
        assert r['y']==2*float(q['Y'])
        yield r
def summarize(rows):
    groups=defaultdict(list)
    for r in rows:
        z={k:np.sign(r[k]) for k in ['y','selfstd','selfraw','D']}
        v={k+'_'+t:50*z[k]*r['other'+t] for k in z for t in ['std','raw']}
        v['Y_raw_minus_std']=v['y_raw']-v['y_std']
        v['repeat_minus_Y']=v['selfstd_std']-v['y_std']
        v['repeat_raw_minus_std']=v['selfraw_raw']-v['selfstd_std']
        groups[r['fam']].append(list(v.values()))
    arr=np.stack([np.mean(g,axis=0) for g in groups.values()])
    gen=np.random.default_rng(20261213)
    values=np.concatenate([arr[gen.integers(len(arr),size=(500,len(arr)))].mean(1) for _ in range(40)])
    ci=np.c_[arr.mean(0),np.quantile(values,[.025,.975],axis=0).T]
    return dict(families=len(arr),pairs=len(rows),nonzero={k:sum(r[k]!=0 for r in rows) for k in z},
        direction={k:dict(Counter(str(int(np.sign(r[k]*r['otherstd']))) for r in rows)) for k in z},
        stats=dict(zip(v,ci.round(5).tolist())))
if __name__=='__main__':
    r=list(endpoints());assert len(r)==252 and len({v['fam'] for v in r})==129
    out={}
    for label,sub in [('all',r),('disagree',[v for v in r if v['y']]),('tie',[v for v in r if not v['y']]),
            ('both_failure',[v for v in r if not v['y0'] and not v['y1']]),('both_success',[v for v in r if v['y0'] and v['y1']]),
            ('both_active',[v for v in r if v['y'] and v['selfstd']]),
            *[(s,[v for v in r if v['bench']==s]) for s in sorted({v['bench'] for v in r})]]:
        if not sub:continue
        out[label]=summarize(sub)
        print(label,len(sub),out[label]['families'],{k:l for k,l in out[label]['stats'].items() if k in ('y_std','y_raw','selfstd_std','D_std')})
    (base/'independent.json').write_text(json.dumps(out,indent=2))
    with (base/'independent.csv').open('w') as f:
        wr=csv.DictWriter(f,list(r[0]));wr.writeheader();wr.writerows(r)
