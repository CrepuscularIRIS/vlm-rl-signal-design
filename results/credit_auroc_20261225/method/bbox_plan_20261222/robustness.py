"""Post-hoc test of replication without matching repetition indices or overlapping prompts."""
from independent import *
from itertools import combinations
def main():
    rows=list(csv.DictReader((base/'independent.csv').open()))
    def diff(z,a,mode):
        draws=[]
        for j in (0,1):
            prefix=z['links'][a+str(j)+mode]
            vals=sorted([t for t in z['results'] if t['prefix']==prefix],key=lambda v:v['rep'])
            assert [t['rep'] for t in vals]==[0,1,2,3]
            draws.append(np.array([int(t['Y']) for t in vals]))
        return draws[0]-draws[1]
    original={(r['uid'],r['actor']):r for r in csv.DictReader((s/'pairs.csv').open())}
    for r in rows:
        a0=original[r['uid'],r['actor']]
        r['same_cost']=float(a0['tail0'])==float(a0['tail1'])
        r['kind']=a0['kind']
        u=r['uid'];a=r['actor'];b='H' if a=='B' else 'B'
        z=[json.loads((p/'receipt/rows'/(reader+hashlib.sha256(u.encode()).hexdigest()+'.json')).read_text()) for reader in [a,b]]
        for k in ['std','raw']:
            x,y=[diff(v,a,k) for v in z]
            assert x.mean()==float(r['self'+k]) and y.mean()==float(r['other'+k])
            v=np.outer(x,y)*50
            r[k+'_same']=v.trace()/4
            r[k+'_off']=(v.sum()-v.trace())/12
            def split(n):
                vals=[]
                for inds in combinations(range(4),n):
                    mask=np.isin(np.arange(4),inds)
                    vals.append(np.sign(x[mask].mean())*y[~mask].mean()*50)
                return np.mean(vals)
            r[k+'_2x2']=split(2)
            r[k+'_3x1']=split(3)
        r['external']=r['std_2x2']-np.sign(float(r['y']))*float(r['otherstd'])*50
        r['matched']=50*np.sign(float(r['selfstd']))*float(r['otherstd'])
    out={}
    for label,sel in [('all',rows),('sameY',[r for r in rows if not float(r['y'])]),('diffY',[r for r in rows if float(r['y'])]),
                      ('same_correct',[r for r in rows if r['y0']==r['y1']=='1']),('same_wrong',[r for r in rows if r['y0']==r['y1']=='0']),
                      ('same_correct_equal_cost',[r for r in rows if r['y0']==r['y1']=='1' and r['same_cost']]),
                      ('all_right',[r for r in rows if r['kind']=='all_right']),
                      ('same_correct_mixed',[r for r in rows if r['y0']==r['y1']=='1' and r['kind']=='mixed']),
                      ('B',[r for r in rows if r['actor']=='B']),('H',[r for r in rows if r['actor']=='H'])]:
        grp=defaultdict(list)
        keys=['std_same','std_off','std_2x2','std_3x1','raw_2x2','external','matched']
        for r in sel:grp[r['fam']].append([r[k] for k in keys])
        v=np.stack([np.mean(z,axis=0) for z in grp.values()])
        rng=np.random.default_rng(20261213)
        b=np.concatenate([v[rng.integers(len(v),size=(500,len(v)))].mean(1) for _ in range(40)])
        ci=np.c_[v.mean(0),np.quantile(b,[.025,.975],axis=0).T]
        out[label]=dict(families=len(v),n=len(sel),stats=dict(zip(keys,ci.round(5).tolist())))
        print(label,len(sel),out[label]['stats']['std_2x2'],out[label]['stats']['std_off'],out[label]['stats']['matched'])
    (base/'robust.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__': main()
