"""Recheck the already published archive rule on equal-supply subsets, no new threshold."""
from independent import *
def main():
    a={(x['uid'],x['actor'],int(x['j'])):x for x in csv.DictReader((p/'gold_actions.csv').open())}
    rows=list(csv.DictReader((base/'independent.csv').open()))
    active=Counter()
    for r in rows:
        u=r['uid'];actor=r['actor']
        v=[a[u,actor,j] for j in range(2)]
        for k in ['std','raw']:
            d=float(v[0][actor+'g'+k])-float(v[1][actor+'g'+k])
            r['g'+k]=int(np.sign(d)) if abs(d)>.0098 else 0
        assert int(r['D'])==r['graw']
        z=[json.loads((p/'receipt/rows'/(reader+hashlib.sha256(u.encode()).hexdigest()+'.json')).read_text()) for reader in 'BH']
        for j in [0,1]:
            ref=[]
            for t in z:
                vals=[v for v in t['results'] if v['prefix']==t['links'][f'{actor}{j}std']]
                ref.append({v['rep']:v['original_attempt']['seed'] for v in vals})
            active['matched']+=sum(ref[0][i]==ref[1][i] for i in range(4))
            active['unmatched']+=sum(ref[0][i]==ref[1][k] for i in range(4) for k in range(4) if i!=k)
        for k in ['otherstd','otherraw','selfstd','selfraw','y']:r[k]=float(r[k])
        r['D']=r['gstd']
    stats={}
    for name,subset in [('all',rows),('tie',[r for r in rows if not r['y']]),('disagree',[r for r in rows if r['y']]),
        ('both_success',[r for r in rows if r['y0']==r['y1']=='1']),('both_failure',[r for r in rows if r['y0']==r['y1']=='0']),
        ('equal_support',[r for r in rows if r['gstd'] and r['selfstd']]),
        ('f4_only',[r for r in rows if r['selfstd']]),('gold_only',[r for r in rows if r['gstd']])]:
        v=summarize(subset)
        stats[name]=v
        print(name,len(subset),v['families'],v['stats']['D_std'],v['stats']['D_raw'],v['stats']['selfstd_std'])
    ref=json.loads((p/'gold.json').read_text())['std']['all']
    for metric,k in [('F4lift','selfstd_std'),('Yonly','y_std'),('lift','D_std')]:
        assert np.allclose(100*np.array(ref[metric]),stats['all']['stats'][k],atol=.0001)
    print(active)
    (base/'proxy.json').write_text(json.dumps(dict(seeds=active,standardized_gold=stats),indent=2))
if __name__=='__main__':main()
