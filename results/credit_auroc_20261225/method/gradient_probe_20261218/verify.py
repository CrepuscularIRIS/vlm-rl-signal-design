"""Recheck the field mapping, counts, OTB bounds and attribution labels."""
import gzip,json,csv,math
import numpy as np
from collections import Counter,defaultdict
def tag(b,c):
    if b*c<0:return 'up' if c>0 else 'down'
    if b==0 and c!=0:return 'from0'
    return ('pos' if c>0 else 'neg') if c else 'zero'
with gzip.open('fields.csv.gz','rt') as f:
    rows={(int(r['step']),r['qid'],int(r['i']),int(r['t']),r['field']):r for r in csv.DictReader(f)}
n=0;tags=Counter();agg=defaultdict(list);recalc=defaultdict(list)
for rank in range(4):
    z=np.load('result%d.npz'%rank)
    arr=z['data'].astype(float);meta=json.loads(str(z['meta']));idx=0
    for j in (0,4):
        p=np.exp(arr[:,j]);w=arr[:,j+1]
        assert ((1-p)**2 <= w+3e-6).all() and (w<=2*(1-p)**2+3e-6).all()
        assert (arr[:,j+2:j+4]>=0).all() and (arr[:,j+2]+arr[:,j+3]<=1.00001).all()
    for m in meta:
        base=m['base'];T=m['T']
        assert len(m['fields'])==3*T+2
        assert m['fields'][-1][0]=='answer'
        for field,t,word,count,bound in m['fields']:
            vals=arr[idx:idx+count];idx+=count;n+=count
            k=(m['step'],m['uid'],m['i'],t,'submit' if field=='act' and t>T else 'crop_word' if field=='act' else field)
            row=rows.pop(k)
            assert int(row['n'])==count and row['word']==word
            change=vals[:,4].mean()-vals[:,0].mean()
            assert abs(change-float(row['u']))<1e-9
            if base is not None:
                if t<=T:
                    post=base+m['delta'][t-1]
                    assert tag(base,post)==row['tag']
                    if field=='box':tags[row['tag']]+=1
                    if field in ['box','caption']:recalc[field,row['tag'],m['family']].append(change)
                assert math.isclose(float(row['adv']),base if field in ('act','answer') else post,abs_tol=1e-9)
            if field=='act' and t==2:
                agg[m['step']==17,m['family']].append(vals[0,6]-vals[0,2])
    assert idx==len(arr)
assert not rows
for row in csv.DictReader(open('by_sign.csv')):
    v=[np.mean(a) for (f,s,_),a in recalc.items() if f==row['field'] and s==row['tag']]
    if v:assert len(v)==int(row['n_fam']) and abs(np.mean(v)-float(row['u']))<1e-8
for row in csv.DictReader(open('continue.csv')):
    if int(row['depth'])!=1:continue
    v=[np.mean(a) for (held,_),a in agg.items() if held==(row['split']=='holdout')]
    assert abs(np.mean(v)-float(row['dc']))<1e-8
print('OK',n,dict(tags))
