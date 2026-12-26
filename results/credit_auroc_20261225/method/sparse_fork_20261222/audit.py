"""Check the rotation without analysis.py and quantify split-credit artefacts."""
from pathlib import Path
from collections import Counter
from itertools import permutations,product
import glob,json,csv,math
import numpy as np
R=Path('receipts')
def lift(d):
    return 50*sum(d[i]*d[j] for i,j in permutations(range(3),2))/6
def directions(a,b):
    return [x-y for x,y in zip(a,b)]
def test():
    for x in product([0,1],repeat=3):
        assert lift(x)==50*sum(x)*(sum(x)-1)/6 or math.isclose(lift(x),50*sum(x)*(sum(x)-1)/6)
    assert lift([-1,-1,-1])==50 and lift([1,0,0])==0 and lift([1,-1,0])<0
    # Equal reliability under each condition, with independent draws, gives zero mean gain.
    assert abs(sum(lift(directions(x[:3],x[3:])) for x in product([0,1],repeat=6)))<1e-8
def main():
    test()
    stats=json.loads((R/'stats.json').read_text())
    records=list(csv.DictReader((R/'rows.csv').open()))
    per=list(csv.DictReader((R/'pairs.csv').open()))
    trials={};raw={}
    for f in glob.glob('receipts/out?.jsonl'):
        for row in map(json.loads,open(f)):
            raw[row['i'],row['mode'],row['rep']]=row
    assert len(raw)==len(records)==945
    for r in records:
        i,m,j=int(r['i']),r['mode'],int(r['rep'])
        trials[i,m,j]=int(r['Y'])
        assert sum(len(t['ids']) for t in raw[i,m,j]['trace'])==int(r['tokens'])
    for i,p in enumerate(per):
        assert p['q']==raw[i,'B',0]['q']
        for m in 'HPB':
            assert p[m]==''.join(str(trials[i,m,j]) for j in range(3))
    result={}
    by=stats['all']
    for m in ['BH','PH','BP']:
        a,b=m
        hist=Counter();values=[];align=[];alt=[]
        for i,p in enumerate(per):
            u=list(map(int,p[a]));v=list(map(int,p[b]))
            diff=directions(u,v); values.append(lift(diff))
            hist[str(diff.count(1))+','+str(diff.count(-1))]+=1
            assert abs(lift(diff)-float(p[m]))<1e-7
            align.append(np.mean([lift(directions(u,q)) for q in permutations(v)]))
            alt.append(50*(int(p['old'])-np.array(v))@np.array([sum(diff)-z for z in diff])/6)
        assert abs(np.mean(values)-by[m]['lift'][0])<1e-6
        assert abs(np.mean(align)-by[m]['all_matchings'][0])<1e-6
        if m=='BH':assert abs(np.mean(alt)-by['one']['lift'][0])<1e-6
        result[m]=dict(hist=hist,positive_families=sum(v>0 for v in values),negative_families=sum(v<0 for v in values))
    assert by['plan_bbox_opp']==by['bh_absent_but_components_nonzero']
    cost={}
    for label in ['H','P','B','HB','HPB']:
        sub=[r for r in records if r['mode'] in label]
        tok=sum(int(r['tokens']) for r in sub)
        inp=sum(int(r['input']) for r in sub)
        cached=sum(int(r['cached']) for r in sub)
        cost[label]=dict(generated=tok,input=inp,cached=cached,cache_pct=100*cached/inp,
            per_point=tok/315,at32=tok*32/315,percent_sg51=100*tok*32/315/(28483435/103936*2048))
    for rank in range(2):
        log=(R/f'run{rank}.log').read_text().splitlines()
        assert (R/f'rc{rank}').read_text().strip()=='0'
        assert sum(int(x.split()[5]) for x in log if x.startswith('round '))==sum(int(r['tokens']) for r in records if int(r['i'])%2==rank)
    result['cost']=cost
    (R/'audit.json').write_text(json.dumps(result,indent=2))
    print('PASS 945 paths, 105 independent families, cross-paired rotation, 6 label matchings, 64 null cases, rank exits and generated tokens')
if __name__=='__main__':main()
