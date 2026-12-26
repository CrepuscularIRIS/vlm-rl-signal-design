"""Recompute paired estimates and off-seed agreement from CSVs and the original receipts."""
import csv, json,hashlib
from pathlib import Path
import numpy as np
from collections import defaultdict
p=Path('receipts')
z=json.loads((p/'stats.json').read_text())
for i,n in enumerate([394,393]):
    assert (p/f'rc{i}').read_text().strip()=='0'
    end=(p/f'run{i}.log').read_text().splitlines()[-1]
    assert end.startswith(f'DONE {n} ')
    print(end)
assert len(z['checks'])==16 and all(r['mae']<.1 and r['cos_mean']>.99 for r in z['checks'])
for tag,n,f in [('sg9',1473,105),('sg10_16',9506,676)]:
    g={r['index']:r for r in csv.DictReader((p/(tag+'_group.csv')).open())}
    pairs=list(csv.DictReader((p/(tag+'_pair.csv')).open()))
    assert len(pairs)==n and len(set(v['fam'] for v in g.values()))==f
    diffs=defaultdict(list)
    for r in pairs:
        d=lambda k:float(r[k])
        auc=lambda k:.5 if abs(d(k))<=1e-12 else float(d(k)>0)
        diffs[r['index']].append([auc('add')-auc('plan'),np.logaddexp(0,-d('plan'))-np.logaddexp(0,-d('add')),auc('T')-auc('G')-auc('sharedT')+auc('sharedG')])
    fam=defaultdict(list)
    for i,v in g.items():
        assert int(v['fold'])==int(v['fam'][:12],16)%5 and int(v['pairs'])==len(diffs[i])
        fam[v['fam']].append(np.mean(diffs[i],0))
    alt=np.mean([np.mean(w,0) for w in fam.values()],0)
    ref=[z[tag]['stats'][k][0] for k in ['add-plan_auc','add-plan_loss']]+[json.loads((p/'contrasts.json').read_text())[tag]['all']['shrink'][0]]
    assert np.max(np.abs(alt-ref))<1e-6
    print(tag,n,f,alt)
cc=Path('../../ideaspark_run/condition-continue-credit')
a={(r['uid'],r['actor'],int(r['j'])):r for r in csv.DictReader((cc/'bh51_swap_20261213/actions.csv').open())}
pool=defaultdict(list)
for r in csv.DictReader((p/'independent.csv').open()):
    actor=r['actor'];peer='B' if actor=='H' else 'H'
    u=r['uid']
    def scores(reader):
        return np.array([list(map(int,a[u,actor,j][reader+'_std_draws'])) for j in (0,1)])
    x=scores(actor);y=scores(peer)
    vals=[]
    for k in range(16):
        bits=[(k>>j)&1 for j in range(4)]
        if sum(bits)!=2:continue
        left=x@bits;right=y@(1-np.array(bits))/2
        vals.append(0 if left[0]==left[1] else right[left.argmax()]-right.mean())
    pool[r['fam']].append(np.mean(vals))
v=100*np.mean([np.mean(a) for a in pool.values()])
assert abs(v-json.loads((p/'robust.json').read_text())['all']['stats']['std_2x2'][0])<1e-5
print('2x2',len(pool),v,'PASS')
