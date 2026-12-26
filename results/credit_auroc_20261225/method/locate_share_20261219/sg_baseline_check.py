"""Recompute SG and B snapshots on existing UID-matched B11 receipts. No inference."""
import json
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parents[2] / 'ideaspark_run/condition-continue-credit'
early = root / 'signed_gold_8_20261218_v1'
late = root / 'sg51_mentor_20261219/raw'
paths = {'SG8':early/'receipts/SG8_B11.json', 'B16':early/'B16_B11.json',
         'SG16':early/'review16/raw/SG16_B11.json', 'B51':late/'B51.json', 'SG51':late/'SG51_B11.json'}
rows = {k:json.loads(v.read_text()) for k,v in paths.items()}
small, full = sorted(rows['SG8']), sorted(rows['B51'])
assert len(small) == 1000 and len(full) == 8296 and set(small)<set(full)
assert rows['SG8'].keys()==rows['B16'].keys()==rows['SG16'].keys()
assert rows['B51'].keys()==rows['SG51'].keys()
assert all(r['benchmark']==rows['B51'][u]['benchmark'] for arm in rows.values() for u,r in arm.items())
def summary(arm, ids):
    vals=[arm[u] for u in ids]
    benchmarks=sorted({x['benchmark'] for x in vals})
    assert len(benchmarks)==9
    return dict(n=len(vals),correct=sum(x['correct'] for x in vals),
                macro=mean(mean(x['correct'] for x in vals if x['benchmark']==b) for b in benchmarks),
                crops=mean(x['crops'] for x in vals), one=sum(x['crops']==1 for x in vals),
                six_plus=sum(x['crops']>=6 for x in vals),full11=sum(x['crops']==11 for x in vals))
def changes(ids):
    b,sg=rows['B51'],rows['SG51']
    return dict(n=len(ids), gain=sum(sg[u]['correct']>b[u]['correct'] for u in ids),
                loss=sum(sg[u]['correct']<b[u]['correct'] for u in ids),
                delta_correct=sum(sg[u]['correct']-b[u]['correct'] for u in ids),
                delta_crops=sum(sg[u]['crops']-b[u]['crops'] for u in ids))
out={'panel':{k:summary(v,small) for k,v in rows.items()},
     'full':{k:summary(rows[k],full) for k in ['B51','SG51']}}
ref=json.loads((late/'B11_summary.json').read_text())
for k,v in out['full'].items():
    assert abs(v['macro']-ref['macro'][k])<1e-12
    assert v['correct']==ref['micro'][k]['correct'] and v['crops']==ref['micro'][k]['mean_crops']
out['contribution_pp']={}
for name, stats in ref['benchmarks'].items():
    ids=[u for u in full if rows['B51'][u]['benchmark']==name]
    c=changes(ids)
    assert c['n']==stats['n'] and c['delta_correct']==stats['SG51']['correct']-stats['B51']['correct']
    out['contribution_pp'][name]=100*c['delta_correct']/len(ids)/9
assert abs(sum(out['contribution_pp'].values())-100*(out['full']['SG51']['macro']-out['full']['B51']['macro']))<1e-10
for part in ['all','o3bench','hrbench_8k','mmmu_pro']:
    ids=[u for u in full if part=='all' or rows['B51'][u]['benchmark']==part]
    def bucket(u):
        b,s = rows['B51'][u]['crops'],rows['SG51'][u]['crops']
        if b>=2 and s==1: return 'multi_to_one'
        return 'fewer_other' if s<b else 'more' if s>b else 'same'
    out[part]={c:changes([u for u in ids if bucket(u)==c]) for c in ('multi_to_one','fewer_other','same','more')}
    assert sum(x['n'] for x in out[part].values())==len(ids)
    assert sum(x['delta_correct'] for x in out[part].values())==changes(ids)['delta_correct']
print(json.dumps(out,indent=2))
