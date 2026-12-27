"""Rebuild B5 tables from anonymous per-question rows. Python 3.10+, no packages."""
from pathlib import Path
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import sys

ROOT = Path(__file__).resolve().parent
MODELS = ['A51', 'B51', 'Immediate', 'Delay', 'PositiveDelay', 'RelativeDelay']
BOARDS = ['mme_lite', 'treebench', 'mmstar', 'chartqa', 'vstar', 'o3bench',
          'hrbench_4k', 'hrbench_8k', 'worldbench', 'mmmu_pro', 'visualprobe_hard']
RD = MODELS[-1]
SIZES = dict(zip(BOARDS, [1919,405,1500,2500,191,345,800,800,2000,1730,106]))


def read(name):
    with (ROOT/name).open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def inputs():
    checks = json.loads((ROOT/'checks.json').read_text())
    for name, key in [('../paired.csv','full'), ('labels_latest.csv','labels_latest')]:
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == checks[key+'_sha256']
    rows = read('../paired.csv')
    new = read('labels_latest.csv')
    assert len(rows) == len(new) == checks['rows'] == 12296
    for i,(r,x) in enumerate(zip(rows,new),1):
        assert r['serial'] == x['serial'] == str(i) and r['benchmark'] == x['benchmark']
        r.update(x)
        for model in MODELS:
            for tag in ([''] if model == RD else ['', '_latest']):
                for key,cap in [('_correct',1),('_crops',5)]:
                    k = model+tag+key
                    r[k] = int(r[k])
                    assert 0 <= r[k] <= cap
    assert Counter(r['benchmark'] for r in rows) == SIZES
    assert not any(k.startswith(RD+'_latest') for k in new[0])
    return rows


def subsets(rows):
    yield 'combined11','micro','All',rows
    yield 'original9','micro','All',[x for x in rows if x['panel']=='original9']
    for b in BOARDS:
        base = [x for x in rows if x['benchmark']==b]
        yield b,'all','All',base
        for axis,keys in [('category',['category']), ('topic',['category','topic']),
                          ('subtype',['category','topic','subtype']),
                          (base[0]['secondary_axis'],['secondary_value'])]:
            if not base[0][keys[-1]]:
                assert not any(x[keys[-1]] for x in base)
                continue
            groups = defaultdict(list)
            for r in base:
                assert all(r[k] for k in keys)
                groups[' / '.join(r[k] for k in keys)].append(r)
            assert sum(map(len, groups.values())) == len(base)
            if b=='mme_lite':
                assert len(groups)=={'category':2,'topic':9,'subtype':39,'domain':5}[axis]
            for part,items in sorted(groups.items()):
                yield b,axis,part,items


def compute():
    rows = inputs()
    ref = {(x['benchmark'], x['model']):x for x in read('../scores.csv')}
    output, pairs, rd_pairs = [], [], []
    for board,axis,part,subset in subsets(rows):
        n = len(subset)
        base = dict(benchmark=board,split=axis,group=part,n=n)
        for model in MODELS:
            full = model+'_correct'
            row = dict(base,model=model)
            for mode,k in [('full',model), ('latest',model+'_latest')]:
                for key in ['correct','accuracy_pct','mean_crops','zero','full5']:
                    row[mode+'_'+key] = ''
                if mode=='latest' and model==RD:
                    continue
                count = sum(r[k+'_correct'] for r in subset)
                crops = [r[k+'_crops'] for r in subset]
                vals = (count, round(count*100/n,6),round(sum(crops)/n,6),crops.count(0),crops.count(5))
                for metric,value in zip(['correct','accuracy_pct','mean_crops','zero','full5'],vals):
                    row[mode+'_'+metric] = value
                if mode=='full' and axis in ('all','micro'):
                    a = ref[board,model]
                    assert int(a['n'])==n and int(a['correct'])==count
                    assert int(a['full5'])==crops.count(5) and int(a['zero'])==crops.count(0)
                    assert abs(float(a['mean_crops'])-sum(crops)/n)<1e-10
            output.append(row)
            if model==RD:
                target,control,comparison = full,'B51_correct','RD_full_minus_B51_full'
            else:
                target,control,comparison = model+'_latest_correct',full,'Latest_minus_Full'
            diffs = [r[target]-r[control] for r in subset]
            (rd_pairs if model == RD else pairs).append(dict(
                              base,model=model,comparison=comparison,gain=diffs.count(1),
                              loss=diffs.count(-1),net=sum(diffs),delta_pp=round(100*sum(diffs)/n,6)))
    return output,pairs,rd_pairs


def main():
    for filename,rows in zip(['scores.csv','pairs.csv','rd_vs_b51.csv'],compute()):
        buf = io.StringIO()
        writer = csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
        if '--write' in sys.argv:
            (ROOT/filename).write_text(buf.getvalue())
        assert (ROOT/filename).read_text()==buf.getvalue()
        print(filename,len(rows),'rows verified')


if __name__=='__main__':
    main()
