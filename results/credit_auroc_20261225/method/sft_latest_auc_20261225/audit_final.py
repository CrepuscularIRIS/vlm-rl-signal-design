from pathlib import Path as P
import json,hashlib,subprocess,pandas as pd,numpy as np
from collections import Counter
def read(k):return json.loads(P(k).read_text())
d={}
assert P('model.local').read_bytes()==P('model.remote').read_bytes()
assert P('release.txt').read_text().split()==['0']*4+['2150']
for root in ['records','reselected/records']:
    hashes=sorted(P(root).glob('*.sha256'))
    assert len(hashes)==(15 if root=='records' else 4)
    for f in hashes:subprocess.run(['sha256sum','--quiet','-c',f.name],cwd=root,check=True)
    d[root]=sum(len(f.read_text().splitlines()) for f in hashes)
for a in pd.read_csv('reuse/manifest.csv').itertuples():
    assert hashlib.sha256(P(a.source).read_bytes()).hexdigest()==a.sha
for name in ['nine','feat','fork','kernel','pair','ctrl','blind','expand','readout','visual']:
    for rank in range(4):assert P(f'records/{name}{rank}.exit').read_text().strip()=='0'
for path in ('pipe.exit lastpull.exit down.exit ci.exit hv.exit blind_finish.exit dev152/sft.exit dev152/reader.exit dev152/score.exit dev152/proposal.exit gather.exit reselected/gather.exit actor.localexit sft.localexit reselected/actor.localexit reselected/sft.localexit').split():
    assert P(path).read_text().strip()=='0',path
d['nine']=read('audit_counts.json')
ep=pd.read_csv('episodes.csv')
assert len(ep)==3456 and ep.n.sum()==8294 and ep.fam.nunique()==415 and ep.Y.sum()==1717
assert ep.groupby('fam').bench.nunique().max()==1 and ep.groupby('i').size().eq(8).all()
m=pd.read_csv('token_masks.csv')
assert len(m)==8294 and m.error.isna().all()
z=pd.read_csv('path_mass.csv')
assert np.allclose(z.positive_I,z.positive_D)
t=pd.read_csv('bench_summary.csv')
assert (t.matched_delay>t.matched_immediate).all() and len(t)==10
f=pd.read_csv('forks.csv')
assert len(f)==427 and f.k.eq(2).sum()==378
d['forks']=sum(len(read(k)['rows']) for k in P('records/forks').glob('*.json'))
assert d['forks']==3416
a,b=[pd.read_csv(t+'labels.csv') for t in ['','reselected/']]
assert [len(a),len(b),len(set(a.state)&set(b.state))]==[200,226,139]
r=read('dev152/actions.json')['sft']
d['proposals']=dict(Counter(x['key'].split(':')[0] for a in r for t in ['real','control'] for x in a[t]))
assert sum(d['proposals'].values())==2432
g=read('dev152/grades.json')
assert len(g)==2150 and all(len(v)==4 for v in g.values())
d['blind_valid']=sum(not x['errors'] for v in g.values() for x in v)
c=pd.read_json('dev152/sft.jsonl',lines=True)
assert c.i.nunique()==152 and len(pd.read_csv('dev152/sft_slots.csv'))==1216
d['cache_checks']=c.check.describe().to_dict()
x=pd.read_csv('index.csv',low_memory=False)
assert x.score.notna().all() and x.target.notna().all()
for filename,group in x.groupby('file'):
    table=pd.read_csv(filename,low_memory=False)
    assert group.line.max()<=len(table)+1
    if 'auc' in table or 'AUROC' in table:
        raw=table['auc' if 'auc' in table else 'AUROC'].to_numpy()[group.line-2]
        assert np.allclose(group.auc,raw,equal_nan=True),filename
d.update(files=x.file.nunique(),indexed=len(x),finite=int(x.auc.notna().sum()))
print(json.dumps(d,indent=2))
P('verified.json').write_text(json.dumps(d,indent=2)+'\n')
