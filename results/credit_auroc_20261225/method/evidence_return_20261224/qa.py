from pathlib import Path
import json,re,hashlib
import pandas as pd,numpy as np
from compare import alltags
for doc in Path('.').glob('*.md'):
 for uri in re.findall(r'\]\(([^ )]+)\)',doc.read_text()):
    assert Path(uri.split('#')[0]).exists(),(doc,uri)
print('All local Markdown links resolve')
run=Path('server/run.log').read_text()
for f in ['tokenizer.json','preprocessor_config.json']:
 for tag in ['A51','B51']:
    h=hashlib.sha256((Path('DATA_ROOT/icml-checkpoint-backups/20261206_c2c_router')/tag/f).read_bytes()).hexdigest()
    assert run.count(h+'  '+f)==2
print('All four tokenizer and image processor files match')
for t in alltags:
 assert Path(t+'.exit').read_text().strip()=='0'
 x=pd.read_csv(t+'_slots.csv')
 y=pd.read_csv(t[-3:]+'_slots.csv')
 cols=['uid','fam','j','U','R','C','Cbar','real_key','control_key','mc','crop']
 assert x[cols].equals(y[cols])
 u=pd.read_csv(t+'_uncertainty.csv')
 assert np.isfinite(u[['auc','lo','hi']]).all().all()
 assert (u.valid>=4950).all()
 for v in map(json.loads,open(t+'.jsonl')):
    if not v['g0']['p']:continue
    for e in [v['g0'],v['g1']]+[a[k] for a in v['arr'] for k in ['raw','clean']]:
        assert abs(sum(e['p'])-1)<1e-10 and e['g'] in e['p']
 print(t,len(x),int(x.crop.sum()),'sample identities, answer distributions and labels verified')
p=pd.read_csv('guarded_ledger.csv.gz')
q=pd.read_csv('samepaths.csv').query('method=="gate"').set_index('tag')
for arm in p.arm.unique():
 d=p[p.arm==arm];assert np.isclose(d.mass.sum(),q.loc[arm,'seq_mass']) and len(d)==q.loc[arm,'n']
print('Eligibility count and sequence-averaged mass unchanged in both ledgers')
