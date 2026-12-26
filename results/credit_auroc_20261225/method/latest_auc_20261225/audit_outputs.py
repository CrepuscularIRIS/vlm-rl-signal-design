"""Final CPU audit. Check evidence files, keys, and links; do not rerun any model."""
from pathlib import Path
import json,hashlib,re,sys
import pandas as pd, numpy as np
def table(p):return pd.read_csv(p,float_precision='round_trip')
def test(s):assert s
def sha(f):
 h=hashlib.sha256()
 with open(f,'rb') as r:
    for z in iter(lambda:r.read(1<<20),b''):h.update(z)
 return h.hexdigest()
for p in ['cf.postexit','double.postexit','finishk.exit','after0.exit','after1.exit','six.postexit','deep.postexit','extras.exit','words.postexit','small.postexit','sft.localexit','actor.localexit','A51.exit','B51.exit','records/expand.exit','ckpt.exit','ns.exit']:
 assert Path(p).read_text().strip()=='0',p
d=table('coverage.csv')
assert len(d)==11286
for k in ('latest','reselected','archive'):
 a=d[d[k+'_auc'].notna()]
 assert (a[k+'_auc'].between(0,1)).all()
 for path,s in a.groupby(k+'_file'):
    assert Path(path).is_file() and 'invalid_first' not in path
    if path.endswith('.json'):continue
    vals=table(path);vals.columns=vals.columns.str.lower()
    v=vals.auc if 'auc' in vals else vals.auroc
    assert np.allclose(v.iloc[s[k+'_line2'].astype(int).to_numpy()-2],s[k+'_auc']),path
print('Index',len(d),d.status.value_counts().to_dict(),d.reselected_auc.notna().sum())
for root,n in [('.',200),('reselected',203)]:
 p=Path(root)
 a=table(p/'endpoints.csv')
 assert len(a)==n*2 and a.id.nunique()==n
 assert len(table(p/'outcomes.csv.gz'))==n*64*2
 assert len(table(p/'labels.csv'))==n
 z=table(p/'paired_auc.csv');t=table(p/'early_actor.csv')
 j=z.merge(t,on=['reader','y','scope','target','match','score'],validate='1:1')
 assert len(j)==len(t)
 for col in ['forced','free']:assert np.allclose(j[col+'_x'],j[col+'_y'],equal_nan=True)
 print(root,n,len(z))
assert len(table('k8_pairs.csv'))==6080
assert len(table('valid_proposals.csv'))==1992
assert len(table('matched.csv'))>0
assert len(table('clarity/latest.csv'))==264
assert len(table('words_scores.csv'))==96
assert len(table('dev152/all_results.csv'))>=1422
for key in ['double','records/rows','records/expanded','records/kread','read','prop','sft','actor']:
 print(key,len(list(Path(key).glob('*.json'))))
for path in map(Path,['PROTOCOL.zh.md','REPORT.zh.md']):
 for href in re.findall(r'\]\(([^\)]+)\)',path.read_text()):
    if not href.startswith('http'):assert Path(href.split('#')[0]).is_file(),href
t=Path("AUROC.html").read_text()
assert len(json.JSONDecoder().raw_decode(t.split('const rows=',1)[1])[0])==len(d)
with open('SHA256SUMS','w')as fh:
 for p in sorted(Path('.').rglob('*')):
    if p.is_file() and not p.is_symlink() and '__pycache__' not in str(p) and p.parts[0] not in ['invalid_first','qc'] and p.suffix in {'.py','.csv','.md','.html','.jsonl','.json','.gz','.sh','.sha256'}:
        print(sha(p),p,sep='  ',file=fh)
print('ok')
