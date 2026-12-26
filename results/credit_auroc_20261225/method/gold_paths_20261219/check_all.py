from pathlib import Path
import re,json,pandas as pd,subprocess
for f in ['REPORT.zh.md','CHECKS.zh.md']:
 for l in re.findall(r'\]\(([^)]+)\)',Path(f).read_text()):assert Path(l).is_file(),l
for d in ['receipt_paths','receipt_gold','cloud']:
 subprocess.run(['sha256sum','-c','base.sha256' if d=='cloud' else 'outputs.sha256'],cwd=d,check=True)
 if d!='cloud':assert int(Path(d,'sequence.exit').read_text())==0
assert Path('cloud/base.sha256').read_bytes()==Path('receipt_paths/base.sha256').read_bytes()
a=pd.read_csv('three_arm.csv')
s=pd.read_csv('three_arm_steps.csv')
assert len(s)==548 and s.k.gt(0).sum()==452 and not s.duplicated(['uid','arm','k']).any()
for arm in a.arm.unique():
 assert int(Path('receipt_paths',arm+'.exit').read_text())==0
 rr=pd.read_json('../premise_audit_20261219/probe/receipt/'+arm+'_results.jsonl',lines=True)
 for r in a[a.arm==arm].itertuples():
  for v in ['raw','neutral']:
   dr=rr[(rr.uid==r.uid)&(rr.variant==v)]
   assert len(dr)==4 and dr.y.sum()==getattr(r,'F'+v)
x=pd.read_csv('SG.csv.gz').query("kind=='G2' and n>=2")
assert len(x)==24348 and x.y.sum()==14864 and (x.rbest.lt(.7)&x.y.eq(0)).sum()==7193
assert (a.Fdelta>0).sum()==20 and (a.Fdelta<0).sum()==5
assert (a.Fraw.sum(),a.Fneutral.sum())==(14,46)
b=a[(a.gap>.1)&(a.prev>.1)]
assert (len(b),b.uid.nunique(),b.Fraw.sum(),b.Fneutral.sum(),b.Fdelta.gt(0).sum())==(10,7,2,21,8)
print('links, manifests, exit codes, 768 existing answers, paired histories, training totals OK')
