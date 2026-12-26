"""Verify the public AUROC snapshot with the Python standard library, no model calls."""
from pathlib import Path
from collections import Counter
import csv,hashlib,json,math,os,functools
root=Path(__file__).resolve().parent
os.chdir(root)
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
if Path('SHA256SUMS').is_file():
    entries=Path('SHA256SUMS').read_text().splitlines()
    for line in entries:
        h,p=line.split('  ',1)
        assert sha(p)==h,p
    print('Hash matches',len(entries))
manifest={r['path']:r for r in csv.DictReader(open('FILES.csv',encoding='utf-8'))}
for name,r in manifest.items():
    assert sha(name)==r['public_sha256'],name
    if r['version']=='exact':assert r['source_sha256']==sha(name),name
@functools.lru_cache(None)
def rows(p):
    with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def eq(a,b):
    if not a or not b:return not a and not b
    return math.isclose(float(a),float(b),rel_tol=1e-12,abs_tol=1e-12)
refs=set();t=Counter();problems=[]
def key(p,f):return os.path.normpath(os.path.join(os.path.dirname(p),f))
def check(p,r,field,idx,metric):
    if not r[field]:return
    f=key(p,r[field])
    assert manifest[f]['version']=='exact',f
    refs.add(f)
    if f.endswith('.json'):
        assert json.load(open(f,encoding='utf8'))
        t['JSON reference verified by hash']+=1
        return
    a=rows(f)[int(float(r[idx]))-2]
    col='auc' if 'auc' in a else 'AUROC'
    if 'forced' in a:col=r.get('arm') or r['subset'].split(' / ')[-1]
    if f.endswith(('timing_control.csv','noise.csv')):col=r['score']
    if not eq(a[col],r[metric]):problems.append((f,r[idx],col,a[col],r[metric]))
    t['CSV score cells']+=1
for name,count in [('gold_echo_20261224/historical.csv',11286),('latest_auc_20261225/coverage.csv',11286),('latest_auc_20261225/supplement.csv',24524),('sft_latest_auc_20261225/index.csv',118601)]:
 p='method/'+name
 assert manifest[p]['version']=='exact' and len(rows(p))==count
 print(name,count)
 for r in rows(p):
    if 'index.csv' in name:check(p,r,'file','line','auc')
    elif 'supplement' in name:
        for k in ['old','latest','reselected']:check(p,r,k+'_file',k+'_line',k+'_auc')
    else:
        check(p,r,'source','line','auc')
        if 'coverage' in name:
            for k in ['latest','fixed','archive','reselected']:check(p,r,k+'_file',k+'_line2',k+'_auc')
print('Distinct referenced files',len(refs),dict(t))
assert not problems,(len(problems),problems[:5])
s=rows('method/sft_latest_auc_20261225/index.csv')
assert sum(bool(r['auc']) for r in s)==116382
assert len(rows('method/ISSUE_LOG_20261225.csv'))==74
assert len(set(r['source'] for r in rows('method/latest_auc_20261225/coverage.csv')))==23
for arm,rho in [('immediate',0),('delay',.25)]:
 path=Path('ideaspark_run/condition-continue-credit/pair_credit_log_20261224/raw/formal_v1_grpo/pair_credit_20261222_v1_'+arm+'/stage_gate.jsonl')
 gs=[json.loads(s)['gf'] for s in path.read_text().splitlines()]
 assert len(gs)==51 and all(v['variant']==arm and v['rho']==rho and v['placement']=='joint' and v['strength']==1 for v in gs)
for r in rows('method/delay_logp_lookup_20261225/summary.csv'):
 tag=('' if r['reader']==r['actions'] else r['reader'])+r['actions']
 base='sft_latest_auc_20261225/dev152' if tag=='sft' else 'evidence_return_20261224'
 v=[a for a in rows('method/'+base+'/'+tag+'_slots.csv') if float(a['crop'])==1]
 q=[a for a in v if float(a['raw_gate'])==1]
 assert [len(v),len(q),len({a['fam'] for a in q}),sum(float(a['depend'])>0 for a in q),sum(float(a['boxdepend'])>0 for a in q)]==[int(r[k]) for k in ['n','gold_pair','families','full_positive','bbox_positive']]
print('PASS. Source identity, table references, 74 issues, I51/D51 and the seven gate summaries checked.')
import zipfile
docs=rows('DOCUMENTS.csv')
with zipfile.ZipFile('DOCUMENTS.zip') as z:
    assert len(docs)==len(z.namelist())==300
    for r in docs:
        assert hashlib.sha256(z.read(r['document'])).hexdigest()==r['zip_entry_sha256']
        if r['archive_version']=='exact':assert r['zip_entry_sha256']==r['source_sha256']
assert sum(r['archive_version']=='exact' for r in docs)==278
assert len(refs)==124 and t['CSV score cells']==225486 and t['JSON reference verified by hash']==516
print('PASS. 300 source documents verified.')
