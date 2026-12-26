from pathlib import Path
import json,statistics,hashlib,collections
d=Path('receipt')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for line in (d/'inputs.sha256').read_text().splitlines():
 digest,f=line.split(); assert sha(Path('bundle')/f)==digest
for f in d.glob('*.exit'):assert f.read_text().strip()=='0'
xs=json.load(open('bundle/panel.json'))
ims={(x['uid'],x['arm'],x['level']):[z['sha256'] for z in x['content'] if z['type']=='image'] for x in xs}
assert len(ims)==66
ref={(i['uid'],i['variant']):i for i in json.load(open('bundle/ref.json'))}
for f in sorted(d.glob('*.jsonl')):
 a=list(map(json.loads,f.open()))
 groups=collections.defaultdict(dict)
 for r in a:
  groups[r['uid'],r['arm'],r['level'],r['rep']][r['mode']]=r
  if r['arm']=='real':
   b=ref[r['uid'],'neutral' if r['mode']=='neutral' else 'raw']
   assert r['imgs']==b['pixel'] and r['nin']==b['n']+20*int(r['mode'] in ('check','general'))
   if r['mode'] in ('raw','neutral'):assert r['ids']==b['ids']
  else:
   assert r['imgs']==ims[r['uid'],r['arm'],r['level']]
 for g in groups.values():
  assert g['check']['nin']==g['general']['nin']==g['raw']['nin']+20
  assert len(set(r['ids'] for r in g.values()))==len(g)
  assert len(set(r['seed'] for r in g.values()))==1
 print(f.name,len(a),len(groups),'mean input, generated tokens per mode')
 for m in sorted(next(iter(groups.values()))):
  print(m,*(round(statistics.mean(g[m][k] for g in groups.values()),3) for k in ('nin','nout')))
print('completed')
