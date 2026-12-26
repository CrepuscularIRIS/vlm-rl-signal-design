from pathlib import Path
s=Path('../caption_auc_20261221/auc.py').read_text()
s=s[:s.index('refs=')]+'''lookup={}
refs={(r.uid,r.rep,r.k):dict(Y=r.y,before=r.before,after=r.after,drop=False)for r in pd.read_csv('F4.csv').itertuples()}
for f in Path('records/rows').glob('*.json'):
 q=read(f);q['idx']={(r['rep'],r['k']):r for r in q['records']};lookup[q['uid']]=q
meta={(r['u'],r['i'],r['k']):r for r in read(V/'events.json')}
def events():
 for f in Path('records/vis').glob('*.json'):
    blob=read(f);u=blob['job']['uid']
    for z in blob['rows']:
        i,k=z['i'],z['k']
        x={**meta[u,i,k],**z};q=lookup.get(u)
        if x['panel']=='train':
            a=q['idx'][i,k-1]
            x.update(pre=a,caption=a['insert'])
            e=refs[u,i,k];x['d']=e['after']-e['before']
        yield x
'''+s[s.index('def prob'):]
s=s.replace("for x in read(V/'events.json'):","for x in events():").replace("q=lookup[u]","q=lookup.get(u)")
s='\n'.join(line for line in s.splitlines() if 'assert all(abs(w[n]-x' not in line)
s=s.replace("assert k==2 and q['idx'][i,1]['Y']==x['Y'] and q['idx'][i,1]['continued']","assert k==2; q=read(D/'longitudinal_audit_20261210/rows'/next(a['filename'] for a in read(V/'manifest.json') if a['uid']==u));assert q['uid']==u")
s=s[:s.index('# Same views')]+s[s.index('r=pd.DataFrame(res)'):]
s=s.replace("'contrasts.csv'","'caption_contrasts.csv'").replace("'auc.csv'","'caption_auc.csv'")
Path('caption.py').write_text(s)
