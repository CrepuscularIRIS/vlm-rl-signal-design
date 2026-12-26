from pathlib import Path as P
D=P('../evidence_return_20261224');O=P('dev152')
for f in ['stats','analyze','extended','single','compare']:
 s=(D/(f+'.py')).read_text()
 if f=='stats':s=s[:s.index('E=O.parents')]+'E=O\n'+s[s.index('N=5000'):]
 if f=='analyze':
    s='\n'.join(l for l in s.splitlines() if not 'ref=pd.read_csv' in l and 'ref.loc' not in l)+'\n'
 (O/(f+'.py')).write_text(s)
for name in ['inputs.json']:
 (O/name).write_bytes((D/name).read_bytes())
