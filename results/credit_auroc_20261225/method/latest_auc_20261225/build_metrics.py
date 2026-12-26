from pathlib import Path
import os,shutil
C=Path(os.environ['C'])
o=Path('../action_likelihood_20261221/retest')
s=(o/'dataset.py').read_text()
s=s.replace("P.parents[2]","P.parents[1]").replace("G=C/'gold_condition_20261212'","G=P/'records'").replace("G/'data/rows'","G/'rows'")
s=s[:s.index(" for old,sd")] + ''' for f in sorted((G/'expanded').glob('*.json')):
    doc=read(f)
    for r in doc['items']:
     assert r['id'] in plan and (r['uid'],r['rep'],r['k']) not in obs
     a=r['answers'];assert len({z['seed'] for v in a.values() for z in v})==8
     assert all(z['nimg']==2 for v in a.values() for z in v)
     obs[r['uid'],r['rep'],r['k']]=(doc['sha'],*[sum(z['Y'] for z in a[side]) for side in ('pre','post')])
'''+s[s.index(' assert len(obs)==948'):]
s=s.replace("   rows[u,r['rep'],r['k']]=z","""   assert r['nimg']==min(2,r['k']+1)
   if 'insert' in r:
    ins=r['insert']
    z['mid']=opts(ins['opt'],q['options'].index(gold))['g'] if q['options'] else np.exp(np.mean([ins['per_token'][i] for i in body]))
   rows[u,r['rep'],r['k']]=z""")
s=s[:s.index(' vis={')]+""" vis={}
 for f in sorted((G/'vis').glob('*.json')):
  j=read(f)
  if j['job']['panel']=='train':
   for z in j['rows']:vis[j['job']['uid'],z['i'],z['k']]=z
"""+s[s.index(' out=[]'):]
s=s.replace("  if 'hf' in e:assert abs(e['hf']-(b['wrap']-a['wrap']))<1e-6","  if k==1 and 'hf' in e:assert abs(e['hf']-(b['wrap']-a['wrap']))<1e-6")
s=s.replace("   assert obs[key]==(a['sha'],e['before'],e['after'])","   assert obs[key][0]==a['sha']\n   e['before'],e['after']=obs[key][1:]")
s=s.replace("  if key in vis:","  if 'mid' in a and d['mc']:d.update(p_text=a['mid']-a['g'],p_resid=b['g']-a['mid'])\n  if key in vis:")
s=s[:s.index(' old=pd.read_csv')] + """ for name in ['gray','detail','dual_gray']:
  if name not in d:d[name]=np.nan
 if len(vis):assert len(d.query('kept==1 and mc==1'))==362
 df.to_csv(P/'first_included.csv',index=False)
"""+s[s.index(" d.to_csv(P/'F4.csv'"):]
s=s[:s.index(' q={r',s.index('def spatial'))]+""" q={r['i']:r for r in map(json.loads,gzip.open(P/(tag+'.jsonl.gz')))}
 old={r['i']:r for r in map(json.loads,(P/(tag+'.jsonl')).open())}
 assert len(q)==len(old)==(383 if tag=='B' else 206)
 frames={}
 for i,z in old.items():
  assert z['uid']==q[i]['uid']
  for side in ['pre','post']:
   a=opts(z[side+'_logits'],z['target']);a['vocab']=z[side+'_vocab'];frames[i,side]=a
   assert abs(a['g']-z[side])<1e-6
"""+s[s.index(' out=[]',s.index('def spatial')):]
s=s.replace("P.parent/(tag+'_rows.csv')","P.parent/'action_likelihood_20261221'/(tag+'_rows.csv')")
s=s[:s.index(" if tag=='S':",s.index("def spatial"))]+s[s.index(' df.to_csv(P/(tag'):]
Path('dataset.py').write_text(s)
s=(o/'stats.py').read_text().replace("P.parent/'S_rows.csv'","P.parent/'action_likelihood_20261221/S_rows.csv'").replace("+(['raw_old','neutral_old'] if tag=='S' else [])","").replace("  report(kind,'old_screen'","  if d.kept.sum():report(kind,'old_screen'")
Path('stats.py').write_text(s)
for f in ['extra','contrasts','checks']:shutil.copy(o/(f+'.py'),'.')
a=Path('../delay_credit_auc_20261222')
s=(a/'audit.py').read_text().replace("M/'action_likelihood_20261221/retest/F4.csv'","D/'F4.csv'").replace(" and p.gate.sum()==71","")
Path('audit.py').write_text(s[:s.index("if __name__")]+"""if __name__=='__main__':
 f4()
 pd.DataFrame(out).to_csv('results.csv',index=False)
 pd.DataFrame(sources).to_csv('sources.csv',index=False)
""")
for f in ['placement','reliability']:shutil.copy(a/(f+'.py'),'.')
b=Path('../gold_location_20261224')
s=(b/'panel.py').read_text().replace("C/'gold_condition_20261212/data/rows'","D/'records/rows'")
Path('frame.py').write_text(s[:s.index("if __name__")])
r=Path('../positive_evidence_20261224')
shutil.copy(r/'credit.py','.')
s=(r/'compare_auc.py').read_text().replace('from panel import build','from frame import build').replace("root.parent/'delay_credit_auc_20261222/f4_scores.csv'","root/'f4_scores.csv'").replace("root.parent/'gold_echo_20261224/endpoints.csv'","root/'endpoints.csv'").replace("['path','state','k'","['path','k'")
s=s.replace("f=read(location","pd.DataFrame(rows).to_csv('pos_f4.csv',index=False)\nif not Path('endpoints.csv').exists():sys.exit()\nf=read(location")
Path('positive.py').write_text(s)
