from pathlib import Path as P
C=P('../../ideaspark_run/condition-continue-credit')
d=C/'c2c_router_stage2_20261206'
s=(d/'run_local_k8.py').read_text().replace("D=Path(__file__).resolve().parent","import history\nD0=Path(__file__).resolve().parent\nD=D0.parents[1]/'ideaspark_run/condition-continue-credit/c2c_router_stage2_20261206'").replace("out=D/'results'","out=D0/'results'").replace("pfpath=out/","pfpath=D/'results'/")
s=s.replace('_,r,plen,_=R.render_fast(st,proc)',"""req_st,keep=history.project(st,'latest')
   _,r,plen,_=R.render_fast(req_st,proc)
   assert len(req_st.images)==r['prompt_token_ids'].count(151655)==2
   j.setdefault('visibility',[]).append([list(keep),plen])""").replace("dict(uid=c['uid'],benchmark=","dict(visibility=j['visibility'],uid=c['uid'],benchmark=")
assert 'history.project' in s
P('local_k8.py').write_text(s)
s=P('../probe_suite_20261218/suite.py').read_text()
s=s.replace('from train import','import sys\nsys.path.insert(0,"../future_success_20261218")\nfrom train import').replace("for tag in ['natural','SG16','SFT','A','B']:","""for tag in ['SFT','A','B']:
        draws_new={(v['uid'],v['rep']):v for v in map(json.loads,open('records/results/'+tag+'.jsonl'))}
        for ii,w in enumerate(a):
            if w['split']!='panel' or w['readout']!=tag:continue
            group=[draws_new[w['uid'],j] for j in range(8)]
            assert all(r['prefix']==w['prefix'] for r in group)
            y[ii]['draws']=[[r['new_crops'],r['Y']] for r in group]""")
P('suite.py').write_text(s+'\nimport csv\nm=json.load(open("metrics.json"))["results"]\n'+''.join(P('../probe_suite_20261218/verify.py').read_text().splitlines(keepends=True)[54:-1]))
s=P('../action_likelihood_20261221/analyze.py').read_text()
s='import sys\nsys.path.insert(0,"../action_likelihood_20261221")\n'+s.replace("+(['B.first.jsonl','B.last.jsonl'] if tag=='B' else [])","")
s=s[:s.index("  d=d.merge(old")]+s[s.index(" assert not d.isna()"):]
s=s.replace("gold='raw' if tag=='S' else 'delta'","gold='delta'").replace("+(['neutral','delta','prior_delta'] if tag=='S' else [])","")
P('geo.py').write_text(s.replace("tag+'_auc.csv'","tag+'_geo.csv'"))
s=P('../delay_credit_auc_20261222/stress.py').read_text().split("for col in ['raw','neutral']:")[0]
P('stress.py').write_text(s+"pd.DataFrame(out).to_csv(D/'stress.csv',index=False)\n")
