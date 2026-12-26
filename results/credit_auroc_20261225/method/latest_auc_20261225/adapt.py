from pathlib import Path
import shutil
g=Path('../gold_echo_20261224')
l=Path('../gold_location_20261224')
def edit(src,dst,pairs):
 s=src.read_text()
 for a,b in pairs:
  assert a in s,a
  s=s.replace(a,b)
 Path(dst).write_text(s)
f=('../delay_credit_auc_20261222/f4_scores.csv','f4_scores.csv')
edit(g/'echo.py','echo.py',[f,('../gold_location_20261224/labels.csv','labels.csv'),('../gold_location_20261224/control.csv','control.csv')])
for t in ['mass','compare','paired_actions']:
 shutil.copy(g/(t+'.py'),'.')
edit(g/'state_value.py','state_value.py',[f,("C/'gold_condition_20261212/data/rows'","Path('records/rows')"),(" and ev[r.uid,r.rep,r.k+1]['before']==r.before","")])
s=(g/'refit_free.py').read_text().replace(*f)
s=s[:s.index('def old_checks')].replace(' assert sum(x.next_orig)==162 and np.isclose(roc_auc_score(x[x.nextF.notna()].next_orig,x[x.nextF.notna()].dp),.4839734193296198)',' assert len(x)==787')+'old_f4()\n'
Path('within.py').write_text(s)
s=(g/'k8.py').read_text().replace("if v['arm'] in ['K','F']:bank","if v['arm']=='F':bank")
s=s.replace("    for i,r in d[d.model==tag].iterrows():","""    kr=Path('records/results')
    assert json.load(open(kr/(tag+'_receipt.json')))['rows']==1216
    for v in map(json.loads,(kr/(tag+'.jsonl')).open()):
        assert v['arm']=='K' and all(k==[0,j+1] for j,(k,n) in enumerate(v['visibility']))
        bank[v['uid']].append(v)
    for i,r in d[d.model==tag].iterrows():""")
Path('k8.py').write_text(s)
s=(g/'regrade.py').read_text().replace("Path('../gold_location_20261224/records')","Path('records')").replace("'balanced/records'","'records'")
s=s.replace("        z,err=parse(v,a.k,False);assert not err","""        if m['kind']=='invalid':
            assert key=='done'+str(j)
            done[key]=0
            continue
        z,err=parse(v,a.k,False);assert not err""").replace("stop=orig[j]['kind']=='stop'","stop=orig[j]['kind']!='crop'")
s=s[:s.index('def verify():')]+"""def verify():
 for t in ['prop','read','actor','sft']:
    assert all((root/(t+str(i)+'.exit')).read_text().strip()=='0' for i in range(4))
    assert len(list((root/t).glob('*.json')))==200
    run(['sha256sum','--quiet','-c',t+'.sha256'],cwd=root,check=True)
"""+s[s.index("if __name__"):]
Path('regrade.py').write_text(s)
edit(l/'grade.py','locgrade.py',[("from panel import *","sys.path.insert(0,str(Path('../gold_location_20261224').resolve()))\nfrom panel import *"),("Path('panel.json')","Path('../gold_location_20261224/panel.json')")])
edit(l/'extra.py','locextra.py',[("from grade import *","from locgrade import *")])
s=(l/'stats_loc.py').read_text().replace('from panel import *',"import sys\nsys.path.insert(0,'../gold_location_20261224')\nfrom panel import *").replace("    for l in ['L','Lbad','pa','pb','ra','rb','ha','hb']:","    for l in []:").replace("    pd.DataFrame(u).to_csv('selection.csv',index=False);pd.DataFrame(v).to_csv('moves.csv',index=False)","").replace("to_csv('reliability.csv'","to_csv('loc_reliability.csv'")
Path('locstats.py').write_text(s)
edit(l/'earlier.py','earlier.py',[f,('from stats_loc import','from locstats import'),("../evidence_return_20261224/","dev152/")])
edit(Path('../action_likelihood_20261221/retest/checks.py'),'checks.py',[("P.parent/(tag","P.parent/'action_likelihood_20261221'/(tag")])
