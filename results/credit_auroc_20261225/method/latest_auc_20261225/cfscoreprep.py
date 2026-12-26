from pathlib import Path as P
d=P('reselected');d.mkdir(exist_ok=True)
import pandas as pd
p=P('locgrade.py')
s=p.read_text()
if 'gate_pick_archive' not in s:
 s=s.replace(' results=[];seen=set();raw=[]',""" for m in ['gate_pick','s_pick','pos_pick']:
    x[m+'_latest']=x[m]
    x[m]=x[m+'_archive']
 results=[];seen=set();raw=[]""")
p.write_text(s)
p=P('regrade.py');s=p.read_text().replace("glob('*.json')))==200","glob('*.json')))==249")
p.write_text(s)
p=P('paired_actions.py');p.write_text(p.read_text().replace('../gold_location_20261224/action_grades','action_grades'))
p=P('echo.py');p.write_text(p.read_text().replace("to_csv('f4.csv'","to_csv('echo_f4.csv'"))
p=P('positive.py');p.write_text(p.read_text().replace('and z.hit.eq(1).all()','and f.hit.eq(1).all()'))
p=P('state_value.py');s=p.read_text().replace('==142 and',' and')
p.write_text(s)
for file in ['cf_frame.csv','cf_panel.json','records','f4_scores.csv','locgrade.py','locextra.py','locstats.py','regrade.py','compare.py','echo.py','mass.py','k8.py','positive.py','state_value.py','paired_actions.py','scoreCF.sh']:
 if file.endswith('.py'):
    s=P(file).read_text().replace("Path('../","Path('../../").replace("'../gold_location_20261224'","'../../gold_location_20261224'")
    if file=='locgrade.py':
        s=s[:s.index(' panel=json.loads')]+""" panel=[a for a in json.loads(Path('cf_panel.json').read_text()) if a['id'] in set(x.id)]
"""+s[s.index(' results=[];seen'):]
        s=s.replace('==200','==203').replace('==37','==38')
    if file=='locstats.py':s=s.replace('70 if y else 44','74 if y else 42')
    if file=='regrade.py':s=s.replace('==400','==406').replace('==25600','==25984')
    if file=='echo.py':s=s.replace('==200','==203')
    if file=='compare.py':s=s.replace('==200','==203')
    if file=='positive.py':
        s=s.replace("root.parent/'gold_location_20261224'","root.parents[1]/'gold_location_20261224'").replace("read(location/'frame.csv')","read(root/'frame.csv')").replace('==128','==135').replace('==114','==124')
    if file=='k8.py':s=s.replace("Path('../state_bank","Path('../../state_bank")
    (d/file).write_text(s)
 else:
    name='frame.csv' if file=='cf_frame.csv' else file
    if not (d/name).exists():(d/name).symlink_to('../'+file)
x=pd.read_csv('frame.csv')
q=pd.read_csv('cf_frame.csv')
for a in [x,q]:
 z=a[a['sample']].merge(pd.read_csv('f4_scores.csv')[['uid','rep','k']].assign(k=lambda x:x.k-1),on=['uid','rep','k'])
 print(len(z),z.state.nunique(),z.fam.nunique())
