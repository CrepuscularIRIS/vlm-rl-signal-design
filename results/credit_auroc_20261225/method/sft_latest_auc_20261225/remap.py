from pathlib import Path as P
d=P('reselected')
for file in ['cf_frame.csv','cf_panel.json','f4_scores.csv','locgrade.py','locextra.py','locstats.py','regrade.py','compare.py','echo.py','mass.py','k8.py','positive.py','state_value.py','paired_actions.py','scoreCF.sh','dataset.py']:
 if file.endswith('.py'):
    s=P(file).read_text().replace("Path('../","Path('../../").replace("'../gold_location_20261224'","'../../gold_location_20261224'").replace('216*215/(54*53)','252*251/(63*62)')
    if file=='locgrade.py':
        s=s[:s.index(' panel=json.loads')]+""" panel=[a for a in json.loads(Path('cf_panel.json').read_text()) if a['id'] in set(x.id)]
"""+s[s.index(' results=[];seen'):]
        s=s.replace('==200','==226').replace('==37','==42')
    if file=='locstats.py':s=s.replace('70 if y else 44','82 if y else 48')
    if file=='regrade.py':s=s.replace('==200','==226').replace('==400','==452').replace('==25600','==28928')
    if file in ('echo.py','compare.py'):s=s.replace('==200','==226')
    if file=='positive.py':
        s=s.replace("root.parent/'gold_location_20261224'","root.parents[1]/'gold_location_20261224'").replace('==128','==148').replace('==114','==134').replace('f.hit_archive','f.hit')
    if file=='k8.py':s=s.replace("Path('../state_bank","Path('../../state_bank")
    (d/file).write_text(s)
 else:
    name='frame.csv' if file=='cf_frame.csv' else file
    if not (d/name).exists():(d/name).symlink_to('../'+file)
s=P('../gold_location_20261224/stats_loc.py').read_text().replace('216*215/(54*53)','252*251/(63*62)')
(d/'weighted.py').write_text(s)
for f in ('positive','echo','locextra'):
 p=d/(f+'.py');p.write_text(p.read_text().replace('from stats_loc import','from weighted import'))
