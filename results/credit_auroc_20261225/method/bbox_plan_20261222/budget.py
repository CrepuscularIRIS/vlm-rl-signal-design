"""Outcome-tied diagnostic of actual remaining cost. Same historical Y, no proposed selector."""
from independent import *
data=list(endpoints())
ledger={(x['uid'],x['actor']):x for x in csv.DictReader((s/'pairs.csv').open())}
for r in data:
    a=ledger[r['uid'],r['actor']]
    r['D']=float(a['tail1'])-float(a['tail0'])
out={}
for label,subset in [('both_success',[r for r in data if r['y0']==r['y1']==1]),('both_failure',[r for r in data if r['y0']==r['y1']==0])]:
    for name,ss in [(label,subset),(label+'_different_cost',[r for r in subset if r['D']])]:
        v=summarize(ss)
        out[name]=v
        print(name,len(ss),v['families'],v['stats']['D_std'],v['stats']['D_raw'])
(base/'budget.json').write_text(json.dumps(out,indent=2))
