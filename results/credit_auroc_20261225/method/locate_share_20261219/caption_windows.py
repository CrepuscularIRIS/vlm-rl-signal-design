"""Check text sensitivity of progress and assignment on saved paired readers."""
from pathlib import Path
import csv, json, gzip
from collections import defaultdict, Counter
root=Path(__file__).resolve().parent
c=defaultdict(Counter)
families=defaultdict(set)
bands={'G2':0.06209738914294238,'G4':0.01}
rows=defaultdict(dict)
for x in csv.DictReader((root.parent/'neutral_kappa_20261219/replay_turns.csv').open()):
    key=(x['uid'],x['rep'],x['kind'],x['family'],int(x['n']))
    seq=rows[key].setdefault(x['reader'],[float(x['before'])])
    assert seq[-1]==float(x['before']) and len(seq)==int(x['t'])
    seq.append(float(x['after']))
assert len(rows)==485 and sum(k[-1] for k in rows)==971
def gates(v,j,tau):
    a,b,h=v[j-2:j+1]
    return (abs(b-a)<=tau and h-a>tau and h-b>tau, abs(b-a)<=tau and h-a>tau and h-max(v[:j])>tau)
def record(study,kind,fam,r,m):
    assert len(r)==len(m)
    tau=bands[kind]
    for j in range(1,len(r)):
        for st in [study,study+'_'+kind]:
            for label in ['any']+(['paired'] if j>=2 else [])+(['no_root'] if j>=3 else []):
                for k in range(1,min(j,3)+1):
                    key=f'{st}/{label}/d{k}'
                    x=r[j]-r[j-k];y=m[j]-m[j-k]
                    assert -1<=x<=1 and -1<=y<=1
                    c[key].update(n=1,opp=x*y<0,strong=min(abs(x),abs(y))>tau,conflict=x*y<0 and min(abs(x),abs(y))>tau,
                        raw_up=x>tau,neutral_up=y>tau,both_up=min(x,y)>tau,raw_up_neutral_down=x>tau and y< -tau,
                        raw_down_neutral_up=y>tau and x< -tau,abs_gap=abs(x-y))
                    families[key].add(fam)
                if j>=2:
                    for rule,a,b in zip(['K1','Peak'],gates(r,j,tau),gates(m,j,tau)):
                        key=f'{st}/{label}/{rule}'
                        c[key].update(n=1,raw=a,neutral=b,both=a and b,either=a or b)
                        if a!=b:
                            v=m if a else r
                            fail=[abs(v[j-1]-v[j-2])>tau,v[j]-(v[j-1] if rule=='K1' else max(v[:j]))<=tau,v[j]-v[j-2]<=tau]
                            assert any(fail)
                            c[key].update(flat_fails=fail[0],rise_fails=fail[1],net_fails=fail[2],
                                flat_alone=fail==[True,False,False],rise_alone=fail==[False,True,False],net_alone=fail==[False,False,True],multiple=sum(fail)>1)
                        if a or b:families[key].add(fam)
for (uid,rep,kind,fam,n),v in rows.items():
    g,m=v['raw'],v['neutral']
    assert len(g)==n+1
    record('SG17',kind,fam,g,m)
    record('sharedroot',kind,fam,g,[g[0],*m[1:]])
with gzip.open(root.parent/'gold_paths_20261219/B16.csv.gz','rt') as f:
    for row in csv.DictReader(f):
        if row['kind']!='G2':continue
        a,b=([float(row[p+str(i)]) for i in range(int(row['n'])+1)] for p in ('r','m'))
        record('B16',row['kind'],row['family'],a,b)
for k,v in c.items():
    v['families_any_or_trigger']=len(families[k])
    if 'abs_gap' in v:v['mae']=v.pop('abs_gap')/v['n']
    if k.endswith('/d2'):assert v['n']==c[k[:-1]+'1']['n'] or '/any/' in k
    if 'either' in v:assert v['either']==v['raw']+v['neutral']-v['both']
assert c['SG17/paired/d2']['n']==486
(root/'caption_windows.json').write_text(json.dumps(c,indent=1))
for s in ['SG17','SG17_G2','SG17_G4','sharedroot','B16']:
 for k in ['paired/d1','paired/d2','paired/K1','paired/Peak','no_root/d1','no_root/d2','no_root/d3','no_root/K1']:
    v=c[s+'/'+k];print(s,k,' '.join(str(round(v[z],3)) for z in (['n','opp','strong','conflict','raw_up','neutral_up','both_up','mae','families_any_or_trigger'] if '/d' in k else ['n','raw','neutral','both','either','families_any_or_trigger'])))
