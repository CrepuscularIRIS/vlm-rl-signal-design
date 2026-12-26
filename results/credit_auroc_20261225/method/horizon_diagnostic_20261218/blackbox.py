"""Read the five archived models. Keep two tool protocols separate."""
import csv,hashlib,json
from pathlib import Path
from collections import defaultdict
p=Path(__file__).resolve().parent
bench=p.parents[1]/'ideaspark_run/condition-continue-credit/behavior_testbed'
local=bench/'r51_four_state_20261203'
api=bench/'three_state_api_20261203'
def verified(path,digest):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
    return map(json.loads,path.open())
D=defaultdict(dict)
def key(r):return (r['uid'],r['arm'],r['rep'])
v=json.loads((local/'SUMMARY.json').read_text())['verification']
for m,tag in zip(['4K SFT','SFT+GRPO (51)','Reset+GRPO (51)'],['SFT','Standard','R51']):
    name=tag+'_B5'
    for r in verified(local/'results'/(name+'.jsonl'),v[name]['raw_sha256']):
        assert key(r) not in D[m]
        D[m][key(r)]=(0 if r['arm']=='C_ref' else r['delivered_new_crops'],r['Y'])
def infra(r):
    t=r['terminal']
    return t in ('provider_paused','route_paused','http_error','model_mismatch','runner_error') or t.startswith(('transport_','envelope_'))
canon={}
for file,digest in json.loads((api/'VERIFICATION.json').read_text())['source_files'].items():
    for r in verified(api/file,digest):
        m={'glm':'GLM-5.4','ds1':'DeepSeek-v4.1-flash','ds2':'DeepSeek-v4.1-flash'}[r['route_api']]
        k=m,key(r)
        assert k not in canon or infra(canon[k])
        canon[k]=r
assert len(canon)==792
for (m,k),r in canon.items():
    assert not infra(r)
    D[m][k]=(sum(t['status']=='crop' for t in r['turns']),r['Y'])
ref=bench/'five_model_cbmt_20261203/table.csv'
with (p/'blackbox.csv').open('w') as f:
    w=csv.writer(f);w.writerow(['protocol','model','scope','state','n','avg_extra','correct_N0','correct_N1','correct_N2','correct_N3','correct_N4','correct','full_fail'])
    common=set.intersection(*[{u for (u,a,i),(n,y) in rows.items() if a=='C_ref' and y} for rows in D.values()])
    assert len(common)==7
    for s in csv.DictReader(ref.open()):
        m=s['model']
        a=s['state']
        rows=D[m]
        assert len(rows)==396
        z=[t for (u,b,i),t in rows.items() if b==a and (s['scope']=='all12' or u in common)]
        assert len(z)==int(s['draws']) and all(0<=n<=4 for n,y in z)
        c=sum(n for n,y in z)/len(z)
        hits=[sum(y for n,y in z if n==j) for j in range(5)]
        assert sum(hits)==int(s['correct']) and abs(c-float(s['new_crops']))<1e-8
        w.writerow([s['protocol'],m,s['scope'],a,len(z),c,*hits,sum(hits),sum(n==4 and not y for n,y in z)])
