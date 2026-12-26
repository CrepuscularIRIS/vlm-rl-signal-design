"""Post hoc description of two completed runs. Uses local data only."""
from collections import Counter
from hashlib import sha256
from itertools import groupby,islice
import json, math
from pathlib import Path

base=Path(__file__).resolve().parents[3]/'ideaspark_run/condition-continue-credit'
sg=base/'sg51_mentor_20261219/raw'
log=base/'sg_log8_20261219_v1'
end=log/'receipts/final'
src=sg/'eval_sc_ab_20261204T164351Z_B_B11'
def read(f):
    return json.loads(f.read_text())
cases_file=src/'cases.jsonl'
assert sha256(cases_file.read_bytes()).hexdigest()==read(src/'run_provenance.json')['configuration']['cases_sha256']
cases={x['uid']:x for x in map(json.loads,cases_file.open())}
a,b=read(log/'SG8_B11.json'),read(end/'SGLog8_B11.json')
assert len(a)==1000 and set(a)==set(b)=={u for us in read(log/'panel.json').values() for u in us}
pair=read(end/'paired_B11_8.json')
for p,name in ((a,'SG8'),(b,'SGLog')):
    assert [sum(v) for v in zip(*[(x['correct'],x['crops'],int(x['crops']>=6),int(x['crops']==11)) for x in p.values()])]==pair['micro'][name+'_totals']
out={'evaluation':{},'all_cases':Counter(x['answer_kind'] for x in cases.values()),'train':{}}
for k in ('mcq','short'):
    ids=[u for u in a if cases[u]['answer_kind']==k]
    assert all(a[u]['benchmark']==b[u]['benchmark']==cases[u]['benchmark'] and bool(cases[u]['choices'])==(k=='mcq') for u in ids)
    v=out['evaluation'][k]=dict(n=len(ids),wins=sum(a[u]['correct']<b[u]['correct'] for u in ids),losses=sum(a[u]['correct']>b[u]['correct'] for u in ids))
    for p,name in ((a,'SG8'),(b,'SGLog8')):
        v[name]=dict(correct=sum(p[u]['correct'] for u in ids),crops=sum(p[u]['crops'] for u in ids),sixth=sum(p[u]['crops']>=6 for u in ids))
assert sum(v['n'] for v in out['evaluation'].values())==1000

def normalize(values):
    if not values: return []
    mu=math.fsum(values)/len(values)
    sd=math.sqrt(math.fsum((v-mu)**2 for v in values)/len(values))
    return [0. if abs(v-mu)<=4*math.ulp(1.) else max(-5.,min(5.,(v-mu)/(sd+1e-6))) for v in values]

for file,name in ((sg/'formal_v1_grpo/signed_gold_q4b_20261218_v1/cost_rollouts.jsonl','SG8'),(end/'training/cost_rollouts.jsonl','SGLog8')):
    rows=list(islice(map(json.loads,file.open()),8*2048))
    assert Counter(x['step'] for x in rows)=={i:2048 for i in range(1,9)}
    keyset=Counter((x['step'],x['qid'],x['kind']) for x in rows)  # batch row indices change with packing
    if name=='SG8': ref=keyset
    else: assert ref==keyset
    out['train'][name]=counts={k:Counter() for k in ('G2','G4')}
    for _,group in groupby(rows,key=lambda x:(x['step'],x['qid'])):
        g=list(group)
        assert len(g)==8 and len({x['kind'] for x in g})==1
        c=counts[g[0]['kind']]
        c['groups']+=1
        prob=[];logs=[];actual=[];low=[];high=[]
        for x in g:
            c['rollouts']+=1
            c['executed']+=x['C']
            f=x.get('fw')
            if not f:continue
            scores=f['gold']
            ll=f.get('log_gold') or list(map(math.log,scores))
            ds=f['S']
            tr=f.get('probability_share',f['share'])
            inc=[v-u for u,v in zip(ll,ll[1:])]
            sh=[(d/ds[j+1])*inc[j+1] if d else 0. for j,d in enumerate(tr)]
            for t,(u,v) in enumerate(zip(scores,scores[1:])):
                prob.append(ds[t]+tr[t]-(tr[t-1] if t else 0.))
                logs.append(inc[t]+sh[t]-(sh[t-1] if t else 0.))
                actual.append(f['z'][t])
                low.append(u<v<=.05)
                high.append(v-u>=.20)
        for p,l,z,small,big in zip(normalize(prob),normalize(logs),actual,low,high,strict=True):
            assert abs(z-(p if name=='SG8' else l))<1e-9
            c['turns']+=1
            c['opposite_z']+=int(p*l<0)
            for yes,label in ((small,'small_up'),(big,'up_20pp')):
                if yes:
                    c[label]+=1
                    c[label+'_strong_prob']+=int(p>=1)
                    c[label+'_strong_log']+=int(l>=1)
print(json.dumps(out,indent=2))
