from analysis import *
from reward_caption import _LETTER
ds=load()
f=list(csv.DictReader(open('families.csv')))
flat=[]
for j,q in enumerate(qs):
    if q['kind']!='mcq': continue
    def opt(t):return t.strip().upper().lstrip('(').rstrip(')')
    real,blur=[Counter(opt(s) for s in ds['read',j,x,'none','now']['draws']) for x in ('real','blur')]
    if real==blur:flat.append(j)
print('MCQ exact same four-answer histogram (post-hoc)',len(flat),[qs[j]['uid'] for j in flat])
print('families with unequal Q',sum(float(f[j]['non_tie'])>0 for j in flat))
print('flat mean L',mean(float(f[j]['L']) for j in flat))
def loo(skip):
    vals=[dict(L=float(r['L'])) for r in f if r['uid']!=skip]
    return conf(vals,['L'])['L']
main=mean(float(r['L']) for r in f)
worst=min(f,key=lambda x:float(x['L']))
print('largest negative family',worst['uid'],float(worst['L'])/37/main,'leave out',loo(worst['uid']))
print('Q ties',Counter(tuple(sorted([float(r['QA']),float(r['QB'])])) for r in csv.DictReader(open('pairs.csv')) if float(r['QA'])==float(r['QB'])))
for k in ['real','blur']:
 print('greedy',k,Counter(ds['pick',idx,0,k]['greedy']+ds['pick',idx,1,k]['greedy'] for idx in range(303)))
print('L for reader splits (post-hoc)')
for sub in [(0,1),(2,3)]:
    per=defaultdict(list)
    for s in csv.DictReader(open('pairs.csv')):
        j=int(s['j']);q=qs[j];g=gold[q['uid']]
        def value(a):
            rw=ds['read',j,'real',a,'uniform']['draws']
            return mean(judge('G2' if q['kind']=='mcq' else 'G4',rw[i].strip(),g['answer'],{},g['question']) for i in sub)
        per[j].append((float(s['pR'])-float(s['pC']))*(value(s['a'])-value(s['b'])))
    print(sub,conf([dict(L=mean(v)) for v in per.values()],['L']))
