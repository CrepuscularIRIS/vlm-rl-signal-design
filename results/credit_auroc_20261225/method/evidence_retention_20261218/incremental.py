"""Matched diagnostic using archived H1, no new model fit. Ordered comparisons are diagnostic only."""
import json, csv
from pathlib import Path
from itertools import combinations
from collections import Counter,defaultdict
import numpy as np
p=Path(__file__).resolve().parent
def load(r):return list(map(json.loads,(p.parent/r).open()))
s={r['key']:r for r in load('probe_suite_20261218/scores.jsonl') if r['model']=='natural'}
st={(r['uid'],r['sample']):r for r in load('state_bank_20261218/bank/state.jsonl') if r['split']=='natural'}
a=load('commit_attention_20261218/paths.jsonl')
rows=[]
for x in a:
    if (x['uid'],x['slot']) not in st:continue
    r=st[x['uid'],x['slot']];v=s[r['key']]
    assert r['gold']==x['p_gold'][1] and v['actual']==[[x['T']-1,x['Y']]] and x['family']==r['family']
    rows.append(dict(f=x['family'],src=r['bench'],G=r['gold'],G0=x['p_gold'][0],e=r['p_continue'],R=v['R'],start=x['correct1'],unique=not x['tie1'],N=x['T']-1,long=int(x['T']>=4),lost=x['loss1'],end_wrong=1-x['directT'],wrong=int(1-x['Y'])))
assert len(rows)==426
with open(p/'h1.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def paired(data,label):
    print(label,len(data),len(set(x['f'] for x in data)),Counter(x['src'] for x in data),[sum(x[k] for x in data) for k in ['long','lost','end_wrong','wrong']])
    for comp in ['same_family','match_G_e','match_G_e_G0']:
        sel=[(x,y) for x,y in combinations(data,2) if (x['f']==y['f'] if comp=='same_family' else x['f']!=y['f'] and x['src']==y['src'] and abs(x['G']-y['G'])<=.1 and abs(x['e']-y['e'])<=.1 and (comp=='match_G_e' or abs(x['G0']-y['G0'])<=.1))]
        for key in ['N','long','lost','end_wrong','wrong']:
            diff=[(x,y) for x,y in sel if x[key]!=y[key]]
            if not diff:print(comp,key,0);continue
            fs=sorted(set(x['f'] for pair in diff for x in pair))
            pos={f:i for i,f in enumerate(fs)}
            ix,jx=np.array([(pos[x['f']],pos[y['f']]) for x,y in diff]).T
            score=.5+.5*np.sign([(x[key]-y[key])*(x['R']-y['R']) for x,y in diff])
            weights=np.random.default_rng(20261218).multinomial(len(fs),[1/len(fs)]*len(fs),10000)
            weights=weights[:,ix]*(1 if comp=='same_family' else weights[:,jx])
            ok=weights.sum(1)>0
            q=np.quantile((weights[ok]@score)/weights[ok].sum(1),[.025,.975])
            print(comp,key,len(diff),len(fs),round(score.mean(),3),np.round(q,3))
for label,sel in [('all_continue',[x for x in rows if x['N']]),('correct_continue',[x for x in rows if x['start'] and x['N']]),('unique_correct_continue',[x for x in rows if x['start'] and x['N'] and x['unique']])]:
    paired(sel,label)
