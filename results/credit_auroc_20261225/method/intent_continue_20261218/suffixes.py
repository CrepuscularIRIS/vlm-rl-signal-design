"""Where differences survive matching, as descriptive counts only."""
from recheck import D,P,F,read
from collections import defaultdict,Counter
import json,itertools
paths={'B16':D/'v6_min_training_20261206/step16_audit/baselines/results/B.jsonl',
       'B51':D/'c2c_router_stage2_20261206/results/B51.jsonl'}
prefix={}
out={}
for model,path in paths.items():
    panel=defaultdict(dict)
    for r in map(json.loads,path.open()):
        if r['arm']!='K':continue
        u=r['uid']
        assert prefix.setdefault(u,r['natural_prefix'])==r['natural_prefix']
        assert len(r['boxes'])==r['new_crops']+1 and r['rep'] not in panel[u]
        panel[u][r['rep']]=r
    assert len(panel)==len(prefix)==152 and all(set(s)==set(range(8)) for s in panel.values())
    out[model]={}
    for valid in [False,True]:
        matches=Counter()
        for g in panel.values():
            s=[r for r in g.values() if r['new_crops']>0 and (not valid or (r['legal'] and r['terminal']=='answer'))]
            tags=set()
            for a,b in itertools.combinations(s,2):
                tags.add('two_continue')
                if a['Y']==b['Y']:continue
                tags.add('mixed')
                if a['new_crops']!=b['new_crops']:continue
                tags.add('cost')
                x,y=[[t['parsed'].get('behavior') for t in r['turns']] for r in [a,b]]
                if x[0]!=y[0] or x[0] not in ['locate','re_examine','fallback']:continue
                tags.add('cost_word')
                if x==y and all(x):tags.add('cost_words')
                if a['boxes'][1]==b['boxes'][1]:tags.add('cost_word_box')
            matches.update(sorted(tags))
        out[model]['legal_answer' if valid else 'all']=matches
ex=[r for r in map(json.loads,(F/'results/Standard_B5.jsonl').open()) if r['uid']=='o3bench:207' and r['arm']=='B' and r['valid'] and r['delivered_new_crops']==4 and r['turns'][0]['parsed']['behavior']=='fallback']
assert len(ex)==6 and len({r['prefix'] for r in ex})==1
out['example']=[dict(rep=r['rep'],Y=r['Y'],boxes=[t['box_abs'] for t in r['receipts']],caption=r['turns'][0]['parsed']['caption'],end=r['turns'][-1]['text'].split('<answer>')[-1].split('</answer>')[0]) for r in ex]
(P/'suffixes.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')
print(out['B16'],out['B51'])
