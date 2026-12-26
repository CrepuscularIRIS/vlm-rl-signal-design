"""Count actual logged SG advantages, without modifying scores or refitting."""
from collections import defaultdict,Counter
import json,gzip,csv
from pathlib import Path
base=Path(__file__).resolve().parent
p=base.parents[1]/'ideaspark_run/condition-continue-credit/sg16_mentor_20261218/fw.jsonl.gz'
groups=defaultdict(list)
for x in map(json.loads,gzip.open(p)):
    if x[0]=='SG': groups[x[1],x[2]].append(x)
assert len(groups)==4096 and all(len(v)==8 for v in groups.values())
out=defaultdict(Counter)
def add(key,g,t,a,d,tag):
    r=out[key]
    r.update(dict(n=1,base_neg=int(a<0),base_pos=int(a>0),final_pos=int(a+d>0),
                  final_neg=int(a+d<0),flip_up=int(a<0<a+d),flip_down=int(a>0>a+d),
                  relief_only=int(a<0 and d>0 and a+d<=0),delta_pos=int(d>0),
                  above_start=int(g[t]>g[0]),final_above_start=int(g[-1]>g[0])))
    r.setdefault('traces',0)
    if tag not in seen[key]:seen[key].add(tag);r['traces']+=1
seen=defaultdict(set)
for (step,q),group in groups.items():
    hits=sum(r[4] for r in group)
    typ='wrong' if not hits else 'right' if hits==8 else 'mixed'
    for slot,(_,_,_,n,y,a,k,g,_,ds,share) in enumerate(group):
        if not g:continue
        assert len(g)==n+1 and len(ds)==n and min(g)>=0 and max(g)<=1
        tau={'G2':.06210,'G4':.01}[k]
        tag=step,q,slot
        for t,d in enumerate(ds,1):
            h=max(g[:t]); v=g[t]; prev=g[t-1]
            restore=min(max(v-prev,0),h-prev)
            fresh=max(v-h,0)
            assert abs(restore+fresh-max(v-prev,0))<1e-9
            add(('all','all','all','all'),g,t,a,d,tag)
            if typ=='mixed' and step<=8:add(('first8','mixed','all','all'),g,t,a,d,tag)
            subset=['all']
            if t>=2:
                subset.append('later')
                if v-prev>tau:
                    subset.append('rise')
                    if h-prev>tau:
                        subset.append('rebound')
                        subset.append('rebound_break' if v>h+tau else 'rebound_no_break')
                        if v<=h+tau and v<=g[0]:subset.append('rebound_below_start')
                    else:subset.append('from_near_peak')
                elif prev-v>tau:subset.append('drop')
                else:subset.append('flat')
            for label in subset:
                for kind in [k,'all']:add((label,typ,y,kind),g,t,a,d,tag)
assert out['all','all','all','all']['n']==85117
check=out['first8','mixed','all','all']
assert (check['n'],check['flip_up'],check['flip_down'])==(36336,2740,4274)
with (base/'counts.csv').open('w') as f:
    w=csv.writer(f);w.writerow(['slice','group','Y','kind',*check.keys()])
    for key,r in out.items():
        w.writerow([*key,*[r[k] for k in check]])
