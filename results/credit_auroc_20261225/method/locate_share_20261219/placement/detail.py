"""First occurrence per path and aligned-placement support. Read-only analysis."""
import gzip,json,csv
from pathlib import Path
from collections import Counter,defaultdict
here=Path(__file__).resolve().parent
bands=json.load((here/'summary.json').open())['bands']
counts=defaultdict(Counter); pats=defaultdict(Counter); examples={}
def record(k,y):
    counts[k].update(n=1,win=y)
with (here/'added.csv').open('w') as out:
    w=csv.writer(out);w.writerow(['step','qid','i','kind','group','y','pattern','early','late','peak','pre','after','end','next','below','final','g','SG','Peak','K0','K1','K2'])
    for x in map(json.loads,gzip.open(here/'paths.jsonl.gz')):
        g=x['g'];p=x['pattern'];t=bands[x['kind']];y=x['y'];A=x['adv']; phase='early' if x['step']<=16 else 'late'
        for key in ['old','local','two','added','below','dip_above','erased']:
            if key not in x['labels']:continue
            j=next(i for i,lab in x['windows'] if key in lab)
            prev=max(g[:j+1]); after=g[j+1]; pre=g[j-1]; peak_gap=prev-after
            later=g[j+2:]
            flags=[key, key+'/'+phase,key+'/position'+str(j),key+'/'+x['group'],key+'/'+x['kind']]
            if key=='added':
                flags+=['added/next_'+(p[j+1] if later else 'end'),'added/prev_'+p[j-2],'added/any_prior_D_'+str('D' in p[:j-1]),'added/prev_deficit_'+str(prev-pre>t)]
                if peak_gap>0:flags.append('added/below')
                if peak_gap>t:flags.append('added/deep')
                if p.startswith('DFU'):flags.append('added/DFUstart')
                if p[j-2]=='D':flags.append('added/DFU')
                pats[p].update(n=1,win=y)
                final='lost' if g[-1]<after-t else 'higher' if g[-1]>after+t else 'held'
                w.writerow([x['step'],x['qid'],x['row'],x['kind'],x['group'],y,p,j,j+1,prev,pre,after,g[-1],p[j+1] if later else 'end',peak_gap>0,final,g,*[A[a] for a in ['SG','Peak','K0','K1','K2']]])
                if x['kind']=='G2' and x['step']>1 and x['group'].startswith('mix') and p in ['DFUU','DFUD','DFUF'] and after<prev-t and A['K0'][j-1]<=0<A['K1'][j-1]:
                    examples.setdefault(p+str(y),x)
            for k in flags:
                record(k,y)
                counts[k].update(followed=int(bool(later)),kept=int(bool(later) and g[-1]>=after-t),lost=int(bool(later) and g[-1]<after-t),higher=int(bool(later) and g[-1]>after+t),
                 reached=int(any(v>=prev-t for v in later)),broke=int(any(v>prev+t for v in later)),end_return=int(g[-1]>=prev-t),end_above_start=int(g[-1]>g[0]+t))
        for i,lab in x['windows']:
            if 'local' not in lab or x['step']==1:continue
            for k in ['local']+[v for v in lab if v in ('old','added','two')]:
                for key in ['update/'+k,'update/'+k+'/'+x['group']]:
                    record(key,y)
                    q=counts[key];q['forward']+=i+1<len(p);q['both_neighbors']+=i+1<len(p)
                    for a in A:
                        q[a+'_early']+=A[a][i-1]>0;q[a+'_late']+=A[a][i]>0
                        q[a+'_bothpos']+=A[a][i-1]>0 and A[a][i]>0
                    for a in ['Peak','K0']:
                        q[a+'_early_gain']+=A[a][i-1]<=0<A['K1'][i-1]
                        q[a+'_late_loss']+=A[a][i]>0>=A['K1'][i]
                    if 'two' in lab:
                        for a in ['K1','K2']:q[a+'_far']+=A[a][i-2]>0
        for j,v in enumerate(p):
            if v!='U':continue
            record('rise/'+('both' if 0<j<len(p)-1 else 'first' if j==0 else 'last'),y)
assert counts['added']['n']==1835 and counts['below']['n']==1196 and counts['update/local']['n']==6573
(here/'details.json').write_text(json.dumps(dict(counts=counts,patterns=pats,examples=examples),ensure_ascii=False,indent=1))
for k,q in counts.items():
    if k in ['added','below','added/deep','local','two','old','update/local/mix_loss','update/added/mix_loss','update/two','update/added'] or k.startswith(('added/next','added/prev','added/any_prior','added/DFU','rise/')):print(k,dict(q))
print(sorted([(v['n'],v['win'],k) for k,v in pats.items()],reverse=True)[:10])
for k,x in examples.items():print(k,x['qid'],x['row'],x['step'],[round(v,3) for v in x['g']],[[round(v,3) for v in x['adv'][a]] for a in ['K0','K1']])
