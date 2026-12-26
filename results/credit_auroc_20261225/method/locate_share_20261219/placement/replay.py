"""Existing SG receipts. No training or model calls. Run with python -B replay.py."""
import sys, json, itertools, math, csv, gzip
from collections import Counter,defaultdict
from pathlib import Path
from statistics import mean
here=Path(__file__).resolve().parent
root=here.parents[2]/'ideaspark_run/condition-continue-credit/sg51_mentor_20261219'
sys.path[:0]=[str(here.parent),str(root/'vlm-rl-signal-design/results/signed_gold_20261218')]
import credit,delayed_example
source=next((root/'raw/formal_v1_grpo').glob('signed*/cost_rollouts.jsonl'))
bands=[json.loads(s)['bands'] for s in (source.parent/'cost_steps.jsonl').open()]
assert len(bands)==51 and all(x==bands[0] for x in bands)
def standardize(rows):
    r=[v for a in rows for v in a]
    if not r:return []
    mu=math.fsum(r)/len(r)
    sigma=math.sqrt(math.fsum((v-mu)**2 for v in r)/len(r))
    return [[min(5,max(-5,(v-mu)/(sigma+1e-6))) if abs(v-mu)>4*math.ulp(1.) else 0. for v in a] for a in rows]
def raw(x):
    f=x['fw'];g=f['gold'];tau=bands[x['step']-1][x['kind']]
    s,d=credit.windows(g,tau)
    assert s==f['S'] and d==f['share'] and f['r']==credit.shift(s,d)
    u=credit.windows(g,tau,'no_peak')[1]
    nominal='prob' if x['kind']=='G2' else 'log'
    a={k:delayed_example.credit(g,tau,k,measure=nominal)[0] for k in range(3)}
    assert all(0<v<=1 for v in g)
    v=[b*a[0][j+1]/s[j+1] if b else 0 for j,b in enumerate(d)]
    out={'SG':f['r'],'Peak':credit.shift(a[0],v),'K0':a[0],'K1':a[1],'K2':a[2]}
    assert all(abs(math.fsum(r)-math.fsum(a[0]))<1e-10 for k,r in out.items() if k!='SG')
    return out
def direction(s,tau):
    return 'U' if s>tau else 'D' if s< -tau else 'F'
counts=Counter();path_types=defaultdict(Counter);events=defaultdict(Counter)
changes=defaultdict(Counter); path_labels=defaultdict(Counter)
groups=defaultdict(set); by_step=defaultdict(Counter)
def scan():
    for (step,uid), group in itertools.groupby(map(json.loads,source.open()),lambda x:(x['step'],x['uid'])):
        group=list(group)
        assert len(group)==8 and len({x['qid'] for x in group})==1
        wins=sum(int(x['Y']) for x in group)
        counts['groups']+=1;counts['rows']+=len(group)
        counts.update('status_'+x['fw_status'] for x in group)
        xs=[x for x in group if x.get('fw')]
        if not xs:continue
        raws=list(map(raw,xs))
        zs={k:standardize([rr[k] for rr in raws]) for k in raws[0]}
        for i,x in enumerate(xs):
            f=x['fw'];g=f['gold'];s=f['S'];d=f['share'];n=len(s);tau=bands[step-1][x['kind']]
            y=int(x['Y']);kind=x['kind'];base=f['base']
            gr={0:'allwrong',8:'allcorrect'}.get(wins,'mix_win' if y else 'mix_loss')
            phase='1-8' if step<=8 else '9-16' if step<=16 else '17-32' if step<=32 else '33-51'
            pat=''.join(direction(v,tau) for v in s)
            z={k:v[i] for k,v in zs.items()}
            adv={k:[credit.f32(base+t) for t in v] for k,v in z.items()}
            assert max(abs(a-b) for a,b in zip(z['SG'],f['z']))<1e-10
            assert [a-base for a in adv['SG']]==f['actual_delta']
            assert n==x['C']
            if not x['delivered_boxes'] or len(x['delivered_boxes'])!=n:counts['boxes_incomplete']+=1
            counts.update(dict(ready=1,turns=n,pairs=n-1,multi=int(n>1),win=y,triples=max(n-2,0)))
            if step>1:
                for a,b in [('SG','Peak'),('Peak','K1'),('K0','K1'),('K1','K2')]:
                    q=changes[a+'→'+b]
                    for k in range(n):
                        q.update(dict(total=1,raw_changed=int(abs(raws[i][a][k]-raws[i][b][k])>1e-10),z_changed=int(abs(z[a][k]-z[b][k])>1e-7),adv_cross=int(adv[a][k]*adv[b][k]<0)))
            extra=credit.windows(g,tau,'no_peak')[1]
            tag=set(); markers=[]
            for j in range(n-1):
                pair=pat[j:j+2]; tags=['pair_'+pair]
                old=d[j]>0;local=extra[j]>0;add=local and not old
                peak=max(g[:j+2]); end=g[j+2]; pre=g[j]; post=g[j+3:]
                two=local and j>0 and max(g[j-1:j+2])-min(g[j-1:j+2])<=tau and end-g[j-1]>tau
                if old:tags+=['old']
                if local:tags+=['local']
                if two:tags+=['two']
                if add:tags+=['added','below' if end<peak else 'near','deep' if end<peak-tau else 'within']
                if pair=='DU':tags+=['dip_above' if end-pre>tau else 'dip_partial' if end-pre< -tau else 'dip_recover']
                if pair=='UD' and end<=pre:tags+=['erased']
                if local or pair in ('DU','UD'):
                    markers.append([j+1,tags])
                for key in tags:
                    tag.add(key)
                    for name in [key]+([key+'_'+gk for gk in (gr,kind,phase,'updates' if step>1 else 'step1')] if key in ['added','old','local','below','deep','two'] else []):
                        q=events[name]
                        q.update(dict(n=1,win=y,first=int(j==0),last=int(not post),later=len(post)>0,below0=end<g[0],below_peak=end<peak,
                            terminal_over_start=g[-1]-g[0]>tau,more_peak=any(v>peak+tau for v in post),
                            lost_later=any(v<end-tau for v in post),lost_end=g[-1]<end-tau,erased_end=g[-1]<=pre and bool(post),
                            k2=two,above_end=g[-1]>end+tau,first_gain=end-pre))
                        for arm in adv:
                            for idx,role in [(j,'early'),(j+1,'late')]:
                                q[arm+'_'+role+'_pos']+=int(adv[arm][idx]>0)
                                q[arm+'_'+role+'_zpos']+=int(z[arm][idx]>0)
                                q[arm+'_'+role+'_z']+=z[arm][idx]
                        q['K1_early_lateboth']+=int(adv['K1'][j]>0 and adv['K1'][j+1]>0)
                        q['K1_early_newpos']+=int(adv['K0'][j]<=0<adv['K1'][j])
                        q['K1_late_lostpos']+=int(adv['K0'][j+1]>0>=adv['K1'][j+1])
                        q['K1_early_newpos_peak']+=int(adv['Peak'][j]<=0<adv['K1'][j])
                        q['K1_late_lostpos_peak']+=int(adv['Peak'][j+1]>0>=adv['K1'][j+1])
            milestones=set()
            for j,t in enumerate(pat):
                if t!='U':continue
                milestones.add('rise')
                counts['rises']+=1
                counts['rise_next']+=int(j<n-1)
                counts['rise_prev']+=int(j>0)
                counts['rise_both']+=int(0<j<n-1)
                if j<n-1:milestones.add('next')
                if j>0:milestones.add('prev')
                if j>0 and j<n-1:milestones.add('both')
            if n>1:
                for k in ['multi',*tag,*milestones]+(['many_added'] if sum(a==0<b for a,b in zip(d,extra))>1 else []):
                    path_labels[k].update(dict(n=1,y=y,G2=kind=='G2',G4=kind=='G4',updates=step>1,win_updates=y*(step>1)))
                    groups[k].add((step,uid))
                if 'added' in tag and 'old' in tag:counts['old_added_overlap']+=1
            for key in ['all',phase,kind,gr]:
                by_step[key].update(dict(n=1,multi=int(n>1),single=int(n==1),pairs=n-1,old=sum(a>0 for a in d),
                                         added=sum(a==0<b for a,b in zip(d,extra)),added_path='added' in tag))
            path_types[pat].update(dict(n=1,y=y,old='old' in tag,added='added' in tag,two='two' in tag))
            if n>1:
                yield dict(step=step,qid=x['qid'],row=x['i'],kind=kind,group=gr,y=y,pattern=pat,labels=sorted(tag),
                           g=g,base=base,boxes=x['delivered_boxes'],windows=markers,adv=adv,raw=raws[i])
with gzip.open(here/'paths.jsonl.gz','wt',encoding='utf8') as file:
    for row in scan():file.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
for k,v in groups.items():path_labels[k]['groups']=len(v)
assert counts['rows']==103936 and counts['pairs']==97155 and counts['turns']==195389
assert events['old']['n']==5174 and events['added']['n']==1841 and events['below']['n']==1199
assert path_labels['added']['n']==1835 and events['local']['n']==7015
assert sum(events['pair_'+a+b]['n'] for a in 'UDF' for b in 'UDF')==counts['pairs']
for name,data in [('patterns',path_types),('windows',events),('path_labels',path_labels),('phase',by_step),('counterfactual_adv',changes)]:
    with (here/(name+'.csv')).open('w') as file:
        w=csv.DictWriter(file,fieldnames=['name',*next(iter(data.values())).keys()]);w.writeheader()
        for key,v in sorted(data.items()):w.writerow({'name':key,**v})
(here/'summary.json').write_text(json.dumps(dict(counts=counts,bands=bands[0],events=events,paths=path_labels,period=by_step,compare=changes),indent=1))
print(counts)
