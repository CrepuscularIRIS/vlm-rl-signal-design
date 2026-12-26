"""Natural B51. Only delivered images, in original coordinates, excluding the first crop."""
from recheck import D,P,area,portion,read
from collections import Counter,defaultdict
import json,gzip,math
panel={q['uid']:q for q in read(D/'three_questions_20261213/panel.json')}
audit={r['uid']:r for r in map(json.loads,(D/'evidence_acquisition_readout_audit_20261204/ROWS.jsonl').open()) if r['scope']=='B11' and r['model']=='Standard'}
assert len(panel)==941 and panel.keys()==audit.keys()
def iou(a,b):
    z=portion(a,b)*area(a)
    return z/(area(a)+area(b)-z)
def typ(a,b,t):
    # a previous, b newly delivered
    x,y=portion(b,a),portion(a,b)
    if x>=t and y>=t: return 'repeat'
    if x>=t and area(b)/area(a)<=t:return 'in'
    if y>=t and area(a)/area(b)<=t:return 'out'
    if max(x,y)<=1-t: return 'move'
    return 'other'
def scale(a,wh):
    return math.sqrt(wh[0]*wh[1]/area(a))
def seen(ref,a): return portion(ref,a)
def counting(rows):
    mat=defaultdict(Counter);hist=defaultdict(Counter)
    for row in rows:
        w=row['word']
        for t in [.7,.75,.8,.85,.9,.95,1.]:
            label=typ(row['old'],row['new'],t)
            for k in ['all',w]:mat[str(t)+' '+k][label]+=1
        label=typ(row['old'],row['new'],.8)
        for k in [label,'all']:
            hist[k].update(n=1,disjoint=int(row['off']),inside=int(row['inside']),increased_capped=int(min(1,scale(row['new'],row['pixels']))>min(1,scale(row['old'],row['sizes'][-1]))),larger=int(row['ratio']>1),plus25=int(row['ratio']>=1.25),plus50=int(row['ratio']>=1.5),twice=int(row['ratio']>=2),earlier=int(row['earlier']),similar=int(.5<=row['area_ratio']<=2),Y=row['Y'])
    return dict(matrix=mat,hist=hist)
def references(rows):
    out=defaultdict(Counter)
    for r in rows:
        ref=panel[r['uid']]['refs']
        for t in [.5,.9,1.]:
            def hits(a):return {j for j,f in enumerate(ref) if seen(f,a)>=t}
            prev,now=hits(r['old']),hits(r['new'])
            history=set().union(*(hits(a) for a in r['prior']))
            unseen=now-history
            regain=(now & history)-prev
            high=any(scale(r['new'],r['pixels'])>max(scale(a,p) for a,p in zip(r['prior'],r['sizes']) if j in hits(a)) for j in now&prev)
            raw_high=any(min(1,scale(r['new'],r['pixels']))>max(min(1,scale(a,p)) for a,p in zip(r['prior'],r['sizes']) if j in hits(a)) for j in now&prev)
            for label in [typ(r['old'],r['new'],.8),'all']:
                c=out[str(t)+' '+label]
                c.update(n=1,old_empty=int(not prev),from_empty=int(not prev and bool(now)),new_ref=int(bool(unseen)),regain=int(bool(regain)),new_and_regain=int(bool(unseen and regain)),kept=int(bool(now&prev)),denser_than_best=int(high),denser_capped=int(raw_high),no_hit=int(not now),ever_prior=int(bool(history)),prior_hit_last_empty=int(bool(history) and not prev),back_from_empty=int(bool(history) and not prev and bool(now&history)))
    return out
rows=[];skip=Counter();uids=set();nu=0
for r in map(json.loads,gzip.open(D/'think_content_capability_audit_20261206/B51_full.jsonl.gz')):
    u=r['uid'];nu+=1
    if len(r['images'])!=1:
        skip[r['benchmark']]+=1; continue
    box=r['boxes_abs'];sizes=r['presented_images'][1:]
    turns=[w for w in r['turns'] if w.get('receipt')]
    assert len(sizes)==len(box)==len(turns)==r['n_crops']
    assert sizes==[w['image_size'] for w in turns]
    assert box==[w['box_abs'] for w in turns] and all(area(a)>0 for a in box)
    if u in panel:
        q=panel[u]
        assert u not in uids and q['refs']==audit[u]['refs'] and q['src']==audit[u]['source']==r['images'][0] and q['C']==len(box) and (box[0] if box else None)==q['nat'] and q['Y']==r['strict']['correct']
        uids.add(u)
    for i in range(1,len(box)):
        a,b=box[i-1:i+1]
        rows.append(dict(uid=u,bench=r['benchmark'],word=turns[i]['parsed']['behavior'],Y=int(r['strict']['correct']),old=a,new=b,pixels=sizes[i],prior=box[:i],sizes=sizes[:i],ratio=scale(b,sizes[i])/scale(a,sizes[i-1]),off=portion(b,a)==0,inside=portion(b,a)==1,earlier=bool(any(iou(b,c)>=.7 for c in box[:i-1]) and iou(b,a)<.7),area_ratio=area(b)/area(a)))
assert uids==panel.keys() and nu==8296
out={'excluded':skip}
for label in ['single','ref','o3bench','treebench','vstar']:
    ss=[r for r in rows if label=='single' or (label=='ref' and r['uid'] in panel) or r['bench']==label]
    o=out[label]=counting(ss)
    o['uids']=len({r['uid'] for r in ss})
    if label!='single':o['targets']=references(ss)
    print(label,o['uids'],o['hist']['all']['n'])
    if label=='single':
        print({k:v for k,v in o['matrix'].items() if k.startswith('0.8')})
        print(o['hist']['in'],o['hist']['move'])
    else:print(o['targets']['0.9 all'])
(P/'geometry.json').write_text(json.dumps(out,indent=2)+'\n')
