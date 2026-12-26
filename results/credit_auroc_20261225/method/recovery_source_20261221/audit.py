"""Recount delivered views, with archived trajectories only. Run python3 -B audit.py."""
from pathlib import Path
import gzip, json, re, sys
import pandas as pd

out=Path(__file__).resolve().parent
D=out.parents[1]/'ideaspark_run/condition-continue-credit'
E=out.parent/'hybrid_k0_eval_20261220'
Z=next((E/'raw').glob('eval_*'))
sys.path.insert(0,str(Z/'evaluator'))
from crop_geometry import executed_box
import present
def read(p): return json.loads(p.read_text())
def lines(p): return map(json.loads,p.open())
def area(a): return (a[2]-a[0])*(a[3]-a[1])
def inter(a,b):
    return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
def iou(a,b):
    n=inter(a,b)
    return n/(area(a)+area(b)-n)
def cover(a,b): return inter(a,b)/area(b)
def best(boxes,refs):
    return [max((cover(b,r) for b in boxes),default=0) for r in refs]
def state(boxes,refs):
    p=best(boxes,refs)
    if not boxes: return 'start'
    if min(p)>=.9: return 'full'
    if max(p)==0: return 'zero'
    return 'part'
def novelty(box,prior):
    # Union of earlier crops, within this crop. Pixel edges are half open.
    xs=sorted({x for b in [box]+prior for x in b[::2] if box[0]<=x<=box[2]})
    used=0
    for l,r in zip(xs,xs[1:]):
        hi=box[1]
        for y,z in sorted((b[1],min(box[3],b[3])) for b in prior if b[0]<=l and b[2]>=r):
            used+=(r-l)*max(0,z-max(y,hi))
            hi=max(hi,z)
    assert 0<=used<=area(box)
    return 1-used/area(box)
refs={x['uid']:x for x in lines(D/'evidence_acquisition_readout_audit_20261204/ROWS.jsonl')
      if x['scope']=='B11' and x['model']=='Standard'}
p=pd.read_csv(E/'paired.csv').set_index('uid')
Q={x['uid']:x for x in lines(Z/'cases.jsonl')}
paths=json.load(gzip.open(E/'paths.json.gz'))
assert len(refs)==941 and p.loc[list(refs)].family.nunique()==790
assert set(Q)==set(paths)==set(p.index)
def actions():
    for uid,x in refs.items():
        rr=x['refs']; size=x['image_size']
        assert Path(x['source']).name==Path(Q[uid]['images'][0]).name
        for arm in ('B51','K'):
            d=paths[uid][arm]; boxes=d['b']
            assert len(d['src'])==len(boxes)==d['n']==len(d['t'])-1
            hit=next((j for j in range(1,len(boxes)+1) if state(boxes[:j],rr)=='full'),99)
            assert hit==p.at[uid,arm[0]+'hit']
            for i,box in enumerate(boxes):
                text=d['t'][i]
                lit=json.loads(re.findall('<grounding>(.*?)</grounding>',text,re.S)[-1])
                src=lit['source']; vals=lit['bbox_2d']
                prior=boxes[:i]; parents=[[0,0,*size]]+prior
                k=(['original_image']+['observation_'+str(j+1) for j in range(i)]).index(src)
                alt=[list(executed_box(vals,b,size,56)) for b in parents]
                assert src==d['src'][i] and box==alt[k]
                assert list(present.present_size(box[2]-box[0],box[3]-box[1]))==d['sizes'][-len(boxes)+i]
                missing=[r for v,r in zip(best(prior,rr),rr) if v<.9]
                def gain(b):return any(cover(b,r)>=.9 for r in missing)
                def touch(b):return any(inter(b,r)>0 for r in missing)
                cap=text.split('<grounding>')[0]
                mentions=sorted(set(map(int,re.findall(r'\bobservation_(\d+)\b',cap,re.I))))
                typ=re.search(r'Step\s+\d+\s*\|\s*(\w+)',cap,re.I)
                parent=parents[k]
                unseen=[r for r in missing if not any(inter(b,r) for b in prior)]
                prev=best(prior,rr)
                def shown(b,j,r):
                    w,h=d['sizes'][-len(boxes)+j]
                    return inter(b,r)*w*h/area(b)
                zoom=any(cover(box,r)>=.9 and val>=.9 and shown(box,i,r)>max(
                    shown(b,j,r) for j,b in enumerate(prior) if cover(b,r)>=.9)
                    for r,val in zip(rr,prev))
                yield dict(unseen=len(unseen),newtouch=int(any(inter(box,r)>0 for r in unseen)),
                    new90=int(any(cover(box,r)>=.9 for r in unseen)),zoom=int(zoom),
                    improved=int(any(val<.9 and val<cover(box,r) for val,r in zip(prev,rr))),
                    uid=uid,bench=x['benchmark'],family=p.at[uid,'family'],refs=len(rr),arm=arm,
                    t=i+1,stage='1' if not i else '2' if i==1 else '3' if i==2 else '4-5' if i<5 else '6-11',
                    y=d['y'],n=len(boxes),hit=hit,before=state(prior,rr),after=state(boxes[:i+1],rr),
                    behavior=typ[1].lower() if typ else 'unknown',source=src,obs=int(k!=0),older=int(0<k<i),
                    mention=str(mentions),has_mention=int(bool(mentions)),mentions_parent=int(k in mentions and k>0),
                    prev_seen=int(i in mentions and i>0),novel=novelty(box,prior),
                    repeat=int(any(iou(b,box)>=.9 for b in prior)),box=str(box),relative=str(vals),
                    parent_touches=int(any(inter(parent,r)>0 for r in rr)),
                    parent90=int(any(cover(parent,r)>=.9 for r in rr)),
                    keep90=int(any(cover(parent,r)>=.9 and cover(box,r)>=.9 for r in rr)),
                    tighter90=int(any(cover(parent,r)>=.9 and cover(box,r)>=.9 and iou(box,r)>iou(parent,r) for r in rr)),
                    current90=int(any(cover(box,r)>=.9 for r in rr)),current_touch=int(any(inter(box,r)>0 for r in rr)),
                    touch=int(touch(box)),gain=int(gain(box)),finish=int(i+1==hit),
                    switch_touch=int(not touch(box) and any(map(touch,alt))),
                    switch_gain=int(not gain(box) and any(map(gain,alt))),
                    root_gain=int(gain(alt[0])),root_touch=int(touch(alt[0])),
                    recover_source=str([j for j,b in enumerate(alt) if gain(b)]))
def suffixes():
    a=D/'signed_gold_8_20261218_v1/recovery16'
    r=read(a/'target_boxes.json')
    b={(x['uid'],x['rep']):x for x in lines(a/'refs/sc_ab_20261204T164351Z/eval16/results/B.jsonl') if x['arm']=='K'}
    s={(x['uid'],d['draw']):d for x in map(read,(a/'eval16/eval16/SGStep16').glob('*.json')) for d in x['draws']}
    assert b.keys()==s.keys() and len(s)==152*8 and len(r)==88
    for uid,rr in r.items():
        for i in range(8):
            for arm,d in [('B16',b[uid,i]),('SG16',s[uid,i])]:
                boxes=d['boxes']; ref=b[uid,0]
                assert boxes[0]==ref['boxes'][0] and d['prefix']==ref['prefix']
                assert len(boxes)==1+d['new_crops']
                yield dict(uid=uid,bench=uid.split(':')[0],arm=arm,draw=i,prefix=d['prefix'],
                    first=state(boxes[:1],rr),n=len(boxes)-1,y=d['Y'],second=state(boxes[:2],rr),
                    last=state(boxes,rr),first_touch=next((t for t in range(1,len(boxes)+1) if max(best(boxes[:t],rr))>0),99),
                    hit=next((t for t in range(1,len(boxes)+1) if min(best(boxes[:t],rr))>=.9),99),boxes=str(boxes))
if __name__=='__main__':
    df=pd.DataFrame(actions())
    df.to_csv(out/'turns.csv',index=False)
    panel=pd.DataFrame(suffixes())
    panel.to_csv(out/'suffix.csv',index=False)
    print(len(df),len(panel))

