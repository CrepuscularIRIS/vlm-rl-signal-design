"""Rebuild 4B submission tables from anonymized records. Python 3.10+."""
import csv, sys, json, hashlib, collections
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'relative_delay_b5_20261227'/'subtasks'))
from verify import inputs,MODELS
def read(f):
    with (D/f).open() as h:return list(csv.DictReader(h))
def save(f,rows):
    with (D/f).open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
codes=['A51','B51','I51','D51','PD51','RD51']
b5=['chartqa','o3bench','treebench']
ap,dg='aperture_zh','docgallery_tool93'
boards=dict(zip(b5+[ap,dg],['ChartQA','O3-Bench','TreeBench','Aperture 中文','DocGallery Tool-93']))
cn={'All':'全榜','augmented_test':'增强题','human_test':'人工题','chart':'图表','map':'地图','Perception':'感知','Reasoning':'推理','necessary':'Necessary · 必需取证','multi':'Multi · 多步任务','direct':'Direct · 直接回答','stop':'Stop · 工具无益','one_field':'单字段','many_fields':'多字段','necessary_ocr':'OCR 识读','crop_stop':'裁后停止','global_local':'全局与局部','necessary_sr':'超分辨率','necessary_resize':'调整尺寸','sr_harmful':'超分有害','multi_region':'跨区域','budgeted_planning':'预算规划','multi_crop_dedup':'多裁图去重'}
def label(x):return cn.get(x,x)
groups=collections.defaultdict(dict)
def add(b,score,axis,g,uid,m,hit,end,parsed):
    sub=end in ('answer','abstain')
    assert not hit or (sub and parsed)
    assert end in ('answer','abstain','truncated','invalid','budget_no_answer','context_guard','extra_crop_invalid')
    rec=groups[b,score,axis,g].setdefault(uid,{})
    assert m not in rec
    rec[m]=(hit,sub,end,parsed)
old={x['serial']:x for x in inputs() if x['benchmark'] in b5}
seen=set()
for r in read('b5_submission.csv'):
    u,m=r['serial'],r['model']
    x=old[u];b=x['benchmark'];k=codes[MODELS.index(m)]
    assert (u,m) not in seen
    seen.add((u,m))
    for a,g in [('all','All'),('group',x['category']),('fine',x['topic'])]:
        if g:add(b,'historic',a,g,u,k,x[m+'_correct'],r['end'],int(r['parsed']))
assert len(seen)==19500
assert hashlib.sha256((D/'outcomes.csv').read_bytes()).hexdigest()==json.loads((D/'receipts.json').read_text())['sha256']
for r in read('outcomes.csv'):
    b=r['bench']
    assert int(r['submitted'])==int(r['cause'] in ('answer','abstain'))
    for score in ['content','strict']:
        for a,g in [('all','All'),('group',r['group']),('fine',r['fine'])]:
            add(b,score,a,g,r['uid'],r['model'].replace('RelativeDelay','RD'),int(r[score]),r['cause'],int(r['submitted']))
summary=[];pairs=[]
def pct(c,n):return round(c*100/n,3) if n else ''
for (b,score,axis,g),rows in groups.items():
    n=len(rows)
    models=[m for m in codes if not (b==dg and m in ('A51','PD51'))]
    assert all(set(r)==set(models) for r in rows.values())
    info=dict(benchmark=b,metric=score,axis=axis,task=g,n=n)
    for m in models:
        z=[v[m] for v in rows.values()]
        hit=sum(t[0] for t in z);sub=sum(t[1] for t in z)
        end=collections.Counter(t[2] for t in z)
        reasons={k:end[k] for k in ('context_guard','extra_crop_invalid','truncated','invalid','budget_no_answer')}
        assert sum(reasons.values())==n-sub
        summary.append(dict(**info,model=m,correct=hit,submitted_wrong=sub-hit,no_submission=n-sub,accuracy_pct=pct(hit,n),
                            submitted_accuracy_pct=pct(hit,sub),submitted=sub,unparsed_in_wrong=sum(t[1] and not t[3] for t in z),explicit_abstain=end['abstain'],**reasons))
    for a,h in [('B51','RD51'),('I51','D51')]:
        z=[(r[a],r[h])for r in rows.values()]
        x=[(s,t) for s,t in z if s[1] and t[1]]
        both=sum(t[0]-s[0] for s,t in x)
        plus=sum(t[0] for s,t in z if not s[1])
        minus=sum(s[0] for s,t in z if not t[1])
        net=sum(t[0]-s[0] for s,t in z)
        assert net==both+plus-minus
        pairs.append(dict(**info,base=a,target=h,net=net,pp=pct(net,n),both_submit_n=len(x),both_submit_net=both,
                       only_target_correct=plus,only_base_correct=minus,submission_net=plus-minus,
                       new_submits=sum(not s[1] and t[1] for s,t in z),lost_submits=sum(s[1] and not t[1] for s,t in z),
                       neither=sum(not s[1] and not t[1] for s,t in z)))
save('submission_counts.csv',summary);save('submission_pairs.csv',pairs)
def main(b):return 'historic' if b in b5 else 'content'
for x in pairs:
    if x['metric']==main(x['benchmark']) and x['axis']!='fine' and x['base']=='B51':
        print(x['benchmark'],x['task'],*[tuple(r[k] for k in ('correct','submitted_wrong','no_submission','unparsed_in_wrong')) for r in summary if r['model'] in ('B51','RD51') and all(r[f]==x[f]for f in ('benchmark','metric','axis','task'))],x['net'],x['both_submit_net'],x['submission_net'])
