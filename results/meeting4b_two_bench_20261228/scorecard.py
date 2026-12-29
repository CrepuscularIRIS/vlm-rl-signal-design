"""Rebuild the 4B comparison with the Python standard library from published rows."""
from pathlib import Path
from collections import Counter, defaultdict
import csv, statistics, sys, math
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'relative_delay_b5_20261227'/'subtasks'))
from verify import inputs, MODELS

def read(name):
    with (D/name).open(encoding='utf8') as f:return list(csv.DictReader(f))

def write(name,rows):
    with (D/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

models=dict(zip(('A51','B51','I51','D51','PD51','RD51'),MODELS))
boards={'aperture_zh':('Aperture 中文',580),'docgallery_tool93':('DocGallery Tool-93',93),'chartqa':('ChartQA',2500),'o3bench':('O3-Bench',345),'treebench':('TreeBench',405)}
recent=('aperture_zh','docgallery_tool93')
cn={'augmented_test':'增强题','human_test':'人工题','chart':'图表','map':'地图','Perception':'感知','Reasoning':'推理','necessary':'Necessary · 必需取证','multi':'Multi · 多步任务','direct':'Direct · 直接回答','stop':'Stop · 工具无益','one_field':'单字段','many_fields':'多字段'}
old={r['serial']:r for r in inputs()}
new={(r['uid'],r['model'].replace('RelativeDelay','RD')):r for r in read('outcomes.csv')}
end={(r['serial'],r['model']):r for r in read('b5_submission.csv')}
data=defaultdict(dict)
for r in read('answer_audit.csv'):
    u,m,b=r['serial'],r['model'],r['bench']
    if b in recent:
        q=new.pop((u,m))
        assert q['bench']==b and all(q[k]==r[v] for k,v in [('strict','strict'),('content','reported'),('submitted','submitted')])
        group,fine,c=q['group'],q['fine'],int(q['crops'])
    else:
        q=old[u]; name=models[m]
        assert q['benchmark']==b and int(r['strict'])==int(q[name+('_strict_correct' if b=='chartqa' else '_correct')])
        assert int(r['reported'])==q[name+'_correct'] and int(r['submitted'])==(end.pop((u,name))['end']=='answer')
        group,fine,c=q['category'],q['topic'],q[name+'_crops']
        assert c<=5
    s,w,p,t=[int(r[k]) for k in ('strict','format_relaxed','reported','submitted')]
    assert 0<=max(s,w,p)<=t<=1 and c>=0
    for axis,g in [('all','All'),('group',group),('fine',fine)]:
        if g:
            z=data[b,axis,g,m]
            assert u not in z
            z[u]=(s,w,p,t,c)
assert not new and not end
summary=[];hist=[];index={}
for (b,axis,g,m),z in data.items():
    assert z.keys()==data[b,axis,g,'B51'].keys()
    n=len(z);s,w,p,t,c=map(sum,zip(*z.values()))
    crops=sorted(x[-1] for x in z.values())
    info=dict(bench=b,protocol='Latest2' if b in recent else 'B5 Full',axis=axis,task=g,model=m)
    x=dict(**info,n=n,strict_correct=s,strict_pct=round(100*s/n,5),relaxed_correct=w,relaxed_pct=round(100*w/n,5),relaxed_minus_strict=w-s,
           content_correct=p if b in recent else '',content_pct=round(100*p/n,5) if b in recent else '',
           submitted=t,submitted_pct=round(100*t/n,5),strict_wrong=t-s,relaxed_wrong=t-w,missing=n-t,
           total_crops=c,mean_crops=round(c/n,5),median_crops=statistics.median(crops),p95_crops=crops[math.ceil(.95*n)-1],
           zero=crops.count(0),exactly5=crops.count(5),over5=sum(k>5 for k in crops),over11=sum(k>11 for k in crops))
    summary.append(x);index[b,axis,g,m]=x
    if axis=='all':
        assert n==boards[b][1]
        for count,num in sorted(Counter(crops).items()):hist.append(dict(bench=b,model=m,crops=count,questions=num))
assert sum(x['n'] for x in summary if x['axis']=='all')==23352 and len(hist)>0
previous=read('relaxed_scores.csv')
assert len(previous)==len(summary)
for r in previous:
    x=index[r['bench'],r['axis'],r['task'],r['model']]
    assert all(x[k]==int(r[v])for k,v in [('n','n'),('strict_correct','strict'),('relaxed_correct','format_relaxed'),('submitted','submitted'),('missing','missing')])
for r in read('cross_scores.csv'):
    b=r['bench']
    if b not in boards or r['split']!='all' or r['protocol']=='B5 Latest':continue
    x=index[b,'all','All',r['model'].replace('RelativeDelay','RD')]
    assert x['mean_crops']==float(r['mean_crops'])
write('scorecard.csv',summary)
write('crop_histogram.csv',hist)
lines=['# 4B 五榜对照 · 严格分、宽松分与裁图次数','',
       '[全部子任务 CSV](scorecard.csv) · [裁图次数分布](crop_histogram.csv) · [逐题配对与交卷分析](RELAXED.md)','',
       'Qwen3-VL-4B，训练 51 步。A51 为 GRPO，B51 加 B0。I51 与 D51 分别为 Fixed Immediate、Fixed Delay，PD51 为 Positive Delay，RD51 为 Relative Delay。','',
       '**读表**　正确率的分母是全榜题数，包括未提交。均裁为每题实际成功裁图次数。粗体标出每列最高正确率，含并列。点击各榜下方可展开细分任务。','',
       '两个新榜保留原图和最近两张回图，未设裁图次数上限。其余三榜使用 B5 Full，最多成功裁图 5 次。两套协议分开看，未计算跨协议均分。']
def table(b,axis,g):
    extra=b in recent
    header=['模型','严格 %','宽松 %']+(['内容 %'] if extra else [])+['均裁','零裁','超过 5 裁' if extra else '满 5 裁','已提交','未提交']
    lines.extend(['','|'+'|'.join(header)+'|','|---|'+'---:|'*(len(header)-1)])
    cells=[index.get((b,axis,g,m)) for m in models]
    for m,x in zip(models,cells):
        if not x:
            assert b=='docgallery_tool93' and m in ('A51','PD51')
            lines.append('|'+m+'|'+'—|'*(len(header)-1));continue
        def score(key):
            a=f"{100*x[key+'_correct']/x['n']:.2f}"
            return '**'+a+'**' if x[key+'_correct']==max(z[key+'_correct']for z in cells if z) else a
        vals=[m,score('strict'),score('relaxed')]+([score('content')] if extra else [])+[f"{x['total_crops']/x['n']:.2f}",x['zero'],x['over5' if extra else 'exactly5'],x['submitted'],x['missing']]
        lines.append('|'+'|'.join(map(str,vals))+'|')
for b,(title,n) in boards.items():
    lines+=['','## '+title+' · '+str(n)+' 题','']
    if b=='docgallery_tool93':lines+=['本次快照中 A51 已保存 76/93 题，PD51 已保存 56/93 题，分数和裁图统计留空。RD51 宽松分为 2/93，B51 为 1/93。']
    if b=='chartqa':lines+=['本榜历史主分采用数字相对误差 5% 的规则，对应下表宽松列。严格列为项目的精确评分。']
    table(b,'all','All')
    lines+=['','<details>','<summary>展开子任务的六模型对照</summary>']
    for g in sorted({x['task']for x in summary if x['bench']==b and x['axis']=='group'}):
        lines+=['','### '+cn[g]+' · '+str(index[b,'group',g,'B51']['n'])+' 题']
        table(b,'group',g)
    lines+=['','</details>']
lines+=['','## 评分与复算','',
       '- 严格分沿用各榜冻结的严格判定。宽松分接受唯一选项全文、规范化格式、整数计数的量词差异及可还原的结构化答案。ChartQA 先按历史榜规计分。只看最终提交，不从推理文字猜答案。',
       '- 内容分沿用新榜已有的语义复核，允许同义表达，可能与宽松判定双向变化，仅供诊断。提交包括明确弃答，未提交得零分。',
       '- 每题一次，种子 20261017，温度 0.7。Aperture 的 A51、PD51 使用加速配置，其余四模型用原配置。DocGallery 部分轨迹跨配置。[采样、评分与引擎限制](README.md)',
       '- 运行 `python3 scorecard.py` 可从仓库中的匿名记录复算。CSV 含正确题数、提交未得分题数、裁图总数、均值、中位数、P95 及超过 5 次和 11 次的题数。各分组分别统计，不能把总榜和子任务重复相加。']
(D/'SCORECARD.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
