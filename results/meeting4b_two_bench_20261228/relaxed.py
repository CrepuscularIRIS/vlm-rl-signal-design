"""Rebuild answer-format comparisons from audited flags without access to free text."""
from pathlib import Path
import csv,collections,sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'relative_delay_b5_20261227'/'subtasks'))
from verify import inputs,MODELS
def read(p):
    with (D/p).open() as f:return list(csv.DictReader(f))
def save(p,rs):
    with (D/p).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rs[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rs)
models=['A51','B51','I51','D51','PD51','RD51']
labels=dict(chartqa='ChartQA',o3bench='O3-Bench',treebench='TreeBench',aperture_zh='Aperture 中文',docgallery_tool93='DocGallery Tool-93')
cn={'augmented_test':'增强题','human_test':'人工题','chart':'图表','map':'地图','Perception':'感知','Reasoning':'推理','necessary':'Necessary · 必需取证','multi':'Multi · 多步任务','direct':'Direct · 直接回答','stop':'Stop · 工具无益','one_field':'单字段','many_fields':'多字段'}
old={r['serial']:r for r in inputs()}
recent={(r['uid'],r['model'].replace('RelativeDelay','RD')):r for r in read('outcomes.csv')}
end={(r['serial'],models[MODELS.index(r['model'])]):r for r in read('b5_submission.csv')}
by=collections.defaultdict(dict)
rows=read('answer_audit.csv')
for r in rows:
    u,m,b=r['serial'],r['model'],r['bench']
    for k in ['submitted','recovered_submission','strict','baseline','format_relaxed','reported']:
        r[k]=int(r[k])
        assert r[k] in (0,1)
    assert r['recovered_submission']==0 and r['submitted']>=max(r['reported'],r['strict'],r['format_relaxed']) and r['format_relaxed']>=r['baseline']
    if (u,m) in recent:
        x=recent.pop((u,m));group=x['group'];fine=x['fine']
        assert b==x['bench'] and all(r[k]==int(x[v])for k,v in [('submitted','submitted'),('reported','content'),('strict','strict')])
    else:
        x=old[u];group=x['category'];fine=x['topic']
        tag=MODELS[models.index(m)]
        assert b==x['benchmark'] and x[tag+'_correct']==r['reported'] and (end.pop((u,m))['end']=='answer')==r['submitted']
        assert int(x[tag+'_strict_correct'] if b=='chartqa' else x[tag+'_correct'])==r['strict']
    assert r['baseline']==(r['reported'] if b=='chartqa' else r['strict'])
    for axis,task in [('all','All'),('group',group),('fine',fine)]:
        if task:
            z=by[b,axis,task,m]
            assert u not in z
            z[u]=r
assert not recent and not end and len(rows)==23352
summary=[];pairs=[]
for (b,axis,g,m),a in by.items():
    n=len(a)
    t={k:sum(x[k] for x in a.values()) for k in ('strict','baseline','format_relaxed','reported','submitted')}
    info=dict(bench=b,axis=axis,task=g,n=n)
    summary.append(dict(**info,model=m,**t,format_added=t['format_relaxed']-t['baseline'],relaxed_wrong=t['submitted']-t['format_relaxed'],missing=n-t['submitted'],relaxed_pct=round(100*t['format_relaxed']/n,4)))
    if m in ('B51','I51'):
        h='RD51' if m=='B51' else 'D51';z=by[b,axis,g,h]
        assert a.keys()==z.keys()
        for key in ['strict','baseline','format_relaxed','reported']:
            y=[z[u][key]-a[u][key] for u in a]
            both=[d for d,u in zip(y,a) if z[u]['submitted'] and a[u]['submitted']]
            pairs.append(dict(**info,base=m,target=h,score=key,net=sum(y),pp=round(100*sum(y)/n,4),up=y.count(1),down=y.count(-1),both_submitted=len(both),both_net=sum(both),one_submitted_net=sum(y)-sum(both)))
save('relaxed_scores.csv',summary);save('relaxed_pairs.csv',pairs)
def val(b,m,g='All'):
    return next((x for x in summary if x['bench']==b and x['task']==g and x['axis']==('all' if g=='All' else 'group') and x['model']==m),None)
def pct(x,k):
    return f"{100*x[k]/x['n']:.2f}"
def counts(x):return f"{x['format_relaxed']} / {x['relaxed_wrong']} / {x['missing']}"
def delta(x,y):return f"{100*(y['format_relaxed']-x['format_relaxed'])/x['n']:+.2f}"
lines=['# 4B 五榜 · 放宽答案格式后，谁多答对了题？','',
'**放宽格式后，Relative Delay 在 ChartQA 仍领先 B51，在 O3、TreeBench 和 Aperture 仍落后。DocGallery 从持平变为多对 1 题。** 最大变化在 Aperture 中文。B51 多判对 48 题，RD51 多判对 41 题。RD51 与 B51 的差距从 −3.62 扩至 −4.83 个百分点。','','## 1. 宽松分对照','',
'分数为百分比。前 3 榜用 B5 Full，后 2 榜用原图加最近两张回图，不限制裁图次数。表中差值单位为百分点。','',
'|榜单|题数|A51|B51|即时 I51|延迟 D51|PD51|RD51|RD−B|D−I|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for b,l in labels.items():
    a,v,i,d,p,r=[val(b,m)for m in models]
    lines.append('|'+l+'|'+str(v['n'])+'|'+'|'.join(pct(t,'format_relaxed') if t else '—' for t in [a,v,i,d,p,r])+'|'+delta(v,r)+'|'+delta(i,d)+'|')
lines+=['','DocGallery 只含已完成的 4 个模型。RD51 比 B51 多答对 1 题，样本不足以判断稳定优势。I51 和 D51 为固定剂量的即时与延迟对照。RD51 同时改变了取证评分和失败保护。','',
'## 2. 每个子任务的交卷情况','',
'每格依次为 **答对 / 提交未得分 / 未提交**，三项相加等于题数。最后两列把净增正确数拆成双方都交卷的题和只有一方交卷的题。','',
'|榜单 · 子任务|题数|B51|RD51|净增|都交卷|仅一方交卷|','|---|---:|---:|---:|---:|---:|---:|']
for b,l in labels.items():
    for x in [x for x in pairs if x['bench']==b and x['base']=='B51' and x['score']=='format_relaxed' and x['axis']=='group']:
        g=x['task']
        lines.append(f"|{l} · {cn[g]}|{x['n']}|{counts(val(b,'B51',g))}|{counts(val(b,'RD51',g))}|{x['net']:+}|{x['both_net']:+}|{x['one_submitted_net']:+}|")
lines+=['','## 3. 放宽了哪些要求','',
'只读自然结束后的最终答案。原规则已得分的保留，不补采样，不从推理、截图或工具请求里猜答案。23,352 条记录中，22,949 条交卷都有答案标签。其余 403 条中，336 条最后仍在请求裁图，67 条生成截断。仅放宽提交标签能恢复 **0 条**。','',
'- **选择题** 接受唯一匹配的选项全文。O3 的 A51 恢复 1 题。TreeBench 无变化。UNCLEAR 不自动映射到“以上都不对”。',
'- **ChartQA** 保留原榜数字相对误差 5% 和百分比换算，额外识别千分位及全半角等写法，没有新增得分。',
'- **Aperture** 在原填空分上增加规范化与整数计数的量词兼容，例如“2”和“2个”。六模型合计新增 259 条。尚未加入同义转述及翻译。',
'- **DocGallery** 接受可还原的答案结构和单字段裸值。整题仍须满足全部字段，RD51 新增 1 题。四模型合计仅 4 条整题通过。','',
'“提交未得分”包含已交卷但未能正确解析或匹配的答案。B5 三榜原有 4 条已交卷却未解析的记录，此次恢复 1 条。明确提交的弃答也按原规则判分。未提交原因见[终止统计](submission_counts.csv)。','',
'## 4. 原分、宽松分和内容分','',
'这里的原分沿用各榜基准。ChartQA 使用历史榜分，其余使用严格分。内容分列只列两个新榜的既有语义复核结果，可能与宽松分双向变化。内容复核未经独立人工认定。','',
'|榜单|模型|原分 %|宽松 %|新增正确|内容 %|宽松答对 / 提交未得分 / 未提交|','|---|---|---:|---:|---:|---:|---:|']
for b,l in labels.items():
    for m in models:
        x=val(b,m)
        if x:lines.append('|'+l+'|'+m+'|'+pct(x,'baseline')+'|'+pct(x,'format_relaxed')+'|+'+str(x['format_added'])+'|'+(pct(x,'reported') if b in ['aperture_zh','docgallery_tool93'] else '—')+'|'+counts(x)+'|')
lines+=['','[全模型子任务分数](relaxed_scores.csv) · [两组同题净变化](relaxed_pairs.csv) · [原评分下的交卷拆分](submission_pairs.csv) · [引擎切换和样本限制](README.md)','','每题一次，不能估算训练方差。Aperture 的 B51、RD51、I51 和 D51 使用同一推理配置，A51 和 PD51 使用加速配置。DocGallery 部分题目跨配置，详情见[配置配对表](engine_pairs.csv)。','',
'在此目录运行 `python3 submissions.py` 与 `python3 relaxed.py` 可从[匿名交卷标记](b5_submission.csv)和[逐题判定](answer_audit.csv)复算统计。[格式规则](answer_gate.py)处理末轮文本、选择题、图表和整数。DocGallery 复用项目的结构化语义评分。原始文本仅保留在本地。']
(D/'RELAXED.md').write_text('\n'.join(lines)+'\n')
