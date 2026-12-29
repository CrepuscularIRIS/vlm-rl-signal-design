"""Run after analyze4.py. Render the complete two-benchmark score tables."""
from analyze4 import D,names
from collections import defaultdict
import csv
t=defaultdict(dict)
with (D/'scores.csv').open(encoding='utf-8') as src:
    for x in csv.DictReader(src):
        key=x['bench'],x['subset']
        assert x['model'] not in t[key]
        t[key][x['model']]=x
sections={'aperture_zh':('Aperture 中文',{'group':'大类','fine':'细类','min_calls':'标注的最少调用次数','max_useful':'标注的最多有效调用次数'}),
          'docgallery_tool93':('DocGallery Tool-93',{'group':'单字段与多字段','fine':'语言代码','hops':'标注的推理跳数','fields':'输出字段数'})}
def rank(s):
    if s=='all':return (-2,'')
    if s=='answerable':return (-1,'')
    prefix,label=s.split('/',1)
    return (list(cols).index(prefix),label.zfill(4))
md=['# 4B 新增两榜逐项跑分','','**[4B 五榜 · 宽松分与交卷情况](RELAXED.md)** · [分任务得分](relaxed_scores.csv) · [同题改对与改错](relaxed_pairs.csv)','','[主报告](README.md) · [完整统计](scores.csv) · [同题差异和区间](pairs.csv) · [终止原因](termination.csv)','',
    '同一行有分数的模型使用相同题目。DocGallery 的 A51、PD51 尚未完成，用空线标注。分数列为正确数 / 题数（百分比）。每种分组分别统计，跨分组有重复题。单题和小样本只作描述。标注的推理跳数与实际裁图次数分开统计。','']
for b,(title,cols) in sections.items():
    md+=['## '+title,'']
    keys=sorted([g for bench,g in t if bench==b],key=rank)
    for field,desc in [('strict','严格分'),('content','内容分'),('mean_crops','平均裁图次数'),('no_submit','未交卷题数')]:
        md+=['### '+title+' · '+desc,'','|栏目|题数|'+'|'.join(names)+'|','|---|---:|'+'---:|'*6]
        for g in keys:
            row=t[b,g];assert set(row)==(set(names) if b=='aperture_zh' else set(names)-{'A51','PD51'}) and len({r['n'] for r in row.values()})==1
            n=row['B51']['n']
            if g=='all':label='全榜'
            elif g=='answerable':label='去除 Stop'
            else:
                a,k=g.split('/',1);label=cols[a]+' · '+k
            def cell(r):
                if field in ('strict','content'):
                    return f"{r[field+'_n']}/{n} ({float(r[field+'_pct']):.2f}%)"
                return r[field]
            md.append('|'+label+'|'+n+'|'+'|'.join(cell(row[m]) if m in row else '—' for m in names)+'|')
        md.append('')
(D/'SUBTASKS.md').write_text('\n'.join(md).rstrip()+'\n',encoding='utf-8')
