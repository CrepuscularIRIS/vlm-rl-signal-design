"""Rebuild paired benchmark and subtask comparisons from repository snapshots."""
from analyze4 import D, ci, names, save
import csv,sys
from collections import defaultdict
sys.path.insert(0,str(D.parent/'relative_delay_b5_20261227'/'subtasks'))
import verify
old=verify.inputs()
labels=dict(visualprobe_hard='VP-Hard',vstar='V*',o3bench='O3-Bench',treebench='TreeBench',hrbench_4k='HRBench 4K',hrbench_8k='HRBench 8K',mme_lite='MME Lite',mmmu_pro='MMMU Pro',worldbench='WorldBench',chartqa='ChartQA',mmstar='MMStar',aperture_zh='Aperture 中文',docgallery_tool93='DocGallery Tool-93')
models=dict(zip(names,verify.MODELS))
contrasts=[('A51','B51'),('B51','I51'),('B51','D51'),('B51','PD51'),('B51','RelativeDelay51'),('I51','D51'),('A51','RelativeDelay51')]
output=[];scores=[]
def calc(protocol,b,axis,g,score,items):
    n=len(items);common=dict(protocol=protocol,bench=b,split=axis,subset=g,metric=score,n=n)
    for m in names:
        if m not in items[0]:continue
        hit=sum(x[m][0] for x in items);crops=sum(x[m][1] for x in items)
        scores.append(dict(**common,model=m,correct=hit,pct=round(hit*100/n,5),mean_crops=round(crops/n,5)))
    for a,h in contrasts:
        if a not in items[0] or h not in items[0]:continue
        y=[x[h][0]-x[a][0] for x in items];net=sum(y)
        lo=hi=''
        if axis=='all' and len({t['family'] for t in items})>1:lo,hi=ci(y,[t['family'] for t in items])
        output.append(dict(**common,base=a,target=h,up=y.count(1),down=y.count(-1),net=net,pp=round(net*100/n,5),low=lo,high=hi,
                     delta_crops=round(sum(x[h][1]-x[a][1] for x in items)/n,4),
                     mixed_engine_n=sum(t[a][2]!=t[h][2] for t in items) if protocol=='Latest2' else ''))
for protocol,tag in [('B5 Full',''),('B5 Latest','_latest')]:
    for b,axis,g,rows in verify.subsets(old):
        if b not in labels:continue
        items=[dict(family=x['family'],**{m:(x[k+tag+'_correct'],x[k+tag+'_crops'],None) for m,k in models.items() if k+tag+'_correct' in x}) for x in rows]
        calc(protocol,b,axis,g,'historic',items)
new=defaultdict(dict)
with (D/'outcomes.csv').open() as f:
    for r in csv.DictReader(f):new[r['bench'],r['uid']][r['model']]=r
for b in ['aperture_zh','docgallery_tool93']:
    for field in ['content','strict']:
        groups=defaultdict(list)
        for (bench,u),z in sorted(new.items()):
            if b!=bench:continue
            ref=z['B51']
            item=dict(family=ref['cluster'],**{m:(int(x[field]),int(x['crops']),x['engine']) for m,x in z.items()})
            for key in ('all','group','fine','depth','detail'):groups[key,ref.get(key,'All')].append(item)
        for (key,g),items in groups.items():calc('Latest2',b,key,g,field,items)
save('cross_scores.csv',scores);save('cross_deltas.csv',output)
def table(lines,header):
    lines.extend(['','|'+'|'.join(header)+'|','|---|'+'---:|'*(len(header)-1)])
def add(lines,values):
    lines.append('|'+'|'.join(str(v).replace('|','&#124;') for v in values)+'|')
docs=['# 4B 分榜与子任务增减','','**[4B 五榜 · 宽松分与交卷情况](RELAXED.md)** · [分任务得分](relaxed_scores.csv) · [同题改对与改错](relaxed_pairs.csv)','', '[结论与限制](README.md) · [准确率和均裁](cross_scores.csv) · [逐项配对差](cross_deltas.csv) · [两个新榜的完整分数](SUBTASKS.md)','',
      '每列差值为列头所示的前者减后者，单位为百分点。均由同题正确数计算。空线代表缺测。B5 沿用各榜历史评分；Latest2 分开列出内容分和严格分。不同协议不合并。文末的 B5 子任务分数保留重叠切面，不能相加。']
for p,metric,title in [('B5 Full','historic','B5 Full · 主榜'),('B5 Latest','historic','B5 Latest · 附榜'),('Latest2','content','原图与最近两张回图 · 内容分'),('Latest2','strict','原图与最近两张回图 · 严格分')]:
    docs+=['','## '+title,'','A51 为 GRPO，B51 加 B0，I51 和 D51 为固定即时与延迟，PD51 为 Positive Delay，RD51 为 Relative Delay。']
    base=[r for r in scores if r['protocol']==p and r['metric']==metric and r['split']=='all']
    bs=[b for b in labels if any(r['bench']==b for r in base)]
    table(docs,['榜单','题数','A51 %','B51 %','I51 %','D51 %','PD51 %','RD51 %'])
    for b in bs:
        rows={r['model']:r for r in base if r['bench']==b}
        add(docs,[labels[b],rows['B51']['n']]+[f"{rows[m]['pct']:.2f}" if m in rows else '—' for m in names])
    ds=[r for r in output if r['protocol']==p and r['metric']==metric and r['split']=='all']
    table(docs,['榜单','B−A','I−B','D−B','PD−B','RD−B','D−I','RD−A'])
    for b in bs:
        lookup={(r['base'],r['target']):r['pp'] for r in ds if r['bench']==b}
        add(docs,[labels[b]]+[f'{lookup[k]:+.2f}' if k in lookup else '—' for k in contrasts])
    for a,h in [('B51','RelativeDelay51'),('I51','D51')]:
        chosen={r['bench']:r for r in ds if r['base']==a and r['target']==h}
        if not chosen:continue
        docs+=['','### '+h+' 相对 '+a]
        table(docs,['榜单','改对','改错','净增','差值 pp','95% 区间','均裁变化'])
        for b in bs:
            r=chosen[b];hi=r['high'];lo=r['low']
            add(docs,[labels[b],r['up'],r['down'],f"{r['net']:+}",f"{r['pp']:+.2f}",f'[{lo:+.2f}, {hi:+.2f}]' if hi!='' else '—',f"{r['delta_crops']:+.2f}"])
docs+=['','## B5 子任务 · 同一任务换协议后的差值','', 'RD−B 仅有 Full 结果。最后两列为 D51 相对 I51 在两种历史图设置下的变化。']
for b in labels:
    lookup=defaultdict(dict)
    for r in output:
        if r['bench']==b and r['protocol'].startswith('B5') and r['split']!='all':
            lookup[r['split'],r['subset'],r['n']][r['protocol'],r['base'],r['target']]=r['pp']
    if not lookup:continue
    docs+=['','### '+labels[b]]
    table(docs,['分类','题数','Full RD−B','Full D−I','Latest D−I'])
    for (dim,g,n),v in lookup.items():
        add(docs,[dim+' · '+g,n]+[f'{v[k]:+.2f}' for k in [('B5 Full','B51','RelativeDelay51'),('B5 Full','I51','D51'),('B5 Latest','I51','D51')]])
(D/'COMPARISONS.md').write_text('\n'.join(docs)+'\n')
inter=[]
for b,axis,g,rows in verify.subsets(old):
    if b not in labels:continue
    for a,h in [('Immediate','Delay'),('A51','B51')]:
        def diff(tag):
            return [r[h+tag+'_correct']-r[a+tag+'_correct'] for r in rows]
        f,l=diff(''),diff('_latest')
        dd=[v-u for u,v in zip(f,l)]
        fam=[t['family'] for t in rows]
        low=high=''
        if axis=='all' and len(set(fam))>1:low,high=ci(dd,fam)
        n=len(dd)
        inter.append(dict(bench=b,split=axis,subset=g,n=n,base=a,target=h,full_pp=round(sum(f)*100/n,4),
                          latest_pp=round(sum(l)*100/n,4),difference_pp=round(sum(dd)*100/n,4),low=low,high=high))
save('history_interaction.csv',inter)
