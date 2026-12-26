from echo import *
def fmt(a,b,c):return f'{a:.3f} [{b:.3f}, {c:.3f}]'
def compare(t,form):
 for r in t.itertuples():
    print('|'+form(r)+'|'+fmt(r.forced,r.flo,r.fhi)+'|'+fmt(r.free,r.rlo,r.rhi)+'|'+fmt(r.delta,r.dlo,r.dhi)+'|')
def nm(r):return ('B16' if r.reader=='actor' else 'SFT')+(' 成功' if r.y else ' 失败')
print('''# 同提案强答与续裁的配对比较

[主报告](REPORT.zh.md) · [定义](METHOD.zh.md) · [全部 AUROC](paired_auc.csv) · [区间与分母](paired_summary.csv)

旧门控且 k≤3，原成功 65 条、原失败 42 条。每条路径一个位置。SFT 中和新增提案文字，B16 保留原文。高分预测每节指定的事件，平局样本在非零方向一节剔除。区间为原图族重抽 95%，左右端点的样本标签可能不同。差值为自然减强答。未校正多重比较。''')
a=read('paired_auc.csv').query('scope=="old_open" and match=="all"')
title='|读者及原终局|分数|强答|自然|差值|\n|---|---|---:|---:|---:|'
names={'u':'U','G':'ΔG','Log':'Δlog G','Odds':'Δlogit G','amountG':'正涨幅','echoG':'U × 正涨幅','echoLog':'U × 有界 log 增幅','echoOdds':'U × 有界赔率增幅','riskOdds':'前刀赔率风险','riskLagOdds':'含后刀赔率风险'}
for goal,desc in [('mis','错配。成功中 L<0，失败中 L>0'),('dec','去平后错配。成功中 L<0，失败中 L>0'),('nz','非零差异。L≠0'),('big','较大差异。|L|≥0.125')]:
 print('\n## '+desc+'\n\n'+title)
 compare(a[(a.target==goal)&a.score.isin(names)],lambda r:nm(r)+'|'+names[r.score])
print('\n## 以恒定回拨 25% 为参照\n\n按相同类别内的均值配平。L 与错配份额均为加权值减原值，数值 .01 代表 1 个百分点。失败为离线诊断。\n\n'+title)
d=read('matched.csv').query('reader!="previous" and scope=="old_open" and base=="one" and metric in ["L","mis"]')
compare(d[d.score.isin(names)],lambda r:nm(r)+' / '+r.metric+'|'+names[r.score])
