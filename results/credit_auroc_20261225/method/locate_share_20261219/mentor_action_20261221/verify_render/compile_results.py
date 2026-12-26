from pathlib import Path
import json, csv, gzip, statistics, re
from collections import defaultdict
T=Path(__file__).resolve().parents[1]
C=Path('ideaspark_run/condition-continue-credit')
out=T/'results/credit_16_51_20261221/REPORT.zh.md'
def read(p):return json.loads(p.read_text())
d=defaultdict(dict)
with gzip.open(C/'step51_comparison_20261213/efficiency/question.csv.gz','rt') as f:
 for r in csv.DictReader(f):
  m,k=r['m'],r['uid']
  assert k not in d[m]
  d[m][k]=(r['bench'],int(r['y']),int(r['n']))
B=d['B51']
with open('method/hybrid_k0_eval_20261220/vs_B51.csv') as f:
 for r in csv.DictReader(f):
  k=r['uid']
  assert B[k]==(r['bench'],int(r['By']),int(r['Bn']))
  for m,tag in [('SG51','S'),('Hybrid-K0','K')]:
   assert k not in d[m]
   d[m][k]=(r['bench'],int(r[tag+'y']),int(r[tag+'n']))
assert len(B)==8296 and len(d)==17
benches=dict(visualprobe_hard='VP-Hard',vstar='V*',hrbench_4k='HRBench 4K',hrbench_8k='HRBench 8K',mme_lite='MME-Lite',mmmu_pro='MMMU-Pro',o3bench='O3Bench',treebench='TreeBench',worldbench='WorldBench')
mean=statistics.mean
stats={}
for m,data in d.items():
 assert data.keys()==B.keys() and all(data[k][0]==B[k][0] for k in B)
 assert all(y in (0,1) and 0<=c<=11 for _,y,c in data.values())
 by={b:[v for v in data.values() if v[0]==b] for b in benches}
 acc={b:mean(v[1] for v in rows) for b,rows in by.items()}
 assert sum(map(len,by.values()))==8296
 n=sum(y for _,y,_ in data.values())
 w=sum(v[1]>B[k][1] for k,v in data.items());l=sum(v[1]<B[k][1] for k,v in data.items())
 assert n==4506+w-l
 stats[m]=(n,mean(acc.values()),mean(c for _,_,c in data.values()),sum(c>=6 for _,_,c in data.values()),sum(c==11 for _,_,c in data.values()),w,l,acc)
def row(*args):return '| '+' | '.join(str(x) for x in args)+' |'
def status(m,label=None,paired=True):
 n,a,c,s,f,w,l,_=stats[m]
 t=[label or m,f'{n:,}',f'{a:.2%}',f'{n/8296:.2%}',f'{c:.3f}',f'{s:,}',f'{f:,}']
 if paired:t+=['基准' if m=='B51' else f'{w} / {l}','基准' if m=='B51' else f'{100*(a-stats["B51"][1]):+.2f}']
 return row(*t)
main={'A51':'A51 · GRPO','B51':'**B51 · GRPO + B0**','C1-51':'C1-51','E3a-51':'E3a-51','H51':'H51','SG51':'**SG51**','Hybrid-K0':'**Hybrid-K0**'}
hist=['Std51','B4V5','CoordFull','TreeOPO','Shadow51','R51','R51-U']
assert set(main)|set(hist)==set(d)-{'SFT','Qwen8BGRPO51','BaseGRPO'}
summary='\n'.join(status(k,v) for k,v in main.items())
early='\n'.join(status(k,paired=False) for k in hist)
other='\n'.join(status(k,tag,False) for k,tag in [('BaseGRPO','4B 原生接口 GRPO'),('Qwen8BGRPO51','8B GRPO')])
def bench_table(names):
 lines=[row('评测集','题数',*names),row('---',*['---:']*(1+len(names)))]
 for b,label in benches.items():
  lines.append(row(label,sum(x[0]==b for x in B.values()),*[f'{stats[m][7][b]:.2%}' for m in names]))
 return '\n'.join(lines)
fixed=['gold_continue_one*/receipts','eh_fixed*/trace','depth_how*/receipts/rent_publication_1216','signed_gold_8*/recovery16']
rows16=[];extra=[]
for p,name,idea in zip(fixed,['One','EH','DH','SG'],['裁前后估值差','扩展成本与终态 Gold','按深度收费与同成本比较','相邻两刀有条件分享']):
 root=next(C.glob(p))
 a=read(sorted(root.glob('paired_B11*.json'))[0])
 if p.startswith('eh'):a=read(root/'paired_B11_16.json')
 x=a['micro']
 assert x['n']==1000 and x['B16_totals']==[506,2596,80,5]
 n,c,s,f=next(v for k,v in x.items() if k.endswith('_totals') and k!='B16_totals')
 assert x['wins']-x['losses']==n-506
 ma=a['macro']['accuracy'];v=ma['B16']+ma['delta']
 if not rows16:rows16.append(row('B16',506,f"{ma['B16']:.2%}",'50.60%','2.596',80,5,'基准','基准'))
 lo,hi=ma['ci95']
 rows16.append(row(name+'16',n,f'{v:.2%}',f'{n/1000:.2%}',f'{c/1000:.3f}',s,f,f"{x['wins']} / {x['losses']}",f"{ma['delta']*100:+.2f} [{lo*100:+.2f}, {hi*100:+.2f}]"))
 k8=read(root/'result16.json')['metrics']
 def kval(metric,ref):
  v=k8[metric]
  assert v['B16']['numerator']==ref
  return int(next(o['numerator'] for k,o in v.items() if k!='B16' and isinstance(o,dict) and 'numerator' in o))
 extra.append(row(name,kval('single',562),kval('pass8',113),f"{kval('crops',2087)/1216:.3f}",kval('immediate',28),idea))
s16='\n'.join(rows16)
k8ideas=['标准 GRPO，关闭超预算继续请求的屏蔽','只在全对组按裁图次数调优势','固定历史，对比停止和继续的结果','从失败历史重试，比较停与继续','用成功路径末裁引导失败后缀，按引导组和对照组的答题差奖罚','跨深度比较同题轨迹，引入 Gold 排名','对成功与失败的自然停止动作排序','按同深度其他轨迹的停止比例分摊成本','按新增区域占比给取景请求分配信用','整轮 Gold 增量在轨内排序，写给 Caption 和取景 JSON','整轮排序叠加自然停止排序','新区域用覆盖率，旧区域与正文用 Gold','同轨排序，只调框坐标数字','增加同题、同深度、同结局的轨迹间比较']
labels=['A','**B0**','v6-min','RC','SGR','S2-free','C1','C2-depth','Cov','R-Gold','R-Gold + C1','E3a','H','H + V']
old=[line.split('|')[2:6] for line in (C/'step51_comparison_20261213/STEP16_RESULTS.zh.md').read_text().split('## 独立面板')[0].splitlines() if line.startswith('|')][2:]
assert len(old)==len(labels)==14
k8table='\n'.join([row(n,*[v.strip(' *') for v in data],idea) for n,data,idea in zip(labels,old,k8ideas)]+extra)
rec=read(T/'verify_render/step8_records.json')
eight=[]
for prefix,name,method,steps in [('fw8','FW','轨内保号，只有正净进展参与分配',10),('signed_gold','SG','允许局部翻号，条件分享',51),('neutral_sg','Neutral SG','只在评分时把 Caption 替换成统一文本',8),('sg_log','SG-Log','用对数增量，保留相邻分享',8),('sg_hybrid_k0_2026','Hybrid-K0','分题型读分，关分享，减均值',51),('sg_hybrid_k0_uncentered','K0 去均值','分子不减均值，保留标准差',8),('action_gold','Action','沿用上一行的差分，只写坐标和可选图源',42)]:
 x,a,counts=next(val for key,val in rec.items() if key.startswith(prefix))
 n,c,s,f=list(v for k,v in x.items() if k.endswith('_totals'))[-1]
 score=next(v for k,v in a.items() if k not in ['delta','ci95'])+a['delta']
 assert sum(counts.values())==1000 and counts==next(iter(rec.values()))[2]
 eight.append(row(name,method,n,f'{score:.2%}',f'{n/1000:.2%}',f'{c/1000:.3f}',s,f,steps))
s8='\n'.join(eight)
print(summary,s16,k8table,s8,early,other,sep='\n')
panel=read(C/'signed_gold_8_20261218_v1/B16_B11.json')
ids=set(panel)
assert len(ids)==1000 and ids<B.keys()
panel16={}
for p,k in zip(fixed,['One16','EH16','DH16','SG16']):
 a=read(next(next(C.glob(p)).glob('paired_B11*.json')) if k!='EH16' else next(C.glob(p))/'paired_B11_16.json')
 for b,x in a['bench'].items():
  assert x['n']==sum(B[i][0]==b for i in ids)
  if b not in panel16:panel16[b]=[x['n'],x['B16_totals'][0]]
  assert panel16[b][1]==x['B16_totals'][0]
  panel16[b].append(next(v[0] for j,v in x.items() if j.endswith('_totals') and j!='B16_totals'))
b16bench='\n'.join(row(label,*panel16[b]) for b,label in benches.items())
for j in range(1,6):assert sum(v[j] for v in panel16.values())==[506,496,497,503,531][j-1]
def subset(m):
 x=[d[m][k] for k in ids]
 return sum(y for _,y,_ in x),mean(mean(y for b,y,c in x if b==bench) for bench in benches),mean(c for b,y,c in x)
print('matched',[(m,subset(m)) for m in ['B51','SG51','Hybrid-K0']])
assert subset('B51')[0]==551 and subset('SG51')[0]==527
print(bench_table(main),b16bench,sep='\n')
out.write_text(f"""# 多轮裁图信用分配实验汇总 · 第 16 步与第 51 步

2026-12-21 · Qwen3-VL-4B · Caption v5.1

[信用怎么算、写在哪](#credit) · [51 步全量九榜](#full) · [16 步固定千题](#subset) · [16 步固定首裁](#recovery) · [BBox + Source 与短训对照](#action) · [历史对照](#history)

**在保留 B0 的第 51 步实验中，还没有一种附加信用让九榜 Macro 超过 B0 的 58.19%。** 原版 Signed Gold（SG）平均裁 2.268 次，Hybrid-K0 平均裁 4.220 次，分别低于和高于 B0 的 3.100 次。这两个版本都把过程信用写给 Caption 正文和框坐标。只看写入位置，解释不了裁图次数为什么向相反方向变化。

把额外信用移到 **BBox + Source** 的实验记作 **Action**。它有第 8 步千题结果，训练最后完整记录为第 42 步，未做第 16 步独立评测，也没有第 51 步成绩。旧表里的 A16、A51 指标准 GRPO，与这次实验分开记。

## 同一批题上，SG 的早期领先没有保持到第 51 步

下表只看固定的 1,000 题。第 51 步从完整九榜里按相同题号取回，便于看差距怎么变化。

| 步数 | B0 答对 | SG 答对 | SG 净变化 | B0 均裁 | SG 均裁 |
|---|---:|---:|---:|---:|---:|
| 16 | 506 | 531 | +25 | 2.596 | 2.496 |
| 51 | 551 | 527 | −24 | 3.141 | 2.252 |

从第 16 步到第 51 步，B0 多答对 45 题，SG 少答对 4 题。两组差距反转，主要来自 B0 后期答对数增加。千题是九榜的子集，已多次用于检查训练，最终分数见[全量表](#full)。

<a name="credit"></a>

## 1　各版本怎样计算和分配信用

[Caption v5.1](../../protocol/CAPTION_V51.md) 每次请求先写 Caption，再生成图源和裁剪框，收到新图后才进入下一轮。Caption 同时包含对上一张图的理解、推理纠错和下一步计划。Source 选择在哪张图上裁，BBox 决定该图上的位置。第一刀只能用原图。

标准 GRPO 按同题 8 条轨迹的终局正误分配优势。B0 只在原始 8 条全对、至少两条有效时，给有效轨迹加上 **0.0353553 ×（有效轨迹平均裁数 − 本条裁数）**。下表的“写入位置”只指额外信用。没有收到逐刀信用的策略文本仍可接受终局项和适用的成本项。

| 版本 | 信用依据 | 额外信用写入位置 |
|---|---|---|
| C1 | 找同题、相同裁图深度、自然停止后正误不同的历史，提高答对一侧的停止倾向 | 对停止概率另加排序损失 |
| R-Gold | 比较同一轨迹中各轮 Gold 的增量，按可写文本长度加权，保留原优势方向 | 合格的 Caption 正文和取景 JSON |
| E3a | 在新区域按新增覆盖分配，在旧区域和正文按整轮 Gold 排序。两种排序冲突时取消该刀覆盖修正 | 区域对应的取景字段和 Caption 正文 |
| H | 同一轨迹内比较各轮 Gold 增量，只在合格轮间重分配 | BBox 坐标数字，不含图源 |
| FW | 混合组内，终态有净进步时分配正进展，允许相邻两刀分享，保留原优势方向 | Caption 正文 + BBox 数值 |
| **SG** | 同题所有合格刀一起减均值、除标准差。保留正负差分，允许相邻分享，局部优势可以翻号 | **Caption 正文 + BBox 数值** |
| **Hybrid-K0** | 关闭相邻分享，短答改用平均对数概率。仍按同题各刀减均值、除标准差 | **Caption 正文 + BBox 数值** |
| K0 去均值 | 沿用 Hybrid-K0，分子直接使用差分，分母仍用标准差 | Caption 正文 + BBox 数值 |
| **Action** | 沿用上一行的读分和缩放，坐标与图源共用一份信用 | **首刀 BBox，后续 BBox + Source** |

**Gold 的读数和时间范围。** SG、Hybrid-K0 和 Action 使用当批策略，比较本轮 Caption 之前与新图返回之后，模型对正确答案的支持度。选择题读正确选项在合法选项中的概率。短答在 SG 中用答案正文各 token 概率的几何平均，在 Hybrid-K0 和 Action 中用平均对数概率。早期 R-Gold 和 H 还把答案包装标记算进了平均对数概率。

**相邻分享。** SG 在前一刀变化很小、后一刀突破历史峰值，且两刀合计有足够进展时，才把部分增量拨给前一刀。拨回量取两刀净进展的 25% 和突破旧峰幅度的一半中的较小值。例如 Gold 从 0.30 到 0.32 再到 0.72，满足条件时，原来的 0.02 和 0.40 变成 0.125 和 0.295。这里展示的是标准化前的数值。Hybrid-K0 用即时差分，仍有过程信用。

**信用尺度。** SG、Hybrid-K0 和 Action 按同题各轨迹的合格刀合并计算总体标准差，分母加 0.000001，结果限在 ±5，常数池不加过程项。原版减均值时，小幅正进展也可能低于同题平均值而收到负信用。去均值版保留原始差分的方向。以上几版仍保留 B0，单独去掉 B0 的 Pure 只完成了 14 步。

<a name="full"></a>

## 2　第 51 步 · 完整九榜

每组从原图开始，8,296 题各生成一次。训练最多裁 5 次，B11 评测最多裁 11 次。Macro 是九榜准确率的等权平均，Micro 是所有题的答对比例，均裁按实际回图数计算。未交卷和非法终止保留在分母中。改对、改错均相对同题 B51，差值用未舍入数计算，单位为百分点。

| 版本 | 答对 | Macro | Micro | 均裁 | ≥6 裁 | 满 11 裁 | 改对 / 改错 | ΔMacro |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{summary}

H51 比 B51 多答对 11 题，九榜等权后低 0.26 个百分点。SG51 比 B51 少答对 39 题，Hybrid-K0 少答对 36 题。两版的满预算次数差异更大，分别为 59 和 655 题。满 11 裁后仍可能正常交卷。

按图像家族配对重抽，SG51 和 Hybrid-K0 相对 B51 的 Macro 差的 95% 区间分别为 **−1.37 [−3.01, +0.29]** 和 **−0.82 [−2.37, +0.78]** 个百分点。两者的点估计都低于 B51，区间都跨零。各版本为单次训练，这些区间未覆盖不同训练种子的波动。

<details>
<summary>展开查看七组第 51 步的分榜准确率</summary>

{bench_table(main)}

SG51 在 MMMU-Pro 高于 B51，在 O3Bench 和 HRBench 8K 低于 B51。Hybrid-K0 在 V* 和 HRBench 4K 高于 B51，在 VP-Hard 和 HRBench 8K 低于 B51。分榜正误本身无法定位是哪一个字段导致了差异。

</details>

<a name="subset"></a>

## 3　第 16 步 · 从原图开始的固定千题

沿用 B11，九榜合计 1,000 题，每题一次。改对、改错及 Macro 差均相对 B16。区间按榜内题号配对重抽 10,000 次。只列有这份千题评测的版本。

| 版本 | 答对 | Macro | Micro | 均裁 | ≥6 裁 | 满 11 裁 | 改对 / 改错 | ΔMacro 与 95% 区间，百分点 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{s16}

- **One** 用历史数据按刀序和 Gold 分档估计最终答对率。用回图后的估计减去裁前已决定继续时的估计，只调本轮 Caption 正文和取景 JSON。
- **EH** 把裁图成本扩到混合组的有效轨迹。评分时把自产推理换成统一文字，在相同裁图次数的轨迹间比较终态 Gold，再把差值写给整条路径上的 Caption、Source 和 BBox。
- **DH** 在混合组的成功路径上，按每个深度仍在继续的成功者的平均 Gold 平方计成本，再按相同裁数比较终态 Gold。两项都写到成功路径的全部生成位置。
- **SG** 把分数细化到每一刀。千题上比 B16 多答对 25 题，但 Macro 差的区间跨零。Hybrid-K0 直接从第 8 步续到第 51 步，没有第 16 步独立评测。

<details>
<summary>展开查看第 16 步千题中的分榜答对题数</summary>

| 评测集 | 题数 | B16 | One16 | EH16 | DH16 | SG16 |
|---|---:|---:|---:|---:|---:|---:|
{b16bench}

</details>

<a name="recovery"></a>

## 4　第 16 步 · 固定首裁后续写

固定 152 个原图家族的首裁历史，每个历史续写 8 次，共 1,216 次。总预算 5 裁，均裁只计首裁后新增的次数。Pass@8 统计至少一次答对的家族数。“已解立即正确”统计预先选定的 36 个已解家族中，至少一次不再裁图就答对的家族数。直接作答和非法结束都留在分母内。

| 版本 | 答对 / 1,216 | Pass@8 / 152 | 平均新增裁图 | 已解立即正确 / 36 | 构造简述 |
|---|---:|---:|---:|---:|---|
{k8table}

固定首裁后，SG 比 B0 少答对 2 次，至少一次答对的家族多 1 个。R-Gold 多答对 13 次，覆盖家族数相同，平均多裁 0.392 次。自然千题允许模型自己选择首框，固定首裁只看后续表现，两种结果不能互相替代。

### 另三组第 16 步实验使用了较小的恢复测试集

在 32 个混合家族的 144 个失败前缀上，每个前缀续写 8 次，每组共 1,152 次。前三项按家族等权，末列来自另一个只含 67 个家族的固定首裁子集。

| 版本 | 单次恢复率 | 八次恢复覆盖率 | 平均新增裁图 | 子集 Pass@8 | 构造简述 |
|---|---:|---:|---:|---:|---|
| B16 | 25.04% | 76.32% | 1.06 | 53/67 | 全对组成本基线 |
| History16 | 26.98% | 71.93% | 1.37 | 50/67 | 从失败路径最后一裁前分出两条后缀，正误不同时分别奖罚 |
| Mixed16 | 22.15% | 66.61% | 0.88 | 56/67 | 在 History 上把裁图成本扩到混合组的成功者 |
| G2 + FR-LOO | 23.97% | 65.69% | 1.30 | 47/67 | 保留同历史后缀比较，至少两条成功路径并列最少裁图时才计成本 |
""")
with out.open('a') as f:f.write(f"""
<a name="action"></a>

## 5　从 Caption + BBox 到 BBox + Source

这些变体都有第 8 步固定千题 B11 记录。下表成绩全部取第 8 步，末列是训练日志中最后完整完成的步数。前六行把过程信用加给 Caption 正文和 BBox，最后一行改到 BBox 和可选图源。没有同一千题的 B0 第 8 步结果。

| 版本 | 主要改动 | 答对 | Macro | Micro | 均裁 | ≥6 裁 | 满 11 裁 | 完成步数 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
{s8}

**最接近的字段对照是最后两行。** 两组都用整轮 Gold 差分，分子都不减均值。Action 改对 110 题、改错 108 题，Micro 差为 +0.20 个百分点，95% 配对区间为 [−2.70, +3.10]。均裁少 0.236 次，区间为 [−0.347, −0.130]。这里同时移除了 Caption 的额外信用、加入图源信用，并改变了收到信用的 token 数量。

在同一批去均值 K0 文本上重放两个掩码，收到信用的 token 从 155,973 个减少到 51,441 个。这个比例只描述写入位置数量，无法据此推断参数更新幅度。

### Action 的训练记录停在第 42 步

第 1–22 步，Action 训练答对率比 B0 高 0.09 个百分点。第 23–42 步每一步都低于 B0。第 33–42 步使用相同的 2,560 道训练题，每题各采样 8 次。

| 第 33–42 步训练采样 | B0 | Action |
|---|---:|---:|
| 答对 / 20,480 | 12,847（62.73%） | 11,781（57.52%） |
| 正常交卷 | 20,293 | 18,102 |
| 首次回图前达到长度上限 | 1 | 2,236（10.92%） |
| 全部轨迹均裁 | 3.718 | 3.408 |
| 剔除各自首轮截断后的均裁，仅作诊断 | 3.718 | 3.826 |

Action 的 2,236 条首轮截断都用满了 640 个生成 token，未收到裁图，没有可分配的裁后 Gold。它们计入答错，训练时整条掩掉。去掉首轮截断后，两组保留的样本不同，均裁的比较方向也发生反转。缺少截断正文，无法把这段差距归因于后续画框不准或减少探索。

![同题训练答对率与首次回图前长度截断率，统计到第 42 步](../../design/action_gold_20261221/step42.png)

本次核对时，训练日志最后一个完整步骤为 42，之后收到终止信号，退出码 143。日志没有说明终止原因。第 16 步未单独评测，第 51 步九榜没有结果。[逐步汇总](../../design/action_gold_20261221/step42.csv) · [截断、图源与公式](../../design/action_gold_20261221/EVIDENCE.zh.md)

<a name="history"></a>

## 6　第 51 步历史对照

以下 7 个 4B Caption 版本和第 2 节的 7 个版本使用同一批 8,296 题。它们改变了训练采样、屏蔽规则或取景信号，单独列出。**14 个版本中 R51-U 的 Macro 点估计最高，SG51 平均裁图次数最少。** R51-U 比 B51 平均多裁 1.990 次。

| 版本 | 答对 | Macro | Micro | 均裁 | ≥6 裁 | 满 11 裁 |
|---|---:|---:|---:|---:|---:|---:|
{early}

| 版本 | 构造简述 |
|---|---|
| Std51 | 旧标准 GRPO。屏蔽用完预算后仍请求裁图的失败，A51 关闭了这项屏蔽 |
| B4V5 | 用粗区域和网格衡量新增覆盖，按超过此前最好覆盖的幅度调整取景 JSON 的优势 |
| CoordFull | 用上下文框、细节框和可读性尺度衡量取景，只调整坐标 token |
| TreeOPO | 固定第二轮行为头，采两种执行，每种再续写两次，按终局结果分配各段信用 |
| Shadow51 | 在动作前强制作答，把最终正误减去当时作答正误，再与同组其他路径比较 |
| R51 | 从共享的裁图历史开始采样后缀，用标准 GRPO 比较终局正误 |
| R51-U | 沿用 Reset 采样，关闭用完预算后继续请求的失败屏蔽 |

<details>
<summary>展开查看历史七组的分榜准确率，以及接口或模型规模不同的两组参照</summary>

{bench_table(hist)}

以下两组也是第 51 步、B11 全量九榜。第一组使用原生工具接口，第二组使用更大的模型，均未计入上面 14 个版本。

| 版本 | 答对 | Macro | Micro | 均裁 | ≥6 裁 | 满 11 裁 |
|---|---:|---:|---:|---:|---:|---:|
{other}

</details>

## 7　这些实验还无法区分的影响

- **文字和图像。** 从写 Caption 前到收到新图后，模型可能先修正对旧图的理解，再决定取景。整轮 Gold 上升时，文字纠错和新图取证各占多少仍不清楚。
- **计划和坐标。** 选错对象后，坐标仍可能忠实执行文字计划。只给坐标和图源同一份信用，无法分辨目标选择、坐标和图源各自的贡献。
- **即时和延迟。** 前一刀可能排除了错误候选，后一刀才读清答案。SG 只在满足峰值条件时回拨，Hybrid-K0 同时改变了分享规则和短答刻度。两者的差距无法单独衡量延迟信用的作用。

### 数据来源与范围

第 51 步按题号和评测集对齐后重新统计。8,296 题中有 1,547 题的原图与 SFT 训练图片完全重合，表中沿用原评测全集。第 16 步分别沿用千题配对记录、固定首裁记录和小样本恢复记录。同一训练的多个检查点不计作多次独立训练。训练经过某一步并不代表做过该步评测。例如 R-Gold 的训练日志还记录了第 17、18 步更新，可核对的固定首裁评测取自第 16 步。NatWin 有 19 步训练记录，未找到上述第 16 步评测。离线替换公式和未运行的构造均未计入。本文只公开汇总数据。

- [标准 GRPO、Reset 与屏蔽规则](../FORMAL_B11_FOUR_ARM_COMPARISON_20261205.zh.md) · [早期几何信用与树状采样](../4b_history_20261128/METHODS_AND_RECOVERY.zh.md) · [历史九榜](../4b_history_20261128/FORMAL_B11.zh.md) · [Shadow](../shadow_commit_loo_b11_20261130/REPORT.zh.md)
- [第 51 步五组对照](../step51_comparison_20261213/REPORT.zh.md) · [早期第 16 步固定首裁](../step16_comparison_20261213/REPORT.zh.md) · [DH 的路径成本和终态比较](../../design/CONDITIONAL_RENT_20261216.zh.md)
- [FW 与 SG 的构造](../signed_gold_20261218/METHOD.zh.md) · [SG 第 16 步](../signed_gold_20261218/REPORT.zh.md) · [SG 第 51 步](../signed_gold_51_20261219/REPORT.zh.md) · [Action 第 8 步配对统计](../../design/action_gold_20261221/step8.json) · [取景实例与归因问题](../../design/action_gold_20261221/README.md)
""")
for file in ['README.md','START_HERE.md']:
 p=T/file
 s=p.read_text()
 if 'credit_16_51_20261221' not in s:
  i=s.index('**2026-12-21')
  s=s[:i]+'''**2026-12-21 · [多轮裁图信用分配实验汇总｜第 16 步与第 51 步](results/credit_16_51_20261221/REPORT.zh.md)**

[51 步九榜](results/credit_16_51_20261221/REPORT.zh.md#full) · [16 步固定千题](results/credit_16_51_20261221/REPORT.zh.md#subset) · [固定首裁](results/credit_16_51_20261221/REPORT.zh.md#recovery) · [Caption、BBox 与 Source 对照](results/credit_16_51_20261221/REPORT.zh.md#action) · [历史版本](results/credit_16_51_20261221/REPORT.zh.md#history)

'''+s[i:]
  if file=='START_HERE.md':s=s.replace('仓库首页](README.md) 说明当前研究问题与近期五组正式结果。','仓库首页](README.md) 提供近期实验和历史报告入口。')
  p.write_text(s)
