from compare import *
from pathlib import Path
import os,re,datetime as dt
tags=alltags
server=[t for t in tags if len(t)>3]
scores=pd.read_csv('all_results.csv')
dic={t:t[-3:].upper()+' / '+(t[0].upper()+'51' if t in server else t.upper()) for t in tags}
def ar(t,trial,m):
    r=scores.query('tag==@t and trial==@trial and signal==@m')
    assert len(r)==1
    return r.iloc[0]
def ci(r):return f'{r.auc:.3f} [{r.lo:.3f}, {r.hi:.3f}]'
def val(t,k,m):return f'{ar(t,k,m).auc:.3f}'
def table(header,rows):
 print('| '+' | '.join(header)+' |')
 print('|---|'+'---:|'*(len(header)-1))
 for row in rows:print('| '+' | '.join(map(str,row))+' |')
 print()
print('''# 首图引导与可答性变化的复核

[返回研究报告](REPORT.zh.md) · [图表](server_auroc.pdf) · [数值与配对区间](all_results.csv) · [诊断口径](METHOD.zh.md)

斜线左边为提出动作的策略，右边为读 Gold 的模型。第一组和第二组各自固定原动作和读者答案。本地只读 A/A、B/B，服务器只读 A/I、A/D、B/I、B/D。表中为 AUROC，方括号为 5,000 次图族配对重抽的 95% 区间。

## 1　全题型的留出引导 L>0

152 个图族，每条分数使用半组的 4 个提案。原规则为前平后升。超额为后刀超过前两次支持度的正增量。左边四个分数只用现成 Gold，最后两项需要额外对照读分。''')
print()
table(['动作 / 读分','原规则','正增量','超额','赔率差','低清依赖','依赖乘正增量'],[[dic[t]]+[val(t,'all',m) for m in ['raw_gate','raw_positive','raw_surplus','raw_odds','depend','raw_weighted']] for t in tags])
print('''预先优先考察的超额在本地主比较 B51 为 .553 [.470, .634]，相对门控 +.018 [−.054, .090]，A51 为 .632 [.553, .707]。B51 和 A51 各自按门控原数量选 21 和 34 个半组，超额所选的平均 L 减门控分别为 +.149 [−.012, .336]、+.092 [.001, .205]。这是当前开发集上的等量筛选，只有在同一臂内可比。[B51 等量](b51_heldout_supply.csv) · [A51 等量](a51_heldout_supply.csv)

## 2　只看选择题，分离变化与方向

120 个图族，每一侧 4 条提案。以 Gold 绝对变化为例，同一个高分也可能预测引导为负。L=0 的题仍纳入“正”和“负”两列的对照，正负直接比较才去掉平局。''')
print()
table(['动作 / 读分','非零','正','负','正对负'],[[dic[t]]+[ci(ar(t,k,'abs')) for k in ['change','guide','harm','direction']] for t in tags])
print('**控制。** 固定 L>0，比较前刀 Gold 自身的不确定性、后刀熵下降、选项 JS、Gold 绝对变化。剔除重复指两半有相同回图读者键时整行移除。全裁表示两侧 16 个提案都实际裁图。后两列及切分范围都用 Gold 绝对变化。')
print()
rows=[]
for t in tags:
 s=pd.read_csv(t+'_mc70.csv').query('key=="mc" and signal=="abs"').iloc[0]
 rows.append([dic[t]]+[val(t,'guide',m) for m in ['punc','raw_entropy','raw_js','abs']]+[val(t,k,'abs') for k in ['strict','allcrop']]+[f'{s.p10:.3f}–{s.p90:.3f}'])
table(['动作 / 读分','前刀不确定性','熵下降','JS','绝对差','剔除重复','全裁','70 种拆分 P10–90'],rows)
print('**更贴近单条轨迹的读法。** 仅保留一条实际后刀作输入，标签仍取未见的另一半。动作数量按实际执行计，AUROC 按图族重抽。')
print()
table(['动作 / 读分','动作数','绝对差预测非零','绝对差预测正','绝对差分正负','赔率差分正负'],[[dic[t],int(ar(t,'one','abs').n)]+[ci(ar(t,k,'abs')) for k in ['one_change','one','one_direction']]+[val(t,'one_direction','raw_odds')] for t in tags])
print('**同一批动作换读分模型。** [D51 减 I51](paired_DI.csv) 按同一来源、同一图族配对。以下检验 Gold 绝对变化。')
print()
d=pd.read_csv('paired_DI.csv').query('signal=="abs"')
table(['动作来源','标签','D−I','95% 区间'],[[r.proposal.upper(),dict(mc='正',change='非零',decisive='正对负')[r.panel],f'{r.diff:+.3f}',f'[{r.dlo:+.3f}, {r.dhi:+.3f}]'] for r in d.itertuples()])
print('## 3　工程回执与复用范围\n')
a=json.load(open('quality.json'))
for t in server:a[t]=json.load(open(t+'_quality.json'))
for t in tags:
 assert Path(t+'.exit').read_text().strip()=='0'
 assert a[t]['n']==152 and a[t]['crops']==a[t[-3:]]['crops']
 assert a[t]['mem']>1
 assert ar(t,'guide','abs').families==120
 assert ar(t,'all','raw_gate').families==152
 assert ar(t,'guide','abs').pos==dict(a51=80,b51=66)[t[-3:]]
 assert ar(t,'direction','abs').n==dict(a51=139,b51=132)[t[-3:]]
table(['动作 / 读分','实际二裁','峰值 GiB','分组累计秒','整段抽检','中位绝对差','最大绝对差'],[[dic[t],a[t]['crops'],round(a[t]['mem'],2),round(a[t]['sec'],1),a[t]['checks'],f"{a[t]['meddiff']:.5f}",f"{a[t]['maxdiff']:.5f}"] for t in tags])
log=Path('server/run.log').read_text()
ts=re.findall(r'^\d{4}-\d\d-\d\dT.*$',log,re.M)
assert len(ts)==2 and Path('server/run.exit').read_text().strip()=='0'
sec=(dt.datetime.fromisoformat(ts[1])-dt.datetime.fromisoformat(ts[0])).total_seconds()
print(f'服务器 4 卡任务从校验至四个进程退出共约 {int(sec)} 秒，完成 {sum(a[t]["crops"] for t in server):,} 次实际二裁的双模板读分。每卡的分组累计秒数不含权重加载和部分输入准备。显存为 PyTorch 张量峰值。[日志及权重哈希](server/run.log) · [输入复核](inputs.json) · [汇总校验](final.log)。')
print()
print('本地首次运行在短答分段边界处中止。修复后复用已完成的 18 题并从断点继续。首批检查曾以 .06 为中止条件，续跑改为记录差异，所有样本保留。两套提案共 2,110 次实际裁图请求，9 次原文可还原但重分词序列不同，涉及各 4 个家族。分词器和预处理配置哈希相同。BF16、SDPA、KV 复用与整段前向存在数值误差，尤其可能让临界的门控跳变。下表对照保留与剔除分词差异家族。')
print()
table(['动作 / 读分','原样本','剔除分词差异','差异≥.06 的缓存抽查数'],[[dic[t],val(t,'guide','abs'),f"{pd.read_csv(t+'_uncertainty.csv').query('panel==\"tokens\" and signal==\"abs\"').iloc[0].auc:.3f}",a[t]['nwarn']] for t in tags])
n=sum(len(pd.read_csv(t+'_'+s+'.csv')) for t in tags for s in ('auc','uncertainty','single','robust'))
m=sum(len(pd.read_csv(f+'.csv')) for f in ('deep_auc','deep_extended','paired_DI'))
print(f'本轮 1 个预先优先的开发比较，另在看过本地结果后追加交叉读分、单动作和分方向检查。含重复指标、基线和敏感性切片，首图 AUROC 表 {n:,} 行，深轮和 D−I 表 {m:,} 行，共 {n+m:,} 行。另列等供给、路径计数和 70 种切分，未校正多重比较。152 图族在原开发时已有至少 14 轮历史使用，计原开发与本轮至少 16 轮。B16 四答至少在 12 月 21、22 日及本轮复用，完整历史次数未知。没有独立新样本，也未重测封存主终点。')
