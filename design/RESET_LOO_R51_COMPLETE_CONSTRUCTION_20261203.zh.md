# Reset+GRPO R51：完整构造、公式、正式代码与实验结果

2026-12-03 · 单文件复现说明

本文将 R51 的研究思路、完整核心代码及技术审核、全量 B11 结果集中在一个文件。附录是本次实际工作包的源码，不是未来候选方法的伪代码。底层仍依赖原 Caption v5.1、EasyR1 和 formal_v1。

## 1. 为什么做 Reset？

我们的目标是：**首裁找错了，要学会找回来；找对但看不清，要学会细看；证据充分就停。**

标准 GRPO 每题采八条完整轨迹，八条轨迹第一刀往往不同。一个答对、一个答错，差异同时来自首裁位置、后续取景、推理及终答。对于“假如已经切错，下一刀该怎么办”，这样并没有控制相同的观察状态。

先前诊断：

- 自然首裁 miss 仅约 2.5%，178 个混合组中只有 2 组出现 miss 类内异奖。
- 60 个信息相似势变体无一改善根部 LOO 的 Brier 预测（主版本 0.226437 对 0.223123）。
- 四态 Testbed 固定错区首窗，Standard GRPO 单次成功率仅 13.54%，但八次至少成功一次的家族占 58.33%；模糊态为 23.96% / 75.00%。成功续写存在，只是自然训练没有充分的同状态对比。

所以 R51 **不改奖励、不规定动作标签，而是改变从哪里练、和谁比较。** 先让模型从同一个历史反复尝试，然后由原来的终答成败训练它。

## 2. POMDP 切入点与数学公式

令 $h_t$ 表示当前完整观察历史，包括问题、概览、裁图、历史文字及剩余预算；真实原图固定。模型需要学习给定历史的动作价值：

```math
Q^\pi(h_t,a_t)=\mathbb{E}_{\pi}[Y\mid h_t,a_t],
\qquad V^\pi(h_t)=\mathbb{E}_{\pi}[Y\mid h_t].
```

自然八轨的终答比较混入了不同首裁历史的价值差：

```math
Y_i-\overline Y_G
=(Y_i-V(h_{1,i}))+(V(h_{1,i})-\overline Y_G).
```

Reset 主动改变训练时观察历史的访问分布，固定首裁历史 $h^R$，从相同图文前缀独立采样 8 条后缀。它不改变真实图像事实，也不需显式构造信念向量或观测似然。

同一个起点 $h$ 的 $n$ 条有效续写，唯一奖励为官方二元 $Y_i$。同状态 MC 价值与留一估计：

```math
\widehat V(h)=\frac1n\sum_{i=1}^nY_i,
\qquad
b_{-i}(h)=\frac1{n-1}\sum_{j\ne i}Y_j.
```

同一固定历史和理想独立续写下，留一基线估计该历史的成功率，不以焦点续写的终答计算。它与组均值中心化精确相差一个尺度：

```math
Y_i-b_{-i}(h)=\frac{n}{n-1}(Y_i-\widehat V(h)).
```

**正式 R51 实际用的是标准 GRPO（algorithm.adv_estimator=grpo），而不是显式 LOO。** 本实验统一命名为 Reset+GRPO（共享 Reset 起点的标准 GRPO）。LOO 只作为公式对照，不参与本轮优势计算。具体优势：

```math
A_i=\frac{Y_i-\widehat V(h)}{s_h+10^{-6}},
\qquad
s_h=\sqrt{\frac{\sum_j(Y_j-\widehat V(h))^2}{n-1}}.
```

逐策略 token 乘原 response mask。注入首轮与工具回执 mask 为零；排除样本不进入组统计；有效样本不足两条、全对或全错组的系数为零。自然组及每个 Reset 组分别计均值，不跨不同首裁历史互减。

例：同一错区八条续写，两条答对、六条答错，组均值 0.25。成功后缀优势分子 +0.75，失败 −0.25，随后用样本标准差缩放。不需要额外判断成功路线到底是哪一刀发挥了作用。

PBRS 联系：若固定该历史价值估计为势 $\Phi(h)$，终态势为零、无折扣、末步只发真实 Y，则剩余塑形回报为 $Y-\Phi(h)$。R51 没有额外势差奖励、逐刀路由或信念读出，不宣称与另一个 PPO 实现严格等价。

## 3. 一批真实训练的完整流程

1. 每题先采 8×1 自然轨迹，按严格规则 Y 计分。
2. 可选题：存在合法答对且首裁真实交付的轨迹。选最早合格槽的首裁作为锚点，保留原始首轮 sampled token IDs、原图像素框和呈现信息。
3. 按题 UID 哈希选至多 25% 题，确定该题可构造的 C/B/T/M 起点之一，优先选择本批使用次数最少的类别，哈希打破平手。
4. 执行真实 Caption 工具重建共享首轮，前缀与回执进入上下文，但不进入 actor loss。
5. 每个选中的起点自由生成 8 条后缀。首裁已占 1 次 B5 预算，最多新增 4 裁。
6. 将额外组联结到自然组；独立 UID 为 reset/{step}/{uid}/{arm}，分开计算原始组内 GRPO。
7. 记录 starts.jsonl、branch_updates.jsonl、stage_gate.jsonl，并检查有效组、得分、mask、非零梯度和 checkpoint。

完整批 256 自然组，至多 64 Reset 组，合计至多 320 个八轨组；附加组数向下对齐到 32 的整数倍，192 题尾批最多附加 32。8 个自然优化器小批增至最多 10 个，因此保留自然宽度，但计算量增加。

### 3.1 四态如何构造

锚点窗为 $B_a$，兄弟首窗为 $B_j$，定义相对覆盖：

```math
\alpha_j=\frac{|B_j\cap B_a|}{|B_a|}.
```

| 组 | 实际选择 | 交付内容 |
|---|---|---|
| C 清晰代理 | 取锚点 | 原样首轮动作、文字和原图裁片 |
| B 降清 | 概览确有源采样缺口且锚点更清晰 | 同坐标、同文本、同输出尺寸，裁自概览像素并放大 |
| T 截断代理 | $0\lt\alpha_j\lt1$ 中最大覆盖，平局最早槽 | 复用该自然兄弟的完整首轮及真实回执 |
| M 错区代理 | $\alpha_j=0$ 优先失败兄弟，其次成功兄弟，缺失则等大平移约一窗宽/高 | 自然兄弟自己的首轮；回退才生成中性模板 |

锚点只代表一条最终成功轨迹的首窗，不是 GT 框，不保证立即可答。T/M 描述相对锚点的空间关系，M 平移空间不足时实际可能重叠，须审计真实交集。

B 并不是随意缩小高分图，它使用概览本来已有的像素，不增加新细节。实际倍率取源、模型输入、视觉网格的各轴最小比例并封顶 1：

```math
s=\min\left(1,\frac{W_{\mathrm{raw}}}{w},\frac{H_{\mathrm{raw}}}{h},
\frac{W_{\mathrm{in}}}{w},\frac{H_{\mathrm{in}}}{h},
\frac{W_{\mathrm{grid}}}{w},\frac{H_{\mathrm{grid}}}{h}\right).
```

真实 16×grid 的视觉尺寸参与检查。B 的坐标和交付尺寸与 C 相同，只有像素来源不同；必须确保 rollout、old logprob、actor 重建用的是同一张图，且 C/B 缓存键不冲突。安装补丁设置 overview_first 并在重建与缓存中用带 -1 的独立窗标识。

### 3.2 共享首轮如何进入训练

inject 使用真实环境执行已选首轮动作，检查执行框与剩余四次预算；自然起点直接复用对应生成 token，不重新改写文字。平移回退缺少原生 token，才生成中性首轮。动作、回执被标记为非 policy segment；模型仍可看这些内容，但不反向训练注入首轮。collect 额外检查每条续写的共享前缀 response mask 全零。所有首裁后的自然后缀仍用旧 GRPO 全部有效策略 token 更新，未限定为特定选框 token。

## 4. 正式运行配置和核验

| 项目 | R51 运行 |
|---|---|
| 运行 tag | cc_directR51_20261202T181445Z |
| 模型 | Qwen3-VL-4B，4K SFT 起点 |
| 训练 | 51 步、四张 RTX PRO 6000、冻结视觉模块 |
| 题流 | 原 pass1 的 12,992 自然题（13K 池） |
| 预算 | B5，原生 8×1 + 至多25%额外八后缀组 |
| 训练采样 | T=1.0、N=8 |
| Actor | LR=1e-6，首步零 LR 预热，clip high=0.3 |
| 奖励 | 官方 fv1_rule_v2，严格 0/1 |
| 其他机制 | tree、Shadow、PBRS、paired、bbox、spin 关闭 |
| checkpoint | 每两步滚动保存，额外保留 step8/16 评测分片及完整 step51 |

首批 256 自然组，214 题可选，实际加 64 组（四态各 16）；174 个自然混合组、44 个 Reset 混合组。M 自然兄弟与平移回退各 8。首步零 LR，第二步四卡均观察到非零参数变化，视觉模块冻结。

51 步全部完成，退出码 0，耗时 18.735 小时。共 12,992 自然组和 3,232 Reset 组（C/B/T/M 为 809/805/809/809）。四卡回执 51/51，末步完整 checkpoint 文件与结构通过核验；resume 加载未测试。50 个非零 LR 步的组统计：

| 组 | 组数 | 混合组 |
|---|---:|---:|
| N | 12,736 | 7,348 |
| C | 793 | 435 |
| B | 789 | 476 |
| T | 793 | 428 |
| M | 793 | 467 |

## 5. 最终自然 B11 结果与 STOP 瓶颈

8,296 题完整配对，所有未完成题保留正式零分。

| 榜单 | Standard GRPO | Reset+GRPO | 净正确题 |
|---|---:|---:|---:|
| VP-Hard | 43.40% | 40.57% | −3 |
| V* | 94.24% | 94.24% | 0 |
| TreeBench | 46.67% | 47.41% | +3 |
| O3-Bench | 32.46% | 36.52% | +14 |
| HR8K | 83.13% | 81.13% | −16 |
| HR4K | 81.75% | 79.25% | −20 |
| MME-Lite | 61.23% | 60.71% | −10 |
| MMMU-Pro | 36.42% | 35.95% | −8 |
| WorldBench | 40.90% | 39.20% | −34 |
| **Micro** | **53.87%** | **52.98%** | **−74** |
| **Macro** | **57.80%** | **57.22%** | **−0.58pp** |

轮数耗尽 44→270，满11裁 543→1,222；原正确变成 R51 耗尽 75 题，反向 5 题，耗尽相关净损失 70 题。双方均 answer 的 7,727 题净多答对 18，双方均严格可评分的 7,695 题净多答对 12。后两个条件结果不等于无偏总体提升。

**现在的核心问题转到 STOP：已经找到证据后能否及时交卷。** Reset 训练成功与失败的后缀，但纯 Y 同样奖励直接答对与多裁后答对。全量 B11 尚未提升，独立恢复能力需扩样 Testbed 验收；耗尽轨迹是否已具备正确作答条件需固定历史强制作答再判断。

[完整 B11 STOP 专项结果](../results/RESET_LOO_R51_B11_FINAL_20261203.zh.md) · [POMDP 主线和 K1–K6 Testbed](RESET_LOO_AND_CORE_AUDIT_20261203.zh.md)

### 5.2 独立 Testbed 怎么验收这个方法？

受控 Audit 与训练 Reset 分开：使用 O3Bench 官方布局和已有解释派生的原子精确数值题，先从 70 个几何合格候选按固定哈希取 12 个不同源图家族，原图 SHA 与 13K 训练源图去重。C/B 首窗相同（焦点宽高约各扩两倍，最大边分别2048/96），M 用零交集官方布局，T 用部分覆盖窗；同一问题、概览、gold。每模型每态每家族 8 次，B5 首窗计一裁、剩四裁，温度0.7。评测按家族 bootstrap。R51 的同环境三模型 12 家族复测已完成，结果见 §5.3；更大样本仍待扩展。

冻结 K1–K6 便于区分恢复和 STOP，设 N 是家族数，K=8：

| 指标 | 定义 |
|---|---|
| K1 | pass@1 = 所有后缀正确数/(NK)，pass@8 = 至少一条后缀正确的家族数/N |
| K2 | 每态首轮裁图请求率；J = (B/M/T请求率的等权均值 − C请求率)×100 pp |
| K3 | 合法终答完成率；零预算仍请求裁图的轨迹数 |
| K4 | 实际新增裁图均值、正确轨裁图均值、生成 token |
| K5 | 独立自然九榜准确率与均裁；完整B5/B11才计算MCY |
| K6 | 同题同态自然续看正确率减合法强制作答正确率；强制协议尚未修好，NA |

几何只构造状态，不作为行为分。最直接的验收是：错区 M 正确率上升，同时清晰态 C 的无谓继续、终局预算耗尽和成本不增加。不同工具协议分表，与自然九榜同时报告。完整现行九模型 Audit 已公开，出处见前述主线文档。

### 5.3 三模型同环境 CBMT 复测：开始续看与结束搜索的区别（2026-12-03）

仅测试 4K SFT、Standard GRPO step51、Reset+GRPO step51。不重跑自然九榜、不测 step8/16、未启动新训练。沿用固定 12 个 O3 原子事实家族、每态 8 次、Caption v5.1、温度 0.7、top_p=1。三模型主表各 396 槽（384 自然 + 12 C_ref）；C 态高预算探针各 108 槽（96 自然 + 12 C_ref），合计 **1,512 槽** 全部独立重评分、终答/掩码/候选数核验通过。B5/B11 各 48 个初始前缀与冻结预检的哈希逐个一致。高预算只改变剩余预算文字，首窗实际像素和网格保持不变。旧 local 结果不与此次同环境数据混表。

#### 四态终答：pass@1 / pass@8（%）

| 模型 | C 清晰 | B 模糊 | M 错区 | T 截断 |
|---|---:|---:|---:|---:|
| 4K SFT | 62.50 / 75.00 | 23.96 / 58.33 | 12.50 / 33.33 | 27.08 / 50.00 |
| Standard GRPO | 61.46 / 83.33 | 27.08 / 75.00 | 14.58 / 50.00 | 29.17 / 66.67 |
| Reset+GRPO51 | 66.67 / 75.00 | 31.25 / 66.67 | 16.67 / 50.00 | 33.33 / 75.00 |

R51 减 Standard 的 pass@1 家族配对差（5000 次 bootstrap，95% 描述区间）：

| C | B | M | T |
|---|---|---|---|
| +5.21pp [−5.21,+16.67] | +4.17pp [−6.25,+15.63] | +2.08pp [−7.29,+10.42] | +4.17pp [−8.33,+15.63] |

四态单次正确率均描述性提高，但区间全部跨零；M pass@8 不变、B 下降、T 上升。尚无足够证据证明错区恢复明显改善。

#### 继续决策与合法完成率（12 家族）

| 指标 | SFT | Standard GRPO | R51 |
|---|---:|---:|---:|
| C 继续请求率 | 39.58% | 77.08% | 66.67% |
| B/M/T 平均请求率 | 89.24% | 100.00% | 98.26% |
| J 状态区分 | 49.65pp | 22.92pp | 31.60pp |
| 四态平均新增裁图 | 1.88 | 3.24 | 3.06 |
| C 合法完成 | 100% | 96.88% | 89.58% |
| B 合法完成 | 98.96% | 75.00% | 67.71% |
| M 合法完成 | 97.92% | 63.54% | 51.04% |
| T 合法完成 | 98.96% | 85.42% | 72.92% |
| B/M/T 零预算请求数 | 0/0/0 | 24/34/13 | 31/46/26 |

R51 清晰态继续请求下降 10.42pp、J 升 8.68pp，但四态合法完成率均下降。M 完成 61/96→49/96，零预算请求 34→46。**是否开始继续与能否结束是两个不同问题。**

#### 固定 7 个共同可答家族

沿用旧固定 7 家族，不根据 R51 结果重选。这三个模型的 C_ref 均 7/7 正确。

| 模型 | C pass@1 | B pass@1 | M pass@1 | T pass@1 | C 继续率 | J |
|---|---:|---:|---:|---:|---:|---:|
| SFT | 96.43% | 37.50% | 19.64% | 44.64% | 17.86% | 67.26pp |
| Standard | 92.86% | 39.29% | 17.86% | 46.43% | 60.71% | 39.29pp |
| R51 | 98.21% | 44.64% | 25.00% | 48.21% | 42.86% | 54.76pp |

这是条件续看的描述性正信号，也说明清晰态继续率下降不必以牺牲清晰态正确率为代价。但样本小，不能外推为总体能力提升。

#### C 态高预算探针：继续之后，为什么停不下来？

仅对 C 态将总预算从 5 提高到 11（首窗计一次，最多新增10裁），同一12家族每态96次：

| 模型 | C 继续率 B5→B11 | 平均新增裁图 B5→B11 | C pass@1 B5→B11 | 触及高预算上限 /96 | 高预算零预算请求 | 高预算合法完成 |
|---|---:|---:|---:|---:|---:|---:|
| SFT | 39.58→39.58% | 0.86→1.17 | 62.50→60.42% | 0 | 0 | 98.96% |
| Standard | 77.08→76.04% | 2.42→3.99 | 61.46→60.42% | 15 | 1 | 98.96% |
| R51 | 66.67→65.62% | 2.09→4.31 | 66.67→63.54% | 27 | 6 | 93.75% |

同样的清晰图，预算增加不使 R51 更常发起继续，但它一旦开始继续，后续平均裁图反而更多。按首轮明确请求裁图的轨迹复算：

| 高预算 C 首轮继续 | 轨迹数 | 新增裁图合计 | 每条继续轨平均新增裁图 |
|---|---:|---:|---:|
| SFT | 38 | 112 | 2.95 |
| Standard | 73 | 383 | 5.25 |
| R51 | 63 | 414 | 6.57 |

固定7可答家族的 C：R51 两预算的请求率42.86%、正确率98.21%、完成率100%不变，但新增裁图1.04→1.77，6/56触及高预算；Standard 为1.64→2.38，4/56触及。高预算尾部风险主要出现在难家族；不是所有清晰态都无法停止。

据此将方法问题拆为两个决策：

1. **Initial Continue：**首窗已交付，是否需要继续看？R51 相对 Standard 有改善趋势。
2. **Conditional Stop：**已经开始探索后，何时现有证据够了、应该结束？R51 的高预算搜索尾部与合法完成退化，和自然 B11 的耗尽问题相吻合。

这组同环境测试支持把下一步集中到停止决策，而不是把 R51 的总体退化全归为探索失败。它没有证明强制 STOP 一定能救回答案，也没有证明错误恢复已经改善。仍用原 K1–K6；K6 合法强制作答对照未修复，NA。

证据目录：ideaspark_run/condition-continue-credit/behavior_testbed/r51_four_state_20261203/，REPORT.zh.md、SUMMARY.json、table.csv、paired_delta.json 以及 6 个正式 JSONL / receipt；服务器四卡已释放。下文 §6.10–6.11 新增实际同环境评测入口与独立复算源码。

## 6. 完整核心源码：按正式工作包原样嵌入

以下源码块涵盖 R51 的全部方法专属逻辑、安装补丁、启动配置、预检和最终成绩复算。第三方 EasyR1/vLLM 和原 Caption 工具框架仍为既有运行依赖，不在本文重复整套框架。每个源码块提供 SHA-256；正式运行的 direct_r.py 哈希已重新从服务器核对一致。启动脚本仅存档，不在本次执行。

### 6.1 direct_r.py — 自然态锚点、四态选择、共享注入、组拼接及逐步审计

SHA-256: `dfcf715a90500def8eb45230c5d482ad65a6cd964527170f1d35a4b2a2659870`

```python
"""Online C/B/T/M reset groups, sharing only a same-update first crop."""
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image


def digest(*parts):
    return hashlib.sha256("/".join(map(str, parts)).encode()).digest()


def overlap(a, b):
    return max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))


def blur(parent, full_size, box, target_size):
    w, h = full_size
    rect = tuple(v * p / s for v,p,s in zip(box, (parent.width,parent.height)*2, (w,h)*2))
    return parent.resize(target_size, Image.Resampling.BICUBIC, box=rect)


def shifted(box,size,uid):
    def seed(dx,dy):
        return int(hashlib.sha256(f"cc-section6-ref-v1:{uid}:{dx}:{dy}".encode()).hexdigest()[:8],16) % 2**31
    x,y,X,Y=box
    w,h=X-x,Y-y
    dx,dy,room=max([(1,0,(size[0]-X)/w),(-1,0,x/w),(0,1,(size[1]-Y)/h),(0,-1,y/h)],
                   key=lambda v:(v[2],seed(v[0],v[1])))
    mx,my=round(min(1,room)*w)*dx,round(min(1,room)*h)*dy
    return [x+mx,y+my,X+mx,Y+my]


def natural_record(state,proc,gold):
    from present import AREA_MAX
    from reward_caption import compute_score
    first=None
    if len(state["images"])>1:
        env=state["env"]
        def rate(i):
            x,y,X,Y=env.boxes[i]
            grid=state["grid"][i]
            dims=(env.images[i].size,state["images"][i].size,(16*grid[2],16*grid[1]))
            return min(1., *(min(w/(X-x),h/(Y-y)) for w,h in dims))
        first=dict(box=list(env.boxes[1]),ids=state["segments"][0][0],size=list(env.full.size),
                   can_blur=env.W*env.H>AREA_MAX and rate(0)<rate(1))
    text=""
    if state["terminal"]=="answer":
        tokens=[t for segment,policy in state["segments"] if policy for t in segment]
        text=proc.tokenizer.decode(tokens,skip_special_tokens=True)
    return dict(first=first,y=int(compute_score([dict(response=text,ground_truth=gold)])[0]))


def select_start(uid, metas, anchor, step, counts):
    from caption_env import render_view
    a=metas[anchor]["r_root"]["first"]
    box=a["box"]
    area=(box[2]-box[0])*(box[3]-box[1])
    firsts=[(i,m["r_root"]["first"]) for i,m in enumerate(metas) if i!=anchor and m["r_root"]["first"]]
    partial=[(overlap(f["box"],box),i) for i,f in firsts if 0<overlap(f["box"],box)<area]
    disjoint=[i for i,f in firsts if overlap(f["box"],box)==0]
    options={"C":anchor}
    if partial:
        options["T"]=min(partial,key=lambda x:(-x[0],x[1]))[1]
    moved=shifted(box,a["size"],uid)
    if disjoint or moved!=box:
        options["M"]=min(disjoint,key=lambda i:(metas[i]["r_root"]["y"],i)) if disjoint else None
    if a["can_blur"]:
        options["B"]=anchor
    def choose():
        return min(options,key=lambda k:(counts[k],digest("arm",step,uid,k)))
    arm=choose()
    if arm=="B":
        rec=metas[anchor]["caption_recipe"]
        args=(rec["min_px"],rec["max_px"])
        if render_view(rec["path"],box,*args).tobytes()==render_view(rec["path"],[*box,-1],*args).tobytes():
            del options["B"]
            arm=choose()
    slot=options[arm]
    origin="shift" if slot is None else "natural"
    first=a if slot is None else metas[slot]["r_root"]["first"]
    return dict(arm=arm,origin=origin,box=moved if slot is None else first["box"],
                tokens=None if slot is None else first["ids"],anchor=anchor,slot=slot,anchor_box=box)


def inject(st,spec,proc,min_px,max_px):
    from verl.utils.dataset import process_image
    from easyr1_caption import proto,receipt_chunk,grid_list,validate_images
    env=st["env"]
    box=spec["box"]
    ids=spec["tokens"]
    if ids is None:
        action=dict(source="original_image",bbox_2d=[v/d for v,d in zip(box,(env.W,env.H)*2)])
        text='<think>\nStep 1 | locate\nI inspect a region of [original_image].\n</think>\n<grounding>'+json.dumps(action)+'</grounding><|im_end|>'
        ids=proc.tokenizer.encode(text,add_special_tokens=False)
    parsed=proto.parse_step(proc.tokenizer.decode(ids,skip_special_tokens=True).strip())
    receipt=env.step(parsed)
    assert receipt and list(env.boxes[1])==box and env.remaining==4
    chunk=receipt_chunk(proc,receipt,ids[-1])
    raw=receipt["image"]
    if spec["arm"]=="B":
        raw=blur(st["images"][0],env.full.size,box,raw.size)
        env.images[1]=raw
    view=process_image(raw,min_px,max_px)
    encoded=proc(images=[view],text=[chunk],add_special_tokens=False,return_tensors="pt")
    receipt_ids=encoded["input_ids"][0].tolist()
    grid=grid_list(encoded["image_grid_thw"])
    validate_images(receipt_ids,grid,proc)
    assert len(st["ids"])+len(ids)+len(receipt_ids)<st["cap"]
    st["ids"].extend(ids+receipt_ids)
    st["segments"] += [(ids,False),(receipt_ids,False)]
    st["images"].append(view)
    st["grid"].extend(grid)
    st["r_prefix"]=len(ids)+len(receipt_ids)


def collect(self, natural, buffers):
    from verl.protocol import DataProto
    step=int(self.global_step)
    mm=natural.non_tensor_batch["multi_modal_data"]
    groups=len(natural)//8
    candidates={}
    originals={}
    for gen, labels in buffers:
        for i,meta in enumerate(gen.non_tensor_batch["multi_modal_data"]):
            originals[meta["env"]["qid"]]=(gen,labels,i)
    by_qid={}
    for j in range(groups):
        pack=list(mm[8*j:8*j+8])
        uid=pack[0]["caption_qid"]
        assert uid not in by_qid and all(m["caption_qid"]==uid for m in pack)
        by_qid[uid]=pack
        wins=[i for i,m in enumerate(pack) if m["r_root"]["y"] and not m["caption_excluded"] and m["r_root"]["first"]]
        if wins:candidates[uid]=wins[0]
    expected=(Path(os.environ["SHADOW_PASS_ORDER"])/"pass1_uids.txt").read_text().splitlines()[(step-1)*256:step*256]
    assert set(expected)==set(by_qid)
    # Keep full standard optimizer minibatches on every rank, including pass1's tail.
    mini=self.config.worker.actor.global_batch_size
    quota=(min(groups//4,len(candidates))//mini)*mini
    selected=sorted(candidates,key=lambda uid:digest("direct-reset-v1","selection",uid))[:quota]
    counts=Counter()
    starts=[]
    prompts=[]
    labels=[]
    for uid in sorted(selected,key=lambda uid:digest("arm-order",step,uid)):
        spec=select_start(uid,by_qid[uid],candidates[uid],step,counts)
        counts[spec["arm"]]+=1
        starts.append(dict(uid=uid,**{k:v for k,v in spec.items() if k!="tokens"}))
        gen,lab,i=originals[uid]
        prompt=gen[i:i+1]
        meta=dict(prompt.non_tensor_batch["multi_modal_data"][0])
        meta["r_start"]=spec
        prompt.non_tensor_batch["multi_modal_data"]=prompt.non_tensor_batch["multi_modal_data"].copy()
        prompt.non_tensor_batch["multi_modal_data"][0]=meta
        prompts.append(prompt)
        label=lab[i:i+1]
        label.non_tensor_batch["uid"]=label.non_tensor_batch["uid"].copy()
        label.non_tensor_batch["uid"][0]=f"reset/{step}/{uid}/{spec['arm']}"
        labels.append(label)
    for m in mm:
        m["r_y"]=m.pop("r_root")["y"]
    parts=[natural]
    for j in range(0,quota,64):
        inp=DataProto.concat(prompts[j:j+64])
        output=self.actor_rollout_ref_wg.generate_sequences(inp)
        extra=DataProto.concat(labels[j:j+64]).repeat(repeat_times=8,interleave=True).union(output)
        assert len(extra)==len(inp)*8
        for i,m in enumerate(extra.non_tensor_batch["multi_modal_data"]):
            s=starts[j+i//8]
            assert m["caption_qid"]==s["uid"] and m["r_arm"]==s["arm"] and m["r_prefix"]>0
            assert not extra.batch["response_mask"][i,:m["r_prefix"]].any()
        parts.append(extra)
    d=Path(os.environ["SHADOW_EVIDENCE"])
    with (d/"starts.jsonl").open("a") as f:
        f.write(json.dumps(dict(step=step,natural=groups,eligible=len(candidates),quota=quota,counts=counts,starts=starts))+"\n")
    print(f"[direct-R] step={step} natural={groups} extra={quota} arms={dict(counts)}",flush=True)
    return DataProto.concat(parts) if quota else natural


def audit(data,mm,scores):
    import torch
    uids=data.non_tensor_batch["uid"]
    groups=defaultdict(list)
    for i,(uid,m,y) in enumerate(zip(uids,mm,scores,strict=True)):
        assert y in (0,1)
        if m.get("r_arm","N")=="N":assert y==m["r_y"]
        groups[uid].append(i)
    tally=defaultdict(Counter)
    for indices in groups.values():
        assert len(indices)==8
        arm=mm[indices[0]].get("r_arm","N")
        valid=[i for i in indices if not mm[i]["caption_excluded"]]
        mixed=len({scores[i] for i in valid})==2
        tally[arm]["groups"]+=1
        tally[arm]["mixed"]+=int(mixed)
        tally[arm]["correct"]+=sum(int(scores[i]) for i in indices)
        for i in indices:
            mask=data.batch["response_mask"][i].bool()
            if arm!="N":assert not mask[:mm[i]["r_prefix"]].any()
            vals=data.batch["advantages"][i][mask]
            if not mixed:assert torch.count_nonzero(vals)==0
            elif vals.numel():assert (vals>0).all() if scores[i] else (vals<0).all()
    with (Path(os.environ["SHADOW_EVIDENCE"])/"branch_updates.jsonl").open("a") as f:
        f.write(json.dumps(dict(tally=tally))+"\n")
```

### 6.2 install.py — 正式 runtime 的全部方法专属补丁

SHA-256: `d3c0b720a0c3ab58b3747f17a4cb418ded81461e81a09c100bb828bc65fcd8f8`

```python
"""Install scoped changes in the run's private copy of the validated four-GPU runtime."""
import shutil
import sys
from pathlib import Path
base=Path(sys.argv[1])
shutil.copyfile(Path(__file__).with_name("direct_r.py"),base/"direct_r.py")

def edit(name,before,after):
    p=base/name
    s=p.read_text()
    if s.count(before)!=1:
        raise RuntimeError((p,before,s.count(before)))
    p.write_text(s.replace(before,after))

file="easyr1_caption.py"
edit(file,'    info["prompt_fields"] = prompt_fields','    info["direct_gold"] = example[self.answer_key]\n    info["prompt_fields"] = prompt_fields')
edit(file,'    active = list(range(len(states)))','''    is_reset = "r_start" in source_mm[0]
    assert all(("r_start" in m) == is_reset for m in source_mm)
    if is_reset:
        from direct_r import inject
        for st, m in zip(states, source_mm):
            inject(st, m["r_start"], proc, min_px, max_px)
    active = list(range(len(states)))''')
edit(file,'    for round_index in range(CENV.MAX_CROPS + 1 + int(NATIVE_TOOL)):','    for round_index in range(int(is_reset), CENV.MAX_CROPS + 1 + int(NATIVE_TOOL)):')
edit(file,'        final_mm.append({"images":','''        if is_reset and source_mm[i]["r_start"]["arm"] == "B":
            recipe["overview_first"] = True
        final_mm.append({"images":''')
edit(file,'        if tree_mode:\n            final_mm', '''        if n == 8 and not is_reset:
            from direct_r import natural_record
            final_mm[-1]["r_root"] = natural_record(state, proc, source_mm[i]["env"]["direct_gold"])
        if is_reset:
            final_mm[-1].update(r_arm=source_mm[i]["r_start"]["arm"], r_prefix=state["r_prefix"])
        if tree_mode:
            final_mm''')
edit("caption_env.py","    full = _decoded(path)\n","""    full = _decoded(path)
    if box is not None and len(box)==5:
        assert box[-1]==-1
        from direct_r import blur
        overview=process_image(present(full, is_original=True)[0],min_px,max_px)
        rect=tuple(int(v) for v in box[:4])
        shown_size=present_size(rect[2]-rect[0],rect[3]-rect[1])
        return process_image(blur(overview,full.size,rect,shown_size),min_px,max_px)
""")
edit("caption_contracts.py",'    if _cache_budget() > 0:\n        parts =','''    if r.get("overview_first"):
        r = dict(r, boxes=[[*r["boxes"][0],-1], *r["boxes"][1:]])
    if _cache_budget() > 0 or r.get("overview_first"):
        parts =''')
edit("frozen_vision_cache.py",'        boxes=[None]+list(r["boxes"])','''        boxes=[None]+list(r["boxes"])
        if r.get("overview_first"):
            boxes[1]=[*boxes[1],-1]''')
edit("easyr1_patches.py",'    actor_edits = SEQ_EDITS\n','''    capture = ('            gen_batch_output = self.actor_rollout_ref_wg.generate_sequences(gen_batch)',
               '            self._r_inputs.append((gen_batch, new_batch))\\n            gen_batch_output = self.actor_rollout_ref_wg.generate_sequences(gen_batch)')
    COUNT_EDITS.append(capture)
    actor_edits = SEQ_EDITS\n''')
edit("easyr1_patches.py",'    if os.getenv("CAPTION_ROLLING_CHECKPOINT") == "1":','''    native_make = RayPPOTrainer._make_batch_data
    def with_resets(self, metrics):
        from direct_r import collect
        self._r_inputs = []
        try:
            natural = native_make(self, metrics)
            return collect(self, natural, self._r_inputs) if natural is not None else None
        finally:
            self._r_inputs = []
    RayPPOTrainer._make_batch_data = with_resets
    if os.getenv("CAPTION_ROLLING_CHECKPOINT") == "1":''')
edit("update_ledger.py",'        scores = rewards.tolist()','        scores = rewards.tolist()\n        from direct_r import audit\n        audit(data,mm,scores)')
edit("stage_gate.py",'        assert set(expected)==set(rec[\'qids\']) and rec[\'n_groups\']==len(expected)','''        start_row=json.loads((D/"starts.jsonl").read_text().splitlines()[-1])
        assert start_row["step"]==step and set(expected)==set(rec['qids']) and rec['n_groups']==len(expected)+start_row["quota"]''')
edit("stage_gate.py","else 'stock 8x1 GRPO'","else 'stock GRPO natural 8x1 plus same-policy C/B/T/M groups'")
edit("stage_gate.py","    if result['stop']:trainer._shadow_gate_stop=True","""    if step in (8,16):
        import shutil
        src=Path(trainer.config.trainer.save_checkpoint_path)/f"global_step_{step}"/"actor"
        dst=D/"evaluation_shards"/f"global_step_{step}"/"actor"
        dst.mkdir(parents=True, exist_ok=True)
        for p in src.glob("model_world_size_*_rank_*.pt"):
            if not (dst/p.name).exists(): os.link(p,dst/p.name)
        assert len(list(dst.glob("model_world_size_*_rank_*.pt")))==world
        shutil.copytree(src/"huggingface",dst/"huggingface",dirs_exist_ok=True)
    if result['stop']:trainer._shadow_gate_stop=True""")
```

### 6.3 launch.sh — 正式 R51 启动配置

SHA-256: `25ea314a10224adcf352f7f15c259b6b49988d755e6ea734042e4008d360d144`

```bash
#!/usr/bin/env bash
set -euo pipefail
work=$(cd "$(dirname "$0")" && pwd)
tag=${1:?unique R run tag}
[[ $tag =~ ^cc_directR51_[0-9TZ]+$ ]]
project=/root/autodl-tmp/myproject
group=$project/evidence/formal_v1_grpo
src=$group/cc_stratS1_20261202T145255Z/runtime
export PATH=/root/autodl-tmp/envs/easyr1/bin:$PATH
exec 8>"$project/formal_v1/perf/ivl8b_speed_20261201/gpu.lock"
flock -n 8
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | tr -d '[:space:]')" ]]
export SHADOW_EVIDENCE=$group/$tag
d=$SHADOW_EVIDENCE
[[ ! -e "$project/outputs/grpo_fv1_$tag" ]]
mkdir "$d"
mkdir -p "$d/runtime/formal_v1" "$d/probe"
cp -a "$src/formal_v1/code_grpo" "$d/runtime/formal_v1/"
cp -a "$src/launchers" "$d/runtime/"
for file in "$project/formal_v1/"*; do target="$d/runtime/formal_v1/$(basename "$file")"; [[ -e "$target" ]] || ln -s "$file" "$target"; done
c=$d/runtime/formal_v1/code_grpo
python "$work/install.py" "$c"
export CAPTION_GRPO_CODE="$c" CAPTION_MAX_CROPS=5 PYTHONPATH="$c:$d/runtime/formal_v1:${PYTHONPATH:-}"
export SHADOW_PASS_ORDER=$project/ideaspark_run/condition-continue-credit/preparation_20261130
export GPUS=0,1,2,3 RAY_ADDRESS=local RAY_TMPDIR
RAY_TMPDIR=$(mktemp -d /root/autodl-tmp/r/directR.XXXXXX)
export MODEL=$project/outputs/sft_fv2beh4kch_q3vl4b ALGO=grpo N=8 ROLL_CHUNK=64 STEPS=51
export POOL=/root/autodl-tmp/datasets/rl_pool_v2_c5_20261112
export MAX_CROPS=5 MASK_TRUNCATED=1 CAPTION_MASK_OVERTURN=1 CAPTION_ONE_PASS=1 CAPTION_TWO_PASS=0 CAPTION_NATIVE_TOOL=0 CAPTION_TREE_CREDIT=0
export CAPTION_PAIRED_CONTINUE=0 CAPTION_SHADOW_COMMIT=0 CAPTION_PBRS_QS=0 CAPTION_BBOX_CREDIT=0 CAPTION_GAMMA_PBRS=0 CAPTION_TCR_PBRS=0 CAPTION_SPIN_CREDIT=0
export CAPTION_EXPECT_TEMPERATURE=1.0 CAPTION_SKIP_ZERO_ADV=1 CAPTION_EXCLUDE_GROUP_STATS=1 CAPTION_FAIL_NONFINITE=1
export CAPTION_UPDATE_PROBE_DIR="$d/probe" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_DEVICE_ORDER=PCI_BUS_ID
export SHADOW_GATE_START_EPOCH SHADOW_GATE_STOP_STEP=51
SHADOW_GATE_START_EPOCH=$(date +%s)
echo "$SHADOW_GATE_START_EPOCH" > "$d/start_epoch"
sha256sum "$c"/{direct_r,easyr1_caption,easyr1_patches,stage_gate,update_ledger,caption_contracts,caption_env,frozen_vision_cache}.py "$SHADOW_PASS_ORDER/pass1_uids.txt" > "$d/inputs.sha256"
exec bash "$d/runtime/launchers/grpo_fv1_fast_combined.sh" "$tag" data.rollout_batch_size=256 trainer.n_gpus_per_node=4 trainer.total_epochs=1 worker.actor.optim.lr_warmup_steps=1 worker.rollout.temperature=1.0 worker.actor.clip_ratio_high=0.3 worker.actor.model.freeze_vision_tower=true worker.actor.fsdp.use_orig_params=true trainer.save_limit=1 trainer.save_freq=2
```

### 6.4 check_contract.py — 冻结前缀与降清像素回放验收

SHA-256: `d55fd1f092df4215e3b274eeb2062d44ad363f5fbcb36790d082a60a1a42f571`

```python
"""Replay selected prefixes and B renderer against the frozen §11 pixel receipts."""
import json
import hashlib
import sys
from collections import Counter
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import run as reference
from direct_r import select_start,blur,shifted
from verl.utils.dataset import process_image
from caption_env import render_view, _decoded, present_size
sys.path.insert(0,str(HERE.parent/"section11"))
from selection import archive,select,density

records=archive()
cases={c["uid"]:c for c in json.loads((HERE.parent/"panel.json").read_text())}
priors={p["uid"]:p for p in json.loads((HERE.parent/"PRIOR_VIEW_CHECK.json").read_text())["records"]}
counts=Counter()
for uid,p in priors.items():
    natural=records[uid,"natural"]
    joint=select(natural)
    i=natural["anchor"]
    box=natural["leaves"][i]["views"][1]["box"]
    full=_decoded(cases[uid]["image"])
    assert shifted(box,full.size,uid)==records[uid,"M1"]["initial"]["boxes"][1]
    counts["shift"]+=1
    if p["b_hash"]:
        params=(reference.cap.MIN_PX,reference.cap.MAX_PX)
        parent=render_view(cases[uid]["image"],None,*params)
        reconstructed=process_image(blur(parent,full.size,box,present_size(box[2]-box[0],box[3]-box[1])),*params)
        assert reference.cap.pixel_sha(reconstructed)==p["b_hash"]
        counts["B_match"]+=1
    # Force one available category at a time solely to compare natural sibling selection.
    metas=[dict(r_root=dict(y=l["Y"],first=dict(box=l["views"][1]["box"],ids=l["turns"][0]["token_ids"],
                size=full.size,can_blur=False) if len(l["views"])>1 else None)) for l in natural["leaves"]]
    for arm in ("T","M"):
        spec=select_start(uid,metas,i,1,{k:int(k!=arm) for k in "CBTM"})
        chosen=joint[arm]
        if chosen:
            assert spec["arm"]==arm and spec["slot"]==chosen["rep"]
            counts[arm+"_natural_match"]+=1
        elif arm=="M":
            assert spec["origin"]=="shift"
            counts["fallback_match"]+=1
print(json.dumps(counts))
```

### 6.5 final_B11_recompute.py — 8296 题配对成绩与 STOP 拆分复算

SHA-256: `d2ade80e330453745c6e61f2d0e4fc8835a2c9fc383a33e9cf2be3342938a7aa`

```python
"""Receipt-only paired recomputation of the completed B11 evaluation."""
from pathlib import Path
from collections import Counter, defaultdict
import gzip,json,hashlib
D=Path(__file__).resolve().parent
B=D.parent/'behavior_testbed/second_crop_route_audit_20261130/b11_trajectories.jsonl.gz'
R=D/'final_B11_minimal_rows.jsonl'
def compact(r):
    s=r['strict']
    return dict(uid=r['uid'],benchmark=r['benchmark'],Y=int(s['correct']),end=r['end'],
        scoreable=r['end']=='answer' and s.get('answer') is not None and s.get('rule')!='none',
        crops=int(r['n_crops']),zero_budget=any('grounding_with_zero_budget' in e for t in r['turns'] for e in t.get('check_errors',[])),tokens=r['gen_tokens'])
b={r['trajectory']['uid']:compact(r['trajectory']) for r in map(json.loads,gzip.open(B,'rt')) if r['model']=='SFTGRPO'}
r={v['uid']:v for v in map(json.loads,R.open())}
assert len(b)==len(r)==8296 and b.keys()==r.keys()
def count(xs):
    c=Counter()
    for x in xs:
        c['n']+=1;c['correct']+=x['Y'];c['scoreable']+=x['scoreable']
        c['wrong_scoreable']+=x['scoreable'] and not x['Y'];c['round_limit']+=x['end']=='round_limit'
        c['max11']+=x['crops']>=11;c['zero_budget']+=x['zero_budget'];c['crops']+=x['crops'];c['tokens']+=x['tokens']
        c['end_'+x['end']]+=1
    return dict(c)
def pairs(us):
    a, z=[b[u] for u in us],[r[u] for u in us]
    ac,zc=count(a),count(z)
    p=Counter()
    for x,y in zip(a,z):
        p['gain']+=not x['Y'] and y['Y'];p['loss']+=x['Y'] and not y['Y']
        p['common_scoreable']+=x['scoreable'] and y['scoreable']
        p['common_scoreable_base_correct']+=x['Y'] and x['scoreable'] and y['scoreable']
        p['common_scoreable_reset_correct']+=y['Y'] and x['scoreable'] and y['scoreable']
        p['common_answer_end']+=x['end']==y['end']=='answer'
        p['common_answer_end_base_correct']+=x['Y'] and x['end']==y['end']=='answer'
        p['common_answer_end_reset_correct']+=y['Y'] and x['end']==y['end']=='answer'
        p['loss_new_round_limit']+=x['Y'] and not y['Y'] and y['end']=='round_limit'
        p['gain_base_round_limit']+=not x['Y'] and y['Y'] and x['end']=='round_limit'
    return dict(baseline=ac,reset=zc,delta=zc['correct']-ac['correct'],paired=dict(p))
groups=defaultdict(list)
for u,x in b.items():
    assert x['benchmark']==r[u]['benchmark']
    groups[x['benchmark']].append(u)
summary=dict(total=pairs(sorted(b)),by_benchmark={k:pairs(v) for k,v in sorted(groups.items())},source_sha256={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in [B,R]})
(D/'final_B11_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary['total'],indent=2))
for k,v in summary['by_benchmark'].items():print(k,v['baseline']['n'],v['baseline']['correct'],v['reset']['correct'],v['delta'])
```

### 6.6 实际运行的 GRPO 包装器（服务器源码摘录）

以下是本次远端 update_ledger.py 第 40–70 行：排除无效轨迹后调用原函数，并执行 direct_r.audit；不额外覆写优势。运行文件完整哈希见 §7。

```python
    if not path and not bbox_cfg:
        return
    import verl.trainer.ray_trainer as RT
    if getattr(RT.compute_advantage, "_ledger", False):
        return
    original = RT.compute_advantage

    def compute_advantage(data, *args, **kwargs):
        global _STEP
        mm = data.non_tensor_batch["multi_modal_data"]
        excluded = [m.get("caption_excluded", False) for m in mm]
        if os.getenv("CAPTION_EXCLUDE_GROUP_STATS") == "1" and any(excluded):
            from collections import Counter
            import torch

            uids = data.non_tensor_batch["uid"]
            counts = Counter(uid for uid, skip in zip(uids, excluded) if not skip)
            keep = [i for i, (uid, skip) in enumerate(zip(uids, excluded)) if not skip and counts[uid] > 1]
            mask = data.batch["response_mask"]
            for key in ("advantages", "returns"):
                data.batch[key] = torch.zeros_like(mask, dtype=torch.float32)
            if keep:
                selected = original(data[keep], *args, **kwargs)
                for key in ("advantages", "returns"):
                    data.batch[key][keep] = selected.batch[key]
        else:
            data = original(data, *args, **kwargs)
        rewards = data.batch["token_level_rewards"].sum(-1)
        scores = rewards.tolist()
        from direct_r import audit
        audit(data,mm,scores)
```

### 6.7 stock GRPO 核心（设计仓库原已归档版本）

来源：设计仓库 code/data/easyr1_runtime/core_algos.py（原 Apache-2.0 文件；HuggingFace Team / Bytedance）。该摘录说明实际包装器调用的标准计算逻辑；已重新核对服务器 /root/EasyR1/verl/trainer/core_algos.py 第 195–217 行，组内含自身均值、样本标准差及 response mask 计算与下列核心逻辑一致。

```python
@register_adv_estimator(AdvantageEstimator.GRPO)
def compute_grpo_outcome_advantage(
    token_level_rewards: torch.Tensor, response_mask: torch.Tensor, index: torch.Tensor, eps: float = 1e-6, **kwargs
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute advantage for GRPO, operating only on Outcome reward (with only one scalar reward for each response).

    Args:
        token_level_rewards: `(torch.Tensor)`
            shape: (bs, response_length)
        response_mask: `(torch.Tensor)`
            shape: (bs, response_length)
        index: `(torch.Tensor)`
            shape: (bs,)
        eps: `(float)`
            epsilon value to avoid division by zero

    Returns:
        advantages: `(torch.Tensor)`
            shape: (bs, response_length)
        returns: `(torch.Tensor)`
            shape: (bs, response_length)

    """
    scores = token_level_rewards.sum(dim=-1)
    id2score = defaultdict(list)
    id2mean, id2std = {}, {}

    bsz = scores.shape[0]
    for i in range(bsz):
        id2score[index[i]].append(scores[i])

    for idx in id2score:
        assert len(id2score[idx]) > 1, "GRPO needs rollout.n > 1."
        id2mean[idx] = torch.mean(torch.tensor(id2score[idx]))
        id2std[idx] = torch.std(torch.tensor(id2score[idx]))

    for i in range(bsz):
        scores[i] = (scores[i] - id2mean[index[i]]) / (id2std[index[i]] + eps)

    returns = scores.unsqueeze(-1) * response_mask
    return returns, returns
```

### 6.8 build_panel.py — 冻结四态 Audit 数据构造

SHA-256: `320d2a6cdfc2e2412f44a11b5985053cf7a57228094d1698c9480a844a44dc97`

```python
"""Objective geometry only; no model result selection."""
import json,hashlib
from pathlib import Path
from PIL import Image
D=Path(__file__).resolve().parent
SRC=D.parent/'v6_symmetric_final_20261130/atomic_pool.json'
ROOT=D.parents[3]
TRAIN=ROOT/'ideaspark_run/verified-visual-reward-shaping/point_box_annotation_20261124/batch/local_source_resolution.jsonl'
train={r['source_sha256'] for r in map(json.loads,TRAIN.open())}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def area(b):return (b[2]-b[0])*(b[3]-b[1])
def inter(a,b):return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
out=[];seen=set();count=0
for c in sorted(json.load(open(SRC)),key=lambda c:hashlib.sha256(('three-state-passk-v1/'+c['uid']).encode()).hexdigest()):
    if len(c['focus'])!=1 or 'wrong' not in c['views'] or 'partial' not in c['views']:continue
    F=c['focus'][0];M=c['views']['wrong'][1]['box'];T=c['views']['partial'][1]['box']
    pre=c['views']['high'][0]
    assert all(c['views'][a][0]['sha256']==pre['sha256'] for a in ['low','wrong','partial'])
    w,h=pre['box'][2:];x,y,X,Y=F
    # Double each focus dimension where possible, clipped to image. C/B share exact first window.
    B=[max(0,x-(X-x)//2),max(0,y-(Y-y)//2),min(w,X+(X-x+1)//2),min(h,Y+(Y-y+1)//2)]
    if area(B)<=area(F) or inter(M,F)!=0 or not 0<inter(T,F)<area(F):continue
    # protocol minimum crop width/height 56, no silent geometry adjustment.
    if any(b[2]-b[0]<56 or b[3]-b[1]<56 for b in [B,M,T,F]):continue
    if c['sha256'] in train or c['sha256'] in seen:continue
    assert sha(c['source_image'])==c['sha256'];assert sha(pre['file'])==pre['sha256']
    count+=1
    if len(out)>=12:continue
    assets=D/'assets';assets.mkdir(exist_ok=True)
    with Image.open(c['source_image']) as im:
        im=im.convert('RGB')
        def render(tag,box,cap):
            p=assets/f"{c['uid'].replace(':','_')}_{tag}.png"
            v=im.crop(box);v.thumbnail((cap,cap),Image.Resampling.LANCZOS);v.save(p)
            return dict(file=str(p),box=box,size=list(v.size),sha256=sha(p))
        C=render('C',B,2048);b=render('B',B,96)
    for a in ('wrong','partial'):assert sha(c['views'][a][1]['file'])==c['views'][a][1]['sha256']
    out.append(dict(uid=c['uid'],image=c['source_image'],family=c['sha256'],question=c['question'],gold=c['gold'],focus=F,
        states={'C':[pre,C],'B':[pre,b],'M':c['views']['wrong'],'T':c['views']['partial']},overview=pre,source=c['source']))
    seen.add(c['sha256'])
assert len(out)==12 and len(seen)==12
(D/'panel.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')
(D/'contract.json').write_text(json.dumps(dict(n=12,objective_eligible_pool=count,selection='fixed sha256 uid, no model-based screening',source_panel_sha=sha(SRC),panel_sha=sha(D/'panel.json'),train_source_sha=sha(TRAIN),n_draws=8,temperature=.7,top_p=1.,budget=5,states=['C','B','M','T'],control=['C_direct','B_direct','overview_direct'],note='C/B 2x focus extent clipped; high cap 2048 / low cap 96; M/T existing true wrong/partial. No alteration to frozen original panel.'),indent=2)+'\n')
print((D/'contract.json').read_text())
```

### 6.9 summarize_extra.py — 九模型 Audit 合并与指标复算

SHA-256: `55e424fbd25e7b609056b5c2b2a5385fe5ec1c306b74e0a6e51004a93149bdbe`

```python
"""CPU-only fixed-panel replay; no geometry-based metric."""
import csv, hashlib, json, statistics, sys, importlib.util
from pathlib import Path
D=Path(__file__).resolve().parent
M=D.parent/'metric_revision_20261203'
ROOT=D.parents[1]/'two_experiments/physical_pair/independent_readout_20261201'
sys.path[:0]=[str(M),str(ROOT/'formal_v1/code_grpo')]
from score_core import arm_stats, STATES
from reward_caption import compute_score
TAGS=('Qwen3-VL-4B-Instruct','Shadow51','Paired8','Natwin18','StratifiedS1_8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
panel=json.loads((D/'panel.json').read_text())
assert sha(D/'panel.json')==sha(D.parent/'three_state_passk_pilot_20261203/panel.json')
gold={x['uid']:dict(group='G4',ground_truth=x['gold'],question=x['question']) for x in panel}
fixed7=tuple(json.loads((M/'core_metrics.json').read_text())['common_families'])
# Fixed7 must be the original four-model joint C_ref qualification, not a new intersection.
assert len(fixed7)==7
out=[]; receipts={}
for tag in TAGS:
    p=D/f'{tag}.jsonl'; receipt=D/f'{tag}_receipt.json'
    if not receipt.exists():continue
    rows=[json.loads(s) for s in p.open()]
    expected={(u,a,r) for u in gold for a in STATES for r in range(8)} | {(u,'C_ref',-1) for u in gold}
    assert len(rows)==len(expected)==396
    assert {(r['uid'],r['arm'],r['rep']) for r in rows}==expected
    g={}; req=[]
    for r in rows:
        assert r['Y'] in (0,1)
        assert not r['Y'] or r['terminal']=='answer'
        if r['arm']=='C_ref':
            response=r['text'] if r['terminal']=='answer' else ''
        else:
            assert len(r['views']) in range(2,7)
            assert r['generated_tokens']==sum(len(t['token_ids']) for t in r['turns'])
            response='\n'.join(t['text'] for t in r['turns']) if r['terminal']=='answer' else ''
        req.append(dict(response=response,ground_truth=gold[r['uid']]))
        g.setdefault(r['uid'],{}).setdefault(r['arm'],[]).append(r)
    assert list(map(int,compute_score(req)))==[r['Y'] for r in rows]
    qual=sorted(u for u in gold if g[u]['C_ref'][0]['Y']==1)
    receipts[tag]=dict(raw_sha256=sha(p),receipt_sha256=sha(receipt),rows=len(rows),correct=sum(r['Y'] for r in rows),C_ref_qualified=len(qual),fixed7_C_ref_qualified=len(set(fixed7)&set(qual)),wall_s=json.loads(receipt.read_text())['seconds'],score_replay=True,terminal_counts={k:sum(r['terminal']==k for r in rows) for k in sorted({r['terminal'] for r in rows})})
    for scope,uids in [('all12',sorted(g)),('common7',fixed7),('own_C_ref',qual)]:
        if not uids:continue
        for a in STATES:
            x=arm_stats(g,uids,a)
            out.append(dict(scope=scope,model=tag,protocol='native_Caption_v5.1',state=a,n=x['n'],pass1=x['acc_pass1'],pass8=x['pass8'],request=x['first_turn_request'],completion=x['completion'],new_crops=x['mean_new_crops'],correct_new_crops=x['mean_new_crops_correct'],zero_budget=x['zero_budget_request'],mean_tokens=x['mean_tokens']))
api_dir=D.parent/'three_state_api_20261203'
spec=importlib.util.spec_from_file_location('api_core_metrics',api_dir/'metrics.py')
api_metrics=importlib.util.module_from_spec(spec);spec.loader.exec_module(api_metrics)
def cost_nullable(r):
    ts=[x.get('usage') or {} for x in r['turns']]
    out=[x.get('output_tokens',x.get('completion_tokens')) for x in ts]
    reason=[(x.get('completion_tokens_details') or {}).get('reasoning_tokens') for x in ts]
    return sum(out) if all(x is not None for x in out) else None,sum(reason) if all(x is not None for x in reason) else None
api_metrics.cost=cost_nullable
def api_add(tag,rows,same_model,receipt=None):
    canonical={}
    for r in rows:
        if api_metrics.infrastructure(r):continue
        k=(r['uid'],r['arm'],r['rep'])
        assert k not in canonical
        canonical[k]=r
    expected={(u,a,r) for u in gold for a in STATES for r in range(8)}|{(u,'C_ref',-1) for u in gold}
    assert set(canonical)==expected
    g={}
    for r in canonical.values():
        if r['terminal']=='answer':
            response='<answer>'+str(r['turns'][-1]['parsed']['answer'])+'</answer>'
        else:response=''
        assert int(compute_score([dict(response=response,ground_truth=gold[r['uid']])])[0])==r['Y']
        g.setdefault(r['uid'],{}).setdefault(r['arm'],{})[r['rep']]=r
    qual=sorted(u for u in gold if g[u]['C_ref'][-1]['Y']==1)
    for scope,uids in [('all12',sorted(g)),('common7',fixed7),('own_C_ref',qual)]:
        if not uids:continue
        for a in STATES:
            x=api_metrics.stats(g,uids,a)
            out.append(dict(scope=scope,model=tag,protocol='minimal_JSON_API',state=a,n=x['n'],pass1=x['pass1'],pass8=x['pass8'],request=x['first_request'],completion=x['completion'],new_crops=x['mean_crops'],correct_new_crops=x['mean_crops_correct'],zero_budget=x['zero_budget_request'],mean_tokens=x['mean_provider_output_tokens']))
    if receipt:
        q=D/f'{tag}.jsonl'
        receipts[tag]=dict(raw_sha256=sha(q),receipt_sha256=sha(receipt),rows=len(canonical),correct=sum(r['Y'] for r in canonical.values()),C_ref_qualified=len(qual),fixed7_C_ref_qualified=len(set(fixed7)&set(qual)),wall_s=json.loads(receipt.read_text())['seconds'],score_replay=True,terminal_counts={k:sum(r['terminal']==k for r in canonical.values()) for k in sorted({r['terminal'] for r in canonical.values()})})
p=D/'Qwen3-VL-4B-Instruct_JSON_receipt.json'
if p.exists():api_add('Qwen3-VL-4B-Instruct_JSON',[json.loads(s) for s in (D/'Qwen3-VL-4B-Instruct_JSON.jsonl').open()],True,p)
# Recompute original API rows, including token costs for both scopes.
original_api={}
for f in ('results.jsonl','ds_resume.jsonl','glm_resume.jsonl'):
    for r in map(json.loads,(api_dir/f).open()):
        if api_metrics.infrastructure(r):continue
        k=(api_metrics.md(r),r['uid'],r['arm'],r['rep'])
        assert k not in original_api
        original_api[k]=r
for tag in api_metrics.MODELS:
    api_add(tag,[r for k,r in original_api.items() if k[0]==tag],True)
old=[r for r in csv.DictReader((M/'four_model_core_comparison.csv').open()) if r['model'] not in api_metrics.MODELS]
local=json.loads((M/'core_metrics.json').read_text())
for r in old:
    r['mean_tokens']=local[r['scope']][r['model']][r['state']]['mean_tokens']
# Common7 means fixed original reference subset for added models; not all necessarily qualified.
table=old+out
fields=list(table[0]);assert 'mean_tokens' in fields
for row in table:
    if row['scope']=='common7':row['scope']='fixed7'
with (D/'combined_core.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(table)
(D/'VERIFICATION.json').write_text(json.dumps(dict(panel_sha256=sha(D/'panel.json'),panel_identical=True,models=receipts),indent=2)+'\n')
for m,r in receipts.items():
    print(m,r)
    for scope in ('all12','fixed7'):
        rr=[x for x in out if x['model']==m and x['scope']==scope]
        print(scope,[(x['state'],round(100*x['pass1'],2),round(100*x['pass8'],2),round(100*x['completion'],2)) for x in rr])
```

### 6.10 run.py — R51 三模型同环境 CBMT 与高预算 C 探针实际评测入口

SHA-256: `1f669c06ee9185d7588cedbfe846addf5fb2ca761d077f2c6d4697914f99f486`

```python
"""Portable frozen C/B/M/T audit, B5 or B11. No training."""
import os,sys,json,hashlib,time,argparse,copy
from pathlib import Path
from types import SimpleNamespace as NS
from PIL import Image
D=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--model',required=True);p.add_argument('--budget',type=int,choices=(5,11),required=True);p.add_argument('--preflight',action='store_true');p.add_argument('--out',type=Path,default=D/'results');p.add_argument('--window',type=int,default=32);p.add_argument('--arms',default='CBMT');a=p.parse_args();assert a.arms and set(a.arms)<=set('CBMT') and len(set(a.arms))==len(a.arms)
BUDGET=a.budget
os.environ['CAPTION_MAX_CROPS']=str(BUDGET);os.environ['CAPTION_NATIVE_TOOL']='0'
RT=D/'runtime';sys.path[:0]=[str(RT),str(RT/'formal_v1/perf/condition_continue_prepare'),str(RT/'evidence/CREDIT-FIRST-PHASE4-FRESH-BLIND-20261123'),str(RT/'formal_v1/code_grpo'),str(RT/'formal_v1')]
os.environ['CAPTION_GRPO_CODE']=str(RT/'formal_v1/code_grpo')
# This standalone evaluation never invokes EasyR1 training. The cloud verl package
# calls easyr1_caption.install at import; isolate that training-only hook in this
# process, keeping the identical crop renderer, process_image and score code.
import easyr1_caption as _audit_adapter
_audit_adapter.install=lambda: None
import section6_reference as ref
import capture_dev_prefix as cap
import rollout
from rollout import Draw,CENV,proto,encode_initial,record_completion,validate_images,exclude_trajectory
from easyr1_caption import receipt_chunk
from caption_contracts import grid_list
from reward_caption import compute_score
from verl.utils.dataset import process_image
from vllm import LLM,SamplingParams
assert CENV.MAX_CROPS==BUDGET
rollout.CROPS=BUDGET
if BUDGET==11:
    proto.MAX_CROPS=11
    assert 'At most eight crops' in proto.SYSTEM
    proto.SYSTEM=proto.SYSTEM.replace('At most eight crops','At most eleven crops')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def checked(file,h):
    path=D/file;assert sha(path)==h,(file,h);return path
def prefix(st):
    return ref.objsha(dict(ids=st.ids,grid=st.grid,images=[cap.pixel_sha(x) for x in st.images]))
def restore(c,vs,proc):
    env=CENV.CropEnv(str(checked(c['image'],c['family'])))
    ov,first=vs
    with Image.open(checked(ov['file'],ov['sha256'])) as im:env.images[0]=im.convert('RGB')
    w,h=env.full.size
    assert ov['box']==[0,0,w,h] and len(vs)==2
    head,tail=proto.first_user_text(c['question'],src_wh=(w,h),shown_wh=env.images[0].size,budget=BUDGET)
    ids,images,grid=encode_initial(proc,env,head,tail,cap.MIN_PX,cap.MAX_PX)
    lim=min(len(ids)+ref.RESPONSE,ref.CONTEXT);b=first['box'];coords=[v/d for v,d in zip(b,(w,h,w,h))]
    text='<think>\nStep 1 | locate\nI inspect a region of [original_image].\n</think>\n<grounding>'+json.dumps(dict(bbox_2d=coords,source='original_image'))+'</grounding>'
    parsed=proto.parse_step(text);assert not proto.check_step(parsed,expected_step=1,crops_used=0,available=env.available,budget=BUDGET)
    rec=env.step(parsed);assert rec and list(env.boxes[-1])==b
    with Image.open(checked(first['file'],first['sha256'])) as im:env.images[-1]=im.convert('RGB')
    assert list(env.images[-1].size)==first['size']
    rec['head'],rec['tail']=proto.receipt_text(prev=1,k=1,source='original_image',fov=coords,src_wh=(b[2]-b[0],b[3]-b[1]),shown_wh=env.images[-1].size,available=env.available,crops_used=1,budget=BUDGET)
    assistant=proc.tokenizer.encode(text+'<|im_end|>',add_special_tokens=False)
    im=process_image(env.images[-1],cap.MIN_PX,cap.MAX_PX)
    enc=proc(images=[im],text=[receipt_chunk(proc,rec,assistant[-1])],add_special_tokens=False,return_tensors='pt')
    ids=ids+assistant+enc['input_ids'][0].tolist();grid=grid+grid_list(enc['image_grid_thw'])
    validate_images(ids,grid,proc);assert len(ids)<lim and env.remaining==BUDGET-1
    return Draw(c['uid'],0,env,ids,images+[im],grid,lim,turns=[dict(round=1,text=text)],sampled=assistant)
def natural_draw(engine,proc,jobs):
    active=[j for j in jobs if j['st'].terminal is None and len(j['st'].ids)<j['st'].cap]
    for j in jobs:
        if j['st'].terminal is None and len(j['st'].ids)>=j['st'].cap:j['st'].terminal='context_limit'
    if not active:return
    req=[];weights=[];meta=[]
    for j in active:
        st=j['st'];num=len(st.turns)+1;mx=min(ref.TURN,st.cap-len(st.ids));seed=ref.seed('three-state-passk',j['uid'],j['rep'],num)
        req.append(dict(prompt_token_ids=ref.raw_image_prompt(st.ids,st.grid,proc),multi_modal_data={'image':st.images}))
        weights.append(SamplingParams(n=1,seed=seed,temperature=.7,top_p=1.,top_k=-1,max_tokens=mx,detokenize=False,logit_bias={int(proc.image_token_id):-100}));meta.append((num,seed,len(st.ids)))
    start=time.monotonic();outs=engine.generate(req,weights,use_tqdm=False);elapsed=time.monotonic()-start
    for j,out,(num,seed,n) in zip(active,outs,meta,strict=True):
        st=j['st'];assert list(out.prompt_token_ids)==st.ids
        o=out.outputs[0];cost=dict(seed=seed,prompt_tokens=n,sampled_tokens=len(o.token_ids),visual_tokens=st.ids.count(int(proc.image_token_id)),batch_sec=elapsed/len(active))
        record_completion(st,NS(prompt_token_ids=list(st.ids),outputs=[NS(token_ids=list(o.token_ids),finish_reason=o.finish_reason)]),proc,num,cost)
def finish(engine,proc,jobs):
    for _ in range(BUDGET):
        active=[j for j in jobs if j['st'].terminal is None]
        if not active:break
        for i in range(0,len(active),a.window):natural_draw(engine,proc,active[i:i+a.window])
    for j in jobs:
        if j['st'].terminal is None:j['st'].terminal='no_answer'
def leaf(j,c,proc):
    st=j['st'];Y,_=ref.terminal_score(st,dict(ground=dict(group='G4',ground_truth=c['gold'],question=c['question'])),proc)
    vs=[]
    for b,raw,im,grid in zip(st.env.boxes,st.env.images,st.images,st.grid):
        vs.append(dict(box=list(b),raw=list(raw.size),shown=list(im.size),grid=grid))
    return dict(uid=c['uid'],arm=j['arm'],rep=j['rep'],Y=Y,terminal=st.terminal,valid=not exclude_trajectory(st.terminal,st.last_grounding,True,True),views=vs,turns=st.turns[1:],receipts=st.receipts,generated_tokens=sum(len(t['token_ids']) for t in st.turns[1:]),prefix=j['prefix'],executed_new_crops=st.env.crops-1,delivered_new_crops=len(st.images)-2,budget=BUDGET)
def direct_ids(st,proc):
    end='<|im_end|>\n<|im_start|>assistant\n';suffix=f'Remaining crop calls: {st.env.remaining}.'+end;repl='Remaining crop calls: 0.'+proto.FINAL_SUFFIX+end
    tok=proc.tokenizer;ids=list(st.ids);n=next(n for n in range(1,100) if tok.decode(ids[-n:],skip_special_tokens=False,clean_up_tokenization_spaces=False).endswith(suffix));tail=tok.decode(ids[-n:],skip_special_tokens=False,clean_up_tokenization_spaces=False)
    assert tok.encode(tail,add_special_tokens=False)==ids[-n:]
    new=ids[:-n]+tok.encode(tail[:-len(suffix)]+repl,add_special_tokens=False);validate_images(new,st.grid,proc);return new
def direct(engine,proc,c,b):
    ids=direct_ids(b,proc);seed=ref.seed('three-state-direct',c['uid'],-1,2)
    req=dict(prompt_token_ids=ref.raw_image_prompt(ids,b.grid,proc),multi_modal_data={'image':b.images})
    sp=SamplingParams(n=1,seed=seed,temperature=0.,top_p=1.,top_k=-1,max_tokens=min(ref.TURN,b.cap-len(ids)),detokenize=False,logit_bias={int(proc.image_token_id):-100})
    out=engine.generate([req],[sp],use_tqdm=False)[0];assert list(out.prompt_token_ids)==ids
    o=out.outputs[0];text=proc.tokenizer.decode(o.token_ids,skip_special_tokens=True).strip()
    try:parsed=proto.parse_step(text);err=proto.check_step(parsed,expected_step=2,crops_used=1,available=b.env.available,budget=1)
    except (TypeError,ValueError,KeyError):parsed={};err=['parse']
    valid=not err and parsed.get('kind')=='answer' and o.finish_reason!='length'
    Y=int(compute_score([dict(response=text if valid else '',ground_truth=dict(group='G4',ground_truth=c['gold'],question=c['question']))])[0])
    return dict(uid=c['uid'],arm='C_ref',rep=-1,Y=Y,terminal='answer' if valid else 'invalid',valid=valid,text=text,parsed=parsed,errors=err,finish=o.finish_reason,generated_tokens=len(o.token_ids),seed=seed,prefix=ref.objsha(dict(ids=ids,grid=b.grid,images=[cap.pixel_sha(x) for x in b.images])),budget=BUDGET)
def main():
    cs=json.loads((D/'panel.json').read_text());out=a.out;out.mkdir(parents=True,exist_ok=True)
    proc=ref.AutoProcessor.from_pretrained(a.model,local_files_only=True,trust_remote_code=True)
    stem=f'{a.tag}_B{BUDGET}'
    if a.preflight:
        vals=[]
        for c in cs:
            for s,vs in c['states'].items():
                b=restore(c,vs,proc);vals.append(dict(uid=c['uid'],arm=s,prefix=prefix(b),grid=b.grid,images=[cap.pixel_sha(x) for x in b.images],remaining=b.env.remaining,context_cap=b.cap))
        (out/f'{stem}_preflight.json').write_text(json.dumps(vals,indent=2)+'\n');print('PREFLIGHT',len(vals),flush=True);return
    # Prevent duplicate dispatch when the fourth card runs the probe early.
    import fcntl
    lock=(out/(stem+'.lock')).open('w');fcntl.flock(lock,fcntl.LOCK_EX)
    expected={(c['uid'],s,k) for c in cs for s in a.arms for k in range(8)}|{(c['uid'],'C_ref',-1) for c in cs}
    f=out/f'{stem}.jsonl';done=set()
    if f.exists():
        for r in map(json.loads,f.open()):done.add((r['uid'],r['arm'],r['rep']))
        assert done<=expected
    pending=[c for c in cs if any(k[0]==c['uid'] and k not in done for k in expected)]
    if not pending:print('already complete');return
    assert len(os.environ.get('CUDA_VISIBLE_DEVICES','').split(','))==1 and os.environ['CUDA_VISIBLE_DEVICES']!=''
    eng=LLM(model=a.model,trust_remote_code=True,dtype='bfloat16',max_model_len=ref.CONTEXT,tensor_parallel_size=1,seed=1,gpu_memory_utilization=.80,max_num_batched_tokens=32768,max_num_seqs=a.window,limit_mm_per_prompt={'image':max(10,BUDGET+1)},mm_processor_cache_gb=4,enable_prefix_caching=True,disable_log_stats=True,disable_custom_all_reduce=True)
    start=time.monotonic()
    with f.open('a',buffering=1) as fp:
        for i in range(0,len(pending),3):
            batch=pending[i:i+3];jobs=[];drows=[]
            for c in batch:
                bases={s:restore(c,vs,proc) for s,vs in c['states'].items() if s in a.arms or s=='C'}
                if (c['uid'],'C_ref',-1) not in done:drows.append(direct(eng,proc,c,bases['C']))
                jobs.extend(dict(uid=c['uid'],arm=s,rep=k,st=ref.clone(b),prefix=prefix(b)) for s,b in bases.items() if s in a.arms for k in range(8) if (c['uid'],s,k) not in done)
            finish(eng,proc,jobs);by={c['uid']:c for c in batch}
            for row in drows:fp.write(json.dumps(row,ensure_ascii=False)+'\n')
            for j in jobs:fp.write(json.dumps(leaf(j,by[j['uid']],proc),ensure_ascii=False)+'\n')
            print('PROGRESS',stem,min(i+3,len(pending)),'/',len(pending),'sec',round(time.monotonic()-start),flush=True)
    rows=list(map(json.loads,f.open()));assert len(rows)==len(expected)==len(cs)*(8*len(a.arms)+1) and {(r['uid'],r['arm'],r['rep']) for r in rows}==expected
    import vllm,torch,transformers
    (out/f'{stem}_receipt.json').write_text(json.dumps(dict(tag=a.tag,model=a.model,budget=BUDGET,families=len(cs),rows=len(rows),seconds=time.monotonic()-start,panel_sha=sha(D/'panel.json'),gpu=torch.cuda.get_device_name(0),physical_gpu=os.environ['CUDA_VISIBLE_DEVICES'],vllm=vllm.__version__,transformers=transformers.__version__,window=a.window,arms=a.arms),indent=2)+'\n')
if __name__=='__main__':main()
```

### 6.11 summarize.py — 同环境三模型 1,512 槽独立终答复算与行为汇总

SHA-256: `07b45d473cfb189d499b73d86a01d68227d72fe35c6b7540bb8838418acd8e6e`

```python
"""Independent CPU replay and frozen-family B5/B11 summaries."""
import csv,json,sys,collections as C,statistics as S,hashlib,random
from pathlib import Path
D=Path(__file__).resolve().parent;F=D/'results';sys.path.insert(0,str(D/'runtime/formal_v1/code_grpo'))
from reward_caption import compute_score
panel=json.loads((D/'panel.json').read_text());gold={x['uid']:dict(group='G4',ground_truth=x['gold'],question=x['question']) for x in panel};uids=sorted(gold)
fixed=json.loads((D.parent/'metric_revision_20261203/core_metrics.json').read_text())['common_families'];assert len(fixed)==7
pre={b:{(x['uid'],x['arm']):x['prefix'] for x in json.load(open(F/f'Standard_B{b}_preflight.json'))} for b in (5,11)}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def key(r):return r['uid'],r['arm'],r['rep']
def request(r):
    return bool(r.get('turns')) and r['turns'][0].get('parsed',{}).get('kind')=='grounding'
def zero(r):return any('grounding_with_zero_budget' in t.get('errors',[]) for t in r.get('turns',[]))
def stat(g,us,arm,b):
    rr=[g[u,arm,k] for u in us for k in range(8)];correct=[r for r in rr if r['Y']];n=len(rr)
    return dict(families=len(us),draws=n,correct=len(correct),pass1=len(correct)/n,pass8=S.mean(any(g[u,arm,k]['Y'] for k in range(8)) for u in us),mixed=sum(0<sum(g[u,arm,k]['Y'] for k in range(8))<8 for u in us),request=S.mean(request(r) for r in rr),completion=S.mean(r['terminal']=='answer' for r in rr),new_crops=S.mean(r['delivered_new_crops'] for r in rr),executed_new_crops=S.mean(r['executed_new_crops'] for r in rr),correct_new_crops=S.mean(r['delivered_new_crops'] for r in correct) if correct else None,generated_tokens=S.mean(r['generated_tokens'] for r in rr),max_budget=sum(r['executed_new_crops']==b-1 for r in rr),zero_budget_request=sum(zero(r) for r in rr),terminal_counts=dict(C.Counter(r['terminal'] for r in rr)))
expected={(u,a,k) for u in uids for a in 'CBMT' for k in range(8)}|{(u,'C_ref',-1) for u in uids}
out={};flat=[];verified={};raw={}
for f in sorted(F.glob('*.jsonl')):
    tag,bb=f.stem.rsplit('_B',1);b=int(bb);take=F/(f.stem+'_receipt.json')
    if not take.exists():continue
    rows=list(map(json.loads,f.open()));g={key(x):x for x in rows};arms=sorted(set(r['arm'] for r in rows)-{'C_ref'})
    ex={(u,a,k) for u in uids for a in arms for k in range(8)}|{(u,'C_ref',-1) for u in uids}
    assert len(rows)==len(g)==len(ex) and set(g)==ex
    for r in rows:
        assert r['budget']==b and r['Y'] in (0,1) and (not r['Y'] or r['terminal']=='answer')
        if r['arm']=='C_ref':txt=r['text'] if r['terminal']=='answer' else ''
        else:
            assert r['prefix']==pre[b][r['uid'],r['arm']],(tag,b,r['uid'],r['arm'])
            assert r['generated_tokens']==sum(len(t['token_ids']) for t in r['turns'])
            assert r['delivered_new_crops']==len(r['views'])-2 and 0<=r['delivered_new_crops']<=r['executed_new_crops']<=b-1
            txt='\n'.join(t['text'] for t in r['turns']) if r['terminal']=='answer' else ''
        assert int(compute_score([dict(response=txt,ground_truth=gold[r['uid']])])[0])==r['Y']
    qual=[u for u in uids if g[u,'C_ref',-1]['Y']]
    raw[tag,b]=g
    verified[f.stem]=dict(rows=len(rows),raw_sha256=sha(f),receipt_sha256=sha(take),all_prefixes_match=True,score_replay=True,qualified_C_ref=len(qual),fixed7_qualified=len(set(qual)&set(fixed)))
    pack={}
    for scope,us in [('all12',uids),('fixed7',fixed)]:
        x={a:stat(g,us,a,b) for a in arms}
        req=x['C']['request'];non=S.mean(x[a]['request'] for a in 'BMT') if set('BMT')<=set(arms) else None
        pack[scope]=dict(states=x,C_request=req,nonC_request=non,J=non-req if non is not None else None,mean_crops=S.mean(v['new_crops'] for v in x.values()))
        for a,z in x.items():flat.append(dict(model=tag,budget=b,scope=scope,arm=a,**{k:v for k,v in z.items() if k!='terminal_counts'}))
    out[f.stem]=pack
# Historical local B5 archive remains independent reference.
old=[json.loads(s) for s in (D.parent/'three_state_passk_pilot_20261203/GRPO.jsonl').open()]
g={key(x):x for x in old if x['arm'] in ('C','B','M','T','C_ref')}
for r in g.values():
    if r['arm']!='C_ref':
        r['delivered_new_crops']=r['executed_new_crops']=len(r['views'])-2
raw['Standard_archive',5]=g
pack={}
for scope,us in [('all12',uids),('fixed7',fixed)]:
    x={a:stat(g,us,a,5) for a in 'CBMT'};req=x['C']['request'];non=S.mean(x[a]['request'] for a in 'BMT')
    pack[scope]=dict(states=x,C_request=req,nonC_request=non,J=non-req,mean_crops=S.mean(x[a]['new_crops'] for a in 'CBMT'))
out['Standard_archive_B5']=pack
(D/'SUMMARY.json').write_text(json.dumps(dict(results=out,verification=verified),indent=2)+'\n')
if flat:
    with (D/'table.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
for tag,r in sorted(out.items()):
    z=r['all12'];s=z['states'];print(tag,'Creq',round(100*z['C_request'],2),'J',round(100*z['J'],2) if z['J'] is not None else 'NA','mean crops',round(z['mean_crops'],2),'Ccloses',round(100*s['C']['completion'],2),'Cmax',s['C']['max_budget'],'Czero',s['C']['zero_budget_request'])
    print('  states',[a+': '+str(round(100*s[a]['pass1'],2))+'/'+str(round(100*s[a]['pass8'],2))+' complete '+str(round(100*s[a]['completion'],2)) for a in 'CBMT' if a in s])
```

## 7. 运行来源与校验清单

正式启动记录 inputs.sha256（原样）：

```text
dfcf715a90500def8eb45230c5d482ad65a6cd964527170f1d35a4b2a2659870  /root/autodl-tmp/myproject/evidence/formal_v1_grpo/cc_directR51_20261202T181445Z/runtime/formal_v1/code_grpo/direct_r.py
fd538124fe35cb90b6acda0b0d03936b5cc3a164646e145a511a579b7ba751e7  /root/autodl-tmp/myproject/evidence/formal_v1_grpo/cc_directR51_20261202T181445Z/runtime/formal_v1/code_grpo/easyr1_caption.py
75de50fc250b51aabaff73ea5c95572842af5649a05fddf290bd78cde3ba66e6  /root/autodl-tmp/myproject/evidence/formal_v1_grpo/cc_directR51_20261202T181445Z/runtime/formal_v1/code_grpo/easyr1_patches.py
ac029177202bb8ae894a5664844fa823b467e75b9365345ae39409f7978739ea  /root/autodl-tmp/myproject/evidence/formal_v1_grpo/cc_directR51_20261202T181445Z/runtime/formal_v1/code_grpo/stage_gate.py
a49f5ebe92b76d2cf30ba1c354bc15496915274e27696b2025be3c34a2931e01  /root/autodl-tmp/myproject/evidence/formal_v1_grpo/cc_directR51_20261202T181445Z/runtime/formal_v1/code_grpo/update_ledger.py
8afbc34a9885a1ef31f1776dc0e86394c9bf3c5d3c689904856412975b3fee29  /root/autodl-tmp/myproject/evidence/formal_v1_grpo/cc_directR51_20261202T181445Z/runtime/formal_v1/code_grpo/caption_contracts.py
23c6211f43a7fc11c84a80a90cf7d524e67d1a21f3dad8655739e3f7173b97ea  /root/autodl-tmp/myproject/evidence/formal_v1_grpo/cc_directR51_20261202T181445Z/runtime/formal_v1/code_grpo/caption_env.py
91e44fa0a3073e0d01aa0b1828cb9ad6379617ddd295ff5fe42d6eab2c845f75  /root/autodl-tmp/myproject/evidence/formal_v1_grpo/cc_directR51_20261202T181445Z/runtime/formal_v1/code_grpo/frozen_vision_cache.py
1c699d0b674c2126dc0c216fb3e3ccd0105f9c9ea2a355146eddfd23ad584e98  /root/autodl-tmp/myproject/ideaspark_run/condition-continue-credit/preparation_20261130/pass1_uids.txt
```

首批执行统计（first_batch.json）：

```json
{"old_max_abs": [0.0, 0.0, 0.0, 0.0], "tally": {"N": {"groups": 256, "mixed": 174, "correct": 1128}, "M": {"groups": 16, "mixed": 12, "correct": 79}, "T": {"groups": 16, "mixed": 11, "correct": 89}, "C": {"groups": 16, "mixed": 12, "correct": 79}, "B": {"groups": 16, "mixed": 9, "correct": 88}}}
```

冻结起点回放（replay_check.json）：

```json
{"shift": 28, "T_natural_match": 24, "fallback_match": 16, "B_match": 22, "M_natural_match": 12}
```

源文件位于本地 ideaspark_run/condition-continue-credit/direct_reset_preflight_20261202/r51/；全量配对数据来自 r51_failure_audit_20261203/。源码块按原样嵌入，未启动或修改训练。
