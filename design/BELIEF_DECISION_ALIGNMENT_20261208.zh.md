# 信念与停续决策对齐：诊断闭环与 B0 + BDR 实验

2026-12-08 · 统一构造、已有审计与当前 step16 实验

**主线：模型知道怎么找，不一定会在合适的时候停止。** 标准 GRPO 的 Continue 概率容易饱和，导致停续行为较难再被自然终答信用调整。我们先量化行为倾向与可答性的关系，再用二元决策正则 BDR（Binary Decision Regularization）检验能否保持停止分支的学习支持，同时保留 B0 的已解组效率信用和混合组原 GRPO 的探索信用。

本轮已实现并启动 B0 + **混合组 BDR**，目标 step16。已有旧 Standard 诊断支持实验动机；严格同历史的 SFT/A51/B51 主诊断及 BDR 训练增益仍待验证。以下以最新 §8.4、实际训练代码和启动回执为准。

## 1. 问题定义：Policy、Belief 与 Action Value

在第 $t$ 次已交付观察之后、下一次行为之前的真实历史 $h_t$ 上，区分三个量：

| 量 | 定义 | 用途 |
| --- | --- | --- |
| Policy | 当前模型的 Stop / Continue 概率 | 测量真实行为倾向 |
| Belief proxy | 固定中性提示下完整 Gold 答案的 logprob | 诊断当前历史对正确答案的支持 |
| Action value | 相同历史独立 Stop 和 Continue 的终答成功概率 | 检验决策真实收益 |

Gold 支持不是决策概率，停止倾向也不是可答性。希望观察后的可答性变化能够调节停续决策，但实际动作价值仍需要真实同历史结局检验。

### 1.1 行为前向

Caption v5.1 每轮头部为 `<think>\nStep k | WORD`。已核验五类行为首 token ID 为 locate 24523、re_examine 312、fallback 32772、commit 5266、abstain 62844。令 $v_w$ 为共同头之后对应 token 的 logit。定义二元 Stop log-odds：

```math
z(h)=\log\left(\sum_{w\in\mathcal{W}_S}\exp v_w\right)
-\log\left(\sum_{w\in\mathcal{W}_C}\exp v_w\right).
```

其中 C 为 locate、re_examine、fallback，S 为 commit、abstain（协议允许时）。完整词表 log-softmax 的归一化常数相消，故可直接从五个 logits 得到二元条件概率：

```math
p(h)=\pi(S\mid h)=\frac{1}{1+\exp(-z(h))},
\qquad e(h)=\pi(C\mid h)=1-p(h).
```

49 个 A51/B51 真实撤回历史的合法首 token 总质量最低为 0.998636 / 0.998868，因此这个聚合在已测协议上具有高覆盖。完整测量协议、Gold 前向、tokenizer 边界和原始质量检查见 [行为与信念 logprob 前向](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/main/design/BEHAVIOR_AND_BELIEF_LOGPROB_FORWARD_20261208.zh.md)。

### 1.2 可答性：K4 强制作答

在同一 $h$、同一剩余预算，预填 commit 头后独立完成作答 $K$ 次：

```math
\widehat{Q}_S(h)=\frac{1}{K}\sum_{j=1}^{K}Y_{S,j},\qquad K=4.
```

$Y$ 为原严格二值判分。此量是指定作答协议的可答性代理，不是最优停止值。Gold 完整序列 logprob 可作补充排序指标，但当前 BDR loss 本身不用 Gold。K4 的先前独立重复测量平均绝对差 15.3pp、MSE 0.032、同题排序一致率 0.75；阈值仍有采样不确定性。

## 2. 已有诊断：SFT 已有饱和，Standard GRPO 更强

### 2.1 行为概率饱和

在旧 SFT / Standard 的同题 40 个选中 re_examine 历史对上，直接读取行为头概率，以 Continue 条件概率至少 0.99 定义继续饱和。

| 位置 | 4K SFT | 旧 Standard GRPO |
| --- | ---: | ---: |
| 首裁后 | 18/40（45%） | 40/40（100%） |
| 第二裁后 | 22/40（55%） | 34/40（85%） |

首裁后家族配对差 +55pp，95% bootstrap CI [+40,+70]。这 40 题选自走到 re_examine 的轨迹，两模型虽然同题，却可能有不同文本历史及已交付观察；不是全训练池均匀抽样，也不是本轮 B16 混合组严格同历史比较。

更早的 Standard51 首裁后 82 个点中，按源统计原始 Continue 首 token 概率至少 0.99：

| 来源 | 饱和点 | 原始 Stop 概率中位 |
| --- | ---: | ---: |
| ZwZ2 | 29/32 | 4.27e-8 |
| VP | 28/30 | 1.61e-5 |
| MME | 14/20 | 3.51e-5 |

两种历史统计口径（原始质量与合法条件概率）分别保留。SFT 不是全局未饱和参考；它能否提供更高的 Stop 支持需要在**当前 actor 的同一历史**逐点验证。

### 2.2 观察后换词不一定改变停续

首裁后到第一次 re_examine 后的 40 个匹配历史：

| 模型 | 最高概率行为词切换 | 五词 JS 中位（bit） | 二元 Stop/Continue JS 中位（bit） |
| --- | ---: | ---: | ---: |
| SFT | 35/40 | 0.7526 | 0.005332 |
| Standard | 34/40 | 0.9864 | 0.000001498 |

五词变化远大于二元门变化。定义 WVS 为两者 JS 的差，旧面板上中位数 SFT 0.62033、Standard 0.98635，家族均值配对差 +0.15449 bit [0.09944,0.21313]。由于聚合不能增加 JS，WVS 非负本身不是放行条件；应比较训练前后差值及两项原始量。这个差同时包含 Stop 内部变化与 Continue 内部变化，不能全部解释为物理取景。

### 2.3 行为是否随着可答性变化

冻结 B51 训练源：每来源 12 题，共 36 家族、68 个实际自然决策点，独立 K4 直接作答，配对至多一条自然 S 与一条自然 C：

| 来源 | ASA（Stop 比 Continue 更可答） | RCR（高可答继续） | PSR（低可答停止） |
| --- | ---: | ---: | ---: |
| ZwZ2 | 0.30（10 对） | 10/12 | 1/10 |
| MME | 0.55（10 对） | 8/10 | 1/12 |
| VP | 0.5833（12 对） | 5/12 | 5/12 |
| 合计 | 0.4844（32 对） | 23/34 | 7/34 |

ASA 家族区间 [0.3906,0.5781]；32 对中 23 对可答性相等，仅 4 对深度相同。因此这组样本尚无可靠对齐方向。RCR/PSR 是该配额样本下的估计，不是全自然策略的真实错误频率。

旧首裁共同 119 家族 F4/K8（F4 改预算为直接作答，属于代理）：

| 模型 | RCR | PSR | 高可答 Stop | 低可答 Stop |
| --- | ---: | ---: | ---: | ---: |
| SFT | 26.78% | 30.72% | 55.74% | 21.37% |
| 旧 Standard | 38.43% | 15.57% | 31.57% | 5.90% |
| MaskOff | 38.80% | 3.49% | 19.23% | 0.67% |
| A16 | 30.34% | 23.25% | 47.31% | 14.09% |
| B16 | 28.78% | 28.57% | 55.14% | 19.58% |

Standard 相对 SFT 高可答 Stop 下降 24.17pp，低可答 Stop 也下降 15.48pp；说明 STOP 整体被抑制，并非只有已解状态。B16 相对 A16 的对应增幅为 +7.82pp、+5.49pp，同时 PSR +5.32pp [0.28,11.32]。进一步配对比较高低可答 Stop 差的变化：

| 对照 | 高减低 Stop 差变化 | 家族 95% CI |
| --- | ---: | ---: |
| Standard − SFT | −8.70pp | [−20.07,+3.25] |
| B16 − A16 | +2.33pp | [−5.03,+9.81] |

均跨零，尚未严格验证信念—行为对齐下降或 B0 收益来自对齐改善。各模型 Q 分层成员可能不同，且 F4 使用的预算协议与本轮不同。

另一个固定 152 同视觉历史面板上，旧 Standard / B51 首裁后 SAT 分别为 77.63% / 73.68%，差 −3.95pp [−7.89,0]；这只是减轻饱和的趋势，旧 Standard 不等于 A51。

### 2.4 诊断的假设与当前证据

| 假设 | 最小检验 | 当前依据 |
| --- | --- | --- |
| P1：标准 RL 加重决策饱和 | SFT/A51 同真实历史读概率 | 旧 Standard 选中历史支持方向；严格主检验未完成 |
| P2：可答性与停续对齐退化 | 同历史 K4、BDA/ASA、深度/预算匹配 | 尚未充分验证 |
| P3：B0 改善对齐 | B51 对 A51 的同历史比较 | STOP 支持改善有部分证据；对齐收益未证实 |
| P4：变化集中在二元门之外 | 比较五词和二元 JS 的训练前后变化 | 旧 40 对历史支持方向 |

先诊断 P1 是原设计顺序。当前用户已选择在已有饱和证据下做一次 BDR step16 经验实验，同时保留严格同历史诊断为后续科学检验。不能把旧 Standard 结果外推为本轮训练池结论。

## 3. 为什么单纯调整轨迹信用可能不够

令 $z$ 为 Stop log-odds，$p$ 为当前 Stop 概率，$e=1-p$。考虑二元动作在固定历史、未发生 PPO clip 下的局部 score 梯度，优化方向取**最大化**策略目标：

```math
\frac{\partial\log\pi(C\mid h)}{\partial z}=-p,\qquad
\frac{\partial\log\pi(S\mid h)}{\partial z}=1-p.
```

| 信用或目标 | 对 Stop log-odds 的局部导数 | 高度 Continue 饱和时 |
| --- | --- | --- |
| 单个 Continue 样本，优势 A | −A p | 趋近零 |
| 单个 Stop 样本，优势 A | A (1−p) | 仍可较强，但此类样本稀少 |
| 期望二元 PG | 见下式 | 随 p(1−p) 缩小 |
| 二元熵奖励 | −z p(1−p) | 饱和时缩小 |
| BDR 参考到 actor 的 KL（最小化） | p−q | 若参考仍有 Stop 支持，可以不随 p(1−p) 缩小 |

两臂固定成功概率 $Q_S,Q_C$ 下的期望二元 PG 导数：

```math
\frac{\partial}{\partial z}
\left(p Q_S+(1-p)Q_C\right)
=p(1-p)(Q_S-Q_C).
```

因此，即使重新设计 GRPO、GiGPO 或 S2 的行为级优势，继续样本对二元门的局部 score 仍可能很小。已出现的 Stop 样本仍提供梯度；网络参数共享、五词相对变化及 PPO 裁剪还会影响实际优化。这里讨论的是二元 logit 局部机制，不是断言所有训练梯度都失效。

原始 B0 是全对组自然轨迹的中心化成本信用，能够利用已解组的效率差，但混合组不改成本。BDR 尝试在混合组保持两类行动的概率支持，让自然 GRPO 仍能比较终答结局。

## 4. B0 + BDR：最新实际构造（只在混合组启用）

### 4.1 组别分工

| 原始自然 G8 | 轨迹级 GRPO | BDR |
| --- | --- | --- |
| 8/8 全对 | B0 成功成本，减少冗余观察 | 关闭 |
| 1–7/8 混合 | 原标准 GRPO，保留成功与失败的探索信用 | 在合格决策点正则二元概率 |
| 0/8 全错 | 原 GRPO，零终答优势 | 关闭 |

设 $m_x$ 为原始八条自然轨迹正确数，$V_x$ 为按原 mask 有效的成员集合。标准 GRPO 优势仍为

```math
A_i^0=\frac{Y_i-\mu_x}{s_x+\epsilon}.
```

其中 $\mu_x$ 和 $s_x$ 分别为有效组含自身均值和样本标准差，$\epsilon=10^{-6}$。全对时在有效成员至少两条的条件下加 B0：

```math
A_i^{\mathrm{B0}}=A_i^0+
\alpha\mathbf{1}[m_x=8](\bar{c}_{V_x}-c_i),
\qquad\alpha=0.0353553.
```

$c_i$ 为实际交付裁图数。其他组增量为零，不增加混合成功成本；[B0 正式结果](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/main/results/SUCCESS_COST_B51_FORMAL_B11_20261206.zh.md)。BDR 不改变任何自然轨迹的终答评分。

### 4.2 合格决策点

每步自然 G8 原始正确数 $1\le m_x\le 7$ 才进入 BDR。对其中未被排除的轨迹，从真实 sampled IDs 定位已交付至少一裁且剩余预算大于零的自然行为首 token。B5 下即 $1\le t\le 4$。根部及预算用尽点不加 BDR，五词均可参与，包括自然采到的 Stop。

令 $\mathcal{D}$ 为一个原 optimizer minibatch 的全部有效 BDR 决策点。原行为头及响应 mask 逐项校验，行为头不能唯一合法定位则不加入。混合组门控使用自然终答，因此属于经验构造，不是动作无关基线。旧 §8.2 的“所有组、不读 Y”提案被最新 §8.4 替代。

### 4.3 冻结 SFT 与当前 actor 的二元概率

在相同真实历史与行为分歧位置读取冻结 4K SFT 参考的五个 logits 以及当前 actor 的五个 logits，分别聚合得到：

```math
p_{i,t}=\pi_{\theta}(S\mid h_{i,t}),\qquad
q_{i,t}=\pi_{\mathrm{SFT}}(S\mid h_{i,t}).
```

冻结参考 $q$ 不反传；actor $p$ 持续更新。两个模型用完全相同的输入 token、实际图像栈和决策位置。不是各自在自然历史比较概率，也不需要 Gold 作答分数。

### 4.4 正则损失与归约

在原 GRPO+B0 actor loss 之外加参考到 actor 的二元 KL：

```math
D_{i,t}=q_{i,t}\log\frac{q_{i,t}}{p_{i,t}}
+(1-q_{i,t})\log\frac{1-q_{i,t}}{1-p_{i,t}}.
```

```math
\mathcal{L}=\mathcal{L}_{\mathrm{GRPO+B0}}+
\frac{\eta}{|\mathcal{D}|}\sum_{(i,t)\in\mathcal{D}}D_{i,t},
\qquad\eta=0.05.
```

无有效 BDR 点时正则项为零。KL 采用 **SFT 到 actor** 的方向，而非 actor 到 SFT。固定系数，不扫参。自然策略 loss 分母完全保留，正则独立按照全局有效 BDR 决策点数归约；零 GRPO 优势的行若含 BDR 点仍保留。分布式实现按全局点数及 world size 缩放，避免 rank 内点数不一致改变剂量。

普通全词表 KL 不启用：启动配置加载 reference，但 `algorithm.use_kl_loss=false`、`algorithm.kl_coef=0`；只使用本节定向二元损失。也不叠加 S2-free、SGR、FR-LOO、PBRS、混合成功成本等改动。

### 4.5 为什么参考必须提供概率差，而不是整体不饱和

固定 $q$，用 Stop log-odds $z$ 参数化 $p$，对单点 KL 求导：

```math
\frac{\partial D_{i,t}}{\partial z}=p_{i,t}-q_{i,t}.
```

正则的损失导数（全局平均之前）为

```math
\frac{\partial(\eta D_{i,t})}{\partial z}
=\eta(p_{i,t}-q_{i,t}).
```

梯度下降时，如果冻结 SFT 的 Stop 概率 $q$ 高于当前策略的 $p$，就提高当前 Stop log-odds；若反过来，则降低；相同则没有这项力。重要的是同历史、相同点的差 $q-p$。

| 示意 | SFT Stop q | actor Stop p | 加权局部损失导数（除以点数前） |
| --- | ---: | ---: | ---: |
| SFT 保留明显支持，actor 饱和 | 0.20 | 0.001 | −0.00995 |
| 两者都近零 | 0.0001 | 0.00001 | −0.0000045 |
| actor 与 SFT 一致 | 0.10 | 0.10 | 0 |

SFT 在部分历史已饱和不构成停止实验的理由；若这些点 $q$ 和 $p$ 几乎相同，BDR 作用自然很小。无需设定“SFT 整体不饱和”的全局门槛。BDR 负责保持概率支持，终答 GRPO/B0 仍负责实际任务信用；最终要检验的是高可答态的停止提升是否大于低可答态。

## 5. 实际代码与训练初段怎么验收

当前 BDR 实现 `bdr.py` 直接在真实行为 token 的 predictor 位置读取五个 logits，而不是只读取本次采样词的 logprob：

```python
def binary_logit(v):
    v = v.float()
    return torch.logsumexp(v[..., 3:], -1) \
         - torch.logsumexp(v[..., :3], -1)

# v: locate, re_examine, fallback, commit, abstain
z = binary_logit(actor_five_logits)
z_ref = binary_logit(sft_five_logits).detach()
p, q = z.sigmoid(), z_ref.sigmoid()
kl = q * (F.logsigmoid(z_ref) - F.logsigmoid(z)) \
   + (1-q) * (F.logsigmoid(-z_ref) - F.logsigmoid(-z))
loss = natural_actor_loss + 0.05 * kl.mean()
```

这是单个完整 minibatch 下的等价写法。训练实际按分布式全局点数归约。梯度通过同一位置的当前五个 logits，其他位置没有直接 BDR 损失；共享模型参数更新仍可能影响其他行为。

训练执行：先自然 rollout → GRPO/B0 → 混合组决策点 mask → 对选中历史冻结 SFT 前向 → actor 原 loss 加 BDR → 记录实际剂量。Reference 只评估有 BDR 点的行；因此参考前向有实际新增成本。

### 5.1 Step1：验实现，不判断收益

第一步学习率为 0，actor 与参考都从同一 4K SFT 开始，期望 KL 和 $p-q$ 接近零。该步只能验前缀、token 对齐、KL 公式、归约、参考开销和梯度/冻结边界，不能表示正则有效或无效。

### 5.2 首次真实更新后：验证正则作用力

按来源、自然动作（S 或 C）分别记录 $p,q,q-p$、有效点数与 mean KL。在同一组五个决策 logits 上比较加权 BDR 梯度与原策略梯度：

```math
R_{\mathrm{grad}}=
\frac{\sqrt{\sum_d\sum_w (g^{\mathrm{BDR}}_{d,w})^2}}
{\sqrt{\sum_d\sum_w (g^{\mathrm{PG}}_{d,w})^2}}.
```

分母为零时记 NA，报告有效点数。此处是五个头 logits 的局部梯度范数比，不是全网络参数梯度范数。当前 `review.py` 检查选择点、参考前向点、四 rank 日志点数一致，8 次 optimizer 更新、有限梯度、冻结视觉塔及参数实际更新，并统计参考耗时。

已有实现 smoke 和启动回执：同分布 KL 为 [0,0]；安装后的小型正则梯度测试通过；运行已进入 step loop。真实首步回执如下。

### 5.3 已完成的首步真实账本

本机新同步的 `receipts/step01.json` 与 B0 同步对照回执：

| 来源 | 自然组 | 混合组 | 自然 C 决策点 | 自然 S 决策点 |
| --- | ---: | ---: | ---: | ---: |
| ZwZ2 | 188 | 148 | 3,068 | 778 |
| MME | 32 | 12 | 200 | 70 |
| VP | 36 | 14 | 202 | 94 |
| 合计 | 256 | 174 | 3,470 | 942 |

共 4,412 个 BDR 决策点、1,376 条需要参考前向的自然行。选择、参考及四 rank 账本点数一致。

| 指标 | Step1 实际值 |
| --- | ---: |
| 平均二元 KL | 0.00053990 |
| 全部点平均 actor Stop p | 21.0330% |
| 全部点平均 SFT Stop q | 21.0417% |
| 最大单点概率差 | 0.303949 |
| 五 logits 梯度范数比（BDR / PG） | 0.464157 |
| 参考前向 RPC 墙钟 | 150.75 秒 |
| BDR 端到端 step | 1,278.51 秒 |
| B0 同步 step | 1,128.18 秒 |
| 端到端增量 | 150.33 秒（+13.33%） |

参考计时占本步约 11.81%。四 rank 各 8 次 optimizer 更新、梯度有限、视觉塔不变、旧 logprob 重算差为零；首步学习率和参数变化均为零。

**首步相同起始权重下，平均 KL 很小，但最大单点差 0.304 不可忽略。** 需要核对同一 predictor 的逐点 actor/reference 数值差和微批/执行路径，不能直接将首步局部梯度范数比 0.464 解释成训练后产生的恢复作用力。当前权重尚未更新，表中差异不是策略漂移。后续有实际更新时，以逐点概率差、正则梯度与高低可答层结果联合判读；保留首步差异作为数值参照。

## 6. 后续冻结评测：区分整体早停与学会何时停

### 6.1 分层度量

在有预算的固定历史上，用独立 K4 作答测可答性，再自然采下一决策、读取二元 log-odds：

| 指标 | 定义 | 方向 |
| --- | --- | --- |
| SAT | 二元任一类别概率至少 0.99 的比例；另报方向 | 检验饱和 |
| ASA | 同题自然 S/C 点配对，Stop 点更可答计 1，平局计 0.5 | 对齐越高越好 |
| RCR | 自然 C 中 K4 至少 3 对的比例 | 高可答仍继续，越低越好 |
| PSR | 自然 S 中 K4 至多 1 对的比例 | 低可答即停，越低越好 |
| BDA | 同题 Q 不同的点对，可答性更高的一点 log-odds 亦更高的比例；log-odds 平局计 0.5 | 对齐越高越好 |
| BDC（扩展诊断） | 同轨迹相邻可度量点的可答性差与 log-odds 差的 Spearman | 正向耦合 |
| WVS（扩展诊断） | 五词 JS 减二元 JS | 比较训练前后变化 |

RCR/PSR 是条件比例，随自然行为边际和难度变化。建议同时报告高低两层中的 Stop 率及每层有效分母：

```math
S_{\mathrm{high}}=\mathrm{P}(a=S\mid\widehat{Q}_S\ge 3/4).
```

```math
S_{\mathrm{low}}=\mathrm{P}(a=S\mid\widehat{Q}_S\le 1/4).
```

```math
G_{\mathrm{align}}=S_{\mathrm{high}}-S_{\mathrm{low}}.
```

主比较 BDR 相对 B16：

```math
\Delta G_{\mathrm{align}}=
(S_{\mathrm{high}}^{\mathrm{BDR}}-S_{\mathrm{high}}^{\mathrm{B16}})
-(S_{\mathrm{low}}^{\mathrm{BDR}}-S_{\mathrm{low}}^{\mathrm{B16}}).
```

正差表示高可答层 Stop 的提升大于低可答层。仍需报告各层变化、家族区间与覆盖；若高低分层按各模型自身 K4 定义，成员可能不同，固定历史并不自动固定层成员。对齐指标配合难题恢复指标，避免把整体 Stop 上升当作能力提升。

### 6.2 最新固定评测规格

本地实现 `alignment.py` 与 `alignment_report.py`：

- 固定 152 家族面板，每家族预选首裁历史和至多两个不同的冻结失败前缀；选择在两模型输出之前完成。对 B16 与 BDR 的历史 hash 逐一匹配。
- 每点一条自然下一行动（非法或截断单列）、四条固定 commit 作答、一次五首 token 受限概率读出。受限读数只计算五词条件分布和二元 log-odds，不报告为完整词表合法质量；温度、提示、剩余预算和种子明确记录。
- BDA 只比较 Q 不相等的同题点对；ASA 比较自然合法 S/C 点；按家族 bootstrap 5,000 次，零分母和非平局覆盖单列。
- L1 可用于 API，但追加“立即作答”指令与原生 commit 预填的干预不同，需按协议标记。L2 依赖可读行为 logits 的模型。

### 6.3 Step16 结果层护栏

| 检验 | 与 B16 的同口径比较 |
| --- | --- |
| 机制 | SAT、BDA/ASA、RCR/PSR、高低 Stop 差及配对区间 |
| 整体能力 | 冻结 K8 152 家族，单次正确率及 pass@8 不低于 B16 |
| 难题 | VP-Hard 32 家族配对变化单列 |
| 停止效率 | 已解立即正确至少 28/36、平均新增裁图不超过 B16 + 0.10 |
| 恢复 | 冻结失败前缀的单次恢复率、成功覆盖不低于 B16；参考缺失单列 |
| 工程与成本 | 原自然分母、四卡实际更新、参考额外前向 GPU/墙钟、有效决策点及梯度比 |

BDR 会向 SFT 的行为分布回拉，也可能增加证据不足时的 Stop。若只观察到平均 Stop 增加而高低层差未改善、恢复下降，就只能说改变了行动支持，不能认为学会了 Conditional Stop。

## 7. 当前实验配置与状态

| 项目 | 已登记实际设置 |
| --- | --- |
| 主臂 | B0 + mixed-BDR |
| 对照 | B16（原 B0，已有） |
| 起始模型 | 4K SFT，冻结视觉塔 |
| 自然 rollout | 每步 256 个 G8，共 2,048 条自然轨迹；B5 |
| 种子 | 数据 42，rollout 1 |
| mask | CAPTION_MASK_OVERTURN=0，MASK_TRUNCATED=1 |
| B0 | raw all correct，系数 0.0353553 |
| BDR | 混合组，SFT 到 actor 的二元 KL，eta=0.05 |
| 其他改动 | S2-free、SGR、FR-LOO、PBRS、混合成功成本均不叠加 |
| 步数 | 16，四卡 |

运行标签 `b0_mixed_bdr_sft_20261208_v1`。本机 `receipts/launch.json` 已核实四卡加载并进入 step loop（2026-12-08，美东时间），启动配置与上述一致，prefix cache 启用。首轮是同 mask B0 的单一增量实验。首步真实账本已完成（§5.3），尚无实际更新后的训练收益或 step16 / 自然 B11 性能结论。

原 §5 的 BL-B0 为历史候选：在全对组按 Gold 秩加权裁图成本。16 个全对组 CPU 回放显示其剂量约为 B0 的 69.2%，31/128 行符号改变，且删除首裁成本会改变零裁与有裁路线的比较。本轮不启用 BL-B0，不与 BDR 混跑。

**研究主线：先证实停续概率饱和及其对齐问题，再检查参考与 actor 同历史的概率差是否产生有效正则梯度，最后以高可答/低可答状态和真实恢复面板验证是否学习到了条件化停止。** 当前首步工程及成本回执已结算，仍处于更新后的机制验证阶段。

## 8. 实现与证据入口

以下为本机 `ideaspark_run/condition-continue-credit/` 下的审计与实现，汇总在本文件，不上传训练权重、原始轨迹或私有运行环境。

| 内容 | 文件 |
| --- | --- |
| 原始度量及 §8.4 最新决策 | `BELIEF_DECISION_ALIGNMENT_20261208.zh.md` |
| CPU 诊断及原始结果 | `belief_decision_alignment_cpu_20261208/REPORT.zh.md`、`RESULTS.json`、`fixed_h1_gap.json` |
| BDR 真实行为定位、loss 与梯度 | `b0_mixed_bdr_20261208/bdr.py`、`install.py`、`verify_tensor.py` |
| 训练启动与回执 | `b0_mixed_bdr_20261208/train16.sh`、`receipts/launch.json`、`receipts/step01.json`、`receipts/B0_step01_stage_gate.json`、`review.py` |
| 有效历史配对与对齐评测 | `b0_mixed_bdr_20261208/alignment.py`、`alignment_report.py`、`compare16.py`、`evaluate.sh` |
