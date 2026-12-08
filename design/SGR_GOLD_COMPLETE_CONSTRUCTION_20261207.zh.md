# B0 + SGR-Gold：全对组学习及时停止，混合组由成功观察引导失败历史恢复

2026-12-07，§9 修订版。**当前已经启动的是 B0 + SGR-Gold，首轮训练目标 step16。** 本文以实际启动环境、已实现的 worker 和训练回执为准，取代旧草案中“donor 必须通过单次消融才训练”的规则。

## 1. 为什么采用这个构造

我们先把主动视觉搜索拆为两个问题：

- **Stop（效率）：** 同题八条都能答对时，裁得更少的成功路线更高效。用 B0 直接学习相对效率，无需额外生成。
- **Recover by Using（恢复）：** 混合组中，成功兄弟已经提供了实际可用的取证路线。失败路线不再盲目重采后缀，而是借用成功兄弟最后一次真实观察，在自己的失败历史上学习利用新证据作答。

此前 FR-LOO 在同一失败历史采两个 Continue 后缀，必须靠模型自己再次发现有效视图。SGR 将已有成功轨迹的观察转移到失败历史，直接比较给定不同新证据后的终答。这样做优先解决“看到有效证据后能不能用好”，自然 GRPO 继续训练模型自主搜索。

| 原始自然组 | 自然策略训练 | 额外训练 | 目标 |
| --- | --- | --- | --- |
| 全对，8/8 正确 | B0：成功路线之间比较裁图成本 | 无 | 及时停止，减少冗余观察 |
| 混合，1–7/8 正确 | 原标准 GRPO，不加成本 | SGR-Gold：成功 donor 与 Sham 注入失败历史 | 失败路线向成功路线的取证结果看齐，学习读出与恢复 |
| 全错，0/8 正确 | 标准 GRPO 的组内优势为零 | 无 | 本轮保留自然探索，不新增低供给分叉 |

特别地，**当前 B0 只在原始全对组启动**。混合组成功者成本扩展、FR-LOO、PBRS、Shadow、全错组 Gold-Guided Discover 均未启用。全池统一规则，不按题源设专门训练开关。

## 2. 自然八轨和 B0：在已解组中学习 Stop

对一道题 $x$ 采样自然组 $\mathcal G_x=\{1,\ldots,8\}$；$Y_i\in\{0,1\}$ 为严格终答规则奖励，$c_i$ 为环境实际交付的裁图次数。B5 下 $0\le c_i\le5$，首轮 8×1 搜索宽度不变。

原始八条的正确数及原 mask 保留集合：

```math
m_x=\sum_{i\in\mathcal G_x}Y_i,\qquad
V_x=\{i\in\mathcal G_x:i\text{ is not excluded}\},\qquad
n_x=|V_x|.
```

对 $n_x\ge2$，标准 GRPO 使用含自身均值与样本标准差：

```math
\begin{aligned}
\mu_x&=\frac1{n_x}\sum_{i\in V_x}Y_i,\\
s_x&=\sqrt{\frac1{n_x-1}\sum_{i\in V_x}(Y_i-\mu_x)^2},\\
A_i^0&=\frac{Y_i-\mu_x}{s_x+\epsilon},
\qquad \epsilon=10^{-6}.
\end{aligned}
```

有效组不足两条时无组内对比，沿用原屏蔽处理。B0 的启动门读取**原始八条**的终答，而不是过滤后的正确数。令

```math
g_x=\mathbf 1[m_x=8]\,\mathbf 1[n_x\ge2],\qquad
\bar c_{V_x}=\frac1{n_x}\sum_{j\in V_x}c_j.
```

成本项仅在门开启时计算：

```math
\boxed{
A_i^{\mathrm{nat}}=A_i^0+
g_x\alpha(\bar c_{V_x}-c_i),
\qquad \alpha=0.0353553.
}
```

全对时 $A_i^0=0$，少裁的路线获得正优势，多裁的路线获得负优势；成本项在有效组内中心化，不进行第二次标准化。混合组和全错组的成本项为零。

例如全对组八条有效路线的裁图次数为 1、1、2、2、3、3、4、4，平均为 2.5。对应 1 裁与 4 裁路线分别获得 $+0.05303$ 与 $-0.05303$。这样不增加任何采样即可利用原本零优势的全对组。

B0 已有正式 B11 结果（同 mask 的 A51 对 B51，8,296 题）：

| 指标 | 标准 GRPO A51 | B51 |
| --- | ---: | ---: |
| Macro | 56.81% | 58.19% |
| Micro | 53.45% | 54.32% |
| 答对题数 | 4,434 | 4,506 |
| 平均裁图 | 5.56 | 3.10 |
| 满 11 裁 | 688 | 34 |
| 超轮次未答 | 7 | 0 |

B51 比 A51 多答对 72 题，平均裁图减少约 44.3%。效率信号比较的是整条成功路线，不需要给每次裁图标注必要性。[B51 正式报告](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/main/results/SUCCESS_COST_B51_FORMAL_B11_20261206.zh.md)

## 3. SGR-Gold：从失败历史向成功观察看齐

### 3.1 混合组选择：失败者为接收方，成功者为 donor

设 $J_i=c_i$，$h_{i,k}$ 为第 $k$ 次裁图回执已返回的真实历史（包括原图、问题、已交付的图像及文本历史）；$w_i$ 为轨迹 $i$ 的末裁真实交付视图，包含原图绝对坐标、实际尺寸及像素哈希。

仅在 $1\le m_x\le7$ 的自然组中构造。记 $L_i=1$ 表示合法作答终止，定义

```math
\begin{aligned}
\mathcal F_x&=\{i\in\mathcal G_x:Y_i=0,\ L_i=1,\ J_i\ge2\},\\
\mathcal D_x&=\{i\in\mathcal G_x:Y_i=1,\ L_i=1,\ J_i\ge1\}.
\end{aligned}
```

- 从 $\mathcal F_x$ 按固定哈希选一条失败焦点 $f$，从失败时的完整历史撤回最后一次裁图及随后的内容。
- donor 候选来自 $\mathcal D_x$；任一集合为空则跳过。
- 每个混合组最多一个分叉；每步 256 个自然组中，从结构合格组按固定哈希最多选 64 组，不以来源分配配额。

接收方起点和剩余预算为

```math
h^\star=h_{f,J_f-1},\qquad b^\star=5-(J_f-1).
```

这保留了失败路线此前真正获得的像素与思路，也保留其尚未解决的问题。我们只替换最后一张观察，不拷贝成功者的思考文字或答案。

### 3.2 Gold 增益：只选择 donor，不改变奖励

令 $y^\ast$ 为题目已有的标准终答。构造规范完整答案序列

```math
a^\ast=\mathrm{tokens}(\texttt{<answer>}y^\ast\texttt{</answer>})
=(a_1^\ast,\ldots,a_L^\ast).
```

在历史 $h$ 后拼接固定中性 commit 文本 $p(h)$（当前 Step 编号、commit、I will answer. 及 think 闭合），用 teacher forcing 读取完整答案的条件 logprob：

```math
B(h)=\log p_{\theta_{\mathrm{old}}}(a^\ast\mid h,p(h))
=\sum_{\ell=1}^{L}
\log p_{\theta_{\mathrm{old}}}
(a_\ell^\ast\mid h,p(h),a^\ast_{<\ell}).
```

这是完整 wrapped gold token 的**概率对数和**，包括答案标签，不取 token 均值。它衡量在固定读出提示下对正确答案的支持程度。它不是独立的终答奖励。

每条候选 donor 在自己的历史上计算

```math
\Delta B_d=B(h_{d,J_d})-B(h_{d,J_d-1}).
```

最终选择

```math
d^\star=
\begin{cases}
\text{the sole donor},&|\mathcal D_x|=1,\\
\arg\max_{d\in\mathcal D_x}\Delta B_d,&|\mathcal D_x|\ge2.
\end{cases}
```

增益并列按固定哈希打破。一条 donor 时直接使用，无 gold 排序前向；多个时每条分别比较其**自己的末裁前后**，而不是在焦点失败历史上为候选视图打分。不可评分 gold 或上下文放不下时跳过该选点。实际实现通过 vLLM prompt logprobs 读取完整 gold token 概率（请求 $max\_tokens=1$ 仅为评分接口，不是额外策略续写）。对应训练代码为 `gold_scores.py` 和 `sgr_worker.py`。

这个设计的理由是：成功只说明整条路线可行，$\Delta B_d$ 进一步在成功路线中寻找末裁后答案支持增长较大的观察。即使 $\Delta B_d$ 为负，仍按相对排序选择；不设增益阈值，也不将其写入优势、奖励或答案监督 loss。

### 3.3 Sham：同样交付一张真实视图的对照

Sham 不是灰图，也不是随机空白框。它从同组失败兄弟的末裁视图中按固定哈希取样：

- 若存在除 $f$ 之外、合法答错且至少实际裁过一次的兄弟，则取其中一条的末裁 $w_s$；
- 若没有此类兄弟且 $m_x=7$，使用 $f$ 自己原来的最后一裁，此时 Sham 是原证据上的一次重答；
- 其他无合格 Sham 来源的组跳过。

Guided 与 Sham 通过同一个真实裁图工具重新交付，令

```math
h_G=h^\star\oplus w_{d^\star},\qquad
h_S=h^\star\oplus w_s.
```

$\oplus$ 表示在同一历史下执行合法工具调用并接收实际回执。实现将原图绝对框重映射到当前可用图源的归一化坐标；检查框和交付视图的快照完全匹配、剩余预算减一。若不可表示或上下文超限则跳过；若两视图原图框及交付尺寸相同也跳过。

两边仅改变选择的新观察，使用同模板注入工具请求及回执，分别得到一张新图，而不是让 Guided 比 Sham 多看一张。它们的工具参数与对应像素自然随视图不同。

### 3.4 行为：给定新观察后立即重新作答

两边注入观察后均预填相同格式的 commit 头，采样一次自由生成的作答轮：

```math
\begin{aligned}
u_G&\sim\pi_{\theta_{\mathrm{old}}}(\cdot\mid h_G,p_{\mathrm{commit}}),\\
u_S&\sim\pi_{\theta_{\mathrm{old}}}(\cdot\mid h_S,p_{\mathrm{commit}}),\\
Y_G&=\mathrm{Score}(u_G,y^\ast),\qquad
Y_S=\mathrm{Score}(u_S,y^\ast).
\end{aligned}
```

两次生成使用各自固定种子。这里 $p_{\mathrm{commit}}$ 是实际作答预填的 think / Step / commit 头，与 §3.2 用于 gold 评分的中性完整文本不同；后续作答轮由模型自由生成。终答判分沿用原严格规则，$Y_G,Y_S\in\{0,1\}$。

**行为含义：** 失败者在自己已有的历史上收到成功兄弟的一次候选观察，再试着理解证据并作答；Sham 给出同样预算的另一张真实观察，控制“多给一张图、再答一次”本身的影响。SGR 的训练目标是 Recover by Using，主动选框与主动 Stop/Continue 决策仍由自然策略训练承担。

## 4. 信用分配：由真实 Guided / Sham 结局决定

设 $l_G,l_S$ 分别表示对应作答轮合法终止且未截断（取值 0 或 1）。SGR 的附加优势为

```math
\boxed{
A_G^{\mathrm{SGR}}=l_Gl_S(Y_G-Y_S),\qquad
A_S^{\mathrm{SGR}}=-A_G^{\mathrm{SGR}}.
}
```

| Guided 正确 | Sham 正确 | Guided 优势 | Sham 优势 |
| --- | --- | ---: | ---: |
| 1 | 0 | +1 | −1 |
| 0 | 1 | −1 | +1 |
| 1 | 1 | 0 | 0 |
| 0 | 0 | 0 | 0 |
| 任一非法或截断 | — | 0 | 0 |

成功 donor 并不天然获得正信用。若 Guided 在该失败历史反而答错而 Sham 答对，信用方向就反转。双合法异果才写入两条附加行；无额外权重或标准差归一化。$\Delta B_d$ 只决定候选，真实比较才决定正负。

令 $M^{\mathrm{nat}}_{i,t}$ 为自然策略 token mask，$M^{\mathrm{SGR}}_{q,t}$ 为附加行此次自由生成的作答轮 mask，$q\in\{G,S\}$：

```math
\begin{aligned}
\widetilde A^{\mathrm{nat}}_{i,t}
&=M^{\mathrm{nat}}_{i,t} A_i^{\mathrm{nat}},\\
\widetilde A^{\mathrm{SGR}}_{q,t}
&=M^{\mathrm{SGR}}_{q,t} A_q^{\mathrm{SGR}}.
\end{aligned}
```

| Token 区域 | 附加 SGR 信用 |
| --- | --- |
| 原始失败历史（共享部分） | 不写，原自然行正常训练一次 |
| donor / Sham 注入的工具请求、框及图源 | 不写 |
| 工具回执和视觉 token | 不写 |
| 预填的 commit 头 | 不写 |
| 模型自由生成的作答轮（后续推理、终答等） | 写入对应的 +1 或 −1 |

附加行各自重新计算实际图像栈下的旧策略 logprob。设 $\ell$ 为原 actor 单行裁剪策略损失（原归约、clip 上界 0.3 等设置保持不变），$\mathcal N$ 是原有效自然行，$\mathcal E_{\mathrm{SGR}}$ 是该 minibatch 双合法异果的附加行：

```math
\mathcal L_{\mathrm{actor}}=
\frac{
\sum_{i\in\mathcal N}\ell(i;\widetilde A_i^{\mathrm{nat}})
+\sum_{q\in\mathcal E_{\mathrm{SGR}}}\ell(q;\widetilde A_q^{\mathrm{SGR}})
}{D_{\mathcal N}}.
```

$D_{\mathcal N}$ 仍是原有效自然行分母，附加行仅增加分子；原自然 8 条不被替换，不重算 GRPO 组统计。正负行数成对相等，模型实际梯度仍取决于不同上下文和生成 token。

## 5. §9 最新修订：donor 消融只审计，不门控

用 donor 自己末裁前、末裁后各强制作答一次，可测量两个二值读出：

```math
\Delta Y_d^{\mathrm{audit}}
=Y_R(h_{d,J_d})-Y_R(h_{d,J_d-1}).
```

其统计对象是 donor 自身末裁对读出的增益。若末裁前答对，仍可能有其他作用；单次试答也有读出随机性。若把末裁前必须答错设为训练硬门槛，会把单次裁前失败混同为末裁有价值。

当前代码采用固定哈希抽样审计：

```math
I_{\mathrm{audit}}(x)=
\mathbf 1[\mathrm{hash}(x,\text{donor-audit})\bmod 8=0].
```

约 1/8 的实际分叉点进行前后作答审计。其结局只记录、不用于 donor 选择或训练样本过滤，也不进入附加 actor loss。其余分叉无需额外 donor 前后生成，但仍正常做 Guided/Sham 配对。这与全局启动前的 pooled 配对合法率和效果验收是不同层面的规则。

用户提供的第 6 步账本观察：64 个分叉全部完成 G/S 配对，实际抽中 4 个 donor 审计点，其中 3 个撤去末裁仍答对。这 3 个均正常参与配对，符合 §9（这个读数来自本次服务器进度转述；本机已同步的详细逐步回执为 step1–2，见 §7）。

## 6. 为什么选择 SGR-Gold：训练源及预检证据

早期独立训练源复验（180 个自然组、56 个合法匹配干预家族、每臂 448 次生成）发现来源差异：

| 来源 | GuidedR − ShamR（pp） | 95% 家族区间 | donor $\Delta B$ 与自身末裁价值 Spearman |
| --- | ---: | --- | ---: |
| 全部 | +5.80 | [−1.79, +13.84] | 0.327 |
| ZwZ2 | −3.26 | [−13.04, +5.43] | −0.024 |
| MME | −5.68 | [−15.91, +5.68] | 0.147 |
| VP | +21.02 | [+7.39, +35.81] | 0.771 |

VP 的候选证据较强，其他来源不能假设同等排序质量。全池 gold 排序是否优于哈希 donor 仍需对照。旧复验的 Guided 自由续写 − GuidedR 只有 +0.89pp，95% CI [−4.02,+6.03]，所以当前只做注入后的立即读出，不额外训练自然续写和停续。

### 6.1 13K 题序结构覆盖

在原 B 自然账本的 12,992 个实际组（13,000 题池中 8 题未进该轮账本）回放结构条件：

| 来源 | 自然组 | 混合组 | 结构合格组 |
| --- | ---: | ---: | ---: |
| ZwZ2 合成 | 8,018 | 5,138 | 4,782 |
| ZwZ2 多区域 | 1,079 | 767 | 725 |
| MME | 1,998 | 846 | 629 |
| VP | 1,897 | 923 | 837 |
| 合计 | 12,992 | 7,674 | 6,973 |

约 90.9% 的混合组结构合格；尚未在这张覆盖表执行所有 gold 排序、视图去重和实际重放。每步实际最多选 64 组。

### 6.2 §9 版本启动前的冻结配对闸门

使用 B16 在与早期复验及评测家族分离的训练源冻结面板，扫描 304 个自然组直到得到 200 个混合组；175 个进入配对，173 个 G/S 双合法。按**全部合法配对**统计：

| 来源 | 双合法对 | Guided 独赢 | Sham 独赢 | 同果 | 正确率差（pp） / 95% 家族 CI |
| --- | ---: | ---: | ---: | ---: | --- |
| 全部 | 173 | 50 | 24 | 99 | +15.03 [5.78, 24.86] |
| ZwZ2 | 133 | 30 | 19 | 84 | +8.27 [−2.26, 18.80] |
| MME | 17 | 6 | 3 | 8 | +17.65 [−17.65, 52.94] |
| VP | 23 | 14 | 2 | 7 | +52.17 [26.09, 78.26] |

差值计算为

```math
\widehat\Delta_{\mathrm{GS}}=
\frac{N_{G\mathrm{\ only}}-N_{S\mathrm{\ only}}}{N_{\mathrm{both\ legal}}}.
```

全体 G、S 各 174/175 合法，验证作答 171/175 合法，按来源合法率均达到 95% 要求。裁前答错的消融层为 83 个双合法对、+19.28pp；裁前答对层为 87 对、+12.64pp。其余为未能归入上述两合法验证层的点。两层均参与总体比较，不依据消融层放行单个样本。全体区间下界大于零，工程及合法率通过，`release16.json` 记录 `train=true`。这是训练启动依据，不是模型训练后的准确率提升。

## 7. 当前实际运行和已核实回执

### 7.1 配置

| 项目 | 实际设置 |
| --- | --- |
| 训练 | 4K SFT → 16 步 GRPO，四卡，冻结视觉塔 |
| 自然采样 | 256 题/步 × 8 自然轨迹 = 2,048；B5，温度 1 |
| mask | overturn=0，MASK_TRUNCATED=1，排除被屏蔽组统计成员 |
| B0 | CAPTION_SUCCESS_COST=1，raw_all_correct，系数 0.0353553 |
| 混合成功成本 | CAPTION_MIXED_SUCCESS_COST=0 |
| SGR | CAPTION_SGR_READOUT=1，SGR_DONOR=gold；每步 ≤64 分叉 |
| donor 审计 | 固定哈希 1/8，不门控 |
| 其他信用 | FR-LOO、PBRS、Shadow、Tree credit 等关闭 |
| 组/语义 | 全池统一规则，全错不分叉 |

运行标签 `b_sgr_gold_sft_20261207_v1`。自然采样仍 8×1；附加生成有实际额外成本，每步至多 128 次 G/S 作答轮，加抽中的 donor 前/后审计及多 donor gold 评分前向。成本需分别报告生成 token、分支 RPC 占用 GPU 秒、相对 B 的真实端到端增量 GPU 秒。

### 7.2 实际训练前及训练初段

工程检查：六个归档 smoke 分叉全部双合法；原自然 actor 接口关闭附加时的 hook 哈希相等，2,048 自然行张量装包预检保留 8 次 optimizer 更新及原有效行分母，附加正负行数一致。

本机同步 `review2.json` 中已逐步核对的实际账本如下：

| 步 | 选中分叉 | Guided 赢 | Sham 赢 | 双合法同果 | 非零信用对 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 64 | 22 | 9 | 32 | 31 |
| 2 | 64 | 11 | 9 | 42 | 20 |
| 合计 | 128 | 33 | 18 | 74 | 51 |

剩余选点未产生双合法对（第一步 1 个、第二步 2 个）。这两步按来源整对统计合计：ZwZ2 104 个选中，Guided 赢 24、Sham 赢 17；MME 11 个选中，Guided 赢 3、Sham 赢 0；VP 13 个选中，Guided 赢 6、Sham 赢 1。

两步共实际产生 102 条非零附加行。四卡各 8 次 optimizer 更新、梯度有限、视觉塔未变化、旧 logprob 复算最大差为零；第 1 步学习率 0（warmup），第 2 步学习率 $10^{-6}$ 且参数更新非零。原有效自然分母在记录的 32 个 rank 小批中均为 64。两步分支 RPC 占用约 1,001.84 GPU 秒，相对匹配 B 步数端到端增加约 1,170.52 GPU 秒（含运行噪声），51/1,170.52 = 0.04357 非零信用对／额外 GPU 秒。

训练进度按用户最新回执已到 step6；详细第 6 步证据见 §5。本轮尚未得到 step16 冻结评测或自然 B11 结果。

## 8. 对照与后续评测

| 对照 | 自然组 | 附加训练 | 检验什么 |
| --- | --- | --- | --- |
| B0（B16/B51 已有） | 原 GRPO + 全对组成本 | 无 | Stop 效率基线 |
| B0 + SGR-Gold（当前） | 同 B0 | 末裁 gold 增益选 donor，G/S 成败信用 | 成功证据迁移和读出恢复 |
| B0 + SGR-Random（对照设计） | 同 B0 | 哈希选 donor，其他完全一致 | gold 排序相对简单双样本构造的增量 |

当前队列只登记 Gold 臂。Random 已有 worker 选择逻辑，但不把对照设计记为已训练。主实验 step16 在同样 152 家族 K8 和冻结失败历史面板上与 B16 比较：单次正确率与 pass@8 不低于 B16，VP-Hard pass@8 高于 B16；冻结失败历史的单次恢复率和覆盖不低于 B16；已解立即正确至少 28/36、平均新增裁图不高于 B16 + 0.10，各来源合法率至少 95%。冻结历史的相同前缀必须逐个匹配；B16 参考缺失时仅报告已配对子集。

**主线总结：B0 让已经成功的路线更高效；SGR-Gold 让失败历史从成功兄弟已获得的证据中学习怎样恢复作答。** gold 做候选选择，终答 $Y$ 做训练判别，消融抽样做审计。取证动作能否相应改善，应由模型自然搜索的准确率、恢复覆盖和裁图效率共同验证。

## 本地实现与回执

以下为本机研究目录 `ideaspark_run/condition-continue-credit/` 下的证据文件（本次发布汇总文档，不将原始轨迹或服务器文件一并上传）：

| 内容 | 文件 |
| --- | --- |
| §9 设计演变 | `SGR_CONSTRUCTION_13K_20261207.zh.md` |
| 实际启动 | `b_sgr_readout_20261207/launch_0.env`、`train16.sh` |
| donor 选择、视图注入、信用 | `b_sgr_readout_20261207/sgr_worker.py` |
| 完整答案 logprob | `b_sgr_readout_20261207/gold_scores.py` |
| 覆盖和冻结闸门 | `b_sgr_readout_20261207/coverage.json`、`gate_result.json`、`release16.json` |
| 工程与实际账本 | `b_sgr_readout_20261207/packing.json`、`smoke.json`、`review2.json` |
| 旧训练源复验 | `sgr_train_source_replication_20261207/REPORT.zh.md` |
| 冻结评测逻辑 | `b_sgr_readout_20261207/compare16.py` |
