# GiGPO 启发的 GRPO：S2-free 跨深度软 Anchor 信用

2026-12-08 · 最新实现与 step16 启动记录

**核心问题：在不分叉、不增加自然 rollout 的条件下，怎样让 GRPO 的行为信用更贴近模型当前的观察历史？** 本构造保持自然 8×1、严格二值终答奖励、冻结视觉编码器和原 B0。在混合组内，用 Gold 接近度找到其他自然路线中最相近的观察点，将兄弟终答均值与 Gold 秩偏差结合，构成行为级基线。

主方法 **B0 + S2-free** 已启动；同 mask 的 **B0 + Depth** 串行排队。当前记录是回放预测证据与训练首步启动，不是训练后的性能结果。

## 1. 从 GiGPO 到单图主动视觉搜索

[GiGPO（Feng 等，NeurIPS 2025）](https://arxiv.org/abs/2505.10978) 将完整轨迹的相对优势与跨轨迹重复环境状态上的步级相对优势结合。相同状态可以出现在不同轨迹的不同时间步；不需要额外分叉来构造 anchor。

在主动视觉搜索的 POMDP 中，模型所用状态是观察历史：

```math
h_{i,t}=(x,I,a_{i,0},o_{i,1},\ldots,a_{i,t-1},o_{i,t}),
\qquad r_{i,t}=B-t .
```

$x$ 是问题，$I$ 是原图，$a$ 是包含取景决定的动作，$o$ 是实际交付的观察与回执，$t$ 是已交付裁图数，$r$ 是剩余预算。本例 B5。历史亦包含完整推理文本。模型要根据现有证据决定直接作答、继续定位、局部复查或回退。

自然八轨之间虽然题目和原图相同，却常访问不同窗口；相同裁图深度也可能具有截然不同的可答性。此前 B51 的首步 256 组上，未见可用的完全相同首裁状态。故采用 Gold 支持度作为可计算的状态代理，再在其他兄弟的任意合格深度寻找参照。

| 参照方式 | 参照集合 | 信息 |
| --- | --- | --- |
| 轨迹级 GRPO | 同题自然 G8 | 终答结局 |
| 原 GiGPO | 跨轨迹重复状态 | 精确环境状态 |
| Depth | 同题同裁图深度的其他兄弟 | 已观察次数 |
| S2 | 同深度兄弟 + 格内 Gold 秩修正 | 同预算下的可答性代理 |
| S2-free（本构造） | 每条其他兄弟最多一个任意深度的最近 Gold 点 | 跨深度可答性代理及秩偏差 |

S2-free 沿用 GiGPO 的“轨迹级 + 行为级”思想，不是原版 GiGPO 状态等价分组。Gold 是一维支持度代理，两个 Gold 接近的历史可以含不同证据、剩余预算也可以不同。

## 2. 原 GRPO 与 B0 保持不变

对题目 $x$ 的八条自然轨迹，令严格终答为 $Y_i\in\{0,1\}$，实际交付裁图次数为 $J_i$，原始正确数为 $m_x=\sum_{i=1}^8Y_i$。自然 GRPO 仅在原 mask 保留的有效集合 $V_x$ 中计算含自身组均值与样本标准差：

```math
A_i^0=\frac{Y_i-\mu_x}{s_x+\epsilon},\qquad
\mu_x=\frac1{|V_x|}\sum_{j\in V_x}Y_j,\qquad
s_x=\sqrt{\frac{\sum_{j\in V_x}(Y_j-\mu_x)^2}{|V_x|-1}}.
```

原实现 $\epsilon=10^{-6}$，不足两条有效轨迹的组按原规则处理。B0 只在**原始八轨全对**且有效成员不少于两条时启动：

```math
A_i^{\mathrm{B0}}=
A_i^0+\alpha\,\mathbf 1[m_x=8]\,(\bar J_{V_x}-J_i),
\qquad
\bar J_{V_x}=\frac1{|V_x|}\sum_{j\in V_x}J_j,\qquad
\alpha=0.0353553.
```

有效成员不足两条时成本项直接为零。全对组之间比较效率；混合组没有成本修正；全错组维持原零优势。[B0 的正式 B51 结果](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/main/results/SUCCESS_COST_B51_FORMAL_B11_20261206.zh.md)

| 原始自然组 | 轨迹级优势 | S2-free 行为级优势 |
| --- | --- | --- |
| 全对（8/8） | B0 成功成本 | 关闭 |
| 混合（1–7/8） | 原 GRPO | 加到真实行为词 token |
| 全错（0/8） | 原 GRPO（零） | 关闭 |

## 3. 计算当前历史的 Gold 支持度

### 3.1 评分位置

从每条已经自然完成的轨迹中重建**当时尚未生成新行为**的真实历史。仅取已交付至少一次裁图且尚有裁图预算的决策点：

```math
\mathcal P_x=\{(i,t):i\in\{1,\ldots,8\},
\ t\ge1,\ B-t>0,\ \text{a recorded decision is present}\}.
```

B5 下为深度 1–4。根部不加行为级信用，以保留初始搜索；预算用尽后的决策也不加，因为继续裁图已不可行。混合组的合格点均作为参照候选，包括较小深度格；不再要求同深度至少四人。

实际 worker 在自然 rollout 后根据记录的 assistant 分段及已交付观察数建点，排除规则用于最终 loss 写入：即便某条轨迹最终被屏蔽，它当时已记录的点仍可参与参照和系数拟合。这与根部 GRPO 的有效组统计不同，见代码 `training/anchor_train.py`。某轮行为头不可解析则不写该轮 token，但该点仍可用于基线。

### 3.2 Gold 评分公式

$y^\ast$ 是 RL 任务已有的标准终答，$a^\ast=(a_1^\ast,\ldots,a_L^\ast)$ 为完整包装答案序列（包括 answer 开闭标签）。在当前历史后加固定中性 commit 文本 $p(h)$，teacher forcing 读取整个序列：

```math
G_{i,t}=\log p_{\theta_{\mathrm{old}}}(a^\ast\mid h_{i,t},p(h_{i,t}))
=\sum_{\ell=1}^{L}\log p_{\theta_{\mathrm{old}}}
(a_\ell^\ast\mid h_{i,t},p(h_{i,t}),a^\ast_{<\ell}).
```

这里是 logprob **求和**，不是答案长度均值或单 token 熵。固定提示包含当前 Step 编号、commit 和中性 I will answer. 文本。采用 log 值比较避免概率下溢。Gold 分数由旧策略前向读取、detach，不作为奖励或监督 loss。自然采样始终不输入标准答案。

真实实现按同题、同深度的精确前缀 token 与已交付框去重，再按 32 个请求一批读取 vLLM prompt logprobs。打分请求 `max_tokens=1`，没有另采一条策略作答轨迹；前向/pre-fill/图像处理等开销仍须计入。

## 4. S2-free：一条兄弟只选一个跨深度参照

### 4.1 参照集合

给定目标点 $(i,t)\in\mathcal P_x$，对每条其他兄弟轨迹 $j\ne i$，若其存在至少一个合格点，则在其**所有**合格点中按 Gold 绝对距离选一个，并以深度差、深度编号依次打破平局：

```math
u_j^\star(i,t)=
\arg\min_{u:(j,u)\in\mathcal P_x}^{\mathrm{lex}}
\bigl(|G_{j,u}-G_{i,t}|,\ |u-t|,\ u\bigr).
```

设实际有参照的兄弟集合为 $\mathcal J_{i,t}$，$K_{i,t}=|\mathcal J_{i,t}|$。每条兄弟只贡献一次，即使它有多个决策点，因此轨迹长的兄弟不会因轮数多而重复加权。没有参照时不加步级信用。

其终答均值为

```math
\bar Y^{\mathrm{free}}_{i,t}
=\frac1{K_{i,t}}\sum_{j\in\mathcal J_{i,t}}Y_j .
```

同一条兄弟的终答 $Y_j$ 与选它的哪个深度无关。所以参照集合一旦固定，**Gold 最近点不会改变这一项的数值，只改变后面的秩修正**。相比 Depth，允许跨深度的直接收益是让此前到不了目标深度的兄弟也可能参与基线。

### 4.2 同题全决策点秩

令 $N_x=|\mathcal P_x|$。在同题所有合格决策点上对 Gold 排秩（从低到高，平局取平均秩）：

```math
\begin{aligned}
R_{i,t}&=\sum_{(j,u)\in\mathcal P_x}
\left(\mathbf 1[G_{j,u}<G_{i,t}]
+\tfrac12\mathbf 1[G_{j,u}=G_{i,t}]\right)-\tfrac12,\\
q_{i,t}&=\frac{R_{i,t}}{\max(N_x-1,1)}-\tfrac12,\\
d_{i,t}&=q_{i,t}-\frac1{K_{i,t}}\sum_{j\in\mathcal J_{i,t}}q_{j,u_j^\star}.
\end{aligned}
```

$q$ 落在 $[-0.5,0.5]$，$d$ 为当前点与已选兄弟参照的相对 Gold 秩差。较大的 $d$ 表示当前点相对选定参照具有更强的 Gold 支持；它估计的是相对答案支持，而非直接观察价值。

### 4.3 完整软 Anchor 基线与步级优势

```math
\boxed{
b_{i,t}^{\mathrm{free}}
=\mathrm{clip}_{[0,1]}
\left(\bar Y^{\mathrm{free}}_{i,t}+\beta d_{i,t}\right).
}
```

```math
\boxed{
A_{i,t}^{\mathrm{step}}=Y_i-b_{i,t}^{\mathrm{free}} .
}
```

其中 $\mathrm{clip}_{[0,1]}(z)=\min(1,\max(0,z))$。给定正的 $\beta$，若当前历史相对更支持正确答案，则提升基线，答对的额外信用相对减小，答错的额外负信用增大；低支持历史若最终答对则可能得到更强正信用。$\beta$ 由数据拟合，不预设其符号。

例如：某失败历史的可用兄弟终答均值为 0.6，目标点秩比参照均值高 0.2，假设 $\beta=0.25$，则基线为 0.65。该轨迹若最终答错，步级项为 −0.65；若另一采样在该基线下答对，步级项为 +0.35。这一例仅说明幅度计算，不是同历史的反事实估计。

基线截断在 $[0,1]$，因此步级项对成功非负、对失败非正。不做组内再中心化或标准差归一化。与硬切半相比，不因 Gold 分半直接丢掉其余兄弟的结局。

### 4.4 如何估计一个全池系数

设 $e_v=Y_v-\bar Y_v$，$d_v$ 为相应秩残差。回归调整先对未截断的线性基线做最小二乘，再在预测时截断：

```math
\widehat\beta=
\frac{\sum_{v\in\mathcal T}d_v e_v}
{\sum_{v\in\mathcal T}d_v^2}.
```

离线审计按家族留一：目标家族完全排除在拟合数据 $\mathcal T$ 外。线上训练是前一步拟合，而不是用本步结局现场拟合本步的系数：

```math
\beta_1=0,\qquad
\beta_{k+1}=
\begin{cases}
\displaystyle\frac{\sum_{v\in\mathcal P_k}d_v e_v}{\sum_{v\in\mathcal P_k}d_v^2},&\sum d_v^2>0,\\
0,&\text{otherwise}.
\end{cases}
```

$\mathcal P_k$ 指第 $k$ 步混合组内具有参照的决策点。实际实现确认相邻步的题目 UID 不相交，逐步写入 `anchor_XX.json`。第一步学习率为零，用于建立 $\beta$ 初值。由于基线只包含其他兄弟的终答，$Y_i$ 不在终答均值中；但同题全轨迹秩、混合组门控和参照可用性依赖本次整体采样结果，因此完整经验算法不具备严格动作无关基线证明。

## 5. 与 Depth、同深度 S2 的统一比较

令 $\mathcal J^D_{i,t}=\{j\ne i:(j,t)\in\mathcal P_x\}$。Depth 只对能到达相同深度的兄弟平均：

```math
b_{i,t}^D=\frac1{|\mathcal J^D_{i,t}|}
\sum_{j\in\mathcal J^D_{i,t}}Y_j,\qquad
A_{i,t}^{D}=Y_i-b_{i,t}^D.
```

同深度 S2 在这批参照上使用深度格内的 Gold 秩及独立拟合的系数：

```math
b_{i,t}^{S2}=
\mathrm{clip}_{[0,1]}
\left(b_{i,t}^D+\widehat\beta_D
\left(q^D_{i,t}
-\frac{\sum_{j\in\mathcal J^D_{i,t}}q^D_{j,t}}{|\mathcal J^D_{i,t}|}\right)\right).
```

S2-free 与 Depth 的差有两个独立来源：

| 方法 | 兄弟参照 | Gold 秩修正 |
| --- | --- | --- |
| Depth | 同深度 | 无 |
| 同深度 S2 | 同深度 | 有 |
| Free-no-Gold | 跨深度、每兄弟一次 | 系数固定 0 |
| S2-free | 跨深度、每兄弟一次 | 有 |

Free-no-Gold 是审计中的分解对照；$\beta=0$ 时 S2-free 退化为 Free-no-Gold，而不必等于 Depth（如果两者参照兄弟集合不同，则均值不同）。Smoke 的同深度单点测试搭建了两臂参照集合恰好相同的情形，故在那一例逐元素一致；不能把该测试外推到全部训练数据。

## 6. 真实行为信用：只写行为词，不覆盖坐标和终答

令 $\Omega_{i,t}$ 是自然生成中第 $t$ 个合格决策点的实际行为词 token 位置，$M_{i,\tau}$ 为原有效策略 token mask。最终 actor 优势：

```math
\boxed{
\widetilde A_{i,\tau}
=M_{i,\tau}\left(
A_i^{\mathrm{B0}}+
\omega\,\mathbf 1[1\le m_x\le7]
\sum_{t:(i,t)\in\mathcal P_x}
\mathbf 1[\tau\in\Omega_{i,t}]\,
A_{i,t}^{\mathrm{step}}
\right),\qquad\omega=1.
}
```

无可用兄弟的点视为零步级项。行为级项加在原 GRPO/B0 之后、零优势压缩之前，不改自然组统计，不增加附加样本，不重写原回报标签。

| 自然 token 区域 | 原优势 | 额外步级项 |
| --- | --- | --- |
| 首轮搜索及预算耗尽之后 | 保留 | 无 |
| Step 编号、分隔符等固定格式 | 保留 | 无 |
| locate / re_examine / fallback / commit / abstain 行为词 | 保留 | 仅当合格并且原 mask 有效时写入 |
| 后续推理内容 | 保留 | 无 |
| grounding 图源与框坐标 | 保留 | 无 |
| 工具回执 | 原 mask | 无 |
| 终答正文 | 保留 | 无 |

S2-free 增强模型根据观察历史选择行为的相对信用；它在现有 Caption v5.1 原生行为头上写 token，因此会同时调节继续/停止和具体继续类别，不是将所有 Continue 动作聚合成严格二元决策头。模型仍用原自然 GRPO 学习框参数、推理和答案。

保持原 actor 裁剪损失及自然有效行归约分母。例如按原 seq-mean 归约，每行有效策略 token 数为 $L_i$，旧策略概率比为 $r_{i,\tau}(\theta)$：

```math
r_{i,\tau}(\theta)=
\exp\left(\log\pi_\theta(a_{i,\tau}\mid h_{i,\tau})
-\log\pi_{\mathrm{old}}(a_{i,\tau}\mid h_{i,\tau})\right).
```

只把原 actor 所用的优势换为上述 $\widetilde A$，保留原 optimizer、clip、KL 等设置；不修改 loss 归约或引入独立 critic。有效策略行本身仍来自 8 条自然轨迹。

## 7. 预测审计：跨深度参照与 Gold 各自带来了什么

### 7.1 审计口径

独立于初期硬分半/S2 筛选面板的 180 个家族，用 B16 采自然 G8 共 1,440 条轨迹。S2-free 的方案选择发生在这批题目结果已经可见之后，因此以下结果仍是探索性回放。对原先未保存的 89 个决策点，在 GPU 上重建真实前缀并补算相同 Gold 打分；不重采自然轨迹。

- 原存：80 个混合家族、2,001 个点。
- 补齐：81 个混合家族有 2,090 个点；S2-free 有参照的 2,087 个点；两法均可计算的配对主集为 80 个家族、2,073 个点。
- 全部 free 参照共 14,598 次，其中不同深度 9,269 次（63.49%）。

定义同一配对点集 $\mathcal C$ 上的预测误差：

```math
\mathrm{MSE}(b)=
\frac1{|\mathcal C|}\sum_{(i,t)\in\mathcal C}(Y_i-b_{i,t})^2.
```

每个方法的系数按家族留一拟合，以各自可用的训练点估计，在共同目标点集上计算平方误差。家族为 bootstrap 单位（5,000 次），区间按重采样后损失和除以点数计算。误差差值为新方法减旧方法，越负越好。

### 7.2 两个增量的配对分解

| 配对比较 | 补齐后 MSE 差 | 家族 bootstrap 95% CI |
| --- | ---: | ---: |
| Free-no-Gold − Depth：跨深度参照 | −0.00655 | [−0.01018, −0.00323] |
| S2-free − Free-no-Gold：固定参照的 Gold 秩修正 | −0.00839 | [−0.01292, −0.00410] |
| **S2-free − Depth** | **−0.01494** | **[−0.02101, −0.00920]** |
| S2-free − 同深度 S2 | −0.00379 | [−0.00749, −0.00013] |

在相同目标点、相同兄弟参照集合上，第二行隔离了 Gold 秩修正的预测增量。第一行的改进来自扩大可用兄弟集合；它不要求 Gold 排序本身能识别有用的下一刀。两项 MSE 差在同集上相加得到完整 free 相对 Depth 的差。

### 7.3 来源与缺点补算敏感性

| 来源 | 家族 / 配对点 | Free − Depth | Free − Free-no-Gold | Free − 同深度 S2 |
| --- | ---: | ---: | ---: | ---: |
| VP | 20 / 421 | −0.02958 | −0.01826 | −0.00922 |
| MME | 20 / 439 | −0.02726 | −0.01266 | −0.00781 |
| ZwZ2 | 40 / 1,213 | −0.00540 | −0.00342 | −0.00044 |
| 全体 | 80 / 2,073 | −0.01494 | −0.00839 | −0.00379 |

完整 free 相对 Depth 的三个来源区间均在零以下；free 相对同深度 S2 的分来源区间均跨零。Gold 秩增量在 VP、MME 的区间不跨零，ZwZ2 区间 [−0.00714,+0.00040] 跨零。

原存 2,001 点上 free 相对 Depth 为 −0.01025 [−0.01466,−0.00600]，固定参照的 Gold 增量 −0.00708 [−0.01120,−0.00296]；free 相对同深度 S2 仅为 −0.00110 [−0.00347,+0.00121]。补齐缺漏点之后最后一项才在 pooled 区间中略低于零。因此较强的依据是**Gold 秩修正确实改善兄弟终答预测**；取消深度格是有数据动机但相对弱的增量。

旧同深度 S2 按原混合组口径达到登记的三项进入条件；按另一种只检查兄弟自身有对有错的 LOO 门控，MSE 差为 −0.00356 [−0.00893,+0.00180]，ZwZ2 反向 +0.00249，未通过原先严格口径。当前已明确采用原始混合组条件作为经验训练算法，允许唯一失败或唯一成功的轨迹获得步级信用。

**研究解释：** MSE 衡量自然轨迹结局预测，不能替代真实策略梯度方差、条件动作因果价值或训练后的准确率。尤其同题全时序秩含焦点后续状态，门控也读取 $Y_i$；这个方案应称为 GiGPO 启发的经验 GRPO 信用构造，而非严格无偏的状态价值估计。Gold 不改变严格终答判分，也不要求在终端推理时提供 Gold。

## 8. 实验设置、行为预检与当前实际运行

| 项目 | S2-free 主臂 | Depth 对照 |
| --- | --- | --- |
| 起点 | 原 4K SFT | 同左 |
| 自然 rollout | 256 题/步，G8，B5，温度 1 | 同左 |
| mask | overturn=0，MASK_TRUNCATED=1 | 同左 |
| 轨迹级 | GRPO + B0（全对启动） | 同左 |
| 步级 | 跨深度参照 + Gold 秩修正 | 同深度参照、无 Gold |
| 行为写入、系数 | 原生行为词、$\omega=1$ | 同左 |
| Gold 额外请求 | 有（前向，不另采轨迹） | 无 |
| 训练计划 | 16 步，四卡 | 16 步，串行 |
| 当前 | 已加载首步 | 已排队 |

实现中 SGR-Readout、FR-LOO、混合成功成本、PBRS、Shadow 等均关闭。Depth/Gold 两臂自然 8×1 不变，视觉塔冻结。从首步开始核对每步 256 组、自然分母、行为写入剂量和原策略 loss。

已用三条真实轨迹核对实际行为词边界（0 基的该轮 token 位置）：

| 自然行为 | 写入位置 | Token IDs |
| --- | --- | --- |
| commit | 6 | 5266 |
| re_examine | 6, 7, 8 | 312, 2702, 19991 |
| fallback | 6 | 32772 |

另有合成 7/8 组预检确认唯一错误轨迹收到行为信用、非行为位置不变；跨深度小例确认 free 可以选到别的深度并让缺同深度兄弟的点获得参照。

启动标签 `s2_free_anchor_sft_20261208_v1`；四卡 GPU 0–3 均已加载（启动回执）。Depth 标签 `depth_free_anchor_sft_20261208_v1`。截至当前提供回执，主臂处于首步，未得到首步完整训练数据、step16 评测或自然 B11 结果。

### 成本和停止条件

线上记录 Gold 评分调用的 GPU 秒（各 worker 的 score_seconds 求和）、实际评分请求数及端到端 step 墙钟。四卡实测比例：

```math
f_{\mathrm{Gold},k}=
\frac{T_{\mathrm{Gold},k}^{\mathrm{GPU}}}
{4\,T_{\mathrm{step},k}^{\mathrm{wall}}}.
```

这是当前工程记账口径。若任一步 $f_{\mathrm{Gold},k}>0.30$ 或任一题源自然合法率低于 95%，记录 protocol_stop 并停止；串行队列需主臂正常完成且无 protocol_stop 才进入 Depth。原训练器梯度和非有限检查保持不变。无额外 rollout 不等于无额外计算，首步实际开销仍待回执。

### Step16 冻结评测

对比 B16 和 Depth，在相同 152 家族 K8 面板及冻结失败历史上测：

- 自然单次正确率、pass@8（均不低于 B16 为自然指标条件），VP-Hard 32 家族配对差单列。
- 已解 36 家族立即正确不少于 28/36，平均新增裁图不高于 B16 + 0.10。
- 相同失败历史下自然采样八次的单次恢复率及成功覆盖；只在与 B16 前缀逐项一致的家族做配对，记录参考不足。
- 两臂相同写入位置和 mask，比较 Gold/跨深度联合改动对策略的增量；再结合本次离线分解判断机制。若需要单独归因 Gold 与跨深度的训练效应，还需要对应训练消融；此次只排 S2-free 和 Depth。

## 9. 总结与证据入口

**构造主线是 B0 解决已解组的停止效率，S2-free 在混合组内通过其他兄弟结局估计当前历史的相对基线，并把局部信用直接加到行为词上。** 初始搜索、框与作答的原 GRPO 信号保留。该方法用自然兄弟作为参照，不需要额外探索枝，也不需要框标注、过程标签或外部 Judge。

以下路径相对本机 `ideaspark_run/condition-continue-credit/`，不将原始训练数据或运行环境上传：

| 内容 | 本地文件 |
| --- | --- |
| 最新实现机会点、跨深度规则 | `soft_anchor_free_step16_20261208/free_features.py` |
| Gold 评分 | `soft_anchor_free_step16_20261208/gold_scores.py` |
| 评分调度、跨步系数、actor 边界 | `soft_anchor_free_step16_20261208/training/anchor_train.py` |
| 补算、配对复核 | `soft_anchor_free_step16_20261208/fill.py`、`compare.py`、`full_pairing.json`、`stored_pairing.json` |
| 训练启动与成本闸门 | `soft_anchor_free_step16_20261208/train16.sh`、`training/install.py`、`queue16.sh`、`launch_observation.txt` |
| 行为 smoke 与 step16 评分 | `soft_anchor_free_step16_20261208/smoke.json`、`score16.py` |
| 同深度历史及独立审计 | `GIGPO_ANCHOR_CONDITIONAL_CONTINUE_20261208.zh.md`（§11）、`soft_anchor_s2_independent_20261208/RESULTS.json` |
