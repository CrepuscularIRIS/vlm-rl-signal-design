# 按轮归一 + 已解态重看成本：设计与实验方案

2026-12-05 · 下一轮实验方案：优先 G+D，A 为同口径基线，G 按资源分阶段消融。不做信念阈值 C 或 A-tok（T）训练。此文记录拟执行顺序，尚未改服务器队列或发车。拟实现与本地代码核对在 `server_code_snapshot_20261205/workbench/T` 上进行，核对通过后再同步到服务器。

依据：长度归一审计、Blackwell 冗余审计、STOP 机制审计、按轮归一方案 CPU 审查与服务器代码快照（本地来源见文末）；[前一轮成功成本 A/B 方案](SUCCESS_COST_GRPO_EXPERIMENT_PLAN_20261204.zh.md)；[Reset overturn-off B11 与 STOP 诊断](../results/FINAL_B11_OVERTURN_UNMASK_20261204.zh.md)。

## 0. 一页结论

- **研究问题：** 主动视觉推理中，RL 带来的冗余观察有多少来自聚合方式造成的决策权重偏差？去掉这部分偏差之后，还剩多少冗余需要靠状态条件化的成本来解决？
- **两处改动：**
  1. **按轮归一（G）**：每一轮决策的训练权重与轨迹轮数、与这一轮的 token 数都无关。保留二值终答奖励，只改变 PPO surrogate 中决策权重。
  2. **已解态重看成本（G+D）**：只在原始 8/8 全对的组里，对密度饱和的重看轮扣固定成本。改目标，但只作用在同题原始八轨全部答对时的密度饱和裁图决策上。D 是几何代理，仍可能有有效读出价值。
- **实现：** 保持 `loss_avg_mode=seq`，D 先在指定轮加局部成本，G 再对每个有效 token 的优势乘正系数。不碰 token 模式，也不碰零优势压缩补丁。
- **不做的：** 信念阈值、token-mean 作主方法、AdaStep/GiGPO 一类步级价值估计、Reset、分叉。原因见 §8。

## 1. 问题与机制证据

| 证据 | 读数 | 来源 |
|---|---|---|
| 已解态不停 | 立即正确 @8：SFT 29/36，Standard 20/36，Mask-off 14/36 | STOP 机制审计 |
| 多出的裁图主要是重看 | Mask-off 比 Standard 多 6,980 刀，其中 D 类净增 5,888 刀，占净差 84.36% | Blackwell 审计 |
| seq-mean 不对称地重罚早答错 | 混合组失败轨迹中，零裁的每 token 负权重是五裁的 12.73 倍；token-mean 下为 1.39 倍 | 长度归一审计 §2 |
| seq-mean 推向多裁 | A 组 step2–23 的裁图推力 $M$：seq +0.3192，token +0.1092（降低 65.79%）；ZwZ2 为 +0.5167 对 +0.2140，22 个非 warmup 步中 seq 全部更高 | 长度归一审计 §1 |
| 剩余推力是真实信号 | ZwZ2 零裁成功 0/44，答对确实需要裁图；MME 零裁正确率 89.47%，token-mean 下推力为负 | 长度归一审计 §1–2 |
| 已解态没有"该停"的梯度 | $Q_{\text{cont}}\approx Q_{\text{stop}}$，续看损害约为 0 | STOP 机制审计 |

所以冗余至少有两个来源：一是聚合方式让决策权重依赖轨迹轮数（可以用信用修正去掉）；二是纯 Y 目标在已解态没有停止的理由（只能改目标）。G 对应第一个来源，G+D 对应第二个。

## 2. G：从原版 GRPO 的归约方式推导按轮归一

### 2.1 原始终答优势与 mask

对题目 x，原始自然组 $\mathcal N_x$ 有八条轨迹，$Y_i\in\{0,1\}$ 是严格终答奖励。$V_x$ 是排除规则后仍参与组统计的成员，$m_x$ 是其数目。A、G、G+D 使用相同 mask：overturn-off 使零预算违规申请以 0 分进入组内比较；生成截断仍被排除。

实际 stock GRPO 使用含自身的均值与样本标准差（不是 LOO）：

```math
\mu_x=\frac{1}{m_x}\sum_{j\in V_x}Y_j,
\qquad
s_x=\sqrt{\frac{1}{m_x-1}\sum_{j\in V_x}(Y_j-\mu_x)^2}.
```

```math
a_i^{\mathrm{base}}=\frac{Y_i-\mu_x}{s_x+10^{-6}}.
```

有效成员不足两条，或全对、全错时，现有包装规则令优势为 0；排除成员也没有有效策略优势。二值奖励下样本方差可化简为

```math
s_x^2=\frac{m_x}{m_x-1}\mu_x(1-\mu_x).
```

例如八条有效轨迹四对四错，均值 0.5，样本标准差为 $\sqrt{2/7}\approx0.53452$，答对轨迹优势约 +0.93541，答错约 −0.93541。标准 GRPO 将这个标量广播到整条轨迹的所有有效策略 token。

### 2.2 助手轮、轨迹长度及共同归一常数

第 i 条轨迹有 $K_i$ 个非空有效助手轮，$\Omega_{i,k}$ 表示第 k 轮有效策略 token 的位置集合，$m_{i,t}$ 为 response mask。定义

```math
\ell_{i,k}=\sum_{t\in\Omega_{i,k}}m_{i,t},\qquad
L_i=\sum_{k=1}^{K_i}\ell_{i,k}.
```

一轮包含 think 与一个动作（grounding 或 answer）；合法保留的 invalid 终止轮也算一轮。工具回执、视觉输入、padding 不计策略 token。正常的 C 裁轨迹一般有 C+1 轮，但代码以实际非空助手 span 为准，不推测边界。

设 S 是本 rollout step 中 response mask 非空的所有序列（**包括零优势但 mask 有效的序列**），定义步级固定的平均轮数：

```math
N_S=\lvert S\rvert,\qquad
\bar K=\frac{1}{N_S}\sum_{i\in S}K_i.
```

再定义 optimizer minibatch b 的有效序列集合 $S_b$、数目 $N_b$ 和有效 token 总量 $T_b=\sum_{i\in S_b}L_i$。实际实现使用 minibatch 的 $N_b$ 和整个 step 的 $\bar K$。二者均按零优势 compaction 之前的有效样本计算，排除全 mask 行。

### 2.3 原版 PPO token loss（保留实际 dual-clip）

令 $\pi_{\mathrm{old}}$ 为采样策略，$\pi_\theta$ 为当前训练策略，$u_{i,t}$ 是采到的 token，$h_{i,t}$ 是其条件上下文。新旧 logprob 差与比率为

```math
z_{i,t}=\log\pi_\theta(u_{i,t}\mid h_{i,t})
-\log\pi_{\mathrm{old}}(u_{i,t}\mid h_{i,t}),
```

```math
\rho_{i,t}=\exp(\mathrm{clip}(z_{i,t},-20,20)),
\qquad
\tilde\rho_{i,t}=\exp(\mathrm{clip}(z_{i,t},\log0.8,\log1.3)).
```

实际 EasyR1 默认 policy loss 使用以下负 surrogate：

```math
q(\rho,\tilde\rho,a)=\max(-\rho a,-\tilde\rho a).
```

```math
\phi(\rho,\tilde\rho,a)=
\begin{cases}
\min(q(\rho,\tilde\rho,a),-ca), & a\lt0,\\
q(\rho,\tilde\rho,a), & a\ge0.
\end{cases}
```

其中 c 是原有 dual-clip 系数（源码配置默认 3，启动时核对与 A 一致）。外部不再加负号，因为 $\phi$ 是直接最小化的 loss。这对应 EasyR1 的 compute_policy_loss 中 pg_loss、pg_loss2、pg_loss3 与 torch.where；A、G、G+D 不改变比率、clip、KL 设置、官方 Y。下文用 $\phi_{i,t}(a)$ 简写。

### 2.4 四种归约方式：单轮信用到底是多少？

先令同轨所有有效 token 均使用 $a_i=a_i^{\mathrm{base}}$。

**A：seq-mean，先除以整轨 token 长度，再平均序列。**

```math
\mathcal L_A^{(b)}=\frac1{N_b}\sum_{i\in S_b}\frac1{L_i}
\sum_{k=1}^{K_i}\sum_{t\in\Omega_{i,k}}\phi_{i,t}(a_i).
```

**T：token-mean，所有有效 token 等权。**

```math
\mathcal L_T^{(b)}=\frac1{T_b}\sum_{i\in S_b}
\sum_{k=1}^{K_i}\sum_{t\in\Omega_{i,k}}\phi_{i,t}(a_i).
```

**TurnWise 型：先平均单轮，再在该轨迹自己的轮数上平均。**

```math
\mathcal L_{\mathrm{TW}}^{(b)}=\frac1{N_b}\sum_{i\in S_b}\frac1{K_i}
\sum_{k=1}^{K_i}\frac1{\ell_{i,k}}
\sum_{t\in\Omega_{i,k}}\phi_{i,t}(a_i).
```

**G：用整个 step 的共同平均轮数替代轨迹自身轮数。**

```math
\mathcal L_G^{(b)}=\frac1{N_b\bar K}\sum_{i\in S_b}
\sum_{k=1}^{K_i}\frac1{\ell_{i,k}}
\sum_{t\in\Omega_{i,k}}\phi_{i,t}(a_i).
```

令 w 表示有效 token 在 loss 中的外部归约系数。把同一轮各 token 的系数乘标量优势 a 后求和，可得到下面的比较（是优势系数，不是实际梯度范数）。

| 归约方式 | 单 token 系数 | 单轮总系数 | 整轨总系数 |
|---|---|---|---|
| A（seq-mean） | $a/(N_b L_i)$ | $a\ell_{i,k}/(N_b L_i)$ | $a/N_b$ |
| T（token-mean） | $a/T_b$ | $a\ell_{i,k}/T_b$ | $a L_i/T_b$ |
| TurnWise 型 | $a/(N_b K_i\ell_{i,k})$ | $a/(N_b K_i)$ | $a/N_b$ |
| **G** | $a/(N_b\bar K\ell_{i,k})$ | **$a/(N_b\bar K)$** | $aK_i/(N_b\bar K)$ |

- A 的每轮系数随整轨 token 长度变化；长轨内又受该轮文本长度影响。
- T 消除整轨分母差异，但一轮写得越长，权重越大。
- TurnWise 型去掉轮长依赖，却仍把每条轨迹固定的总优势分给自身 K 轮。
- **G 同时消除轮长与轨迹自身轮数对每轮系数的影响。** 但整轨总信用随 K 增加。G 保留二值终答奖励、改变 surrogate 归约，不能称原目标的无偏梯度或保证训练一定减少裁图。

这里 TurnWise 型仅指写明的数学归约；具体论文出处与完整方法仍需核对。T 也不是完整 Dr. GRPO。本轮不训练两者。

### 2.5 具体算例：为什么短轨迹错误提交被重罚？

为了单独比较归约，假设两条失败轨迹有相同的原优势 −1。一条直接错误提交，1 轮、60 token；另一条五裁后失败，6 轮，长度分别 80、60、40、50、30、40，总长 300。令示例步的平均轮数为 3.5。

| 轨迹 | A 平均每轮系数（乘 $N_b$） | TurnWise 每轮（乘 $N_b$） | G 每轮（乘 $N_b$） |
|---|---:|---:|---:|
| 零裁、1 轮 | −1.0000 | −1.0000 | −0.2857 |
| 五裁、6 轮 | −0.1667 | −0.1667 | −0.2857 |

从 A/TW 到 G，固定优势下的轮均惩罚比从 6 降到 1。A 的长轨第一轮（80 token）与第五轮（30 token）系数分别为 −0.2667 和 −0.1000（均乘 $N_b$）；G 下都为 −0.2857。

这就是 G 希望修复的短轨失败重罚不对称。它不会额外给早停奖励，只改变终答信用如何进入各决策轮。该例是固定 A 的数学对照，真实样本的优势、clip 和参数 Jacobian 会改变实际梯度。

## 3. D：在成功轨迹中定位到密度饱和的那一轮

### 3.1 G 还缺少什么？

全对组的 stock 优势为零。即便 G 将每轮归约完全对齐，零乘任何系数仍为零。因此 G 自身不创造“证据已经够了还继续看”的成本信号。D 专门为原始八轨全对组中的密度饱和观察增加局部负优势。

### 3.2 密度饱和 D 的严格计算

令 $B_{i,0}$ 为初始概览在原图的区域，后续 j 为成功交付的第 j 张视图。所有执行框都变换至原图坐标：

```math
B_{i,j}=[x^{(1)}_{i,j},y^{(1)}_{i,j},x^{(2)}_{i,j},y^{(2)}_{i,j}],
```

```math
w_{i,j}=x^{(2)}_{i,j}-x^{(1)}_{i,j},\qquad
h_{i,j}=y^{(2)}_{i,j}-y^{(1)}_{i,j}.
```

真实回执的交付宽高为 W、H，视觉处理器网格为 $(1,g^h,g^w)$，patch size 为 p。按 density_cost.flags() 的实际实现，取交付尺寸与网格可表示尺寸较小的一方：

```math
u_{i,j}=\min(W_{i,j},p\,g^w_{i,j}),\qquad
v_{i,j}=\min(H_{i,j},p\,g^h_{i,j}).
```

标称源像素密度为两轴较低的一侧，封顶为 1：

```math
s_{i,j}=\min\left(1,\frac{u_{i,j}}{w_{i,j}},
\frac{v_{i,j}}{h_{i,j}}\right).
```

新视图 j 与**所有密度不低于它的历史视图**比较，不局限上一框：

```math
U_{i,j}=\bigcup_{\substack{0\le r\lt j\\s_{i,r}\ge s_{i,j}}}B_{i,r}.
```

```math
D_{i,j}=\mathbf 1\left[
\mathrm{area}(B_{i,j}\cap U_{i,j})=\mathrm{area}(B_{i,j})
\right].
```

D=1 表示新框完全被历史同等或更高标称密度视图的并集覆盖。实现以有理数比较密度，将相交矩形在 x 边界分段、计算各条带 y 区间并集面积；覆盖允许由多个旧窗共同提供。没有额外 IoU、信念阈值、目标框标签或外部 Judge。只计算实际交付回执，未成功交付的请求无 D。

**算例：** 假设原图 3200×1600、概览 1600×800，密度 0.5；有效显示尺寸等于例中的显示尺寸。

| 实际新窗 | 源宽高 | 有效显示宽高 | 密度 | D | 解释 |
|---|---|---|---:|---:|---|
| 首裁 A | 800×400 | 800×400 | 1 | 0 | 概览只有 0.5 密度 |
| A 内再次放大 | 400×200 | 800×400 | 1 | 1 | A 已完全覆盖且源密度为 1 |
| A 外新的区域 | 800×400 | 800×400 | 1 | 0 | 该区只有低清概览，获得新密度覆盖 |

D 是密度饱和代理，并非严格 Blackwell 可重建证书。回宽视图若密度与概览一致，也可能 D=1；不能仅从 D 断言无有效读出价值。既有独立 D=1 的 44 个合法 F4 前后配对正确率增加 2.84pp（95% 区间 −4.55 至 +10.80pp），训练源 20 对增加 6.25pp。因此需用恢复、正确率及预算曲线验收局部成本。

### 3.3 局部优势与原始 8/8 全对门控

将每个成功交付的第 j 张裁图映射回发出该请求的助手轮 $k(i,j)$。第 k 轮的 D 标记为

```math
d_{i,k}=\sum_{j=1}^{C_i}D_{i,j}\,\mathbf 1[k(i,j)=k],
\qquad d_{i,k}\in\{0,1\}.
```

每轮最多一次裁图，终答或未交付请求的轮均为 0。原始全对门控为

```math
g_x=\prod_{j\in\mathcal N_x}Y_j
=\mathbf 1\left[\sum_{j\in\mathcal N_x}Y_j=8\right].
```

强调原始 8 条而非过滤后的有效成员；任一条原样本失败，D 整组关闭。原始 8/8 是有限样本的题级成功条件，不等于每个中间历史已充分。

成本尺度沿用上一轮固定值，不做 sweep：

```math
\alpha=\frac{1}{2\sqrt8\,C_{\max}},\qquad
C_{\max}=5,\qquad \alpha=0.0353553.
```

局部轮优势：

```math
a_{i,k}^{G+D}=a_i^{\mathrm{base}}-\alpha g_xd_{i,k}.
```

| 原始组别／当前轮 | 原 GRPO 优势 | D 修正 | 最终轮优势 |
|---|---|---|---|
| 混合组：任意轮 | 按 Y 正负 | 0 | 原 stock |
| 全错组：任意轮 | 0 | 0 | 0 |
| 原始全对：D=0、终答或未交付请求 | 0 | 0 | 0 |
| 原始全对：D=1 的裁图轮 | 0 | $-\alpha$ | $-\alpha$ |

D 不改官方 Y、不重新做均值和标准差、不中心化成本，直接对指定轮的有效助手 token 减 α。其它取证轮及终答不获得这项扣分；也不额外给 STOP token 正奖励。这与之前 B 的整轨中心化成本不同。

### 3.4 合并 G+D：实际送入 actor 的公式

保持 actor 的 seq-mean，不改原 optimizer minibatch 分割。对第 k 轮每个有效 token，把局部优势乘正缩放系数

```math
f_{i,k}=\frac{L_i}{\ell_{i,k}\bar K}\gt0.
```

**最终的实际优势张量：**

```math
A_{i,t}^{\mathrm{actor}}
=\frac{L_i}{\ell_{i,k(t)}\bar K}
\left[a_i^{\mathrm{base}}-\alpha g_xd_{i,k(t)}\right],
\qquad m_{i,t}=1.
```

若 mask 为 0，则实际优势直接置 0，不需要求轮索引。G 令 α 项为 0；A 既不扣 D 也不缩放。

**为何乘 advantage 就足够？** 对固定比率、任意正缩放 f，原 PPO 的 max/min 运算对优势是正齐次的：

```math
q(\rho,\tilde\rho,fa)
=\max(-\rho fa,-\tilde\rho fa)=f q(\rho,\tilde\rho,a).
```

```math
\phi(\rho,\tilde\rho,fa)=f\phi(\rho,\tilde\rho,a),
\qquad f\gt0.
```

正缩放保持优势正负，从而 dual-clip 的分支也不改变。代回原 seq-mean，得到：

```math
\begin{aligned}
\mathcal L_{G+D}^{(b)}
&=\frac1{N_b}\sum_{i\in S_b}\frac1{L_i}
  \sum_k\sum_{t\in\Omega_{i,k}}
  \phi_{i,t}(f_{i,k}a_{i,k}^{G+D})\\
&=\frac1{N_b}\sum_{i\in S_b}\frac1{L_i}
  \sum_k\frac{L_i}{\ell_{i,k}\bar K}
  \sum_{t\in\Omega_{i,k}}\phi_{i,t}(a_{i,k}^{G+D})\\
&=\frac1{N_b\bar K}\sum_{i\in S_b}\sum_{k=1}^{K_i}
  \frac1{\ell_{i,k}}
  \sum_{t\in\Omega_{i,k}}
  \phi_{i,t}(a_i^{\mathrm{base}}-\alpha g_xd_{i,k}).
\end{aligned}
```

L 正好抵消。等价性针对实际 minibatch 中的策略 loss（浮点与数值保护误差除外），不是整个 rollout batch 都严格同一轮平均，也不是无偏性证明。

在全对组的 D 轮，累加该轮所有有效 token 的优势系数得到

```math
\frac1{N_b L_i}\sum_{t\in\Omega_{i,k}}A_{i,t}^{\mathrm{actor}}
=-\frac{\alpha}{N_b\bar K}.
```

这意味着 D 的局部负信用系数不依赖该轮文本的长短。

### 3.5 算例：正确轨迹只扣第二轮

假设原始组八条全部正确；其中一条轨迹为首裁、重看、终答三轮，长度 80、100、60，总长 L=240，当前步 $\bar K=3.5$。第 2 轮满足 D，另两轮不满足。

| 助手轮 | token 数 | D | 原优势 | D 后轮优势 | 缩放 f | actor token 优势 |
|---|---:|---:|---:|---:|---:|---:|
| 首次有效取证 | 80 | 0 | 0 | 0 | 0.857143 | 0 |
| 密度饱和重看 | 100 | 1 | 0 | −0.0353553 | 0.685714 | −0.0242436 |
| 正确终答 | 60 | 0 | 0 | 0 | 1.142857 | 0 |

第 2 轮含原 seq-mean 除数 L 的总优势系数（尚未乘 $1/N_b$）为

```math
\frac{100(-0.0242436)}{240}\approx
-\frac{0.0353553}{3.5}=-0.0101015.
```

如果第 2 轮写成 200 token，总长变为 340；使用相同 $\bar K$ 时仍有相同的单轮总系数 −0.0101015。只有第二轮承担 D 成本。

反过来，若组内任何一条原始轨迹失败，g=0，D 全部关闭，G 仅根据原二值奖励的 stock 优势缩放各轮。首裁、终答、必要继续均不会接收到 D 的局部扣分；但 G 的信用重权、共享参数的泛化仍需难题护栏实测。

### 3.6 对应代码、分母及验收恒等式

实际 workbench 候选接口对应：

| 顺序 | 模块 | 公式操作 |
|---|---|---|
| 1 | stock GRPO 包装 | 原始 Y、原 mask、有效成员均值和样本标准差 |
| 2 | density_cost.flags() / metadata() | 真实回执中执行窗、显示尺寸、grid、D 标记及助手/回执 spans |
| 3 | density_cost.apply() | 原始八轨全对门控，并对 D 轮有效策略 token 减 α |
| 4 | turn_norm.layouts() / scale_row() | 计算压缩前有效序列的 $K_i,\bar K,L_i,\ell_{i,k}$，按实际 span 正缩放 |
| 5 | 原 actor | 同步 advantages/returns 后做零优势压缩，保留原 minibatch 全 rank 分母和 seq-mean dual-clip |

压缩之前由所有 rank 的有效序列数求和得到 $N_b$；零优势有效样本仍计入分母。G 的正缩放不激活零优势；D 会主动激活全对组中的 D 轮，但不应新增 optimizer minibatch 或悄然改变分母。

启动前按每条轨迹每一轮验收：

```math
\frac1{L_i}\sum_{t\in\Omega_{i,k}}A_{i,t}^{\mathrm{actor}}
=\frac{a_{i,k}^{G+D}}{\bar K}.
```

同时核对所有有效 token 恰属于一个助手 span、回执和 padding 的 mask 不变、最后作答及保留 invalid 轮均纳入、G/D 都关闭时同一批数据逐元素等于 A。需要检查正负优势 dual-clip 正齐次性、跨 rank 与微批的原始分母、零优势压缩前后 loss/梯度等价、全 mask 及尾批边界。真实第 2 步仍需有限非零更新、视觉冻结及实际开关验收；这里的公式不替代 GPU 运行验收。

## 4. 信用分配在这里做的是什么

信用分配没有被放弃，而是收敛成两件更直接的事：

1. **决策之间的权重分配（G）。** 在同等标量优势下令不同轨迹的每轮权重相同，取消 seq-mean/TurnWise 的轮数相关稀释。G 改的是 surrogate 的信用权重，保留原 Y 奖励，不保证无偏或策略不变；长轨迹的总绝对信用随轮数增加。是否减少裁图由 A/G 对照决定。
2. **可识别的冗余决策上的局部信用（D）。** 在原始八轨全对组里，把成本精确地落在 D 类重看的那一轮上，而不是广播给整条轨迹。

**没有做**的是"估计每一步的价值差"（$Q-V$ 一类）。两级方差分解测得决策方差比例 ρ≈0.11、区间含 0，同一历史下这一步怎么选只解释约一成的结果方差，因此基于估计的局部信用在这一预检中受到下游噪声限制；本轮不引入该额外估计。

## 5. 代码改动（`workbench/T`）

| # | 文件 | 改动 | 验收 |
|---|---|---|---|
| 1 | `density_cost.py`（`metadata`） | 记录所有助手轮的 span，包括最后的作答轮；旧版只记录了成功裁图请求轮；本地 workbench 已有候选 span 实现，待完整验收 | 断言：每个有效策略 token 恰好属于一个助手 span；span 数等于 $K_i$ |
| 2 | 本地候选 `turn_norm.py` | 按 §3.4 重缩放优势；$\bar K$ 用本步保留轨迹计算；开关 `CAPTION_TURN_NORM=1` | 每轮总权重 $\sum_{t\in k}A'_{i,t}/L_i=A_{i,t}/\bar K$，误差小于 1e-6 |
| 3 | `update_ledger.py` | 顺序：stock 优势 → `density_cost.apply`（G+D 时扣成本，G 时只记录）→ `turn_norm.apply` → 零优势压缩 | 开关全关时与 A 逐元素一致 |
| 4 | `launch_arm.sh` | 去掉 `worker.actor.loss_avg_mode=token`，保持 seq；G 组 `CAPTION_TURN_NORM=1 CAPTION_DENSITY_COST=0`，G+D 组两者都为 1 | A→G 只开按轮归一；G→G+D 只开密度成本，其他设置一致 |
| 5 | `stage_gate.py` | 第 2 步回执写明 turn-norm 与 density-cost 的实际开关值；G+D 第 2 步激活组为 0 时报错（沿用现有逻辑） | 回执字段齐全 |
| 6 | 账本 | `cost_rollouts.jsonl` 增加每轮 $\ell_{i,k}$、$K_i$、$\bar K$、缩放系数 | 可离线逐轮复算 |

**离线核对（启动前必须通过）：**
- 用 CARE 审计中已保存的 256 条真实轨迹，重放 span 与缩放：同标量优势下每轮总权重相同，所有有效 token 都被覆盖，回执 token 的 mask 不变。还需核对实际 actor 跨微批、跨 rank 的分母及 compaction 等价性；第 2 步验收须有真实有限非零更新、视觉冻结不变。
- 开关全关时，优势与 A 的 stock 输出逐元素一致。
- G+D 中被扣成本的 token 只出现在 D 轮，且原优势为 0。

## 6. 实验

### 6.1 组别

| 组 | 配置 | 回答的问题 | 状态 |
|---|---|---|---|
| A | Standard GRPO + overturn-off，seq-mean | 基线 | 在跑 |
| B | A + 全对组整轨成本 | 参照：整轨成本 | 在跑 |
| **G** | A + 按轮归一 | RQ1：去掉轮数偏差后，冗余减少多少 | 拟排队，替换 T |
| **G+D** | G + 已解态重看成本 | RQ2：去偏后还剩多少冗余需要条件成本（主方法） | 拟优先排队，替换 C |

其余设置与 A 完全相同：4K SFT 起点、题流与 seed、B5、51 步、temperature 1.0、lr 1e-6（第 1 步零学习率）、clip 0.2/0.3、冻结视觉塔、`MASK_TRUNCATED=1`、`CAPTION_MASK_OVERTURN=0`、`CAPTION_EXCLUDE_GROUP_STATS=1`、`CAPTION_SKIP_ZERO_ADV=1`。

### 6.2 实验优先级与队列（拟执行）

4 张卡上训练和评测不能默认完全并行。最少新增一个完整训练，即 G+D；A 已在跑。其余按时间从后向前删减。

| 优先级 | 实验 | 4 卡估时 | 用途 |
|---|---|---|---|
| 必须 | A 跑满 51 步 + B11 | 已在跑 | 同 mask 的标准基线 |
| 必须 | G+D 跑满 51 步 + B11 | 约 15 小时，另加评测 | 主方法 |
| 应该做 | G 跑到 step16 + 同套诊断 | 约 5 小时 | 用训练消融验证按轮归一的贡献 |
| 可选 | G 续跑到 step51 + B11 | 再约 10 小时，另加评测 | 完成对 D 的同训练步归因 |
| 可选 | B 跑满 51 步 | 已在跑 | 整轨成功成本参照 |
| 不做 | token-mean T、TurnWise、信念阈值 C | — | 用已有 CPU 权重回放替代，不新增训练 |

- A、G+D 为主结果；step16 只做伤害筛查，不选唯一赢家。G 若做 step16，与 A 和 G+D 的 step16 同面板比较。
- 伤害筛查：相对 A 同步 step16，K8 pass@8 下降超过 3pp，或共同未解家族恢复覆盖下降；触发则停该组汇报，不将其宣称为有效方法。A 照常跑满。
- 152 个 F4/K8 家族用于 step16 伤害筛查，最终主结果为 B11 九榜；G+D step51 加 F4/K8、CBMT v2。G 若跑满，同样评测。
- 若只完成 A 和 G+D，能够报告组合方法相对 A 的端到端差；不能从这两臂分离 G 和 D 各自的提升。G step16 只能支持相同步数的消融，不冒充 step51 归因。
- 以上是优先级与拟排队方案；本次发布不操作服务器队列或 GPU。

### 6.3 不需要 GPU、马上可做的分析

在 A 已有的训练账本上（`cost_rollouts.jsonl`，step 2 起），分别按 seq-mean、token-mean、TurnWise、本方案四种权重计算：

- 裁图推力 $M=\sum_i w_{i}\,A_i\,(C_i-\bar C)$，按题源分开；
- 混合组失败轨迹中"零裁失败对五裁失败"的每轮权重比。

理论上固定同一 A 和 batch 时，seq-mean/TurnWise 的平均每轮系数比为 6，G 为 1；token-mean 仍随轮长。现有 CPU 审查已按 A step2–23 的 45,028 有效行、5,632 组复算（协议 C+1 近似 K，invalid 轮数为推断）：

| 口径 | seq | token | TurnWise | G |
|---|---:|---:|---:|---:|
| 全体裁图推力（平均轮权重代理） | 0.33953 | 0.12484 | 0.33953 | 0.10920 |
| ZwZ2 | 0.53435 | 0.22954 | 0.53435 | 0.21401 |
| MME | 0.02379 | −0.03734 | 0.02379 | −0.03986 |
| VP | −0.24070 | −0.19499 | −0.24070 | −0.22496 |
| 混合组零裁失败 / 五裁失败经验轮均权重比 | 8.280 | 0.996 | 8.280 | 1.385 |

实际 A 值和样本构成不同，经验比不等于固定优势理论比。G 与 token 的轮均代理接近，CPU 数据支持去掉轮数依赖的研究动机，并不证明 G 的真实训练效果优于 token 或 TurnWise。

## 7. 评测与判定

**主指标（G+D 对 A 为必须；有 G 同步检查点时报告 G 对 A、G+D 对 G 的配对差）：**
- 已解态立即正确 @8（SFT 原生定义的 36 个家族），CBMT v2 共同已解状态的立即正确 @8；
- 平均新增裁图；D 类重看占全部裁图的比例（B11 与 F4/K8 上都报告）。

**护栏：**
- 恢复率与恢复覆盖 @8（共同未解家族）、续看损害、合法完成率、零预算请求；
- K8 pass@8（下降不超过 2pp）；
- 正确率-预算曲线（新增裁图上限 0/1/2/4）；
- 自然 B11 九榜 Macro / Micro 的配对差及 bootstrap 区间，HR4K/HR8K 单列。

**判定：**

| 结果 | 结论 |
|---|---|
| G 相对 A 裁图下降、D 比例下降、护栏不触发 | 轮数偏差是冗余的一个来源，修正信用即可部分消除 |
| G+D 相对 G 已解态立即正确上升、D 比例进一步下降、护栏不触发 | 去偏后剩余的冗余集中在已解态，条件成本有效 |
| G 几乎不变，G+D 有效 | 冗余主要来自目标本身，聚合偏差贡献小 |
| 任一组裁图下降但恢复或 K8 下降 | 削减伤到了探索，不调 α 补救，回到设计层面讨论 |
| B11 Macro 差在约 0.5pp 噪声以内 | 仅报告观测差及配对区间；只有满足预设损害容忍条件才能作不劣结论 |

## 8. 不做的部分及原因

| 项 | 原因 |
|---|---|
| 信念阈值 C | 独立样本处于天花板；首次越过阈值后，6/125 次又跌回阈值以下；`prompt_logprobs` 跳过 prefix cache。gold 似然保留为 Testbed 里的状态诊断（区分已解与未解，AUC 0.95–0.999） |
| token-mean 作主方法 | 轮长依赖仍在，长推理轮权重偏大；只保留 CPU 账本参照，本轮不训练 |
| Dr. GRPO 的去 std 归一 | 改变不同难度题之间的权重，与本问题无关；同时改会无法归因 |
| 步级价值估计（GiGPO、AdaStep、CARE） | ρ≈0.11，决策信号弱；AdaStep 在 $N_s=8$ 下 77% 回退；Fork-CARE 未过 G2 |
| Reset、分叉 | 自然错误多在第 2–5 裁之后；h₁ Reset 在 STOP 之外没有净提升；分叉增加采样且决策信号弱 |
| 严格 Blackwell 冗余 R 作成本 | 训练源上几乎为 0（0.24%、0%），太稀 |

## 9. 风险

- **新颖性：** 长度偏置由 Dr. GRPO 提出，按轮归一已有 TurnWise。本方案能主张的是：多轮工具调用中，轮数依赖的权重可能导致"早答错被不对称重罚"，进而造成观察膨胀；用全批常数轮数修正这一点；再把剩余冗余定位到已解态的重看。写作前需查重。
- **效应量：** 若 G 和 G+D 的 B11 差异都在噪声内，论文定位为效率工作，主结论落在裁图数、D 类比例和已解态及时停止上。
- **α 的尺度：** 按轮归一后，成本项在每轮上的力度与 seq 下的 B 不同，两者不能直接按 α 比较。
- **共享参数泛化：** 已解题上学到的"少重看"可能泛化到难题，靠恢复与预算曲线护栏监测。

## 10. 原始资料与当前状态

当前最新计划以 §6.2 为准，取代此前 C（信念阈值）及 T 的训练安排。A/B 仍是既有运行，本次不更改。按用户提供的发布状态，服务器尚未发车 G+D；代码及队列须待独立验收后同步。

本地参考资料均位于 `ideaspark_run/condition-continue-credit/`：

- `length_normalization_audit_20261205/REPORT.zh.md`：同一 A 训练账本中的 seq/token 归约投影与早答失败权重。
- `turn_norm_review_20261205/REVIEW.zh.md`：公式与实际 minibatch 分母、四种归约 CPU 复算、启动验收限制。
- `blackwell_redundancy_audit_20261204/REPORT.zh.md`：密度 D 与严格可重建 R 的区分、B11 和 F4 回放。
- `stop_mechanism_audit_20261204/REPORT.zh.md`：已解态与多轮 CBMT 停止诊断。
- `server_code_snapshot_20261205/README.zh.md`：服务器只读代码快照和本地预检范围；workbench 为本地候选实现，非远端部署证明。
