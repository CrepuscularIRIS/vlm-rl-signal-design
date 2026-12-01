# 经典理论重构工作包 R1-A

## 共享采样下的组内比较、终奖信用与颗粒度

**本轮最值得深入的两个框架是：Hoeffding 的对称统计与 U-statistics，以及条件期望投影与 Doob 鞅。** 前者准确对应“同一生成机制产生多个样本”；后者准确对应“随着动作和观察发生，终奖的条件预测如何变化”。

它们不能免费恢复每一步的因果必要性。结构因果模型、Blackwell 实验比较和半马尔可夫时间抽象，分别用于约束“必要性”“信息价值”和“颗粒度变化”的含义。

可编辑完整版已整理：经典理论重构工作包 R1-A 组内比较 信用分配与颗粒度。正文与公式已回读核对；页面视觉排版未单独预览。下面给出完整论证。

全文区分三类结论：

- **原理论**：经典来源中的定义与性质。

- **本场景推导**：在明确假设下，针对当前视觉 Agent 推导的公式。

- **待验证**：尚不能由这些性质推出的实际学习收益。

---

# 一、经典理论候选比较

## 1. 先广泛召回，再按结构筛选

本轮召回了以下建模路线：对称统计与 U-statistics、条件控制变量与 Rao–Blackwell 化、鞅与逐步预测、实验的信息比较、成对胜负模型、战略博弈、合作价值分摊、结构因果、时间抽象、资格迹，以及势函数奖励变换。

最终保留五个框架。**U-statistics 与鞅同属概率统计传统，不把它们重复计算为跨域。** 此外，统计决策、结构因果逻辑和随机控制分别改变了比较对象、反事实语义和动态决策单位，具有实质区别。

| 框架 | 原来真正处理的困难 | 主要对应 | 保留的结构理由 | 最重要的边界 |
| --- | --- | --- | --- | --- |
| Hoeffding U-statistics | 大量样本组合互相重叠，怎样估计总体量及计算方差 | A1 | 组内比较正是共享分布下的对称统计 | 不自动产生时间信用 |
| 条件投影与 Doob 鞅 | 信息逐步增加，怎样组织一致的条件预测 | A2、A3 | 能区分动作选择、观察创新及颗粒度细化 | 预测更新不等于因果必要性 |
| Blackwell 实验比较 | 什么意义下一个实验比另一个更有信息 | A2、A3 | 用可达到的决策风险定义信息价值 | 最优决策者的保证不等于固定 policy 的收益 |
| Halpern–Pearl 结构因果 | 冗余、备用路径与抢先作用下，什么构成实际原因 | A2 | 分开来源、触发、必要性和时间顺序 | 日志与终奖通常不足以识别反事实 |
| Options / semi-MDP | 一个动作持续多步且内部依赖观察，怎样保持动态决策语义 | A3 | 区分重新分段、改变时间尺度和改变策略类 | 事后切出的段落不自动成为 option |

几条没有进入主框架的路线，需要说明淘汰理由。

**成对胜负模型**首先需要稳定的比较对象及其参数；这里的 rollout 是同一分布产生的一次性样本，核心问题不是估计不同“选手”的能力。

**战略博弈**缺少真实对应：没有各自可调整的策略，没有对手行为改变生成环境的机制，也没有独立玩家的效用优化。组均值造成的统计耦合，不足以建立这些对象。

**合作价值分摊**可以作为成分归因语言，但必须先定义联盟价值。Shapley 的 [1952 年 RAND 原始报告](https://www.rand.org/pubs/papers/P295.html?utm_source=chatgpt.com)及[1953 年同名书章](https://doi.org/10.1515/9781400881970-018)已核对作者、题名和年份；本轮未取得可读的扫描正文，不声称核过其公理证明。[RAND+1](https://www.rand.org/pubs/papers/P295.html?utm_source=chatgpt.com)

对当前任务，若人为定义

```math
v(S)=\sum_{i\in S}R_i,
```

仍然只是可加奖励；若定义

```math
v(S)=\max_{i\in S}R_i,
```

则已经转成“组内至少一个成功”的价值结构。两者都不能从原本的单次回答正确率目标自然推出真实多智能体博弈。

**资格迹**可以安排时间上的梯度追踪，但不能仅凭时间距离识别必要性。**势函数变换**则留作后面的守恒与最优策略审查，不把它当成新增信用的来源。

---

## 2. 框架一：Hoeffding 的 U-statistics

### 原始来源与阅读层级

Wassily Hoeffding，1948：

**A Class of Statistics with Asymptotically Normal Distribution**，*The Annals of Mathematical Statistics*，19(3):293–325。

- [原刊 DOI](https://doi.org/10.1214/aoms/1177730196)

- [出版社重印的原文前两页](https://page-one.springer.com/pdf/preview/10.1007/978-1-4612-0919-5_20?utm_source=chatgpt.com)

**本轮直接读到原文重印的前两页**，包括摘要、定义及下一节开头；没有取得原刊完整正文，未直读其方差证明。下文的有限样本公式会针对本场景独立推导。原文明确以独立观测构成的组合统计量为对象，并研究其无偏性、方差和分布。[page-one.springer.com](https://page-one.springer.com/pdf/preview/10.1007/978-1-4612-0919-5_20?utm_source=chatgpt.com)

### 原困难 → 数学重构 → 关键性质

困难在于：一个估计量可能由许多样本对或样本三元组组成，但这些组合共享观测，不能当成相互独立的数据。

重构为对称核的平均。对独立同分布的 $`Z_1,\ldots,Z_G`$，定义

```math
U_G=\binom G2^{-1}\sum_{i<j}h(Z_i,Z_j).
```

若 $`h`$ 对称、可积，则它无偏估计

```math
\mathbb E[h(Z,Z')],
```

其中 $`Z,Z'`$ 独立同分布。有限二阶矩进一步允许计算共享样本造成的协方差。

### 映射到当前问题

把**完整 rollout**作为一个 $`Z_i`$，把奖励和 score 的组内差异放入核。

这允许单条轨迹内的观察、推理、工具动作高度依赖。要求的是：给定图像 $`x`$ 和固定参数 $`\theta`$ 后，完整轨迹之间独立。

### 哪里不对应，额外得到什么

它没有“玩家”，也没有证据必要性的语义。

如果只是把 $`R_i-\bar R`$ 改写成 pairwise difference，确实只是代数改名。真正有用的是：

- 精确计算自含组均值的缩放；

- 区分共享参数、统计耦合和真实跨轨迹依赖；

- 计算重叠 pair 的有效信息量；

- 明确条件 baseline 的合法依赖范围。

---

## 3. 框架二：条件投影与 Doob 鞅

### 原始来源与阅读层级

J. L. Doob，1951：

**Continuous Parameter Martingales**，*Proceedings of the Second Berkeley Symposium on Mathematical Statistics and Probability*，269–277。

- [作者原始论文](https://digicoll.lib.berkeley.edu/record/112761/files/math_s2_article-20.pdf?utm_source=chatgpt.com)

**本轮取得可读原文，核读了定义及用未来事件的条件概率构造鞅的例子。** 更早的 1940 年论文 **Regularity Properties of Certain Families of Chance Variables** 的作者、年份、卷页已核，[AMS 原刊入口](https://www.ams.org/journals/tran/1940-047-03/S0002-9947-1940-0002052-6/S0002-9947-1940-0002052-6.pdf)访问失败，不能标为正文已读。[digicoll.lib.berkeley.edu+1](https://digicoll.lib.berkeley.edu/record/112761/files/math_s2_article-20.pdf?utm_source=chatgpt.com)

### 原困难 → 数学重构 → 关键性质

原困难是：随机过程的增量未必独立，却可能仍有一致的条件预测结构。

用递增信息集合表示已经知道什么：

```math
\mathcal F_0\subseteq\cdots\subseteq\mathcal F_K.
```

对平方可积终值 $`R`$，定义

```math
M_k=\mathbb E[R\mid\mathcal F_k],
\qquad
D_k=M_k-M_{k-1}.
```

塔式法则给出

```math
\mathbb E[D_k\mid\mathcal F_{k-1}]=0.
```

在有限离散时间下，这些增量两两正交；条件期望还是平方损失下的最优可测预测。本文使用的离散版本将在模型二自证，不把视觉 Agent 的信用结论归给原论文。

### 映射到当前问题

动作被选中、工具观察到达、推理文本生成、最终反馈揭示，是不同事件。它们对应不同的信息集合扩张。

### 哪里不对应，额外得到什么

$`D_k`$ 是**按指定揭示顺序分配的预测修正**，可以正也可以负，不是必要性分数。

相较任意 return decomposition，它增加了三种约束：

- 只能使用什么信息；

- 哪些增量条件均值为零；

- 细化或合并后哪些量保持不变。

精确的动作增量会回到优势函数。重要的是推导清楚这种等价及其边界，而不是重新命名。

---

## 4. 框架三：Blackwell 的实验比较

### 原始来源与阅读层级

David Blackwell，1951：

**Comparison of Experiments**，*Second Berkeley Symposium*，93–102。

- [原文](https://digicoll.lib.berkeley.edu/nanna/record/112749/files/math_s2_article-08.pdf?registerDownload=1&version=1&withMetadata=0&withWatermark=0&utm_source=chatgpt.com)

**本轮取得全文可读文本，核读定义、可达风险和随机核比较部分。** 会议在 1950 年举行，出版年是 1951 年。

1953 年的 **Equivalent Comparisons of Experiments**，*Annals of Mathematical Statistics* 24(2):265–272，[原刊 DOI](https://doi.org/10.1214/aoms/1177729032)，本轮只核到元数据和原摘要转录，未核正文。以下只使用可以直接解释的随机核充分方向。[digicoll.lib.berkeley.edu+1](https://digicoll.lib.berkeley.edu/nanna/record/112749/files/math_s2_article-08.pdf?registerDownload=1&version=1&withMetadata=0&withWatermark=0&utm_source=chatgpt.com)

### 原困难 → 数学重构 → 关键性质

“哪个实验信息更多”不能仅靠某个估计量的方差判断，需要问它能支持哪些决策。

设未知状态为 $`Y`$，实验产生信号 $`Z`$，决策规则根据 $`Z`$ 选择答案，损失为 $`\ell`$。若较弱信号 $`W`$ 可由 $`Z`$ 经一个不依赖真实状态的随机核 $`K`$ 模拟：

```math
P_W(w\mid y)=\sum_zP_Z(z\mid y)K(w\mid z),
```

则使用 $`Z`$ 的决策者可以先模拟 $`W`$，再采用原来的决策规则。因此

```math
\inf_\delta \mathbb E[\ell(Y,\delta(Z))]
\le
\inf_\eta \mathbb E[\ell(Y,\eta(W))].
```

关键条件是允许采用相应决策规则，包括忽略额外信息。原文用可达到的风险集合建立这种比较。[digicoll.lib.berkeley.edu](https://digicoll.lib.berkeley.edu/nanna/record/112749/files/math_s2_article-08.pdf?registerDownload=1&version=1&withMetadata=0&withWatermark=0&utm_source=chatgpt.com)

### 映射与限制

观察对应信号，答案对应决策，正确性对应损失的补。

但非负的是**允许优化的决策规则的事前信息价值**，不是每次 crop 都应该获得正奖励。固定有限模型可能被更多上下文干扰；两个 crop 也未必存在信息退化次序。

尤其是：如果完整图像已经数学上可用，确定性 crop 不是新增外部信息。它可能改善受限计算者的处理能力，却不能直接套用“全信息最优决策者获得新信息”的保证。

### 多得到什么

它为“证据价值”提供了决策标准，排除简单奖励工具调用数、图像细节数或预测信心的做法。但它不提供免费的最优决策器，所以适合作为约束框架，不直接作为轻量奖励计算器。

---

## 5. 框架四：结构因果模型与实际因果

### 原始来源与阅读层级

Joseph Y. Halpern、Judea Pearl，2005：

**Causes and Explanations: A Structural-Model Approach. Part I: Causes**，*The British Journal for the Philosophy of Science* 56(4):843–887。

- [作者全文](https://www.cs.cornell.edu/home/halpern/papers/actcaus.pdf?utm_source=chatgpt.com)

**本轮直接读到结构模型、干预、递归模型及 §3 的 AC1–AC3。** 采用这一版本的定义，不混合不同修订版本。[cs.cornell.edu+1](https://www.cs.cornell.edu/home/halpern/papers/actcaus.pdf?utm_source=chatgpt.com)

### 原困难 → 数学重构 → 关键性质

先后和相关不足以定义实际原因；备用来源、冗余和抢先作用也使简单的实际世界 but-for 测试不够。

结构方程为

```math
V_j=f_j(\mathrm{Pa}_j,U_j).
```

干预 $`\operatorname{do}(X=x')`$ 替换 $`X`$ 的生成方程。实际因果定义要求：事实成立；在规定的 contingency 下出现依赖并满足恢复稳定性；候选原因满足最小性。无环模型在给定外生背景下具有唯一解。

### 映射到当前 Agent

可以写为

```math
A_t=f_\theta(H_t,U_t),\qquad
O_t=g(x,A_t,\xi_t),
```

```math
H_{t+1}=\operatorname{Append}(H_t,A_t,O_t),
\qquad
R=\mathbf1\{D=y\}.
```

至少需要四类不同关系：

| 关系 | 回答的问题 | 不能直接推出 |
| --- | --- | --- |
| 时间顺序 | 哪个事件先发生 | 先发生者有用 |
| 信息来源 | 数据来自哪个图像区域或前序内容 | 删除来源一定失败 |
| 控制触发 | 哪个命令启动工具、分支或终止 | 触发者提供最多证据 |
| 因果必要性 | 在指定干预和背景下，改变它是否改变结果 | 它具有最大预测增量 |

**本场景说明例：**

```math
L=E,\qquad R=E\,T.
```

实际 $`E=L=T=1`$。其中 $`E`$ 是证据来源，$`T`$ 是必要触发条件；$`L`$ 虽然与成功相关，但结果方程不使用它，干预 $`L`$ 不改变 $`R`$。

如果真实 Agent 会使用 $`L`$，方程就必须改写。不能因为文本看似复述，就断言它没有作用。

### 多得到什么，代价是什么

在正确的无环模型中，如果某步骤到 $`R`$ 没有有向路径，干预它不会改变 $`R`$。这是真正的 dummy 判据。

但模型本身不是从终奖免费获得的。删除后冻结后文，与删除后重新生成后文，是不同干预。该理论提供的是**可审查的因果问题定义**，而不是廉价的 causal oracle。

---

## 6. 框架五：Options 与半马尔可夫时间抽象

### 原始来源与阅读层级

Richard S. Sutton、Doina Precup、Satinder Singh，1999：

**Between MDPs and Semi-MDPs: A Framework for Temporal Abstraction in Reinforcement Learning**，*Artificial Intelligence* 112:181–211。

- [原文](https://people.eecs.berkeley.edu/~russell/classes/cs294/f05/papers/sutton%2Bal-1999.pdf?utm_source=chatgpt.com)

- [原刊 DOI](https://doi.org/10.1016/S0004-3702(99)00052-1)

**本轮直接读到 option 定义、Theorem 1 和持续时间相关的价值公式。**[people.eecs.berkeley.edu+1](https://people.eecs.berkeley.edu/~russell/classes/cs294/f05/papers/sutton%2Bal-1999.pdf?utm_source=chatgpt.com)

### 原困难 → 数学重构 → 关键性质

一个行为可能持续随机长度，并在内部根据观察改变动作。把它当普通一步动作，会遗漏持续时间和内部控制。

一个 option 包含启动集合、内部策略和终止规则：

```math
o=(I_o,\pi_o,\beta_o).
```

若持续 $`K`$ 步：

```math
Q^\mu(s,o)=
\mathbb E\!\left[
\sum_{j=0}^{K-1}\gamma^jr_{t+j+1}
+\gamma^KV^\mu(S_{t+K})
\mid s,o
\right].
```

原文的关键性质是：在底层 MDP 上，选择给定 options、各自执行至终止后再选择，形成 SMDP；状态、累计奖励和持续时间的分布需要定义良好。

### 映射与不对应

多 token 的工具命令、具有内部行为的推理过程，可以考虑为时间抽象。但任意事后切出的段落，不自动成为 option。

完整历史可以作为状态；压缩摘要是否充分，需要另证。原任务只有终奖且没有时间偏好，本轮取 $`\gamma=1`$，不为套公式加入长度折扣。

### 多得到什么

它把三个容易混淆的操作分开：

- 对同一生成过程重新记账；

- 改变时间尺度及折扣；

- 改变策略能选择的行为集合。

只有第一种可能只是等价变换。改变 option 集后，最优值相对于新的策略类定义，不能无条件宣称保留底层最优策略。

---

# 二、两份草案的共同建模边界

固定图像与问题 $`x`$，固定采样参数 $`\theta`$。默认工具环境及正确性判定不显式依赖 $`\theta`$，轨迹有有限上界长度，并允许交换微分和期望：

```math
\tau_i\mid x,\theta
\overset{\mathrm{iid}}{\sim}p_\theta(\cdot\mid x),
\qquad
J_x(\theta)=\mathbb E_\theta[R\mid x].
```

令 $`H_{it}`$ 为动作前历史，

```math
s_{it}=\nabla_\theta\log\pi_\theta(A_{it}\mid H_{it}),
\qquad
S_i=\sum_ts_{it}.
```

则

```math
\nabla_\theta J_x=\mathbb E[R_iS_i\mid x].
```

这里的 iid 只要求**完整轨迹之间条件独立**，允许每条轨迹内部的观察相互依赖。

工具返回的图像 patch 不是 policy 采样动作，不自动拥有一个 actor score。它的学习作用需经发起工具的动作与后续决策体现。

以下权重均按 score-function 方式使用，目标值和 baseline 停止梯度。**停止梯度只切断自动微分路径，不能消除同样本拟合造成的统计泄漏。** 无偏性也不自动扩展到截断重要性权重、反复离策略复用或按随机长度平均的更新。

---

# 三、模型草案一：对称组比较与动作前条件参照

## 1. 定义比较对象与函数

令

```math
Z_i=(\tau_i,R_i,S_i).
```

比较关系是同题独立样本之间的对称关系，没有玩家效用。定义核

```math
h(Z_i,Z_j)=\frac12(R_i-R_j)(S_i-S_j),
```

以及

```math
\widehat g_U
=
\frac1{G(G-1)}
\sum_{i<j}(R_i-R_j)(S_i-S_j).
```

### 性质一：无偏性，以及它与组均值的精确关系

**本场景推导。** 因为

```math
\mathbb E[S_i\mid x]=0,\qquad
\mathbb E[R_jS_i\mid x]=0\quad(i\ne j),
```

展开核可得

```math
\boxed{\mathbb E[\widehat g_U\mid x]=\nabla_\theta J_x.}
```

进一步整理：

```math
\boxed{
\widehat g_U
=
\frac1G\sum_i(R_i-\bar R_{-i})S_i,
}
```

其中

```math
\bar R_{-i}=\frac1{G-1}\sum_{j\ne i}R_j.
```

因此普通自含组均值估计量满足

```math
\widehat g_{\mathrm{center}}
=
\frac1G\sum_i(R_i-\bar R)S_i
=
\frac{G-1}{G}\widehat g_U.
```

即

```math
\boxed{
\mathbb E[\widehat g_{\mathrm{center}}\mid x]
=
\frac{G-1}{G}\nabla_\theta J_x.
}
```

固定 $`G`$ 时，这是可修正的常数缩放，但未经修正不能称为原梯度无偏。存在裁剪、长度归一化等操作时，也不能把全部影响都解释成调学习率。

**这一步本身没有新增信用：它恰好就是 leave-one-out baseline。**

---

## 2. 性质二：pair 很多，不等于独立信息很多

省略固定 $`x`$，记

```math
\mu=\mathbb E[R],\qquad g=\mathbb E[RS].
```

定义

```math
h_1(Z)=\frac12[(R-\mu)S-g],
```

```math
h_2(Z,Z')
=
-\frac12[(R-\mu)S'+(R'-\mu)S].
```

直接展开得到

```math
h=g+h_1(Z)+h_1(Z')+h_2(Z,Z'),
\qquad
\mathbb E[h_2\mid Z]=0.
```

因此在有限二阶矩下，对任意一个梯度坐标：

```math
\boxed{
\operatorname{Var}(\widehat g_U)
=
\frac4G\operatorname{Var}(h_1)
+
\frac2{G(G-1)}\operatorname{Var}(h_2).
}
```

推导的关键是：退化核的条件均值为零，使相交 pair 的相关项可以被明确处理。

这揭示：

- $`\binom G2`$ 个 pair 不是同数独立样本；

- 主要波动通常仍为 $`O(1/G)`$；

- LOO 引入的随机 baseline 也有噪声；

- 不能仅凭“做了所有成对比较”保证优于其他 baseline。

### 真正跨轨迹相关时的误差

若只有交换性，存在

```math
c=\mathbb E[R_jS_i],\qquad i\ne j,
```

则相同代数给出

```math
\boxed{\mathbb E[\widehat g_U]=g-c.}
```

共享参数本身不造成这个额外项。真正互看结果、共享未条件化随机状态、联合筛选才可能改变所需独立性。

如果实际联合生成分布改变，还须先写正确的联合 score；上式不能修补一个错误的目标梯度定义。

---

## 3. $`G=3`$ 的有限样本手算

取一个 Bernoulli 答案动作：

```math
A\sim\operatorname{Bernoulli}(p),\qquad R=A,
\qquad \theta=\operatorname{logit}(p).
```

正确答案编码为 1，score 为

```math
S=A-p.
```

在 $`p=1/2`$ 处，本组采到

```math
R=(1,0,0),\qquad
S=(1/2,-1/2,-1/2).
```

LOO 权重为

```math
A^{\mathrm{LOO}}=(1,-1/2,-1/2),
```

故

```math
\widehat g_U
=
\frac13\left(\frac12+\frac14+\frac14\right)
=
\frac13.
```

普通组中心权重为

```math
A^{\mathrm{center}}=(2/3,-1/3,-1/3),
```

故

```math
\widehat g_{\mathrm{center}}
=
\frac13\left(\frac13+\frac16+\frac16\right)
=
\frac29.
```

所有六个混合序列——一个成功或两个成功——总概率为 $`3/4`$，均给出上述两个值。全对或全错总概率为 $`1/4`$，均给出零。

所以

```math
\mathbb E[\widehat g_U]
=
\frac34\cdot\frac13
=
\frac14
=
\frac{\partial p}{\partial\theta},
```

而

```math
\mathbb E[\widehat g_{\mathrm{center}}]
=
\frac34\cdot\frac29
=
\frac16.
```

这个例子同时解释了：**全组同分时没有比较信号，并不妨碍 LOO 对总体梯度无偏。**

---

## 4. 从组参照推进到中间条件信号

令 $`D_{-i}`$ 表示其他独立 rollout。构造

```math
b_{it}=f(H_{it},D_{-i}),
\qquad
A_{it}^{\mathrm{cond}}=R_i-b_{it}.
```

一个轻量形式是根据动作前前缀相似度，使用其他样本的终奖：

```math
b_{it}
=
\sum_{j\ne i}w_{ijt}R_j,
\qquad
w_{ijt}\ge0,\quad
\sum_{j\ne i}w_{ijt}=1.
```

相似度和匹配规则可以使用目标动作前的历史，以及其他轨迹的信息；不能使用目标当前动作之后的 crop 结果、后续解释或终奖来挑选参照。

**本场景无偏条件是**

```math
\mathbb E[s_{it}\mid H_{it},D_{-i}]=0.
```

于是

```math
\mathbb E[s_{it}b_{it}]=0,
```

因此可将 $`A_{it}^{\mathrm{cond}}`$ 作为每步 log-probability 的权重进入 actor 更新。

这里不要求 baseline 准确才无偏。准确程度影响的是方差。

若采用预测头，最简单的合法路径是用此前数据训练，并在当前批次冻结。严格交叉拟合必须排除整条目标轨迹；仅遮住一个奖励标签，不能排除未来 token 或同样本拟合的泄漏。

### 为什么不能承诺一定更好

对单步 score，最小化梯度二阶矩的 baseline 为

```math
b^*(H)
=
\frac{\mathbb E[R\|s\|^2\mid H]}
{\mathbb E[\|s\|^2\mid H]}.
```

它未必等于 $`\mathbb E[R\mid H]`$。记

```math
m(H)=\mathbb E[\|s\|^2\mid H],
```

配方得到

```math
\mathbb E\|s(R-b)\|^2
-
\mathbb E\|s(R-b^*)\|^2
=
\mathbb E[m(H)(b-b^*)^2].
```

这只是**单步**二阶矩的结论；整个轨迹梯度仍有跨时协方差。随机 peer baseline 还会带入自身的条件方差。

**待验证的猜测**是：动作前匹配能否解释足够多的奖励相关差异，并且匹配噪声足够小，从而比全组均值更有用。

该草案获得的是条件参照，不是因果必要性。若最终实现的就是 $`R-\widehat V(H)`$，应直接称为条件 baseline。

---

# 四、模型草案二：动作与观察分开的条件投影

## 1. 定义状态、动作、观察与函数

固定当前 policy 诱导的分布。将每个工具步骤拆成三个信息集合：

```math
\mathcal F_t^-
\subseteq
\mathcal F_t^a
\subseteq
\mathcal F_t^+,
```

分别对应动作前、加入当前动作后、加入工具观察后。

定义

```math
V_t=\mathbb E[R\mid\mathcal F_t^-],
```

```math
Q_t=\mathbb E[R\mid\mathcal F_t^a],
```

```math
V_t^+=\mathbb E[R\mid\mathcal F_t^+].
```

再定义两种不同增量：

```math
\boxed{D_t^a=Q_t-V_t},
\qquad
\boxed{D_t^o=V_t^+-Q_t}.
```

- $`D_t^a`$：选择该动作，相对于动作前混合策略的价值差。

- $`D_t^o`$：动作已选定后，实际观察造成的预测修正。

生成的解释文本属于 policy 动作；工具返回属于环境观察；终奖反馈另列事件。

精确 $`V,Q`$ 在这里只用于定义目标和推导，**不预设它们可以免费获得**。

---

## 2. 条件投影比任意 return decomposition 多约束了什么

对微事件信息流，令

```math
M_k=\mathbb E[R\mid\mathcal F_k],
\qquad D_k=M_k-M_{k-1}.
```

若终奖在末端可测：

```math
R-M_0=\sum_{k=1}^KD_k.
```

塔式法则给出

```math
\mathbb E[D_k\mid\mathcal F_{k-1}]=0.
```

当 $`j\lt k`$ 时，$`D_j`$ 已在 $`\mathcal F_{k-1}`$ 可测，所以

```math
\mathbb E[D_jD_k]
=
\mathbb E\!\left[D_j\mathbb E[D_k\mid\mathcal F_{k-1}]\right]
=0.
```

此外，对任意 $`\mathcal F_k`$-可测、平方可积的预测 $`f`$：

```math
\boxed{
\mathbb E[(R-f)^2]
=
\mathbb E[(R-M_k)^2]
+
\mathbb E[(M_k-f)^2].
}
```

因此它给出平方损失下唯一到几乎处处意义的最优预测，以及正交增量。

**任意拆分只保证总和；条件投影还规定每项何时可用、条件均值是什么、预测误差怎样分解。**

---

## 3. 哪个增量可以作为当前动作的梯度权重

动作 score $`s_t`$ 在 $`\mathcal F_t^a`$ 可测，且

```math
\mathbb E[s_t\mid\mathcal F_t^-]=0.
```

因此

```math
\begin{aligned}
\mathbb E[s_tR]
&=\mathbb E[s_tQ_t]\\
&=\mathbb E[s_t(Q_t-V_t)]\\
&=\mathbb E[s_tD_t^a].
\end{aligned}
```

但是

```math
\boxed{
\mathbb E[s_tD_t^o]
=
\mathbb E\!\left[
s_t\mathbb E[D_t^o\mid\mathcal F_t^a]
\right]
=0.
}
```

这是一条很强的限制：

**把精确的“工具观察到达后的预测创新”单独作为发起该工具动作的即时奖励，其期望梯度为零。**

动作的预期作用已包含在 $`Q_t-V_t`$ 中。实际观察创新是事后修正，不是动作价值的替代品。

用

```math
V_t^+-V_t=D_t^a+D_t^o
```

作为该动作的权重，仍可得到正确期望，但增加了观察实现的随机波动。

这里的精确动作增量就是优势函数。该框架新增的是对动作、观察和反馈的分离，以及对错误“信息奖励”的直接否证。

---

## 4. 完整图像与确定性 crop 的关键边界

若完整图像 $`x`$ 已在初始信息中，且

```math
O_t=f(x,A_t)
```

是确定性的，则

```math
\sigma(\mathcal F_t^a,O_t)=\mathcal F_t^a,
```

所以

```math
\boxed{D_t^o=0.}
```

这不代表 crop 没用。crop 可以改变模型实际处理的表示、上下文和后续计算，使得

```math
Q_t(\mathrm{crop})\ne Q_t(\mathrm{skip}).
```

必须区分两种建模：

- **真正的新观测**：初始只开放低分辨率图像，随后才开放高分辨率数据，可以建立更细的信息流。

- **受限计算中的重新呈现**：完整图像已给定，但有限模型通过 crop 更容易处理细节。此时收益属于受限决策或计算机制，不能直接称为新增外部信息。

若小头只读一个压缩隐藏状态，它仍可以作为 baseline 输入；但这些隐藏状态未必构成递增的 $`\sigma`$-field，不能自动套用全部鞅正交结论。

---

## 5. 三步手算：crop、复述、最终决定

构造同一图像上的三步 policy：

- 以 $`1/2`$ 概率选择有效 crop，记 $`C=1`$；否则 $`C=0`$。观察是图像的确定性函数。

- 生成一个随机复述段 $`Z`$，**明确假定它不影响后续分布**。

- 采样最终答案 $`B`$。在 $`C=1`$ 时正确率为 $`0.8`$，在 $`C=0`$ 时为 $`0.2`$，终奖 $`R=B`$。

这些数值是为手算指定的生成机制，不是经验结果。

初始成功概率为

```math
M_0=\frac12(0.8)+\frac12(0.2)=0.5.
```

对一条 $`C=1`$、最终答对的路径：

| 边界 | 条件成功预测 | 增量 |
| --- | --- | --- |
| 初始 | $`0.5`$ | — |
| crop 选择及确定性返回后 | $`0.8`$ | $`+0.3`$ |
| 无作用复述后 | $`0.8`$ | $`0`$ |
| 最终答案确定为正确 | $`1`$ | $`+0.2`$ |

总增量为

```math
0.3+0+0.2=0.5=R-M_0.
```

考虑只改变 crop 选择 logit 的一个参数方向，其他条件概率固定。此时

```math
s_C=C-\frac12.
```

真实梯度为

```math
\frac{\partial J}{\partial\theta_C}
=
\frac14(0.8-0.2)=0.15.
```

局部动作增量给出

```math
\mathbb E[s_CD_C^a]
=
\frac12\cdot\frac12\cdot0.3
+
\frac12\cdot\left(-\frac12\right)\cdot(-0.3)
=
0.15.
```

**观察没有新增随机信息，crop 选择仍有正梯度。** 真正无作用的复述，精确动作优势为零；但单次终奖加权更新仍可能随机奖励它。

### 守恒却有偏的反例

把预测头改成：

```math
\widehat V(C=1)=0.9,\qquad
\widehat V(C=0)=0.1,
```

初始仍为 $`0.5`$，终点仍使用真实 $`R`$。

上述成功路径的增量变为

```math
(0.4,0,0.1),
```

总和仍是 $`0.5`$。但 crop 的局部梯度成为

```math
\frac12\cdot\frac12\cdot0.4
+
\frac12\cdot\left(-\frac12\right)\cdot(-0.4)
=
0.20.
```

偏差为 $`0.05`$。

```math
\boxed{\text{信用总和守恒}\ \not\Rightarrow\ \text{逐步加权梯度无偏}.}
```

---

## 6. 信息来源、必要输入与最后揭示不能合并

再给一个纯数学反例。

令 $`U,V`$ 为独立公平比特，

```math
R=U\oplus V.
```

按 $`U`$、$`V`$、重复 $`U`$ 的顺序揭示，则

```math
(M_0,M_1,M_2,M_3)
=
(1/2,1/2,R,R),
```

所以

```math
(D_1,D_2,D_3)
=
(0,R-1/2,0).
```

$`U`$ 是决定异或结果的必要输入，但先揭示 $`U`$ 的预测增量为零；后揭示的 $`V`$ 获得全部本次创新。交换顺序，归属交换。重复揭示为零。

因此：

- 预测增量可以依赖揭示顺序；

- 必要性并不等于非零预测增量；

- 最后触发预测变化的因素，不一定是唯一信息来源。

后续解释既可能只是重新表达已有证据，也可能改变下游计算。两者需要不同关系和不同估计对象。

---

## 7. 近似预测器：误差项与三个训练入口

令

```math
\widehat V_t^+=V_t^++e_t^+.
```

动作前预测器须在当前目标轨迹上冻结或严格交叉拟合。

### 入口一：只用局部预测差作为 actor 权重

定义

```math
\widehat A_t^{\mathrm{local}}
=
\widehat V_t^+-\widehat V_t.
```

则

```math
\boxed{
\mathbb E\!\left[\sum_ts_t\widehat A_t^{\mathrm{local}}\right]
-\nabla J
=
\sum_t\mathbb E[s_te_t^+].
}
```

动作前误差因可测性消失；动作后误差不能自动消失。一个粗界是

```math
\|\operatorname{Bias}\|
\le
\sum_t
\sqrt{\mathbb E\|s_t\|^2}
\sqrt{\mathbb E(e_t^+)^2}.
```

预测器整体准确，不代表每类工具信用都准确；偏差取决于误差与 score 的相关方向。

可以用一个理论插值明确展示权衡：

```math
A_t^\lambda
=
(1-\lambda)(R-\widehat V_t)
+
\lambda(\widehat V_t^+-\widehat V_t),
\qquad 0\le\lambda\le1.
```

其偏差为

```math
\lambda\sum_t\mathbb E[s_te_t^+].
```

若动作后值精确，对单个 score 坐标，令

```math
X=s(R-b),\qquad
Y=s(V^+-b)=\mathbb E[X\mid\mathcal F^+],
```

则

```math
\operatorname{Var}((1-\lambda)X+\lambda Y)
=
\operatorname{Var}(Y)
+
(1-\lambda)^2
\mathbb E[\operatorname{Var}(X\mid\mathcal F^+)].
```

这是**单步、精确投影**的方差性质。近似误差和跨时协方差存在时，不能推出总梯度必然降方差。

### 入口二：保留终端残差，进入条件 baseline

设预测序列为 $`\widehat M_k`$，最终残差为

```math
\eta=R-\widehat M_K.
```

则

```math
\boxed{
\sum_{k=t}^K
(\widehat M_k-\widehat M_{k-1})+\eta
=
R-\widehat M_{t-1}.
}
```

完整剩余量进入 actor 后，只要 baseline 合法，无需精确价值函数也能保持原梯度无偏。

**代价是：它确实退回条件 baseline。** 全部加回后，不存在额外的局部信用优势可以凭空保留。

### 入口三：辅助表示或预测头

用既有终奖监督边界表示：

```math
L_{\mathrm{pred}}(\phi)
=
\sum_{i,k}
\bigl(f_\phi(z_{ik})-R_i\bigr)^2.
```

这属于终奖监督的预测学习，不是给自报信心加奖励。

若只训练独立小头，actor 仍可由合法 baseline 驱动；若辅助梯度进入共享主干，总更新就包含额外目标，不能再称为纯原奖励的无偏 policy gradient。

**待验证的是实际收益**：少量边界预测能否在有限数据、有限计算下改善学习，是否优于动作前 baseline，以及是否容易形成可被 policy 利用的预测误差。上述定理没有替这些问题给出答案。

---

## 8. A3：颗粒度变化有两种不同的不变量

### 第一种：同权重下，score 聚合样本级不变

保留同一生成机制和终止概率，对一个块 $`B`$：

```math
S_B
=
\nabla_\theta\log p_\theta(A_B\mid H_{\mathrm{start}})
=
\sum_{t\in B}s_t.
```

因此同一个权重 $`w`$ 下：

```math
wS_B=\sum_{t\in B}ws_t.
```

这是样本级完全相同的更新。

反而，如果把块信用除以 token 数，再分配给各 token：

```math
\sum_{t\in B}\frac{w}{|B|}s_t
=
\frac1{|B|}wS_B,
```

就改变了梯度。**信用数值“平均分配”不等于梯度守恒。**

工具宏动作还必须包含参数 token 的 score，不能只保留“crop”这个类别标签的概率。观察本身没有 actor score。

### 第二种：精确投影下，粗细估计可以只保持期望

令

```math
D_B=M_{\mathrm{end}}-M_{\mathrm{start}}.
```

在固定边界，或有界时域中满足相应停止时刻和二阶可积条件的边界下：

```math
\boxed{
\mathbb E[S_BD_B]
=
\mathbb E\!\left[
\sum_{t\in B}s_tD_t^a
\right].
}
```

展开后，非对角交叉项因条件均值零而消失。

这说明粗细估计的期望一致，但单次结果和方差可以不同；没有普遍的总方差排序。

按最终奖励或全文 hindsight 挑选“关键段落”，未必是合法停止边界。将一段 token 序列边缘化成一个语义标签，也改变了概率对象，不能自动沿用上述 score 等式。

---

# 五、统一审查：抵消、成本与四种不同保证

## 1. 五种情形分别审查

| 情形 | 严格结论 | 仍不能承诺的内容 |
| --- | --- | --- |
| **共享 policy** | 固定 $`\theta`$ 后独立采样，允许 U-statistic 和条件 baseline | 参数共享不建立真实博弈 |
| **组内相关统计** | 自含均值的依赖可代数计算；真实轨迹依赖出现交叉项 | stop-gradient 不消除统计相关 |
| **全组同分** | 纯差分及只对 peer 奖励加权的 baseline 没有信号 | 相同标签不能凭空产生相对因果信用 |
| **搭便车步骤** | 真正不改变未来条件分布的动作，其精确动作优势为零 | 成功轨迹上的每段并非都有功；看似复述也未必无用 |
| **异常高分** | 二值正确性无无限大的数值离群，但孤立成功、错标及归一化仍影响整组 | 奖励有界不保证代理信号不可被利用 |

全组同分时，已有条件头仍可能给出不同预测，但它借用的是其他数据中学到的结构。不能把这种迁移说成本组标签识别出了相对必要性。

异常值处理也要分入口：截断或取中位数来构造**其他样本的 baseline**，仍可能保持合法性；截断目标 $`R_i`$、pair 差值或 advantage，一般会改变估计目标。

---

## 2. 组标准差归一化是随机权重，不只是 baseline

若使用

```math
w(R-b)S,
```

则相对于原梯度：

```math
\boxed{
\mathbb E[w(R-b)S]-\mathbb E[RS]
=
\mathbb E[(w-1)RS]-\mathbb E[wbS].
}
```

本组标准差包含当前样本，不能直接使右侧为零。

即使尺度只由其他独立样本估计，也可能重标不同图像或状态的梯度。共享参数下，不同问题的重标会改变折中关系，不能普遍保证原最优点不变。

某些有限二值情形可能简化为常数缩放，但需要单独证明。加入 $`\epsilon`$ 只处理除零，不创造信息。

---

## 3. 哪些信号会抵消

首先，

```math
\sum_iA_i=0
\quad\not\Rightarrow\quad
\sum_iA_iS_i=0.
```

各样本 score 不同，所以组中心本身不会使梯度必然归零。

但若某种中间分解满足

```math
\sum_tc_{it}=R_i-c(x),
```

完整求和后再做组中心：

```math
\left(\sum_tc_{it}\right)
-
\frac1G\sum_j\left(\sum_tc_{jt}\right)
=
R_i-\bar R.
```

**分解的信息确实全部消失。**

如果把这个完整和再次加到 $`R_i`$，通常只是重复奖励和尺度变化。逐步乘不同 score 时虽然不会这样抵消，但必须重新证明梯度性质；三步反例已经显示，总和守恒不够。

对条件 baseline 后的信号再次组中心也不能默认安全：其他样本的 baseline 可能使用了本样本奖励，新的“组均值”于是反过来依赖本动作。

### 势函数作为经典边界校验

Andrew Y. Ng、Daishi Harada、Stuart Russell，1999：

**Policy Invariance under Reward Transformations: Theory and Application to Reward Shaping**，[作者原文](https://ai.stanford.edu/~ang/papers/shaping-icml99.pdf?utm_source=chatgpt.com)。

本轮读到 Theorem 1、Corollary 2 及其正则条件。势函数形式

```math
F(s,a,s')=\gamma\Phi(s')-\Phi(s)
```

在相应折扣或 proper episodic 条件下保留最优策略。其普适必要性有量词范围，不能误读为每个特定 MDP 的全部有效变换都必须如此。[ai.stanford.edu](https://ai.stanford.edu/~ang/papers/shaping-icml99.pdf?utm_source=chatgpt.com)

本任务若 $`\gamma=1`$、固定有界 $`\Phi`$、终态 $`\Phi=0`$，则

```math
\sum_t(r_t+F_t)=R-\Phi(H_0).
```

同题组中心后仍是 $`R_i-\bar R`$。$`\Phi`$ 不必是精确价值函数，但要满足固定性和边界条件。最优策略不变定理不能代替实际梯度估计的审查。

---

## 4. 成本账本

| 入口 | 额外参数与前向 | 分支采样与标签成本 |
| --- | --- | --- |
| U-statistic 等价 LOO | 无额外参数；均值可 $`O(G)`$ 计算，无需显式计算全部梯度 pair | 无 |
| 动作前 peer 匹配 | 固定表征可不加模型；直接匹配约 $`O(G^2Kd)`$，$`K`$ 为边界数、$`d`$ 为表征维度 | 沿用已有轨迹和终奖 |
| 线性预测头 | $`d+1`$ 参数；每个边界 $`O(d)`$ 头前向；有缓存时可不增加大模型前向 | 无新分支，用既有 $`R`$ 监督 |
| 严格交叉拟合 | 多折小头训练和数据管理有成本；此前批次冻结头更省 | 不提供额外真值 |
| 等价分段 | 索引和 score 加和 | 无 |
| 学习真实 options | 选择器、终止器或内部策略可能增加参数与前向 | 取决于具体定义 |
| 数值化因果干预 | 规定替换并重新运行后续过程 | 新 continuation 和正确性判定；必要性标签不是免费获得 |

“复用缓存”是条件，不是无条件零成本。若没有边界表示，就要补算模型前向。

若要给反事实分支标注正确性，必须能复用原有判分接口或支付相应标注成本；已有实际轨迹的 $`R_i`$ 不能自动提供分支标签。

---

## 5. 四种保证不能合成一句“保持原目标”

| 路线 | 原环境奖励 | 原最优策略 | 原梯度无偏 | 有限训练不被利用 |
| --- | --- | --- | --- | --- |
| 合法 LOO / 条件 baseline | 不变 | 目标仍是原 $`J`$ | 条件满足时成立 | 无此一般保证 |
| 精确局部条件投影 | 不变 | 对应原 $`J`$ 的梯度 | 理想精确条件下成立 | 不能外推到近似学习 |
| 近似局部预测差 | 日志中的 $`R`$ 不变 | 一般无保证，甚至未定义固定新目标 | 有 score 相关误差项 | 可能利用预测误差、重复表达或长度边界 |
| 合法固定势函数 shaping | 每步奖励改变，总回报差边界常数 | 相应条件下成立 | 仍需检查实际估计式 | 不由策略不变定理推出 |
| 共享主干的额外表示损失 | 环境 $`R`$ 不变 | 附加目标一般无保证 | 总更新不再只是原 policy gradient | 无一般保证 |

“最优策略不变”是目标层性质；“无偏”是估计量性质；有限训练还受模型近似、优化、数据覆盖和代理误差影响。

这两份草案都没有证明有限训练不会被钻空子。可以证明的部分应准确保留，尚未证明的部分不能由经典理论的声望补上。

---

# 六、第二轮最应逐项推导的四个小问题

- **动作前 peer 参照的合法边界是什么？**
对

```math
b_{it}=f(H_{it},D_{-i})
```

逐项列明允许使用的随机变量，统一推导自含组均值、再次中心、随机尺度和真实跨轨迹依赖的偏差。产物应是一条带条件的无偏命题，以及一个明确失败反例。

- **一次 crop 究竟改变了信息，还是改变了计算与控制？**
分别定义“完整图像已可测”和“高分辨率数据后开放”两个信息流，证明何时 $`D_t^o=0`$、何时可以非零；明确受限隐藏表示的预测头在估计哪个条件量。来源、动作价值、触发和必要性必须保留为不同关系。

- **近似局部信用的收益和误差分别进入哪一项？**
对

```math
A_t^\lambda
=(1-\lambda)(R-\widehat V_t)
+\lambda(\widehat V_t^+-\widehat V_t)
```

推导包含动作后预测误差和跨时协方差的完整表达式，检查补回终端残差后，哪些“新增作用”实际上退回条件 baseline。产物应是偏差与方差的明确表达式。

- **颗粒度变换满足什么合成律？**
对 token → 工具命令 → 推理段落，分别写出概率、score、边界和权重的变换；证明何时样本级完全不变、何时只保期望、何时因长度平均或事后边界改变目标。用“重复无作用段”和“互补证据”各给一个数学反例，检验所声称的不变量。
