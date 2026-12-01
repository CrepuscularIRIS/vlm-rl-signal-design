# R1-D 报告：辅助信号、闭环测量与轻量代理

## 一、经典候选比较

本轮独立召回了委托代理与多任务激励、适当评分、闭环系统辨识、约束优化、自然梯度、信息瓶颈和近似充分性等路线。保留以下四个框架，覆盖**契约理论、系统辨识、几何优化、信息论**。其中契约框架使用两篇互补原文，不将它们算成两个数学传统。

| 框架 | 原理论的困难 | 对应问题 | 新获得的结构 |
| --- | --- | --- | --- |
| 辅助监测与激励设计 | 终端产出不能充分反映隐藏行为；指标奖励会重新分配努力 | D1、D2 | 区分真实收益、测量通道和实际激励 |
| 闭环系统辨识 | 输出影响输入，使相关性混入反馈 | D2、D4 | 明确时序、误差正交与可辨识条件 |
| 自然梯度与度量优化 | 同一目标在不同参数几何下学习效率不同 | D1 | 改变更新方式而不增加标量目标 |
| 信息瓶颈 | 压缩前不知道哪些细节与任务相关 | D3、D4 | 用外部相关目标定义允许丢失的信息 |

**以下来源均核读了相关原文正文。** 深入构造选择后两项：它们分别允许不估计隐藏行为分布、不建立完整 world model；前两项负责审查激励和测量是否有效。

### 1. Holmström：辅助观测何时有激励价值

**原始来源：**Bengt Holmström，1979，[*Moral Hazard and Observability*](https://doi.org/10.2307/3003320)，*Bell Journal of Economics* 10(1):74–91；[所读原文](https://personal.utdallas.edu/~nina.baranchuk/Fin7310/papers/Holmstrom1979.pdf?utm_source=chatgpt.com)。已读 §2、§4–5，包括 Proposition 3。

原困难是隐藏行为 $`a`$ 与随机因素共同产生终端产出 $`R`$。仅按产出支付，需要在风险分担和行为激励之间权衡。辅助观测 $`Z`$ 的用途，是改进支付规则 $`s(R,Z)`$，同时保留委托人的收益目标及代理人的激励约束：

```math
a\in\arg\max_{a'}\mathbb E_{a'}[U(s(R,Z))]-C(a').
```

若

```math
p_a(R,Z)=g(R,Z)h(R,a),
```

则 $`R`$ 已是关于行为的充分统计量，$`Z`$ 没有额外监测信息。原文在风险厌恶、共同信念、正则性及旧合同诱导唯一内点行为等条件下，刻画额外信息何时可以改善合同。[personal.utdallas.edu](https://personal.utdallas.edu/~nina.baranchuk/Fin7310/papers/Holmstrom1979.pdf?utm_source=chatgpt.com)

**补充来源：**Bengt Holmström、Paul Milgrom，1991，[*Multitask Principal–Agent Analyses: Incentive Contracts, Asset Ownership, and Job Design*](https://web.stanford.edu/~milgrom/publishedarticles/Multitask%20Principal%20Agent.pdf?utm_source=chatgpt.com)，JLEO 7，24–52。已读 §2.1–2.3、§3.2。

其重构把行为扩展为向量 $`t`$，测量为 $`x=\mu(t)+\varepsilon`$，线性激励为 $`\alpha^\top x`$。在所设模型中：

```math
t\in\arg\max_{t'}\{\alpha^\top\mu(t')-C(t')\}.
```

当 $`\mu(t)=t`$ 且解为内点，

```math
\frac{\partial t}{\partial\alpha}=[\nabla^2 C(t)]^{-1}.
```

因此奖励一个指标，可能挤出另一个行为方向；真实收益 $`B(t)`$ 可以不在测量 $`x`$ 中。[web.stanford.edu](https://web.stanford.edu/~milgrom/publishedarticles/Multitask%20Principal%20Agent.pdf?utm_source=chatgpt.com)

这与 D1 的结构高度对应：设计者仍想提高 accuracy，不代表新训练分数没有改变激励。但 policy 没有原模型的金钱效用与风险偏好；自报信心还可能被直接操纵。**可迁移的是“收益—测量—行为响应”的分离，福利定理不能直接变成 RL 保证。**

### 2. Akaike：闭环中的好拟合不一定识别了真实作用

**来源：**Hirotugu Akaike，1968，[*On the Use of a Linear Model for the Identification of Feedback Systems*](https://www.ism.ac.jp/editsec/aism/pdf/020_3_0425.pdf?utm_source=chatgpt.com)，AISM 20:425–439。已读导论、模型、一致性及错设偏差部分。

原困难是反馈让输入携带输出扰动，破坏普通相关分析所需的正交性。重构为带合法时序的联合预测模型，将扰动白化为创新，再恢复响应结构。其识别机制可简写为

```math
Y_t=\phi_t^\top\beta+\varepsilon_t,\quad
\mathbb E[\phi_t\varepsilon_t]=0,\quad
M=\mathbb E[\phi_t\phi_t^\top]\succ0,
```

从而 $`\beta=M^{-1}\mathbb E[\phi_tY_t]`$。原文的一致性依赖正确结构、稳定性、创新条件、无瞬时反馈回路及样本协方差收敛。[ism.ac.jp](https://www.ism.ac.jp/editsec/aism/pdf/020_3_0425.pdf?utm_source=chatgpt.com)

映射到 D2，内部判断影响 crop 与引用，所得解释又强化内部判断。**稳定、一致和低预测误差，都没有替代识别条件。** 但也不能反过来说闭环必然不可辨识；已有随机采样与真实终奖可能提供必要变化。

### 3. Amari：同一个目标，可以采用不同更新几何

**来源：**Shun-ichi Amari，1998，[*Natural Gradient Works Efficiently in Learning*](https://doi.org/10.1162/089976698300017746)，*Neural Computation* 10(2):251–276；[所读原文](https://citeseerx.ist.psu.edu/document?doi=5a767a341364de1f75bea85e0b12ba7d3586a461&repid=rep1&type=pdf&utm_source=chatgpt.com)。已读 §2–4。

原困难是欧氏梯度依赖参数化，不一定是给定几何下的最陡方向。令局部长度为 $`dw^\top G(w)dw`$，$`G\succ0`$，约束长度后的最陡下降方向为

```math
-G(w)^{-1}\nabla L(w).
```

这是原文 Theorem 1。其另一些统计效率结论还有可实现模型、独立样本及渐近条件，不能整体移植到 Agent。[citeseerx.ist.psu.edu](https://citeseerx.ist.psu.edu/document?doi=5a767a341364de1f75bea85e0b12ba7d3586a461&repid=rep1&type=pdf&utm_source=chatgpt.com)

对 D1，它提供一个不同入口：辅助信息用于构造更新度量，优化目标仍是原任务。任意正定度量并不自动加速；下面只推导受限性质。

### 4. 信息瓶颈：用任务结果定义压缩失真

**来源：**Naftali Tishby、Fernando C. Pereira、William Bialek，1999，[*The Information Bottleneck Method*](https://arxiv.org/pdf/physics/0004057?utm_source=chatgpt.com)，Allerton；公开 arXiv 版本为 2000 年。已读导论、§3、Theorems 4–5。

原困难是普通有损压缩必须先指定失真，而哪些信息重要恰恰未知。给定联合分布 $`p(X,Y)`$，用相关目标 $`Y`$ 定义压缩：

```math
\min_{p(z\mid x)} I(X;Z)-\beta I(Z;Y),\qquad Y-X-Z.
```

有限字母表下，最优编码满足

```math
p(z\mid x)\propto p(z)
\exp\{-\beta D_{\mathrm{KL}}[p(y\mid x)\Vert p(y\mid z)]\}.
```

任务相关失真由此导出；原文的迭代收敛不意味着解唯一或神经训练达到全局最优。[arxiv.org](https://arxiv.org/pdf/physics/0004057?utm_source=chatgpt.com)

对 D3，关键是声明“为哪个结果、哪族继续策略保留信息”。低维、一致性或自报置信都不能单独定义相关性。

---

## 二、先把“改善学习”分成真实机制

固定原目标 $`J(\theta)=\mathbb E_\theta R`$，以下操作不同：

- **改估计器：**要求 $`\mathbb E[\widehat g]=\nabla J`$，例如满足条件的 baseline。

- **改更新几何：**用 $`P\nabla J`$，仍优化同一 $`J`$，但更新不再是原欧氏梯度的无偏估计。

- **增加共享参数辅助损失：**优化 $`J-\lambda L_{\mathrm{aux}}`$，一般已经增加目标。

- **加入约束或硬剪枝：**改变可行集合；只有约束不排除原最优解时，才能保留该最优解。

“奖励数值没动”不足以区分它们。

### 零均值与 group centering 也不足以保目标

**【迁移手算】**设 $`R,Z`$ 给定参数 $`a`$ 独立且都服从 $`\mathrm{Bern}(a)`$。在 $`a_0=1/2`$ 冻结辅助分数 $`T=4Z-2`$，则

```math
\mathbb E_{a_0}T=0,\qquad
\left.\frac{d}{da}\mathbb E_aT\right|_{a_0}=4.
```

它均值为零，却改变边际激励。令 $`s_i=\partial_a\log p_a(R_i,Z_i)`$，独立组样本下：

```math
\mathbb E\!\left[\frac1G\sum_i s_i(T_i-\bar T)\right]
=\left(1-\frac1G\right)4.
```

$`G=3`$ 时为 $`8/3`$。**未加权总和抵消，不代表逐样本 score 加权更新抵消。** 若 $`Z`$ 可由另一参数单独操纵，这个梯度甚至可以只改善报告。

反之，若构造势差 $`\delta_t=\Phi(h_{t+1})-\Phi(h_t)`$，末端势为零，则

```math
\sum_t\delta_t=-\Phi(h_0).
```

同图共同起点的完整和会在组中心化中消失。它仍可能通过剩余回报中的 $`-\Phi(h_t)`$ 起条件 baseline 作用，但没有新增终端事实。

---

## 三、模型草案一：辅助梯度只进入有界度量

### 3.1 构造与性质

取 policy 的一个小参数块 $`w`$，其余参数沿原更新。对固定问题和运行接口，令 $`g=\nabla_wJ`$，$`\widehat g`$ 是基于原始终奖的无偏 on-policy 估计。

从此前数据计算一个中间辅助任务梯度

```math
u=\nabla_w L_{\mathrm{aux}},
\qquad
P=(I+\lambda uu^\top)^{-1},
\qquad
\Delta w=\eta P\widehat g.
```

辅助任务可以预测终奖或可核验的工具属性。**这里只用它形成度量，不把 $`-\lambda u`$ 加进 actor 梯度。** 对当前批次冻结 $`P`$，并限制 $`u`$ 的范数，使 $`P`$ 的特征值有正下界。

**【迁移推导】**对真实梯度：

```math
g^\top Pg\gt 0\quad(g\ne0).
```

因此同一 $`J`$ 的小步仍是上升方向，正定性也保留驻点；坏驻点同样被保留。这是度量思想的构造，不声称 $`P`$ 是 Fisher 矩阵。

若 $`J`$ 的梯度为 $`L`$-Lipschitz，且当前梯度噪声协方差为 $`\Sigma`$，则

```math
\boxed{
\mathbb E[\Delta J]
\ge
\eta g^\top Pg
-\frac{L\eta^2}{2}
\left(\|Pg\|^2+\mathrm{tr}(P\Sigma P)\right).
}
```

噪声与步长可能压过上升项，故不能承诺有限训练改善。并且

```math
\mathbb E[P\widehat g]=Pg\ne g：
```

保留同一目标，不等于保留原梯度无偏。已有组标准化或裁剪的偏差，也不会被 $`P`$ 修复。

### 3.2 手算与三类反例

设真实任务梯度 $`g=(1,0)`$，错误辅助信号给出 $`u=(-1,1)`$。

直接增加辅助方向得到

```math
g+2u=(-1,2),\qquad g^\top(g+2u)=-1,
```

原目标一阶下降。度量构造取 $`\lambda=1`$：

```math
P=\frac13
\begin{pmatrix}2&1\\1&2\end{pmatrix},
\qquad
Pg=(2/3,1/3),
```

所以一阶增益为 $`2/3\gt 0`$。

但它的能力有限：

- **稳定错误：**若错误自训练已经停在 $`u=0`$，且原奖励梯度也为零，更新仍完全停住。

- **常数表示：**若一致性目标被常数表示满足，$`u=0`$ 只使 $`P=I`$，没有产生任务信息。

- **代理投机：**辅助通道若制造极大的 $`u`$，可把有效方向压得很小。范数限制避免无限压缩，仍不证明学习更快。

**【待验证】**有任务依据的辅助梯度是否能提供有用的敏感方向、改善更新效率，是猜测；正定性只给上述方向性质。

### 3.3 成本与入口

单个低秩度量无需存储 $`d\times d`$ 矩阵：

```math
P\widehat g
=\widehat g-
\frac{\lambda u(u^\top\widehat g)}
{1+\lambda\|u\|^2}.
```

对 $`d`$ 维参数块，存储与应用均为 $`O(d)`$。代价是取得一次辅助梯度；若只作用于缓存表示上的小训练块，额外反传可局限于该块。若作用全模型，就可能增加整模型反传，不能称为免费。复用已有终奖时不必增加分支；语义辅助标签另计。

---

## 四、模型草案二：有限继续策略族的结果预测压缩

### 4.1 对象与可学习目标

固定接口、低层 policy 版本和可执行继续策略族

```math
\mathcal K=\{\kappa_1,\ldots,\kappa_m\}.
```

令 $`H`$ 是当时实际可访问的历史，$`Z=e_\phi(H)`$，定义未知参考量

```math
p_j(h)=P(R=1\mid h,\text{执行 }\kappa_j).
```

它们只用于定义误差，不假设可以直接读取。训练小头 $`q_j(Z)`$ 预测真正结算的终奖。

用外生均匀方案编号 $`C`$ 定义评价分布，则相关目标为 $`(C,R)`$，对应条件瓶颈 $`I(H;Z)-\beta I(Z;R\mid C)`$。实际日志若并非如此采样，需要覆盖及适当校正；未执行方案不会自动获得标签。

### 4.2 从预测误差推到决策误差

定义

```math
D_2=\mathbb E_{H,C}(q_C(Z)-p_C(H))^2.
```

总体平方预测风险满足

```math
B=\mathbb E(R-q_C(Z))^2
=\mathbb E[\mathrm{Var}(R\mid H,C)]+D_2.
```

所以真实终奖可监督小头；但训练损失不直接给出 $`D_2`$。总体 $`B`$ 是其保守上界，噪声大时这个上界可能很松。

令 $`j^*=\arg\max_jp_j(H)`$，$`\widehat j=\arg\max_jq_j(Z)`$。误选时，两项误差给出

```math
p_{j^*}-p_{\widehat j}
\le |e_{j^*}|+|e_{\widehat j}|
\le\sqrt{2\sum_j e_j^2}.
```

相同选择时损失为零。取期望得：

```math
\boxed{
\mathbb E[p_{j^*}(H)-p_{\widehat j}(H)]
\le\sqrt{2mD_2}.
}
```

**这是本次迁移推导。** 它保证有限策略族内的选择损失，不保证任意未来动作的充分性，也不证明 $`Z`$ 可以替换整个 policy 上下文。

### 4.3 手算及反例

令历史 $`H\in\{0,1\}`$ 等概率，$`\kappa_j`$ 直接回答 $`j`$，奖励为 $`R=1\{j=H\}`$。

- 完整历史下选对程序，成功率为 1。

- 常数表示只能给 $`q_0=q_1=1/2`$，成功率为 $`1/2`$，$`D_2=1/4`$。

- 若忽略方案编号 $`C`$，均匀方案产生的 $`R`$ 与 $`H`$ 独立；单一成功率预测头根本看不出应保存哪一位信息。

因此“低预测误差”必须说明预测的条件变量。此例的条件瓶颈目标还变成

```math
(1-\beta)I(H;Z).
```

当 $`\beta\lt 1`$，常数表示正是压缩目标的最优解，并非训练失败。

**稳定错误反例：**若目标改成模型自己恒报的“解释正确”，常数预测可以完全自洽，却与真实终奖无关。

**代理投机反例：**两种 policy 分别成功率 $`0.8`$ 和恒失败。最佳常数成功预测的平方损失分别为 $`0.16`$ 和 0。若联合优化

```math
\mathbb E R-6B,
```

两者得分分别为 $`-0.16`$ 和 0，代理偏好可预测的失败。适当评分并未被违反：预测定理固定结果分布，此处 policy 改变了分布。

**【待验证】**这种压缩是否改善共享 policy 学习，仍取决于表示迁移与实际使用；族内最优本身也可能全失败。

### 4.4 轻量成本

复用 $`d`$ 维编码时，$`m`$ 个线性头增加约 $`m(d+1)`$ 参数，每边界 $`O(md)`$ 计算。另学编码器，其参数和前向单独计入；仅降低维数不等于限制信息率，有限 $`K`$ 码字才直接给 $`I(H;Z)\le\log K`$。

已有 rollout 只监督实际执行的程序。未覆盖程序需要其他覆盖数据或新增后缀、终奖结算。多个前缀共享同一个 $`R`$，不能被算成多份独立事实标注。

---

## 五、闭环测量与 Harness 归因

### 5.1 结构约束到底保证什么

一个**故意违反无瞬时回路条件的迁移反例**是

```math
Y=\tfrac12U+\varepsilon,\qquad U=\tfrac12Y.
```

反馈增益为 $`1/4`$，观测却永远满足 $`Y=2U`$。普通回归可零误差地得到斜率 2，真实输入作用仍是 $`1/2`$。稳定与完美拟合没有识别结构系数。

对 Agent，冻结教师、停止梯度、保持一致或排除常数坍缩，只能限制某类更新或表示退化。非恒定表示仍可以编码无关噪声。需要的独立信息是**结算真实性不由同一可操纵报告自行决定**，并非与行为统计独立。

已有终奖可以否定某次错误末答；工具日志可以认证来源与调用。它们通常不能唯一确定哪条解释错误。随机变化提供覆盖，也不会单独提供语义真值。

### 5.2 四层对象必须分别声明

令

```math
L_{\le t}:\text{已有日志},\quad
A_t=\mathsf H(L_{\le t}):\text{实际开放输入},
```

```math
Z_t=e_\theta(A_t):\text{编码},\quad
D_t\sim\pi_\theta(\cdot\mid Z_t):\text{实际决策}.
```

这是接口分解，不是对完整闭环日志无条件套用 Markov 链。若 actor 有旁路输入，也须计入。

例如 $`Y`$ 是公平比特、$`Z=Y`$，probe 可完全解码；actor 恒答 0，成功率仍只有 $`1/2`$。**已编码不等于已使用。** 新增外接 decoder 取得成功率 1，也可能只是 Harness 学会了读取已有表示。

写性能为 $`J(\theta,\mathsf H)`$，有

```math
J(\theta_1,\mathsf H_1)-J(\theta_0,\mathsf H_0)
=
[J(\theta_1,\mathsf H_0)-J(\theta_0,\mathsf H_0)]
+
[J(\theta_1,\mathsf H_1)-J(\theta_1,\mathsf H_0)].
```

第一项才是固定旧接口下的参数变化。只有总分差，不能识别两项。辅助标签可以来自训练日志，但证明“已编码”的头只能读取所声明的表示，不能偷用未来观察或日志旁路。

---

## 六、两份构造能保留的受限性质

| 结论 | 度量更新草案 | 预测压缩草案 |
| --- | --- | --- |
| 回报数值保持 | 保留原 $`R`$ | 独立头可保留；加成奖励则改变 |
| 最优策略保持 | 目标与策略集合未改 | 压缩、硬选择及共享辅助目标均需另证 |
| 原梯度无偏 | 原估计可无偏，但更新均值为 $`Pg`$ | 独立头不影响 actor；共享辅助梯度一般不无偏 |
| 有限训练抗投机 | 不保证；仍有噪声、停滞及度量操纵风险 | 不保证；有覆盖缺失、坍缩及可预测失败风险 |

前者提供一个保持目标的训练入口，不能补出缺失监督；后者提供受限任务代理及误差界，不能把可解码性、实际使用和新参数能力合并成一个结论。

## 七、第二轮最应逐项推导的四个问题

- **零均值何时才是合法辅助？** 分别推导标量求和、逐样本 score 加权、同组中心化与交叉拟合下的期望，明确需要的是哪种正交条件。

- **辅助度量何时改善有限更新？** 在低秩正定约束下，分离任务梯度、噪声协方差和度量估计相关性，给出有意义的步长与噪声条件。

- **轻量代理的界由谁支撑？** 将压缩、拟合、不可约随机性、方案覆盖和 actor 利用误差逐项分开，明确哪些可由现有终奖估计，哪些需要新增结算。

- **能力形成究竟发生在哪一层？** 在固定接口与有限程序族下，定义访问损失、编码损失和利用损失；说明哪些观测足以区分参数变化、外接头变化及 Harness 变化。
