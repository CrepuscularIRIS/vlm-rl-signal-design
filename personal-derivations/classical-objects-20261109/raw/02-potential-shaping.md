# PBRS 的势差构造：保留原任务，究竟能提供什么训练信号？

**PBRS 最值得借用的是一种受约束的构造方法：先让辅助奖励在完整回报中只留下与行为无关的边界项，再学习其中的状态评分。** 这能保持原任务的策略排序，却不自动产生新的步骤监督。在你们“同题采样、完整回报、Group Advantage”的设定下，严格满足条件的势差甚至会被完全消掉。

## 一、对象核验与实际阅读范围

名称匹配的候选已经核实：Henrik Müller、Daniel Kudenko，*Automating Potential-based Reward Shaping with Vision Language Model Guidance*，arXiv:2606.27180v1，提交日期为 **2026年6月25日**。**ICML 2026 归属未核**：本轮核查了正式 PMLR 第306卷目录，没有检出该标题或 Kudenko；这不足以断言其所有会议状态，但不能将它写成已确认的 ICML 论文。[arxiv.org+2](https://arxiv.org/abs/2606.27180?utm_source=chatgpt.com)

实际阅读证据如下：

| 原文 | 实际读取范围与重点位置 |
| --- | --- |
| Ng–Harada–Russell 1999 | Berkeley 作者站原 PDF 全文10页。重点为 §1 的循环问题、§2.1 的终止假设、§3 Theorem 1 与 Corollary 2、Remark 1/2，以及附录必要性证明。 |
| Müller–Kudenko 2026 | arXiv 直连读取失败，实际通过 ResearchGate 承载的**原稿全文转写**读完28页，含附录和参考文献。重点为 pp.5–9、§§3–4、式(5)、算法1/2；pp.10–18 的实验；pp.20–23 的参数和提示模板。 |

Ng 等论文的 ICML 1999 身份另由 Berkeley 官方书目确认。以下手算及 Group Advantage 分析是针对本题的独立推导，并非这两篇论文已经完成的实验或结论。[people.eecs.berkeley.edu+2](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf?utm_source=chatgpt.com)

## 二、从“奖励靠近”到“势差结算”

### 1. 经典原问题是什么？

只在靠近目标时奖励、远离时不扣分，会让一次往返产生净收益。Ng 等原文 §1 描述了这样的自行车绕圈现象；§3 将问题转成：在不额外知道环境转移和原奖励的情况下，什么附加奖励能一般性地保持最优策略集合？

答案是势差形式：

```math
F_t=\gamma\Phi(s_{t+1})-\Phi(s_t),\qquad r'_t=r_t+F_t.
```

原文的“必要性”具有明确量词：非势差构造可能在某个环境中改变最优策略，并非说它在每一个特定任务中都会失败。[people.eecs.berkeley.edu+1](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf?utm_source=chatgpt.com)

关键可以直接展开。对 $`T`$ 步完整轨迹：

```math
\begin{aligned}
\sum_{t=0}^{T-1}\gamma^tF_t
&=\sum_{t=0}^{T-1}
\left[\gamma^{t+1}\Phi(s_{t+1})-\gamma^t\Phi(s_t)\right]\\
&=-\Phi(s_0)+\gamma^T\Phi(s_T).
\end{aligned}
```

每个中间状态的势，前一项加一次、后一项减一次。**“不刷辅助奖励”的结构来源是这种结算关系，而不是势函数识别进展的准确率。**

### 2. 三状态、三步：包含循环与终点

取三个物理状态：远处 $`A`$、近处 $`B`$、终点 $`Z`$，距离为 $`2,1,0`$，令 $`\Phi=-d`$，即 $`(-2,-1,0)`$。只有进入终点时原奖励为1。

考虑有限回合中的三步路径 $`A\to B\to A\to Z`$：

| 转移 | 原奖励 | 只奖接近：$`\max(0,d(s)-d(s'))`$ | 势差，$`\gamma=1`$ | 势差，$`\gamma=0.9`$ |
| --- | --- | --- | --- | --- |
| $`A\to B`$ | 0 | 1 | 1 | 1.1 |
| $`B\to A`$ | 0 | 0 | −1 | −0.8 |
| $`A\to Z`$ | 1 | 2 | 2 | 2 |

当 $`\gamma=1`$，朴素辅助奖励合计3，直接 $`A\to Z`$ 却只有2；多绕一圈多赚1。PBRS 则为 $`1-1+2=2`$，直接到达也为2。两条轨迹原回报均为1，整形后均为3，保持原任务对长度的无差别。

当 $`\gamma=0.9`$，必须匹配折扣求和：

```math
1.1+0.9(-0.8)+0.9^2(2)=2.
```

直接路径的原回报为1，绕圈路径为 $`0.9^2=0.81`$；整形后分别为3和2.81。原目标已有的“更早成功”偏好得到保留。

但两步闭环自身的折扣势差为 $`1.1-0.72=0.38`$，**不是零**。它等于 $`(0.9^2-1)\Phi(A)`$，是尚未结清的边界项。只有未折扣闭环才直接和为零；折扣情形需要看完整终止轨迹或无限尾部。

### 3. 终点、有限时域与 $`\gamma`$ 的条件

核心条件是让末项不随行为产生新的偏好：

- **无限折扣任务**：$`\gamma\lt 1`$，有界势足以保证 $`\gamma^T\Phi(s_T)\to0`$。

- **有限回合**：最方便的充分条件是所有实际终点势为零，包括成功、失败、放弃，以及任务规定的预算耗尽。

- **零势并非唯一可能**：固定 $`T`$、所有终点势同为常数 $`c`$，仍只增加共同常数；$`\gamma=1`$ 时共同终点常数也不依赖时长。但时长可变且 $`\gamma\lt 1`$，非零 $`c`$ 会引入 $`\gamma^Tc`$。

- **未折扣无限循环不在保证内**：1999 年原文对 $`\gamma=1`$ 假定所有策略最终到达吸收终点。有限时域可把时刻纳入状态。[people.eecs.berkeley.edu+1](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf?utm_source=chatgpt.com)

数值上，若将上例终点势改成4，$`\gamma=0.9`$，到达即停止，则直接路径辅助回报为 $`2+0.9\times4=5.6`$，三步路径为 $`2+0.9^3\times4=4.916`$。同一个非零终点势也会增加长度偏好。

尤其要区分：**终点势置零，不等于把最后一次势差奖励删掉。** 最后一跳正负责结清先前积累的势；Grześ 2017 §4.1 明确纠正了删除最后一跳的做法。[ifaamas.org](https://www.ifaamas.org/Proceedings/aamas2017/pdfs/p565.pdf?utm_source=chatgpt.com)

如果原任务只看未折扣终局正确性 $`R`$，自然口径是 $`\gamma=1`$。为了整形方便改成0.99，可能已经改变原任务；PBRS 只保持相同折扣口径下的目标。

## 三、VLM-PBRS：从偏好标签到策略训练

原文的构造链可以拆成四步。

**第一，图像对偏好。** 从交互缓存采样两幅单帧图像，加入任务目标描述，让 VLM 比较目标完成程度并输出偏好；无偏好样本不用于偏好模型训练。

**第二，学习标量评分。** 用 Bradley–Terry 形式

```math
P_\psi(I_a\succ I_b)
=\frac{\exp r_\psi(I_a)}
{\exp r_\psi(I_a)+\exp r_\psi(I_b)}
```

及交叉熵学习图像评分 $`r_\psi`$。这一阶段得到的是偏好代理，不是已经校准的成功概率。[researchgate.net+1](https://www.researchgate.net/publication/408106242_Automating_Potential-based_Reward_Shaping_with_Vision_Language_Model_Guidance?utm_source=chatgpt.com)

**第三，转成势函数。** 原文式(5)规定：

```math
\Phi(s)=
\begin{cases}
0,&s\text{ 为终点},\\
0.9\,\sigma(r_\psi(s)),&\text{其他情况}.
\end{cases}
```

**第四，取势差训练。** 将 $`r+F`$ 交给 SAC；偏好模型更新后，算法1第19行重算 replay buffer 中的整形奖励，并继续采样、标注、训练。[researchgate.net](https://www.researchgate.net/publication/408106242_Automating_Potential-based_Reward_Shaping_with_Vision_Language_Model_Guidance?utm_source=chatgpt.com)

由此应分清三类结论：

| 层次 | 可以支持的判断 |
| --- | --- |
| 结构保证 | 匹配折扣、相邻势值一致、边界正确时，完整回报只平移；势模型不必准确。 |
| 标签质量 | 决定代理是否提供有用的进展信息，影响有限训练的探索、估计误差和学习速度。 |
| 实验观察 | 论文报告所测机器人任务中的加速，也报告错误标签可能拖慢早期学习；这些不等于任意训练器都不会变差。 |

其中第二、三层不能由第一层推出。原文使用0.9限制势的幅度，还意在让奖励为1的成功转移保持正奖励；这是学习上的设计选择，不是策略保持定理必须要求势小于1。

论文也并非无需在线标注：它采用16B/8B VLM，默认每4000环境步查询20个图像对。实验使用固定回合、处于目标状态时每步给1的机器人 SAC 设置；与你们仅终局 $`R`$ 的 Group Advantage 不同。原文 §7 还承认动态整形造成的非平稳性可能妨碍收敛。[researchgate.net+1](https://www.researchgate.net/publication/408106242_Automating_Potential-based_Reward_Shaping_with_Vision_Language_Model_Guidance?utm_source=chatgpt.com)

## 四、进入 Group Advantage 后，什么消失，什么留下？

令 $`h_t`$ 为动作前历史，包含题目、图像、此前定位、裁剪、读取和工具观察。这样可以讨论部分可观测的视觉 Agent，而不假设单张裁剪图已包含全部状态。

### 1. 完整回报：逐条优势可以完全相等

对同题第 $`i`$ 条轨迹定义

```math
Z_i=\sum_{t=0}^{T_i-1}\gamma^t r_{i,t}.
```

若同起点、使用同一势函数、终点势为零，则

```math
Z'_i=Z_i-\Phi(h_0)=Z_i-c.
```

因此，无论只减组均值，还是再除组标准差，

```math
A'_i
=\frac{Z'_i-\overline{Z'}}{\operatorname{std}(Z')+\epsilon}
=\frac{Z_i-\bar Z}{\operatorname{std}(Z)+\epsilon}
=A_i.
```

这是**同一批数据上逐样本严格相等**，比“最优策略不变”更具体。若其余损失、输入和优化过程相同，把优势广播到各 token 后，梯度也相同；此时 PPO ratio clipping 同样不会制造差异。

轨迹长短不同也不妨碍上述抵消，前提是完整回报与势差的折扣一致。反之，势差用了 $`\gamma\lt 1`$，训练却直接不折扣地累加，就会留下路径项：

```math
\sum_tF_t
=-\Phi(h_0)+(\gamma-1)\sum_{t=1}^{T-1}\Phi(h_t).
```

### 2. Return-to-go：留下的是当前历史 baseline

从时刻 $`t`$ 开始求剩余回报：

```math
U_{i,t}=\sum_{k=t}^{T_i-1}\gamma^{k-t}r_{i,k},
\qquad
U'_{i,t}=U_{i,t}-\Phi(h_{i,t}).
```

因此，势函数成为当前动作之前的历史 baseline。对冻结、停止梯度、没有未来信息泄漏的势，在理想 on-policy score-function 估计下：

```math
\mathbb E\!\left[
\nabla_\theta\log\pi_\theta(a_t\mid h_t)\Phi(h_t)
\mid h_t\right]=0.
```

这说明线性估计器的**期望梯度**不因该 baseline 改变；有限批次中的对应求和通常不为零，方差可能降低，也可能升高。

若逐时刻跨轨迹中心化，因为各轨迹已经处在不同历史，会留下

```math
A'_{i,t}=A_{i,t}
-\left[\Phi(h_{i,t})-\overline{\Phi}_t\right].
```

但这没有回答“哪次裁剪导致答对”“哪次读取纠正了错误”。若精确价值函数也同步变换为 $`V'=V-\Phi`$，则真实优势仍满足 $`Q'-V'=Q-V`$。**稠密数值不等于真实步骤因果标签。**

### 3. 两个同题手算例子

取 $`\gamma=1`$，两条三步轨迹，A 的证据一致，B 中途出现矛盾。假设势模型确实看出了后者：

| 项目 | A | B |
| --- | --- | --- |
| 势序列 $`(\Phi_0,\Phi_1,\Phi_2,\Phi_3)`$ | $`(0.5,0.8,0.9,0)`$ | $`(0.5,0.9,0.2,0)`$ |
| 势差序列 | $`(0.3,0.1,-0.9)`$ | $`(0.4,-0.7,-0.2)`$ |
| 完整辅助回报 | −0.5 | −0.5 |

**例一：A 答对、B 答错。** 原总回报为 $`(1,0)`$，中心化得到 $`(0.5,-0.5)`$。整形后总回报为 $`(0.5,-0.5)`$，中心化仍是 $`(0.5,-0.5)`$。忽略 $`\epsilon`$，标准化后两者都为 $`(1,-1)`$。

**例二：两条都答对。** 原各步奖励均为 $`(0,0,1)`$：

| 项目 | A | B |
| --- | --- | --- |
| 整形后各步奖励 | $`(0.3,0.1,0.1)`$ | $`(0.4,-0.7,0.8)`$ |
| 整形后总回报 | 0.5 | 0.5 |
| 序列 Group Advantage | 0 | 0 |
| 整形后 return-to-go | $`(0.5,0.2,0.1)`$ | $`(0.5,0.1,0.8)`$ |

逐时中心化 RTG 后，第二步为 $`(+0.05,-0.05)`$，第三步为 $`(-0.35,+0.35)`$。最后一步反而给 B 更大的正残差，因为它从较低势的历史答对了。这正体现 baseline 的作用，不能读成“B 的矛盾证据值得奖励”。

## 五、哪些实现改动会改变结论？

**局部替换。** 直接把 $`F_t`$ 当作该步 advantage，或只奖励定位、裁剪而删掉回退与终点项，没有保留完整抵消结构。PBRS 定理不自动覆盖这种训练权重。

**动态势。** 动态本身并非问题。正确形式是

```math
F_t=\gamma\Phi_{t+1}(h_{t+1})-\Phi_t(h_t),
```

相邻边界必须使用同一个带时间索引的数值。这对应 Devlin–Kudenko 2012 §3.1、式(4)–(7)。[ifaamas.org](https://www.ifaamas.org/Proceedings/aamas2012/papers/2C_3.pdf?utm_source=chatgpt.com)

若每步换模型，却在本步两端都使用当前 $`\Phi_t`$，完整回报还会留下

```math
\sum_{t=1}^{T-1}\gamma^t
[\Phi_{t-1}(h_t)-\Phi_t(h_t)].
```

冻结一组轨迹的势模型并缓存边界分数最简单；随机重算同一历史，也可能破坏数值一致性。

**截断。** 在非终点 $`K`$ 截断会留下 $`\gamma^{K-t}\Phi(h_K)`$。若原任务继续，应配合 $`V'(h_K)=V(h_K)-\Phi(h_K)`$ 做一致 bootstrap。把计算截断强行当终止，只能支持截断任务的结论。

**归一化与 clipping。** 必须看它们作用在哪里：

| 操作 | 判断 |
| --- | --- |
| 对势乘固定系数，或先固定变换势、再取差并处理终点 | 仍可保持势差结构 |
| 完整回报之后组中心化、组标准化 | 共同常数平移会严格消失 |
| 对各步势差分别缩放、归一化或 clip | 一般不再保证抵消 |
| RTG 优势按结果相关标准差缩放 | baseline 的零期望论证不自动成立 |
| PPO ratio clipping | 输入优势相同时仍相同；仅相差 baseline 时，非线性 surrogate 一般不等价 |

例如势序列 $`0\to0.4\to0.8\to0`$ 的差为 $`0.4,0.4,-0.8`$，合计零。逐步 clip 到 $`[-0.5,0.5]`$ 后变成 $`0.4,0.4,-0.5`$，凭空留下0.3。

这些区别说明：**回报恒等式、最优策略集合保持、期望梯度相等、有限样本梯度相等，是四个不同命题。**

## 六、对三项需求的贴切程度

| 需求 | PBRS 内部的判断 |
| --- | --- |
| 探索 | **条件性贴切。** 势差可以影响局部价值更新、初始化与有限训练动态；完整回报 Group Advantage 下则没有新增 actor 信号。 |
| 步骤信用 | **有限贴切。** 可提供价值估计的进展先验，但 RTG 中仍是历史 baseline，不能识别反事实因果贡献。 |
| 观察一致性 | **作为保证机制不贴切。** 势模型可以读取证据历史，但识别矛盾需要额外信息与能力，势差代数不会赋予它这些能力。 |

尤其是例二：若可靠策略与证据矛盾但总能答对的策略，在原 $`R`$ 下都最优，严格保持整个最优策略集合，就必须保留两者。不能同时要求“集合完全不变”和“把不可靠策略排除出最优集合”。

有限训练可能受先验影响，更常选到可靠策略；这不是可靠性保证。若希望正确答案之外的证据一致性成为严格目标偏好，就需要原奖励或约束表达它。单纯把“可靠性分数”放进严格 PBRS，不会改变这个事实。

同理，原任务若不惩罚重复、也不评价步骤成本，PBRS 不能在保持完整目标的同时，凭空加入永久的重复惩罚。

## 七、最轻可成立的候选与方法启示

如果坚持现有**序列级完整回报 Group Advantage**，结论很明确：严格 PBRS 会被消掉，没有必要增加这条计算支路。

若允许改为步骤 RTG 估计，可以成立的轻量候选是：**复用已有历史表示，训练一个有界标量小头作为势；整组冻结，缓存势值，真实终点设零。** 用此前轨迹已有的 $`(h_t,R)`$ 拟合剩余成功回报，无须在线大模型 judge。它是成功回报代理，不应被称为观察可靠性的监督器。

取 $`\gamma=1`$，使用留一法组均值，一种可以明确解释的权重是

```math
w_{i,t}
=R_i-\bar R_{-i}
-\bigl[\Phi(h_{i,t})-\Phi(h_0)\bigr].
```

它恰好等于整形 RTG 减去其他轨迹的整形完整回报均值。在独立同题采样、冻结势、按轨迹累加步骤 score、没有 clipping 和结果相关归一化的 on-policy 估计中，附加项具有 baseline 的零期望性质。恢复现有复杂 surrogate 后，需要重新分析相应梯度，不能直接沿用这个结论。

其成本和边界也比较清楚：

- **数据**：已有轨迹与终局 $`R`$ 即可；若坚持图像对偏好代理，才需要另备偏好标签或离线 VLM 标注。

- **forward**：复用缓存表示时，每个非终止历史增加一次小头计算；若重新编码裁剪图，须另计视觉编码成本。

- **误差**：势估计错误不破坏正确实现下的完整回报恒等式，却可能提高方差、误导早期训练；全组失败时也可能学成几乎常数。

- **梯度边界**：势值对 actor 停止梯度；不要用当前轨迹结局拟合后立即给自身充当 baseline。通过辅助损失更新共享主干，会产生 PBRS 定理之外的梯度。

因此，这个候选能合理主张的是“改变估计与优化动态”，尚不能主张改善探索、获得真实步骤信用或保证证据一致性。

值得借用的研究方法可以提炼为三个连续问题：

**先要保留什么？** 明确原奖励、折扣、终止规则，以及究竟保留最优策略集合还是更强的回报排序。

**怎样构造抵消结构？** 先推导完整回报及边界，确认哪些项消失，再检查训练器是否也把所需信号消掉。

**剩下的自由度适合学习什么代理？** 可以学习距离、进展排序或成功回报，但代理准确性负责训练效用，结构负责目标保持，两者分工不同。

终局正确性、图像偏好、历史评分、势差奖励和优势估计各有角色。只有放入一致差分并满足边界条件的标量函数，才承担这里“势函数”的数学作用。

### 原始来源与定位

- **Ng、Harada、Russell，1999**：[原论文 PDF](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf?utm_source=chatgpt.com)；[Berkeley 官方书目](https://www2.eecs.berkeley.edu/Pubs/Faculty/russell.html?utm_source=chatgpt.com)。核心为 PDF pp.3–5，§§2.1、3。

- **Müller、Kudenko，2026**：[arXiv 原始记录](https://arxiv.org/abs/2606.27180?utm_source=chatgpt.com)；[本次实际读取的原稿全文转写](https://www.researchgate.net/publication/408106242_Automating_Potential-based_Reward_Shaping_with_Vision_Language_Model_Guidance?utm_source=chatgpt.com)。构造见 pp.5–9；参数见 p.20、表3。

- **Grześ，2017**：[Reward Shaping in Episodic Reinforcement Learning](https://www.ifaamas.org/Proceedings/aamas2017/pdfs/p565.pdf?utm_source=chatgpt.com)。终止边界见 §4.1，印刷 pp.567–568，式(3)。

- **Devlin、Kudenko，2012**：[Dynamic Potential-Based Reward Shaping](https://www.ifaamas.org/Proceedings/aamas2012/papers/2C_3.pdf?utm_source=chatgpt.com)。动态势见 PDF p.3，§3.1、式(4)–(7)。

- **会议归属核查**：[ICML 2026 正式 PMLR 第306卷目录](https://proceedings.mlr.press/v306/?utm_source=chatgpt.com)。本轮未检出目标论文的正式记录。
