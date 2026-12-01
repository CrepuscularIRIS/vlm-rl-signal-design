**我选择的唯一主经典对象是 Sutton、McAllester、Singh、Mansour（1999）的策略梯度定理，具体采用它在有限时域、完整历史树上的“对动作求和”形式。** 在这个对象中，匹配前缀的真实 LOOK/STOP 续写提供条件动作价值的样本；两臂之差负责当前门的信用，两臂内部的续写梯度负责 crop、推理和答案的学习。

因此，本题的主问题应定为：**由条件价值估计支撑的原策略梯度估计**。如果目标改成部署时模拟几次、直接选表现更好的动作，经典 policy rollout 会更贴切；但它不足以单独说明你们关心的共享参数三项梯度、强制分层权重、token mask 和历史占用。

完整保存版已完成：

**[look_stop_classical_report_zh.pdf](https://chatgpt.com/library?file_id=libfile_fde3_f-4116b1dbd0f0819189ef08d1317d961c_9b01651cbad0819180ed76fcf2da41b1&account_id=personal)**

报告共 **20 页、41 个公式**，包含完整推导、两种采样算法、手算例子、失效反例、原文核读记录与近邻对照。以下给出能够独立阅读的主线和关键结论。

本次只依据你提供的条件性构造与原始论文，没有读取两份本地重审报告，没有查看你们的代码或轨迹，也没有运行模型实验。文中的概率和成本数字均为教学设定。

---

## 一、经典选择：为什么是策略梯度定理

### 1. 少量经典原问题

| 经典对象 | 原来解决的具体问题 | 本题中的位置 |
| --- | --- | --- |
| Sutton 等，1999，策略梯度定理 | 在函数逼近下，如何直接调整可微随机策略，使更新对应长期任务回报 | **唯一主对象**：容纳当前门、两臂内部参数和全局历史占用 |
| Tesauro、Galperin，1996，在线 Monte Carlo rollout | 给定基策略，模拟不同第一步动作之后的长期结果，再选择动作 | 决策改进近邻；说明“固定第一步、之后交还当前策略”的含义 |
| Ng、Jordan，2000，PEGASUS | 在可显式控制随机数的模拟器中，用共同随机场景比较策略 | 采样接口近邻；界定 reset 与随机数耦合的区别 |

这些工作起初由经典问题 Recall 得到，本次均打开原文核读了相关部分。其书目信息与实际阅读范围如下。

| 原始论文 | 正式出处 | 本次核读范围 |
| --- | --- | --- |
| Richard S. Sutton、David A. McAllester、Satinder P. Singh、Yishay Mansour，*Policy Gradient Methods for Reinforcement Learning with Function Approximation* | NIPS 1999；*Advances in Neural Information Processing Systems 12*，论文集出版于 2000 年，1057–1063 | 导言、第 1 节 Theorem 1、附录起始状态公式 Eq. (7)；核查 Theorem 2、3 的假设与保证范围。[原文](https://papers.neurips.cc/paper_files/paper/1999/file/464d828b85b0bed98e80ade0a5c43b0f-Paper.pdf?utm_source=chatgpt.com) |
| Gerald Tesauro、Gregory R. Galperin，*On-line Policy Improvement using Monte-Carlo Search* | NIPS 1996；*Advances in Neural Information Processing Systems 9*，1068–1074 | 第 1、1.1 节的原问题与 rollout 构造。[原文](https://papers.nips.cc/paper_files/paper/1996/file/996009f2374006606f4c0b0fda878af1-Paper.pdf?utm_source=chatgpt.com) |
| Andrew Y. Ng、Michael I. Jordan，*PEGASUS: A Policy Search Method for Large MDPs and POMDPs* | UAI 2000，406–415 | 第 2–3 节，尤其 deterministic simulative model 与随机场景复用；不借用未展开核查的复杂度结论。[原文](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgJordan-Pegasus-UAI2000.pdf?utm_source=chatgpt.com) |

主论文的关键贡献是给出性能梯度的动作求和表达式；rollout 论文的目标更直接地指向在线选动作；PEGASUS 的随机数接口比“能恢复一个状态”更强。这里不把三者拼成三个并列模型。[papers.neurips.cc+2](https://papers.neurips.cc/paper_files/paper/1999/file/464d828b85b0bed98e80ade0a5c43b0f-Paper.pdf?utm_source=chatgpt.com)

势函数另用 Ng、Harada、Russell 的 *Policy Invariance under Reward Transformations: Theory and Application to Reward Shaping*，ICML 1999，278–287，作为合法奖励变换的边界约束。本次核读第 2–3 节、Theorem 1 的充分性、Corollary 2 和 Remark 1；未把必要性附录全部当作已精读内容。[原文](https://ai.stanford.edu/~ang/papers/shaping-icml99.pdf?utm_source=chatgpt.com)。[ai.stanford.edu](https://ai.stanford.edu/~ang/papers/shaping-icml99.pdf?utm_source=chatgpt.com)

### 2. “观察价值”与“计算价值”在这里意味着什么

```math
Q_L(h)-Q_S(h)
```

可以准确称为：**在给定历史、给定当前策略和两种动作语义下，先 LOOK 相对于现在 STOP 的期望终局正确性增量。**

它已经是一个合法的动作价值差，无须先引入元推理理论。

若要严格称为 value of computation，则还需明确计算状态、允许的计算操作、终止回答规则，以及效用与计算成本的定义。成本可以明确设为零，但不能一面只优化正确性，一面暗中用“计算价值”引入成本奖励。LOOK 还是一种外部感知动作，未必等同于经典意义上的内部计算操作。

本报告保持最终正确性奖励不变，把计算成本放在**采样预算约束**中。

---

## 二、先讲经典原问题：为什么会有三项梯度

### 1. 一棵最小树

先设一个教学机器人。它在状态 $`s`$ 选择 $`a`$ 或 $`b`$，之后环境转移、策略继续，最终成功记 1、失败记 0。以下把“环境转移与之后按同一个当前策略行动”压缩为两臂终局分布；这是教学缩减，不是声称原论文使用了这个例子。

这里有三个不同问题：

1. **决策问题：**现在先走哪一臂？
2. **估计问题：**先固定一臂、之后继续当前策略，其成功概率是多少？
3. **学习问题：**如何调整参数，使整个策略的期望成功率上升？

真实续写直接提供第二个问题的样本。对估值取最大值服务于第一个问题。本次用策略梯度定理把第二个问题接到第三个问题。

主论文面对的是函数逼近下的策略学习。对近似动作价值取 argmax，可能因微小估值变化突然切换动作与访问分布；因此它研究直接参数化的可微随机策略及其性能梯度。[papers.neurips.cc](https://papers.neurips.cc/paper_files/paper/1999/file/464d828b85b0bed98e80ade0a5c43b0f-Paper.pdf?utm_source=chatgpt.com)

### 2. 为什么朴素方案不够

“同一状态各试一次，赢的动作得到正信用”仍有三个缺口：

- 一次成功或失败不是已知动作价值。
- 两臂的后续行为也由共享参数决定，不能只求第一步动作概率的导数。
- 固定状态下正确的估计，不自动具有全局目标所需的访问频率。

关键不是给配对差起一个新名字，而是明确它估计的数学对象和进入更新的位置。

### 3. 变量和信息顺序

使用有限时域、终局奖励的完整历史树。动作前先固定：

- 完整历史 $`h`$；
- 当前参数快照 $`\theta_0`$；
- 工具状态、剩余预算和解码规则。

随后采样动作，真实执行环境转移，再由同一快照策略继续至最终答案。终局才记录真实正确性 $`R`$。

令

```math
V_t^\theta(h)=\sum_a\pi_\theta(a\mid h)Q_t^\theta(h,a).
```

这里 $`Q_t^\theta(h,a)`$ 是“固定当前动作，之后继续当前策略”的价值，**不是之后改用最优策略的价值**。

### 4. 决定性的证明步骤

直接使用乘积法则：

```math
\nabla V_t(h)
=
\underbrace{\sum_a\nabla\pi_\theta(a\mid h)Q_t(h,a)}_{b_t(h)}
+
\sum_a\pi_\theta(a\mid h)\nabla Q_t(h,a).
```

环境规律与奖励不直接依赖参数时，

```math
\nabla Q_t(h,a)
=
\mathbb E[\nabla V_{t+1}(H_{t+1})\mid h,a].
```

于是

```math
\nabla V_t(h)
=
b_t(h)+
\mathbb E_\pi[\nabla V_{t+1}(H_{t+1})\mid h].
```

递归展开到终局，得到有限历史树版本：

```math
\boxed{
\nabla J(\theta)
=
\sum_t
\mathbb E_{H_t\sim d_t^\pi}
\left[
\sum_a\nabla\pi_\theta(a\mid H_t)Q_t^\pi(H_t,a)
\right].
}
```

这是本报告对原论文 Theorem 1 与附录证明的有限时域转写。**后续的 $`\nabla Q`$ 被递归计入未来节点，并没有消失。** 原定理不显式出现 $`\nabla d^\pi`$，也不表示历史占用分布可以任意替换。[papers.neurips.cc](https://papers.neurips.cc/paper_files/paper/1999/file/464d828b85b0bed98e80ade0a5c43b0f-Paper.pdf?utm_source=chatgpt.com)

这就解释了一个常见混淆：

> 全局策略梯度中，每个局部动作项可以把 $`Q`$ 当停止梯度的系数；但固定一个 $`h`$，求它整棵子树的导数时，不能把两臂的 $`\nabla Q`$ 删除。

### 5. 精确保证是什么

以上需要有限时域或足够的可积性、可微策略、固定环境与奖励，以及合法交换求导和期望。

它首先给出的是**梯度恒等式**。用真实续写替代 $`Q`$，还需正确条件分布，才能获得**条件无偏估计**。这两点都不是“每一步更新必然改善”的保证。

原论文的兼容函数逼近定理还有额外条件；本报告没有用它引入 critic。其收敛结果也不能升级为有限样本、带 clipping 与组内归一化的 GRPO 必然改善。[papers.neurips.cc](https://papers.neurips.cc/paper_files/paper/1999/file/464d828b85b0bed98e80ade0a5c43b0f-Paper.pdf?utm_source=chatgpt.com)

---

## 三、逐项对应到 LOOK/STOP

| 经典对象 | 本题中的严格对应 |
| --- | --- |
| 状态 | 原图、全部既往文字、工具动作、观察、预算及恢复所需状态 |
| LOOK | 在原策略支持内进入观察分支，按原条件策略选 crop，真实执行工具，再自然继续 |
| STOP | 在原策略支持内进入不再获取新观察的回答模式，真实生成答案 |
| 回报 | 最终答案的真实任务正确性 |
| 两臂价值 | 固定当前分支、之后继续同一当前策略的期望回报 |
| reset | 恢复完整操作条件；仅重放文字不必然恢复隐藏工具状态 |

若工具有未由可见历史决定的隐藏状态 $`z`$，恢复一个固定快照后反复采样，严格估计的是 $`Q(h,z,a)`$。要写成 $`Q(h,a)`$，还需 $`z`$ 由 $`h`$ 决定，或按正确的 $`z\mid h`$ 分布平均。

假设真正存在一个可读概率的二元门，令

```math
p=\pi_\theta(L\mid h),\qquad
\Delta=Q_L-Q_S.
```

那么

```math
V(h)=pQ_L+(1-p)Q_S,
```

从而

```math
\boxed{
\nabla V(h)
=
\nabla p\,\Delta
+
p\nabla Q_L
+
(1-p)\nabla Q_S.
}
```

三项分别负责：

1. 当前选择 LOOK 还是 STOP；
2. LOOK 臂里的 crop、后续推理和答案；
3. STOP 臂里的答案生成。

对一个独立门 logit $`\ell`$，第一项为

```math
\frac{\partial V}{\partial\ell}\Big|_{\mathrm{gate}}
=
p(1-p)\Delta.
```

共享参数时，这只是完整梯度的一部分。

---

## 四、手算：一次配对为什么会误判

### 1. LOOK 很常见，而且确实更好

设

```math
Q_S=0.5,\qquad Q_L=0.9,\qquad p=0.9.
```

则

```math
V=0.86,\quad
\Delta=0.4,\quad
A_L=0.04,\quad
A_S=-0.36.
```

门 logit 的真梯度是

```math
g_\ell=0.9\times0.1\times0.4=0.036.
```

两臂独立各续写一次，令 $`D=R_L-R_S`$：

| LOOK 回报 | STOP 回报 | 概率 | 配对差 $`D`$ |
| --- | --- | --- | --- |
| 1 | 1 | 0.45 | 0 |
| 1 | 0 | 0.45 | +1 |
| 0 | 1 | 0.05 | −1 |
| 0 | 0 | 0.05 | 0 |

因此，一次配对：

- 有 **5%** 概率给出错误方向；
- 有 **50%** 概率不给方向；
- 仍满足 $`\mathbb E[D]=0.4`$。

并且

```math
\mathrm{Var}(D)=0.34.
```

独立重复 $`n`$ 对后，

```math
\mathrm{Var}(\widehat\Delta)=\frac{0.34}{n}.
```

例如 $`n=100`$ 时，差值均值的标准误约为 $`0.0583`$，相应门梯度估计的标准误约为 $`0.00525`$。

**反复配对估计的是当前策略下的条件价值差，不能直接揭示“训练好以后 LOOK 能有多大潜力”。**

### 2. LOOK 很少，而且当前确实很差

再设

```math
p=0.01,\quad Q_L=0.1,\quad Q_S=0.5.
```

则

```math
V=0.496,\qquad
\Delta=-0.4,\qquad
g_\ell=-0.00396.
```

这时更准确的信用仍然建议降低 LOOK，因为当前 LOOK 分支确实更差。

20 条原策略 i.i.d. 续写中完全没有 LOOK 的概率为

```math
0.99^{20}\approx0.8179.
```

主动分层可以消除“这组数据没有 LOOK 样本”的问题，却不会自动消除原目标中的小概率权重。例如，若 LOOK 臂内部成功率为 $`Q_L=\sigma(\beta)=0.1`$，则

```math
p\frac{\partial Q_L}{\partial\beta}
=
0.01\times0.1\times0.9
=
0.0009.
```

即使后来 $`\Delta`$ 变成 $`+0.4`$，在独立 logit 的局部梯度流中，

```math
\dot p=[p(1-p)]^2\Delta
\approx0.0000392.
```

所以必须区分：

- **同一个动作得到更准确的信用；**
- **罕见分支获得样本覆盖；**
- **罕见分支摆脱缓慢学习的动力学。**

它们不是同一个结论。本报告只建立前两者与原梯度的关系，不代替下一轮训练动力学设计。

---

## 五、最低复杂度算法与明确的 loss

以下固定采样快照 $`\theta_0`$，以 $`\mathrm{sg}`$ 表示停止梯度。所有 $`S`$ 都是需要**最大化**的 surrogate；使用梯度下降时取

```math
\mathcal L=-S.
```

每臂均值为

```math
\widehat Q_a=\frac1{n_a}\sum_iR_{ai},
\qquad
\widehat\Delta=\widehat Q_L-\widehat Q_S.
```

最简门项是

```math
\boxed{
S_{\mathrm{gate}}(\theta)
=
p_\theta(h)\,\mathrm{sg}(\widehat\Delta).
}
```

在 $`\theta_0`$ 处，其条件期望梯度就是 $`\nabla p\,\Delta`$。

### 1. 算法 A：复用原分支，补跑相反分支

步骤是：

1. 原动作 $`A_0`$ 按原门概率采样；
2. 保留其原条件续写 $`Y_0`$ 与真实回报 $`R_0`$；
3. 恢复相同历史和工具快照；
4. 在另一臂的原条件分布中补跑到答案；
5. 用两臂回报构造 $`\widehat\Delta`$。

令

```math
f_0(\theta)
=
\log K_\theta(Y_0\mid h,A_0),
```

其中 $`K_\theta`$ 是臂内条件续写分布，排除当前门的 score。则固定 $`h`$ 的最小完整 surrogate 为

```math
\boxed{
S_A(\theta)
=
p_\theta(h)\,\mathrm{sg}(\widehat\Delta)
+
\mathrm{sg}(R_0)f_0(\theta).
}
```

在 $`\theta_0`$ 处，

```math
\mathbb E[\nabla S_A\mid h]
=
\nabla p\,\Delta
+
p\nabla Q_L
+
(1-p)\nabla Q_S.
```

这是一个有用的结论：**即使补跑后缀只用于评分、不参与 actor loss，A 仍可补齐固定子树的完整三项梯度。** 原始分支本身按 $`p,1-p`$ 抽样，因此它的后缀梯度在期望上已经正确混合两臂。

但如果原始其他 token 继续使用现有 GRPO，而不是上式的真实回报 score 项，准确说法应是

```math
S_{A,\mathrm{hybrid}}
=
S_{\mathrm{GRPO}}^{\text{原轨迹、其余 score}}
+
S_{\mathrm{gate}}.
```

这可以是有用的实践方案，但不能自动宣称它是完整原任务梯度的无偏估计。组内标准差、clipping、KL 和长度归一化都需分别分析。也应当**替换原门项**，避免保留原门训练后又额外加一次。

### 2. 算法 B：主动分配两臂样本

预先固定 $`n_L,n_S\ge1`$，分别从正确的两臂条件分布采样，所有样本都真实完成答案。

令

```math
f_{ai}(\theta)=\log K_\theta(Y_{ai}\mid h,a).
```

完整 surrogate 为

```math
\boxed{
\begin{aligned}
S_B(\theta)
={}&p_\theta(h)\,\mathrm{sg}(\widehat\Delta)\\
&+\frac{\mathrm{sg}(p_0)}{n_L}
 \sum_i\,\mathrm{sg}(R_{Li})f_{Li}(\theta)\\
&+\frac{\mathrm{sg}(1-p_0)}{n_S}
 \sum_i\,\mathrm{sg}(R_{Si})f_{Si}(\theta).
\end{aligned}
}
```

**样本数量决定估计精度，原门概率决定目标中的两臂权重。**

若把两臂样本拼成统一 batch 平均，设 $`\alpha_a=n_a/(n_L+n_S)`$，则臂内项对应的权重是 $`w_0(a)/\alpha_a`$。外层权重必须停止梯度，否则会增加不属于该构造的乘积求导项。

### 3. 一个方向反转的失效反例

固定 $`p=0.9`$，在 $`\theta=0`$ 附近设

```math
Q_L(\theta)=0.9+\theta,\qquad
Q_S(\theta)=0.5-2\theta.
```

真实目标导数为

```math
\frac{dV}{d\theta}
=
0.9\times1+0.1\times(-2)
=
+0.7.
```

若强制两臂各采一样多，再把所有后缀等权训练，则导数变成

```math
\frac12\times1+\frac12\times(-2)
=
-0.5.
```

方向相反。这是目标权重改变，不是增加样本就会消失的误差。

### 4. mask 应当落在哪里

| 位置 | 本次门项 | 臂内后缀项 |
| --- | --- | --- |
| 共享前缀生成 token | 不作为本次门动作 score | 固定 $`h`$ 时不计前缀动作 score |
| 当前二元门 | 计算门概率的完整导数 | 排除，避免重复 |
| LOOK 的 crop 参数与之后模型 token | 不把一个门差值无差别广播整段 | 计入条件策略 score |
| STOP 的答案 token | 不作为额外门动作 | 计入条件策略 score |
| 工具输出、图像观察、padding | 无策略动作 score | 不计 loss |

还需区分：**mask 前缀动作 score，不等于把网络处理前缀的计算图全部 detach。** 后续 logits 对共享参数的导数仍可能经过前缀和图像计算；只复用停止梯度的旧 KV cache，不一定保留完整共享参数梯度。

这些无偏结论定位在采样快照 $`\theta_0`$。同一批数据反复多轮更新，需要进一步处理分布变化；token PPO ratio 与 clipping 不能自动替代完整条件续写的重要性校正。

---

## 六、“强制两臂”什么时候仍在估计原策略

假设原动作空间被穷尽地分成 $`L,S`$ 两类，那么强制进入某类后，类内动作必须来自

```math
\Pr(u\mid h,A=a)
=
\frac{\pi_0(u\mid h)\mathbf1\{u\in\mathcal A_a(h)\}}
     {w_0(a\mid h)}.
```

也就是说，主动分层只改变外层类别的采样频率，保留各类内部的正确条件分布。

以下情况要分开：

- **真正的即时二元门：**可以按类别条件分布采样。
- **类别由整段未来推理决定：**“最终不调用工具”是一个未来事件，普通 token 屏蔽或 prompt 改写未必实现其条件分布。
- **新增“必须去看”的提示词：**历史或策略已经改变，估计的是另一干预下的价值。
- **自由推理已说完“我要放大右上角”，只在最后 tool tag 分叉：**比较只覆盖这个晚期历史下的执行选择，不能自动把信用归给早期计划。
- **硬零概率或支持外动作：**不能作为原策略支持内条件样本处理。
- **非 tool tag token：**不一定等于 STOP，因为之后可能继续思考并调用工具。

还必须统一实际采样分布与训练概率：temperature、top-p、top-k、语法约束都会影响分布和支持。

因此，**可读概率的真实二元门仍是最小实现前置条件，不是本报告确认过的项目事实。**

---

## 七、离开固定 $`h`$：选点、占用与前缀信用

### 1. 全局定理累加局部门项，不是任意累加完整子树

全局策略梯度对访问到的历史累加的是局部项

```math
b(h)=\sum_a\nabla\pi(a\mid h)Q(h,a).
```

若对祖先、子孙节点都使用完整 $`\nabla V(h)`$，会重复计算后代贡献。固定 $`h`$ 的 $`S_B`$ 不能未经计数设计就在多个重叠节点直接相加。

### 2. “选点只看动作前信息”还不够

若只用选中节点代表所有节点的贡献，节点纳入概率为 $`\rho(h)`$，则需要

```math
\widehat G_{\mathrm{selected}}
=
\sum_t\frac{I_t}{\rho(H_t)}\widehat g(H_t).
```

若历史来自另一个 proposal，还需相应历史分布权重。只看动作前信息，解决不了覆盖频率不正确的问题。

例如两个历史原本等概率访问，局部门梯度分别为 $`+0.1,-0.1`$，总平均为零。只选择第一个历史，即使完全依赖动作前信息，也会得到 $`+0.1`$。

### 3. 一个重要例外：替换原有无偏项

若已有完整无偏估计 $`G_0`$，保留所有未选中的原信用，只把选中门替换为同条件均值的配对估计：

```math
\widehat G
=
G_0+
\sum_t I_t
\left(
\widehat g_{\mathrm{pair}}(H_t)
-
\widehat g_{\mathrm{old}}(H_t)
\right),
```

则在适当条件下不需要再除以 $`\rho`$，因为括号内的条件均值为零。

这里仍要求纳入事件在给定动作前历史后，不依赖当前动作和后续结果。整条轨迹结束后挑“成功样本”“长样本”，或按整条路径做 top-$`M`$ 筛选，一般不能仅凭评分函数使用动作前 entropy 就自动满足这一条件。

若 $`G_0`$ 本身是 GRPO surrogate，这个替换也不会把它变成原任务梯度的无偏估计。

### 4. 前缀 token 需要的是 $`V(h)`$

若每条轨迹恰好通过一个固定或在 $`\theta_0`$ 冻结的截点 $`H`$，则

```math
\boxed{
\nabla J
=
\mathbb E\left[
s_{\mathrm{pre}}(H)V(H)+\nabla V(H)
\right].
}
```

其中 $`s_{\mathrm{pre}}`$ 是生成该前缀的模型动作 score。可以用

```math
\widehat V=p_0\widehat Q_L+(1-p_0)\widehat Q_S
```

给前缀终局价值信用。

不能把局部中心化优势直接当作前缀价值：给定 $`H`$，它的均值为零，而前缀需要学习的是“如何到达高价值历史”。提前终止、未到目标门的轨迹也不能被丢弃。

---

## 八、预算与方差：门项最优不等于全梯度最优

### 1. 成本必须分账

至少分别记录：

- 生成 token；
- 前缀重放与图像 prefill；
- crop/zoom 等工具执行；
- 训练中的前向、反向与被训练后缀数量。

模型参数少，不代表这些成本低。

算法 A 的额外续写成本为

```math
\boxed{
C_{\mathrm{extra}}
=
pC_{\mathrm{STOP}}+(1-p)C_{\mathrm{LOOK}}.
}
```

设 $`C_L=10,C_S=2`$：

| $`p`$ | 原分支期望成本 | 补跑相反分支的额外成本 |
| --- | --- | --- |
| 0.9 | 9.2 | 2.8 |
| 0.01 | 2.08 | 9.92 |

因此，补跑并不总是短 STOP。LOOK 很罕见时，补跑通常是昂贵 LOOK。

算法 B 即使不增加 group 条数，也未必保持 token 或工具成本。例如 10 条生成改成 5 LOOK、5 STOP，成本为 60；原 i.i.d. group 在 $`p=0.01`$ 时只有 20.8，在 $`p=0.9`$ 时则是 92。

### 2. 门项的成本分配推导

固定 $`h`$，设

```math
k=p(1-p),\qquad
\sigma_a^2=\mathrm{Var}(R_a\mid h).
```

在各臂内部、两臂之间均独立，且样本数预先固定时，

```math
\mathrm{Var}(\widehat g_\ell)
=
k^2\left(
\frac{\sigma_L^2}{n_L}
+
\frac{\sigma_S^2}{n_S}
\right).
```

在期望成本约束

```math
c_Ln_L+c_Sn_S=B
```

下，对正方差、正成本的连续内点求解，得到

```math
\boxed{
\frac{n_L}{n_S}
=
\frac{\sigma_L/\sqrt{c_L}}
     {\sigma_S/\sqrt{c_S}}.
}
```

具体为

```math
n_a
=
\frac{B\,\sigma_a/\sqrt{c_a}}
{\sigma_L\sqrt{c_L}+\sigma_S\sqrt{c_S}}.
```

第一例中 $`\sigma_L=0.3,\sigma_S=0.5`$，设 $`c_L=10,c_S=2,B=120`$，连续解约为

```math
n_L=6.88,\qquad n_S=25.62.
```

可行整数分配 $`7,25`$ 的成本恰为 120，差值方差约 $`0.02286`$；同成本的 $`10,10`$ 分配方差为 $`0.034`$。

这只是**固定历史、标量门项**的分配结果。它没有证明整个共享参数梯度最优，也没有处理不同历史之间的预算分配。未知方差、整数约束、零方差边界、随机成本与自适应停止，需要另行处理。

### 3. 可以耦合随机数，但必须保持边缘分布

对配对续写，

```math
\mathrm{Var}(\widehat\Delta)
=
\frac{
\sigma_L^2+\sigma_S^2
-
2\,\mathrm{Cov}(R_L,R_S)}
{m}.
```

第一例取同一 $`U\sim{\mathrm{Unif}}(0,1)`$：

```math
R_L=\mathbf1\{U\lt 0.9\},\qquad
R_S=\mathbf1\{U\lt 0.5\},
```

则差值方差为 $`0.24`$，低于独立时的 $`0.34`$。

但若改成

```math
R_S=\mathbf1\{U\gt 0.5\},
```

两臂边缘分布仍正确，差值方差却变成 $`0.44`$。

所以，“同 seed”不等于必然降方差。必须保证每条完整条件轨迹的边缘分布正确；工具随机性也在此列。PEGASUS 对可控随机数模拟器的定义能帮助明确这一接口，但普通 reset 不自动提供有效的正相关耦合。[people.eecs.berkeley.edu](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgJordan-Pegasus-UAI2000.pdf?utm_source=chatgpt.com)

---

## 九、baseline 与势函数仍有明确价值

### 1. 等价 baseline 并不等于无用

动作无关 baseline 满足

```math
\sum_a\nabla\pi(a\mid h)b(h)=0.
```

这说明它不改变期望梯度，不说明它不能降低方差。

第一例中，若暂用精确 $`Q`$ 做手算，独立 logit 的最小方差标量 baseline 为

```math
b^\star=(1-p)Q_L+pQ_S=0.54.
```

抽到 LOOK 时，梯度估计为

```math
0.1(0.9-0.54)=0.036;
```

抽到 STOP 时则为

```math
-0.9(0.5-0.54)=0.036.
```

动作抽样噪声恰好消失。真实终局回报仍有续写噪声，精确 $`Q`$ 也不是已知项目条件；但这个例子已经足以否定“只是 baseline，所以无效”的判断。

全动作枚举时，共同 baseline 会在门项中样本级抵消；原始轨迹和后缀 score 仍可能受益。保留现有 baseline 完全合理，只需准确描述其估计性质。

### 2. 势函数保留为合法信号的约束

在本题有限时域、$`\gamma=1`$、固定势函数且所有终端势为零时，

```math
F_t=\Phi(H_{t+1})-\Phi(H_t)
```

沿路径求和为

```math
\sum_tF_t=-\Phi(H_0).
```

从同一 $`h`$ 出发，两臂都减去相同量，因此

```math
Q_L^{\mathrm{shaped}}(h)-Q_S^{\mathrm{shaped}}(h)
=
Q_L(h)-Q_S(h).
```

这说明合法势函数可以保持策略排序，但不保证训练更快。终端势不同、漏掉最后一步抵消、只给 LOOK 加 bonus，都不能自动得到这个结论。这里保持原正确性奖励不变，仅将势函数定理用于审查未来信号是否合法。[ai.stanford.edu](https://ai.stanford.edu/~ang/papers/shaping-icml99.pdf?utm_source=chatgpt.com)

---

## 十、五篇现代近邻：核读后的有限范围结论

以下核查了实际方法、相关定理或附录，未凭标题判重。完整版本、作者、出处与阅读位置列在 PDF 中。

| 工作 | 核到的真实机制 | 与本题的关键差别 |
| --- | --- | --- |
| **BPO，2607.14171** | 恢复 sandbox，同策略 sibling 真实续写；分叉优势及向前缀传播，树内 PPO 更新 | 局部理论要求相应 i.i.d. 条件；未保证构造 LOOK/answer-now 两臂；选点与全树权重不能仅靠局部定理担保。[arxiv.org](https://arxiv.org/pdf/2607.14171?utm_source=chatgpt.com) |
| **C3，2603.06859** | 恢复完整 trace，独立采样候选消息，每个候选真实续写；加权 LOO 信用 | 理论对候选与续写独立性、样本数提出条件；主要把优势赋给被评估消息的 token，不是自动训练所有后缀，也没有专门的 answer-now 两臂。[arxiv.org+1](https://arxiv.org/html/2603.06859v4?utm_source=chatgpt.com) |
| **VinePPO，2410.01679** | 从原轨迹 prefix 用当前策略做辅助续写估值 | 辅助样本主要用于估值，不直接加入 actor 更新；原轨迹按 reasoning step/token 获得优势。正式发表为 ICML 2025。[arxiv.org+1](https://arxiv.org/html/2410.01679v2?utm_source=chatgpt.com) |
| **ToolGate，2606.03054** | 工具前后增加强制回答 probe，构造代理标签，训练外部门控分类器 | 实际训练不是配对执行/跳过的真实终局续写；probe 增加指令且限制输出；skip 为 no-op 后继续，不等于本题 STOP。[arxiv.org+1](https://arxiv.org/html/2606.03054v1?utm_source=chatgpt.com) |
| **OPO，2611.04943** | 同一 pre-tool prefix 重采 crop，真实执行与续写；候选经过 IoU 拒绝过滤 | 局部使用冻结视觉 judge 的证据奖励，更新观察动作 token；其他 token 使用混合 global reward。既非原始 i.i.d. 两臂，也非仅终局正确性设置。[arxiv.org+2](https://arxiv.org/html/2611.04943v1?utm_source=chatgpt.com) |

### BPO 的“根节点无方差收益”究竟说了什么

BPO 第 4.4 节 Theorem 2 比较的是未标准化 LOO **优势标量**的方差：

```math
\mathrm{Var}(\widehat A_k^{\mathrm{BPO}}\mid s_0)
=
\mathrm{Var}(\widehat A_k^{\mathrm{LOO}}\mid s_0)
-
\frac{K}{K-1}
\mathrm{Var}(V^\pi(S_t)\mid s_0).
```

原定理陈述取 $`t\gt 0`$。把相同全方差分解延伸到固定根节点 $`t=0`$，被减项为零。

**这不是整个 score-weighted 参数梯度的方差定理，也没有覆盖固定一条 LOOK、一条 STOP 的主动分层采样。** 非根节点严格改善还要求被减去的价值方差为正；归一化优势也不是上述等式的同一对象。[arxiv.org](https://arxiv.org/pdf/2607.14171?utm_source=chatgpt.com)

已核读文献明确覆盖了“恢复相同前缀、运行替代动作、真实终局回报提供局部信用”等宽泛思想，因此不能把这些原则本身宣称为创新。五篇指定近邻未直接给出本报告全部配置，也不能据此断言全领域首次。模型判断、数学可写性与他人实验都不是你们项目的科研验证。

---

## 十一、最终主张清单与最小前置条件

### 已成立、尚缺条件、不成立

| 类型 | 主张 |
| --- | --- |
| **成立：恒等式** | 合法二元门下，$`V=pQ_L+(1-p)Q_S`$，完整共享参数梯度包含三项 |
| **条件成立：无偏** | 恢复正确状态、冻结策略、支持内条件续写、正确评分与抽样后，臂均值、差值和上述 surrogate 在 $`\theta_0`$ 处具有所述条件无偏性 |
| **条件成立：A 的完整更新** | 原分支按原策略抽样、原后缀用正确回报 score 时，补跑仅用于门项也不遗漏两臂续写梯度的期望 |
| **条件成立：B 的完整更新** | 主动分层后，臂内项按原门概率加权，而非按生成条数等权 |
| **有限范围成立：方差** | 成本分配公式只优化固定 $`h`$ 的标量门项，依赖明确独立性与成本假设 |
| **有限范围成立：策略保持** | 合法势函数满足终端边界与固定势条件时保持策略排序；不等于训练改善 |
| **尚缺项目条件** | 真二元门、可读概率、支持内 STOP、正确条件 crop 分布、完整工具恢复、采样与训练 likelihood 一致、统一真实正确性评分 |
| **不成立的升级** | 一次配对知道真差；固定 $`h`$ 无偏意味着全局无偏；两臂等数可直接等权训练；更准信用自动打破学习循环；等价 baseline 无用；BPO 根节点结论覆盖所有完整梯度 |

### 最小实现前置条件

在任何具体实现之前，至少应把以下接口定义清楚：

1. **门的语义与支持：**什么事件算 LOOK，什么事件算 STOP，二者是否穷尽且互斥。
2. **概率与条件采样：**能否读取对应概率，并从原策略支持内采样各臂。
3. **恢复状态：**完整历史、工具隐藏状态、预算和解码配置是否能恢复。
4. **统一终局评分：**两臂都完成真实答案，使用相同任务正确性规则。
5. **更新范围：**区分门项、原分支后缀、补跑后缀、前缀 token；避免重复训练。
6. **全局接法：**明确采用原梯度项替换，还是单截点完整子树更新；不要未经设计叠加多个重叠子树。

最低复杂度的理论原型可以从 **A：一条原分支加一条相反分支**开始。它无需 critic、judge 或 world model，也不必训练额外后缀；但“完整原梯度”的保证取决于原后缀信用是否使用相应的合法估计。若保留 GRPO，应把它明确写成门项替换后的混合 surrogate。

### 下一轮最多三个值得继续形象化推导的问题

1. **门究竟位于哪里？**把“早期计划—crop 参数—tool tag—答案模式”画成具体动作树，找出真正可条件采样的二元分叉。
2. **如何把局部估计接回整条轨迹？**比较“原门零均值替换”与“每条轨迹一个截点”的完整信用流，明确哪些前缀和后缀各计一次。
3. **当罕见 LOOK 当前较差时，目标与学习动力学如何区分？**用独立门参数和臂内能力参数的二维例子，单独分析覆盖改善后仍然存在的小梯度问题。
