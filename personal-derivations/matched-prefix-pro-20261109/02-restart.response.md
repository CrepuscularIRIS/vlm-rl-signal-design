**结论：这个方向值得保留，但固定权重 Level II 的一般性解释需要修正。**它准确抓住了“下游能力尚弱，导致入口回避；入口回避，又压低下游学习”的循环。不过，原式在共享 VLM 参数下既不一般是某个固定标量目标的普通梯度，也不保证改善原任务正确率，更不能仅凭“均匀两臂的覆盖因子至多 2”继承保守策略迭代的保证。

完整报告已完成，包含详细推导、手算、两个共享参数反例、算法伪代码、成本表、成立条件表及逐篇阅读记录：

**[agentic_vlm_classical_modeling_report.docx](https://chatgpt.com/library?file_id=libfile_fde3_f-d9f5d1dc6ac08191ac2287f122e8dff5_9b01651cbad0819180ed76fcf2da41b1&account_id=personal)**
25 页，公式可编辑。

以下给出可以独立阅读的主要报告内容。本次仅依据你提供的条件性构造展开，没有读取两份重审报告全文、你们的代码或轨迹，也没有进行实验或数值模拟。

# 一、少量 Recall 后，只选一个主经典对象

| 经典对象 | 原来要解决的具体问题 | 本次定位 |
| --- | --- | --- |
| Kakade–Langford，2002：状态重启与保守策略迭代，CPI | 很少访问的状态难以学好；直接按近似价值大幅换策略，又可能损害性能 | **唯一主对象** |
| Kakade，2001：自然策略梯度 | 普通梯度受到参数坐标及策略几何影响，造成不合适的更新尺度 | 辅助解释正定预条件；不能据此把 Level II 叫作自然梯度 |
| Borkar，1997：双时间尺度随机逼近 | 两组相互作用的递推，在不同渐近时间尺度下如何稳定和收敛 | 只 Recall 并核对摘要；不调用未经全文核读的定理 |

选择 CPI 的理由，是它的原始问题已经包含：**在环境和奖励固定时，下游策略的学习会改变上游动作价值，而当前占用率又会决定下游得到多少学习机会。**这比价值固定的两臂 bandit 更贴切。自然梯度回答的是更新几何；双时间尺度还需要明确的步长比、快系统稳定性等条件，固定两个训练权重并不自动满足它们。[people.eecs.berkeley.edu+2](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/KakadeLangford-icml2002.pdf?utm_source=chatgpt.com)

## 1.1 先讲原来的难题

设有两个状态：

| 当前情况 | 入口策略的合理反应 | 对后续训练的影响 |
| --- | --- | --- |
| 容易到达的状态 $`i`$ 能取得尚可回报 | 经常留在 $`i`$ | 下游状态 $`j`$ 很少出现 |
| 在 $`j`$ 的行为还没学好 | 当前看来，进入 $`j`$ 不划算 | 入口进一步减少进入 $`j`$ |
| 可以直接从 $`j`$ 开始训练 | 不必先等入口愿意过去 | $`j`$ 学好后，进入它的价值才提高 |

这是对原问题的教学改写。Kakade–Langford 原文 §3.2 讨论了链式 MDP，以及两个状态学习相互制约的例子。它关心的困难包括：沿当前策略走，可能很难发现奖励；即使有精确的梯度，低占用状态的改进也可能只产生很小的当前目标梯度。[people.eecs.berkeley.edu](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/KakadeLangford-icml2002.pdf?utm_source=chatgpt.com)

这里有两个不同问题：

- **发现一条已经很好的分支**：好行为已经存在，只是尚未采到。
- **把一条目前不好的分支训练好**：当前分支价值确实低，必须先改善其后续策略。

你们的主问题属于第二种，并可能同时受到第一种困难影响。把 LOOK 的价值当作固定未知常数，会漏掉这个核心。

## 1.2 两个朴素方案为什么不够

**朴素方案一：只沿当前任务梯度更新。**

它没有算错。当前策略很少进入 $`j`$，所以在 $`j`$ 的小幅改善对当前回报贡献确实很小。但这不等于 $`j`$ 对将来能学到的策略不重要。降低估计噪声，也不会自动去掉这个占用率系数。

**朴素方案二：估出哪个动作更好，就立即把整套策略换过去。**

近似价值可能排序错误；新策略还会改变状态分布，让自己进入旧数据覆盖不足的位置。旧分布下平均优势为正，不足以证明大幅换策略之后性能提高。

CPI 同时处理这两件事：**重启提供训练访问，保守策略混合控制分布变化。**仅保留前一半，就不能继承完整保证。[people.eecs.berkeley.edu+1](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/KakadeLangford-icml2002.pdf?utm_source=chatgpt.com)

# 二、主经典对象的变量、信息顺序和证明

## 2.1 先区分三个分布

为避免与你们的分支权重混淆，下面把经典状态重启分布记为 $`\nu`$，保留 $`\mu_L,\mu_S`$ 表示两臂训练权重。

| 对象 | 含义 |
| --- | --- |
| $`D`$ | 原任务的初始状态分布 |
| $`\nu`$ | 训练能够真实重置到的状态分布 |
| $`d_{\pi,\nu}`$ | 从 $`\nu`$ 开始，执行当前策略 $`\pi`$ 后的状态占用分布 |

原文采用有界奖励和折扣 MDP。使用归一化记号：

```math
V^\pi(s)
=(1-\gamma)\,
\mathbb E_\pi\!\left[\sum_{t\ge0}\gamma^t r_t\mid s_0=s\right],
```

```math
Q^\pi(s,a)
=(1-\gamma)r(s,a)+\gamma\mathbb E[V^\pi(s')\mid s,a],
\qquad
A^\pi=Q^\pi-V^\pi.
```

若 $`0\le r\le R_{\max}`$，则 $`V,Q\in[0,R_{\max}]`$。定义

```math
d_{\pi,\nu}
=(1-\gamma)\sum_{t\ge0}\gamma^t\Pr_\pi(s_t=\cdot\mid s_0\sim\nu),
\qquad
\eta_\nu(\pi)=\mathbb E_\nu V^\pi .
```

**环境转移和真实奖励保持固定，$`Q^\pi`$ 随后续策略变化。**这就是本案需要的内生价值变化。重启也不是 world model：它要求能取得相应真实状态，并从那里继续。[people.eecs.berkeley.edu](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/KakadeLangford-icml2002.pdf?utm_source=chatgpt.com)

## 2.2 原算法的信息顺序

原算法先固定当前策略 $`\pi`$，据此定义 $`Q^\pi`$，再产生候选策略 $`\pi'`$，估计候选优势，最后决定是否更新以及更新多大。

令

```math
f(s)=\mathbb E_{a\sim\pi'(\cdot\mid s)}A^\pi(s,a),
\qquad
\mathcal A=\mathbb E_{s\sim d_{\pi,\nu}}f(s).
```

其更新是逐状态的动作分布混合：

```math
\pi_\alpha(\cdot\mid s)
=(1-\alpha)\pi(\cdot\mid s)+\alpha\pi'(\cdot\mid s).
```

这是**每次决策时混合两个动作分布**。它不一般等于混合网络参数、加权两条梯度，或每回合只抛一次硬币决定全程使用哪个网络。[people.eecs.berkeley.edu](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/KakadeLangford-icml2002.pdf?utm_source=chatgpt.com)

## 2.3 决定性证明：先有恒等式，再控制分布误差

以下用统一记号重推关键步骤。

### 第一步：性能差分只是恒等式

沿新策略 $`\widetilde\pi`$ 的轨迹，对

```math
A^\pi(s_t,a_t)
=(1-\gamma)r_t+\gamma\mathbb E[V^\pi(s_{t+1})\mid s_t,a_t]
-V^\pi(s_t)
```

乘 $`\gamma^t`$ 并求和，中间值函数项望远镜消去，得到

```math
\boxed{
\eta_\nu(\widetilde\pi)-\eta_\nu(\pi)
=
\frac{1}{1-\gamma}
\mathbb E_{d_{\widetilde\pi,\nu},\,a\sim\widetilde\pi}A^\pi(s,a)
}
```

这对应原文 Lemma 6.1。注意右端是**新策略占用分布**。未经控制地换成旧分布，等号就不再成立。[people.eecs.berkeley.edu](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/KakadeLangford-icml2002.pdf?utm_source=chatgpt.com)

### 第二步：保守混合使误差成为二阶项

由于当前策略的平均优势为零，

```math
\mathbb E_{a\sim\pi_\alpha}A^\pi(s,a)=\alpha f(s).
```

耦合新旧轨迹：前 $`t`$ 次决策均未使用候选策略的概率为 $`(1-\alpha)^t`$。由此，

```math
\|d_{\pi_\alpha,\nu}-d_{\pi,\nu}\|_1
\le
\frac{2\gamma\alpha}{1-\gamma(1-\alpha)}.
```

记 $`B=\max_s|f(s)|\le R_{\max}`$，代回性能差分式：

```math
\Delta\eta_\nu
\ge
\frac{\alpha}{1-\gamma}
\left[
\mathcal A-
\frac{2\gamma\alpha B}{1-\gamma(1-\alpha)}
\right].
```

一个更松而易用的形式是

```math
\boxed{
\Delta\eta_\nu
\ge
\frac{\alpha\mathcal A}{1-\gamma}
-\frac{2R_{\max}\alpha^2}{(1-\gamma)^2}.
}
```

优势收益是一阶，分布变化损失是二阶。于是，当 $`\mathcal A\gt 0`$ 时，取

```math
\alpha=\frac{(1-\gamma)\mathcal A}{4R_{\max}}
```

可得

```math
\Delta\eta_\nu\ge\frac{\mathcal A^2}{8R_{\max}}>0.
```

这重现了原 Theorem 4.1、Corollary 4.2 的核心机制。保证来自**具体的策略混合、优势信息和步长控制**。[people.eecs.berkeley.edu](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/KakadeLangford-icml2002.pdf?utm_source=chatgpt.com)

### 第三步：停止保证还需要近似贪心器

原文要求近似贪心器输出的 $`\pi'`$ 满足

```math
\mathcal A_{\pi,\nu}(\pi')
\ge
\operatorname{OPT}(\mathcal A_{\pi,\nu})-\varepsilon.
```

这里的 OPT 是对所有逐状态可选策略优化。若只在受限神经策略类中搜索，还要计入表达与优化误差。

结合优势估计误差 $`\varepsilon/3`$、停止阈值 $`2\varepsilon/3`$ 和保守步长，原 Theorem 4.4 给出高概率的重启目标改善及有限次贪心器调用保证，停止时有 $`\operatorname{OPT}\lt 2\varepsilon`$。原文给出的调用上界为 $`72R_{\max}^2/\varepsilon^2`$。**这不是总训练计算量，也没有免费提供大模型的近似贪心器。**[people.eecs.berkeley.edu+1](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/KakadeLangford-icml2002.pdf?utm_source=chatgpt.com)

## 2.4 覆盖常数传递的究竟是什么

定义非负贪心残差：

```math
e_\pi(s)=\max_a A^\pi(s,a)\ge0.
```

非负性来自当前策略对优势的平均为零。令 $`\pi^*`$ 为最优策略，则

```math
\eta_D(\pi^*)-\eta_D(\pi)
\le
\frac{1}{1-\gamma}\mathbb E_{d_{\pi^*,D}}e_\pi.
```

若

```math
C=\left\|\frac{d_{\pi^*,D}}{d_{\pi,\nu}}\right\|_\infty<\infty,
```

便有

```math
\eta_D(\pi^*)-\eta_D(\pi)
\le
\frac{C}{1-\gamma}
\mathbb E_{d_{\pi,\nu}}e_\pi.
```

又因 $`d_{\pi,\nu}\ge(1-\gamma)\nu`$，若贪心残差小于 $`\varepsilon`$，可得

```math
\eta_D(\pi^*)-\eta_D(\pi)
\le
\frac{\varepsilon}{(1-\gamma)^2}
\left\|\frac{d_{\pi^*,D}}{\nu}\right\|_\infty.
```

这对应原 Theorem 6.2 与 Corollary 4.5；若使用上述停止条件，需代入 $`2\varepsilon`$。此外，每步单调改善的是 $`\eta_\nu`$，不是任意原始任务分布下的 $`\eta_D`$。[people.eecs.berkeley.edu+1](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/KakadeLangford-icml2002.pdf?utm_source=chatgpt.com)

# 三、逐项迁移：哪些成立，哪些没有成立

| 经典构件 | 在本案中的合理对应 | 目前的缺口 |
| --- | --- | --- |
| 状态 | 完整历史 $`h`$，包括图像、工具结果和相关状态 | “LOOK”标签本身不是状态 |
| 策略 | 入口决策、工具参数及后续回答的完整策略 | 不能只建模门概率 |
| 状态重启 $`\nu`$ | 能恢复并继续执行的历史分布 | 两臂权重 $`\mu_L,\mu_S`$ 不自动定义它 |
| 状态占用 | 重启后真正经过的历史分布 | 不等于人为设置的两臂采样频率 |
| 近似贪心器 | 对整套后续策略的有保证改善 | 真实跑两臂不等于拥有它 |
| 优势误差 | 候选策略相对最优贪心改善的误差 | 不只是两个成功率的标准误差 |
| 保守步长 | 逐状态策略分布的混合比例 | 不等于 SGD 学习率或 $`\mu`$ |
| 覆盖常数 | 最优策略状态占用相对训练覆盖的密度比 | 二元动作比值至多 2 不能替代 |

因此，**CPI 是贴切的经典建模方向，但现有 Level II 不是已经满足 CPI 条件的算法。**

## 3.1 仅均匀抽两个动作，是否就是状态 restart？

一般不是。

如果能从同一个完整 $`h`$ 真实执行某动作，并把动作产生的完整后继历史作为训练起点，那么它可以诱导一个**局部后继状态重启分布**。但还需要说明：

- LOOK 包含哪些 crop 参数和工具随机性；
- 强制 LOOK 的后续分布，是否等于自然策略条件于 LOOK 的分布；
- 能否恢复相同环境状态；
- 重启后还会访问哪些其他历史。

只写“两个臂各采一半”，尚未回答这些问题。

## 3.2 因子 2 能界什么？

固定同一个 $`h`$，且条件续写核不变时，均匀行为分布 $`\mu(a)=1/2`$ 满足

```math
\frac{\pi(a\mid h)}{\mu(a)}\le2.
```

例如对相同条件核下的随机量 $`X`$，

```math
\mathbb E_\mu
\left[\left(\frac{\pi}{\mu}\right)^2X^2\right]
\le
2\mathbb E_\pi[X^2].
```

这是一个**前向重要性权重及非负二阶矩的界**。它不能证明：

- 方差一定更低；
- Level II 等于原目标梯度；
- 更新改善原任务；
- 最优策略的整个状态占用得到覆盖。

反方向

```math
\frac{\mu_L}{p}=\frac{1}{2p}
```

在 $`p\to0`$ 时无界，恰恰是预条件解释中的危险尺度。

对 $`k`$ 个门，只有在每个相关门都得到均匀覆盖、其他条件核相同且支持集适当时，路径动作比值才可能给出 $`2^k`$。它不自动覆盖新的 crop 坐标、新的文本历史或训练后改变的回答分布。

## 3.3 有符号优势不能直接乘覆盖常数

取

```math
\nu=(0.5,0.5),\qquad d=(0.9,0.1),\qquad f=(-0.4,0.6).
```

虽然

```math
\left\|\frac d\nu\right\|_\infty=1.8\le2,
```

却有

```math
\mathbb E_\nu f=0.1>0,\qquad
\mathbb E_d f=-0.30<0.
```

所以“旧分布下平均优势为正，覆盖常数至多 2，因此新分布也改善”是错误的。经典近优证明使用的是**非负贪心残差**；保守改善证明则另外控制占用漂移。

## 3.4 不把折扣偷偷带入任务目标

你们的目标是最终真实正确率。若不同工具路径长度不同，直接加折扣会改变偏好。

可以独立推导有限时域、无折扣版本。若时域为 $`H`$，候选状态优势的绝对值不超过 $`B`$，逐状态混合仍满足

```math
\Delta J_\nu
\ge
\alpha\mathcal A_H-B\alpha^2H(H-1),
```

其中

```math
\mathcal A_H
=\sum_{t=0}^{H-1}\mathbb E_{d_t^\pi}f_t.
```

它来自逐时刻的占用差界 $`\|d_t^{\pi_\alpha}-d_t^\pi\|_1\le2t\alpha`$。这是本报告的直接推导，保持终局奖励不变；它仍要求候选优势和逐状态策略混合，不能直接转成神经 SGD 的保证。

# 四、手算：Level I 为什么无噪声也可能慢

从同一个 $`h`$ 出发：

| 分支 | 当前进入概率 | 成功率 | 对正确率的贡献 |
| --- | --- | --- | --- |
| STOP | $`1-p`$ | $`c=0.5`$ | $`(1-p)c`$ |
| LOOK | $`p`$ | $`q=\sigma(w)`$ | $`pq`$ |

于是

```math
J=c+p(q-c),\qquad p=\sigma(\ell).
```

## 4.1 原梯度包含两个不同的学习任务

```math
\frac{\partial J}{\partial\ell}
=p(1-p)(q-c),
\qquad
\frac{\partial J}{\partial w}
=pq(1-q).
```

当 $`q\lt c`$ 时，减少 LOOK 确实提高当前正确率；与此同时，阅读器梯度被 $`p`$ 缩小。

取 $`p=q=0.1`$：

```math
J=0.46.
```

| 精确量 | Level I | Level II，$`\mu_L=0.5`$ |
| --- | --- | --- |
| 门 logit 方向 | $`-0.036`$ | $`-0.036`$ |
| 阅读器 logit 方向 | $`0.009`$ | $`0.045`$ |
| 连续时间 $`\dot p`$ | $`-0.00324`$ | $`-0.00324`$ |
| 连续时间 $`\dot q`$ | $`0.00081`$ | $`0.00405`$ |

这些是同一点的手算方向，不是整体训练加速倍数。

**Level I 即使准确知道两臂价值，阅读器仍只获得 $`p\nabla Q_L`$。**分层采样解决了“有没有样本、估计有多噪”的一部分问题，没有修改期望动力学中的占用率系数。

可把阅读器的有效训练时钟写为

```math
s_I(t)=\int_0^t p(u)\,du,
\qquad
s_{II}(t)=\mu_Lt.
```

Level II 改变的是这个时钟。

## 4.2 但这个精确小世界不能证明永久锁死

对连续时间的 Level I，

```math
\dot p=p^2(1-p)^2(q-c),
\qquad
\dot q=pq^2(1-q)^2.
```

在 $`q\lt c=0.5`$ 期间，

```math
\dot p\ge-\frac12p^2,
```

故

```math
p(t)\ge\frac{p_0}{1+p_0t/2},
\qquad
\int_0^\infty p(t)\,dt=\infty.
```

若 $`q`$ 永远停在 $`[q_0,c]`$，其中 $`q_0\gt 0`$，则 $`q^2(1-q)^2`$ 有正下界，结合上述积分发散会产生矛盾。

因此：

> **在这个内部初始化、参数分离、精确连续梯度的小世界中，可以证明学习迟缓，不能据此证明永远学不到。**

永久或实际长期停滞还可能涉及有限预算、稀疏采样、有限精度、零支持、共享参数干扰或其他结构。这些需要另行说明。

## 4.3 用理想贪心器说明 CPI 多做了什么

仍从 $`p=q=0.1`$ 开始。假设存在一个理想候选策略：

- 在入口直接 STOP，即 $`p'=0`$；
- 如果已经处于阅读状态，则总能正确回答，即 $`q'=1`$。

逐状态取一半混合后，

```math
p_{\mathrm{new}}=0.05,\qquad q_{\mathrm{new}}=0.55,
```

```math
J_{\mathrm{new}}
=0.95\times0.5+0.05\times0.55
=0.5025.
```

这个例子说明：**入口目前不看，可以与下游能力继续改善同时发生。**但其中“已经找到了 $`q'=1`$ 的候选阅读策略”是实质性假设。一次真实二元回报或一次反向传播，没有自动提供这个贪心器。

# 五、固定权重 $`F`$ 的严格审计

令

```math
\Delta=Q_L-Q_S,\qquad
B_\mu=\mu_LQ_L+\mu_SQ_S.
```

则

```math
F=\Delta\nabla p+\nabla B_\mu.
```

## 5.1 可积性检查：Codex 给出的判断成立

一般地，

```math
\partial_jF_i-\partial_iF_j
=
(\partial_j\Delta)(\partial_i p)
-
(\partial_i\Delta)(\partial_jp).
```

在参数分离的小世界中，

```math
F_\ell=p(1-p)(q-c),\qquad
F_w=\mu_Lq(1-q),
```

因此

```math
\frac{\partial F_\ell}{\partial w}
=p(1-p)q(1-q)>0,
\qquad
\frac{\partial F_w}{\partial\ell}=0.
```

所以，在内部开集上，$`F`$ 一般不是这组坐标中的普通标量梯度。

一些特殊情况可以可积：例如 $`p`$ 固定，或局部有 $`\Delta=f(p)`$。一维向量场也总能局部积分，但**能积分不等于在优化原来的 $`J`$**。

## 5.2 stop-gradient surrogate 到底提供什么？

在第 $`t`$ 轮冻结旧差值：

```math
U_t(\theta)=p(\theta)\Delta(\theta_t)+B_\mu(\theta).
```

有

```math
\nabla_\theta U_t(\theta_t)=F(\theta_t).
```

因此可以构造一个每轮变化的 surrogate，使其当前梯度等于 $`F`$。但这没有给出一个固定的全局目标 $`U`$。

如果把数值表达式 $`p(\theta)\Delta(\theta)+B_\mu(\theta)`$ 当作普通函数求导，还会出现

```math
p(\theta)\nabla\Delta(\theta),
```

正是原更新漏掉的部分。

这里需要区分：

- 冻结目标后取部分导数，是移动 surrogate 或半梯度解释；
- REINFORCE 中对回报、采样权重做 detach，可以是正确无偏估计的实现；
- 是否合理取决于期望恒等式，不能仅凭代码中出现 stop_gradient 判断。

## 5.3 严格参数分离时，正预条件解释确实成立

若参数真正分成互不共享的三块：

```math
\theta=(\theta_g,\theta_L,\theta_S),
```

分别只影响 $`p,Q_L,Q_S`$，则

```math
F=M\nabla J,
```

```math
M=
\operatorname{diag}\!\left(
I,\frac{\mu_L}{p}I_L,\frac{\mu_S}{1-p}I_S
\right).
```

在 $`0\lt p\lt 1`$、$`\mu_L,\mu_S\gt 0`$ 时，$`M`$ 正定。因此

```math
\nabla J^\top F
=\nabla J^\top M\nabla J>0
```

对非驻点成立。

这支持的结论是：

- 精确方向对原 $`J`$ 是局部上升方向；
- 内部驻点集合相同；
- 优化对象可以继续解释为原 $`J`$。

它**不自动支持任意有限步改善、随机逐步改善或全局收敛**。

若 $`J`$ 是 $`L`$-光滑函数、$`M\preceq M_{\max}I`$，则

```math
J(\theta+\eta F)
\ge J(\theta)+\eta\nabla J^\top F-\frac{L\eta^2}{2}\|F\|^2.
```

例如 $`\eta\lt 2/(LM_{\max})`$ 是一个充分的小步条件。当 $`p\to0`$ 时，$`\mu_L/p`$ 可能无界，固定学习率不能不加说明地继续使用。

将分母截为 $`\max(p,\epsilon_0)`$ 可以得到有界预条件，但此时罕见分支的有效系数又变成

```math
\frac{\mu_Lp}{\epsilon_0}\to0.
```

**稳定缩放与完全消去稀有度，在这个简单截断方案中存在取舍。**

# 六、共享参数下的两个反例

## 6.1 最小反例：更新直接损害原 $`J`$

只用一个共享参数：

```math
p=q=\sigma(\theta),\qquad c=\mu_L=0.5.
```

此时

```math
J=\frac12-\frac12q+q^2,
```

```math
J'=q(1-q)(2q-\tfrac12),
```

而 Level II 给出

```math
F=q(1-q)(q-\tfrac12)+\frac12q(1-q)
=q^2(1-q).
```

在 $`q=0.1`$ 时，

```math
J'=-0.027,\qquad F=0.009,
```

```math
\boxed{J'F=-0.000243<0.}
```

所以足够小的正步长也会降低原任务正确率。

这个反例的意义很直接：提高共享参数会让阅读器更强，也会让入口更频繁地进入当前较差的分支。在这里，后者的损失更大。

而且 $`F`$ 在这个一维例子中确实是 $`q^2/2`$ 的梯度。这进一步说明：**存在某个标量解释，仍不足以证明保留原任务。**

## 6.2 “各分支全局最优可以同时实现”仍不足以保证收敛

取 $`\theta\in[-0.2,1]`$，定义

```math
p=\sigma(\theta-\log9),
```

```math
r=\frac12-\frac12\theta^2+\theta^4,\qquad
a=\frac1{10}\theta(1-\theta),
```

```math
Q_L=r+a,\qquad Q_S=r-a,\qquad
\mu_L=\mu_S=\frac12.
```

这些 $`Q`$ 在区间上都是合法概率；报告附录给出了范围证明。在 $`\theta=1`$ 时，

```math
Q_L=Q_S=1,
```

所以两个分支的全局最优可以同时达到。

但

```math
J=r+(2p-1)a,\qquad
F=r'+2p'a.
```

在 $`\theta=0`$：

```math
F(0)=0,\qquad J'(0)=-0.08,\qquad F'(0)=-0.982.
```

因此 $`\theta=0`$ 是小步更新下的局部稳定平衡，却甚至不是 $`J`$ 的驻点。

由此不能从“联合好解存在”推出：

- $`F`$ 的平衡点都是好解；
- 更新收敛到联合好解；
- $`F`$ 拥有与 $`J`$ 相同的“最优集”。

一般向量场没有先验定义好的最优集，应先谈平衡点和动力学。即使参数分离，非凸局部极值或平坦区域也不会因联合全局解存在而消失。

# 七、最轻量、目标明确的修复

我的建议是：**保留原梯度，再加固定分支练习；不要用固定权重覆盖原梯度中的分支系数。**

定义

```math
\boxed{
S_\lambda(\theta)
=
J(\theta)+\lambda B_\mu(\theta),
\qquad
B_\mu=\mu_LQ_L+\mu_SQ_S.
}
```

于是

```math
\boxed{
\nabla S_\lambda
=
(Q_L-Q_S)\nabla p
+(p+\lambda\mu_L)\nabla Q_L
+(1-p+\lambda\mu_S)\nabla Q_S.
}
```

这个式子对共享参数也是真正的普通梯度。

## 7.1 保留什么，放弃什么？

**保留：**

- 奖励仍然只有最终答案的真实正确性；
- 原任务梯度完整保留；
- 每个分支训练项有固定的额外系数；
- 不需要新 judge、world model 或独立 critic。

**需要明确接受：**

- 训练目标由 $`J`$ 变为 $`S_\lambda`$；
- 训练分布包含强制分支协议；
- 原任务 $`J`$ 可以暂时下降；
- 固定系数不保证共享参数下每个分支能力都提高。

当 $`\mu_L+\mu_S=1`$ 时，

```math
\frac{S_\lambda}{1+\lambda}
```

可解释为以下固定协议混合的真实正确率：

| 协议 | 混合权重 |
| --- | --- |
| 正常运行 | $`1/(1+\lambda)`$ |
| 强制 LOOK 后继续 | $`\lambda\mu_L/(1+\lambda)`$ |
| 强制 STOP 后回答 | $`\lambda\mu_S/(1+\lambda)`$ |

这里改变了训练协议及其分布，**没有添加工具使用奖励或成本奖励**。

若存在一个参数同时最大化 $`J`$ 和 $`B_\mu`$，则对 $`\lambda\gt 0`$：

```math
\arg\max S_\lambda
=
\arg\max J\cap\arg\max B_\mu.
```

这是关于全局最大值集合的代数事实，不是梯度算法的收敛定理，也不说明保留了全部 $`J`$-最优解。

## 7.2 显式二元门下的最小估计器

先假设：

- 同一个固定完整历史 $`h`$；
- $`p_\theta(h)`$ 可计算；
- 两臂续写来自当前策略的正确条件分布；
- $`R_L,R_S\in\{0,1\}`$ 由真实任务判据给出。

令

```math
\psi_a=\nabla_\theta\log P_\theta(\tau_a\mid h,a).
```

则

```math
\mathbb E[R_a\psi_a\mid h,\theta]=\nabla Q_a.
```

可构造

```math
\widehat g_J
=
\nabla p(R_L-R_S)
+pR_L\psi_L+(1-p)R_S\psi_S,
```

```math
\widehat g_B
=
\mu_LR_L\psi_L+\mu_SR_S\psi_S.
```

最轻量伪代码如下：

```
输入：固定分支权重 μL、μS，代理强度 λ，学习率 η

对每个选定的完整动作前历史 h：
    冻结本轮采样策略 θ
    计算 pθ(h)

    从同一 h 真实执行 LOOK，并按当前条件策略续写，得到 τL、RL
    从同一 h 真实执行 STOP，并按当前条件策略作答，得到 τS、RS

    ψL ← ∇θ log Pθ(τL | h, LOOK)
    ψS ← ∇θ log Pθ(τS | h, STOP)

    gJ ← ∇θp · (RL − RS) + p RL ψL + (1 − p) RS ψS
    gB ← μL RL ψL + μS RS ψS

    θ ← θ + η (gJ + λ gB)
```

在上述条件下，它对 $`\nabla S_\lambda`$ 条件无偏。它仍然没有逐次真实正确率改善保证。

实现时，续写项的系数要作为采样点系数冻结；门的乘积法则导数已经由第一项计算。否则容易重复求导。

## 7.3 如果必须保留原 $`J`$ 的局部上升

那就使用完整原梯度的有界正定预条件：

```math
d=M\nabla J,\qquad 0<mI\preceq M\preceq M_{\max}I,
```

并控制步长。

但共享反例证明：**当提高阅读能力与当前 $`J`$ 上升发生方向冲突时，不能普遍同时承诺两者。**这时需要接受代理目标或两阶段课程，或者接受原任务上升方案未必能充分训练罕见分支。

# 八、自由推理和历史分布会在哪一步破坏推导？

## 8.1 没有独立门 token

如果 LOOK/STOP 是许多 token 序列共同定义的事件，则 $`p`$ 是事件概率，通常不能用某个局部 token 概率替代。

条件续写 score 也有归一化项：

```math
\nabla\log P_\theta(\tau\mid \text{LOOK},h)
=
\nabla\log P_\theta(\tau,\text{LOOK}\mid h)
-\nabla\log p_\theta(h).
```

强制插入 crop 调用、改提示或固定工具参数，未必是在原自然策略的 LOOK 条件分布中采样。

这种情况下，更诚实的定义是：

```math
S=J_{\mathrm{natural}}+\lambda B_{\mathrm{intervention}}.
```

正常协议估计自己的梯度，强制协议估计自己的梯度。若无法用两条强制续写恢复自然目标梯度，可能需要额外正常 rollout；不能继续声称“只用两条就精确保持原梯度”。

## 8.2 历史本身来自当前策略

若 $`h\sim\rho_\theta`$，则

```math
\nabla_\theta\mathbb E_{\rho_\theta}[V_\theta(h)]
=
\mathbb E_{\rho_\theta}
\left[
\nabla_\theta V_\theta(h)
+
V_\theta(h)\nabla_\theta\log\rho_\theta(h)
\right].
```

固定 $`h`$ 的子树更新只给出第一项。完整原任务梯度还需要前缀产生历史的贡献。

因此，重放旧历史可以定义一个清楚的冻结分布代理目标；若声称优化完整原任务，就要把前缀 score 或相应校正说明白。

## 8.3 成立条件表

| 条件 | 成立时能说什么 | 不成立时 |
| --- | --- | --- |
| 两臂从同一完整 $`h`$ 出发 | 条件价值可以直接比较 | 差异混入历史和任务差别 |
| STOP 协议明确 | $`Q_S`$ 是指定停止策略的价值 | 改提示或答案预算会改变比较对象 |
| 强制分支等于自然条件分支 | 两臂乘积法则可恢复子树梯度 | 应声明干预目标 |
| 显式门或事件概率可计算 | 门梯度可获得 | 单个 token 不能冒充 $`p`$ |
| 参数块真正互不共享 | Level II 是正分块预条件 | 共享反例适用 |
| 历史分布固定 | 子树目标梯度完整 | 需要前缀分布导数 |
| 精确梯度或正确条件无偏估计 | 局部方向或期望梯度结论 | 单次 noisy 回报无逐步保证 |
| 真实重启、贪心器、策略混合、覆盖均具备 | 才能调用对应 CPI 保证 | 只能保留机制启发或较弱局部结论 |

# 九、Baseline、势函数与计算成本仍应分别保留

## 9.1 “等价 baseline”不意味着无用

令门动作 $`A\in\{0,1\}`$，LOOK 为 1。对不依赖当前动作、且在求导时停止梯度的 baseline $`b`$：

```math
\mathbb E[(R-b)(A-p)]
=
p(1-p)(Q_L-Q_S).
```

它不改期望梯度，但可能改变方差。

二元门这个标量估计器的方差最优常数为

```math
b^*=(1-p)Q_L+pQ_S,
```

一般不等于状态价值 $`pQ_L+(1-p)Q_S`$。在 $`p=q=0.1,c=0.5`$ 时，前者是 $`0.14`$，后者是 $`0.46`$。

Greensmith 等人的原始研究同样强调：baseline 的主要价值在方差，而常用值函数 baseline 不一定方差最优。[jmlr.org+1](https://www.jmlr.org/papers/volume5/greensmith04a/greensmith04a.pdf?utm_source=chatgpt.com)

分层采样也不是无条件降方差。两臂差值的方差为

```math
\operatorname{Var}(R_L-R_S)
=
\operatorname{Var}(R_L)+\operatorname{Var}(R_S)
-2\operatorname{Cov}(R_L,R_S).
```

必须说明采样预算、分配和配对协方差。

## 9.2 势函数继续作为合法信号约束

势函数整形的望远镜恒等式是

```math
\sum_{t=0}^{T-1}\gamma^t
\bigl(\gamma\Phi(h_{t+1})-\Phi(h_t)\bigr)
=
-\Phi(h_0)+\gamma^T\Phi(h_T).
```

固定势函数和正确终端处理可以支持策略不变性；它不自动保证方差降低、优化加速或解除探索饥饿。Ng、Harada、Russell 的原文充分性结果应按这些边界使用。[people.eecs.berkeley.edu+1](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf?utm_source=chatgpt.com)

本次推荐算法不需要增加势函数奖励，但原推导作为信号合法性的约束仍有价值。

## 9.3 参数少，不等于计算便宜

令 $`G_a`$ 表示续写生成，$`P_h`$ 表示公共前缀与原图 prefill，$`P_a`$ 表示分支新增 prefill，$`T_a`$ 表示工具执行。

| 成本 | 普通单条 on-policy | 两臂配对 |
| --- | --- | --- |
| 续写生成 | $`pG_L+(1-p)G_S`$ | $`G_L+G_S`$ |
| 公共前缀与原图 prefill | 一份 $`P_h`$ | 可分叉缓存时一份，否则两份 |
| 新图像与分支 prefill | 加权平均 | $`P_L+P_S`$ |
| 工具执行 | $`pT_L+(1-p)T_S`$ | $`T_L+T_S`$ |
| 训练前向与反向 | 一条轨迹 | 两条轨迹 |
| 真实正确性判定 | 一次 | 两次 |

还要另列三个成本：

- 取得或重放稀有历史 $`h`$ 的成本；
- 无显式门时，为原自然目标增加正常 rollout 的成本；
- 推理 KV 缓存不能自动替代反向传播所需激活，参数更新后的缓存也不能默认继续复用。

局部二分叉不等于完整覆盖 $`k`$ 层树。若完整展开所有组合，叶子数才会达到 $`2^k`$。

# 十、现代近邻：提供现象背景，不替代经典保证

**Pixel Reasoner。**核读正式 NeurIPS 2025 论文的相关方法段落后，可以确认它讨论了视觉工具能力不足与使用不足相互影响的训练困难。但其方法包含 warm start 和好奇心等奖励构造，原文 Eq. 3 明确改变训练奖励。因此，它可支持“此类困难已有研究”的背景，不能支持“本案纯终局正确率的 Level II 已获验证”。[proceedings.neurips.cc+2](https://proceedings.neurips.cc/paper_files/paper/2025/hash/0c38f54740062529aa4117a04b583f3c-Abstract-Conference.html?utm_source=chatgpt.com)

**Information Self-Locking / AReW。**官方条目列为 ICML 2026；本次方法核读使用 arXiv v2。其信息自锁讨论与本案相近，但 AReW 包含方向 critique、置信读出及辅助似然目标；相关推导还有具体近似条件。即便环境奖励保持不变，也不能因此把它的辅助更新称为原任务梯度。这里没有把那些额外模块引入默认方案。[proceedings.mlr.press+2](https://proceedings.mlr.press/v306/zou26b.html?utm_source=chatgpt.com)

在本次核读范围内，重启、能力练习和改变训练分布都已有明确先例。**本报告不据此认定方案新颖，也不把模型审稿意见当作验证。**

# 十一、主张强度与最终取舍

| 主张 | 判断 | 强度或边界 |
| --- | --- | --- |
| $`J=(1-p)Q_S+pQ_L`$ 及乘积法则 | 成立 | 同一 $`h`$ 的正确条件分解恒等式 |
| Level I 恢复原子树期望梯度 | 条件成立 | 正确条件采样、真实奖励、固定历史分布 |
| Level I 无噪声也可能慢 | 成立 | 占用率系数仍在 |
| 给定精确 sigmoid 小世界永久锁死 | 不能这样断言 | 内部连续梯度情形可以排除此结论 |
| Level II 一般是普通标量梯度 | 不成立 | 二参数混合偏导反例 |
| 分离参数时 Level II 是正预条件 | 成立 | 内部概率、严格块结构 |
| 共享参数时 Level II 改善原 $`J`$ | 不成立 | 一维共享 sigmoid 已反证 |
| 各分支联合最优存在即可保证收敛 | 不成立 | 存在稳定错误平衡 |
| 单门均匀采样给出前向动作比值 2 | 成立 | 同条件核的局部比值 |
| 因子 2 可继承 CPI 近优保证 | 不成立 | 缺状态覆盖、贪心器和策略混合 |
| 加法修复是固定代理目标梯度 | 成立 | 明确协议和分布后成立 |
| 加法修复保持每步原正确率上升 | 不成立 | 代理训练可以牺牲当前 $`J`$ |
| 该方案对当前 VLM 更有效、更快 | 未验证 | 本次没有项目实验依据 |

**建议保留的研究表述是：**

> 我们研究固定环境和终局正确性奖励下，策略占用与后续能力学习相互制约的训练循环。真实分支重启使罕见后续策略得到额外训练。严格参数分离时，固定分支权重可解释为原任务的正分块预条件；共享参数时采用显式的“原任务加固定分支练习”代理目标，并分别分析其与原任务的关系。

这比“均匀两臂覆盖因子至多 2，因此具有 CPI 改善保证”准确得多，也留下了可实施的轻量算法。

下一阶段真正未决的理论问题有四个：

1. 自由推理中的 LOOK/STOP，能否定义为可计算、可采样的原策略条件事件？
2. 重放历史来自什么分布，能否清楚区分子树代理与完整任务梯度？
3. 共享参数中，提高分支能力与原任务梯度的冲突有多强，是否存在可利用的结构？
4. 应采用固定 $`\lambda`$、逐渐减小的 $`\lambda`$，还是明确的“先练能力、再优化原任务”阶段目标？这些选择目前是算法设计，尚无本项目保证。

# 十二、经典原文与实际阅读深度

完整书目和链接也已写入报告，主要记录如下。

| 文献 | 正式出处 | 本次实际阅读深度 |
| --- | --- | --- |
| **Sham Kakade, John Langford. *Approximately Optimal Approximate Reinforcement Learning.* 2002.** [原文](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/KakadeLangford-icml2002.pdf?utm_source=chatgpt.com) | ICML 2002，pp. 267–274，Morgan Kaufmann | 核读 §2–7 相关正文及附录主证明；重点为 Def. 2.1、Thm. 4.1、Cor. 4.2、Def. 4.3、Thm. 4.4、Cor. 4.5、Lemma 6.1、Thm. 6.2 |
| **Sham M. Kakade. *A Natural Policy Gradient.* 2001.** [原文](https://proceedings.neurips.cc/paper/2001/file/4b86abe48d358ecf194c56c69108433e-Paper.pdf?utm_source=chatgpt.com) | NIPS 2001，Advances in NIPS 14，pp. 1531–1538；采用官方会议年份 | 核读 §1–4，重点为 Fisher 度量、Thm. 1–3、局部改善及 line search 边界；实验未全面复核 |
| **Vivek S. Borkar. *Stochastic approximation with two time scales.* 1997.** [出版条目](https://doi.org/10.1016/S0167-6911(97)90015-3) | Systems & Control Letters 29(5):291–294，**期刊** | 仅核对元数据与摘要；未读全文，不援引具体收敛定理 |
| **Andrew Y. Ng, Daishi Harada, Stuart Russell. *Policy Invariance Under Reward Transformations: Theory and Application to Reward Shaping.* 1999.** [原文](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf?utm_source=chatgpt.com) | ICML 1999，pp. 278–287 | 核读引言、§2、§3 Thm. 1 充分性及 Cor. 2；未全面核读必要性附录 |
| **Evan Greensmith, Peter L. Bartlett, Jonathan Baxter. *Variance Reduction Techniques for Gradient Estimates in Reinforcement Learning.* 2004.** [原文](https://www.jmlr.org/papers/volume5/greensmith04a/greensmith04a.pdf?utm_source=chatgpt.com) | JMLR 5:1471–1530，**期刊** | 核读摘要、引言和相关 baseline 推导，重点 Thm. 10–11、16；未核全篇估计界 |

最值得保留的对象，是**真实分支训练访问、原目标梯度、以及明确的目标或预条件解释**。最需要撤回的，是把这些对象合在一起之后，直接宣称已获得共享神经策略的 CPI 改善或近优保证。
