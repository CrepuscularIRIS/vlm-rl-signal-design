已完成 **28 页可保存报告**，包括完整证明附录、手算例子、伪代码、成本核算、近邻机制审查，以及逐篇阅读深度和原文链接：

**[crop_credit_theory_report_zh.docx](https://chatgpt.com/library?file_id=libfile_fde3_f-4ff6449ea6fc81919c5017edba789052_9b01651cbad0819180ed76fcf2da41b1&account_id=personal)**

核心判断是：**题设两层 LOO 可以合法估计固定历史下的联合策略梯度，但普通回报均值的平方根预算公式不能直接决定它的最优重复次数。** 在题设的独立采样条件下，可以进一步得到包含答案梯度、两层协方差及有限样本 LOO 修正的**精确梯度方差公式**，据此做整数预算分配。

以下给出可独立阅读的主要论证。所有数字均为明示模型的手算值；没有运行实验，也没有读取你们的代码、轨迹或两份本地报告。

---

## 一、少量 Recall 后，选择唯一主经典对象

### 1. 三个候选原问题

| 候选 | 原来解决什么 | 对本题的适合程度 | 本次证据地位 |
| --- | --- | --- | --- |
| Cochran 的两阶段抽样 | 抽取主单元、子单元均有成本时，怎样估计总体统计量 | 很贴合“新 crop 有启动成本、同 crop 重复答案有边际成本”；但普通总体均值不是策略梯度 | 核验教材版本与目录，相关章证明未核读，仅 Recall |
| Hoeffding 的 U 统计量 | 从 iid 样本构造对称统计量，处理共享索引造成的方差 | LOO 可写成这种代数形式，适合展开有限样本方差；但它本身不指定策略梯度目标 | 英文原版访问受阻，仅作结构 Recall；下文直接证明所需分解 |
| Greensmith、Bartlett、Baxter 的策略梯度方差设计 | 在保持梯度期望的同时，用控制变量降低**梯度向量**的方差 | 直接命中“回报估计更准是否等于梯度更好”的问题 | **唯一主经典，核读关键方法与定理** |

主经典为：

**Evan Greensmith, Peter L. Bartlett, Jonathan Baxter.
*Variance Reduction Techniques for Gradient Estimates in Reinforcement Learning*.
NIPS 2001，正式论文集 *Advances in Neural Information Processing Systems 14*，pp. 1507–1514；论文集出版年为 2002。**

本次核读了 §1–2、Assumption 1、Theorem 1–2、Lemma 3、Theorem 4–5。[原文 PDF](https://papers.neurips.cc/paper_files/paper/2001/file/584b98aac2dddf59ee2cf19ca4ccb75e-Paper.pdf?utm_source=chatgpt.com)。另外核读同作者 **JMLR 2004，5:1471–1530** 的扩展，重点是 §5.2–5.3、Theorem 13、Lemma 14 和 Example 1。[期刊扩展 PDF](https://www.jmlr.org/papers/volume5/greensmith04a/greensmith04a.pdf?utm_source=chatgpt.com)。会议年份与论文集出版年份在报告中分别列明。[papers.neurips.cc+2](https://papers.neurips.cc/paper_files/paper/2001/file/584b98aac2dddf59ee2cf19ca4ccb75e-Paper.pdf?utm_source=chatgpt.com)

这两篇属于同一理论主线；下文不会把两阶段抽样、Rao–Blackwell、U 统计量和策略梯度几个名字拼成一个“新模型”。

### 2. 原问题：昂贵的梯度样本，怎样减少更新噪声？

原论文考虑随机控制器：观察环境、选择动作、获得后续回报。模拟轨迹能提供梯度样本，但少数大梯度可能主导一次更新；延长模拟又有成本。

朴素想法是减去平均回报。问题在于：**回报误差最终要乘上动作的 score。同样大小的回报误差，乘上不同的 score，产生的梯度噪声可能相差很大。**

原文的信息顺序为：

| 顺序 | 原变量 |
| --- | --- |
| 环境状态 | $`i`$，来自当前策略诱导的平稳分布 |
| 观测 | $`y\sim\nu(i)`$ |
| 动作 | $`u\sim\mu_\theta(\cdot\mid y)`$ |
| 下一状态 | $`j\sim P_i(u)`$ |
| 后续价值 | $`J_\beta(j)`$ |

它分析的基本向量是

```math
Z[J_\beta(j)-b(y)],
\qquad
Z=\nabla_\theta\log\mu_\theta(u\mid y).
```

这里 $`E[ZJ_\beta]`$ 对应带折扣参数的平均回报梯度近似，不能无条件等同于原平均回报的精确梯度。[papers.neurips.cc](https://papers.neurips.cc/paper_files/paper/2001/file/584b98aac2dddf59ee2cf19ca4ccb75e-Paper.pdf?utm_source=chatgpt.com)

### 3. 决定性构造：先证明零均值，再优化 score 加权方差

概率归一化给出

```math
E[Z\mid y]=0.
```

因此，对动作前观测的函数 $`b(y)`$，

```math
E[Zb(y)]=0.
```

这说明 baseline 可以改变方差，而不改变该梯度估计的期望。它不必等于真实价值。

选择向量方差指标

```math
\mathcal V(X)
=
\mathrm{tr}\,\,\mathrm{Cov}(X)
=
E\|X-EX\|^2.
```

固定 $`y`$，把方差中与 $`b`$ 有关的二次式配方，得到

```math
b^*(y)
=
\frac{E[\|Z\|^2J_\beta\mid y]}
     {E[\|Z\|^2\mid y]},
```

以及精确差距

```math
\mathcal V\!\left(Z[J_\beta-b]\right)
=
\mathcal V\!\left(Z[J_\beta-b^*]\right)
+
E\!\left[\|Z\|^2(b-b^*)^2\right].
```

决定性的一步，是把优化对象写成 **score 乘回报之后的平方范数**。这对应 NIPS 的 Lemma 3、Theorem 4–5，以及 JMLR §5.3 的展开。[papers.neurips.cc+3](https://papers.neurips.cc/paper_files/paper/2001/file/584b98aac2dddf59ee2cf19ca4ccb75e-Paper.pdf?utm_source=chatgpt.com)

**保证必须限定范围：**这些最优 baseline 结果最小化的是原文中的 iid 方差对象。相关轨迹的结果还涉及平稳性、混合、随机回报替代条件价值及截断项；不能扩大成任意轨迹和预算下的整体全局最优，更不能直接推出训练必然改善。

### 4. 与本题逐项对应

| 主经典对象 | 本题对应 | 必须保留的区别 |
| --- | --- | --- |
| 动作前观测 $`y`$ | crop 前完整历史 $`h`$，答案层则是各自完整 $`h_i`$ | “同题”“同像素”都未必是同历史 |
| 动作 $`u`$ | crop 宏动作 $`c`$，或答案后缀 $`a`$ | 宏动作必须包含实际采样的推理文本和坐标 |
| 后续价值 | $`q_\theta(c)=E[R\mid h,c]`$ | 本题为有限后缀的真实终局正确率，不引入折扣近似 |
| baseline | 独立 baseline 或 LOO 均值 | LOO 随机且相互复用，有限样本方差需要重新计算 |
| 梯度向量方差 | 固定 $`h`$ 下完整两层更新的 trace covariance | 同 crop 的叶子共享父历史，不能视为全部 iid |

### 5. 原失败结构的手算

取两个动作，概率分别为 $`0.8,0.2`$，奖励分别为 $`1,0`$。对第一个动作的 logit 求导，score 分别为 $`0.2,-0.8`$，真实梯度为 $`0.16`$。

| baseline | 动作一的梯度样本 | 动作二的梯度样本 | 期望 | 方差 |
| --- | --- | --- | --- | --- |
| $`b=0`$ | 0.20 | 0 | 0.16 | 0.0064 |
| 平均回报 $`b=0.8`$ | 0.04 | 0.64 | 0.16 | 0.0576 |
| score 加权 $`b^*=0.2`$ | 0.16 | 0.16 | 0.16 | 0 |

这些是按原文两臂例子结构自选的数字。它说明两件不同的事：

- “等价于 baseline”并不使一种方法无效：三种估计器都合法。
- “baseline 合法”也不保证降方差：平均回报 baseline 在这个例子里更差。

由此得到的最低复杂度算法，就是固定策略、采样动作和真实回报，用预先固定或独立估计的 baseline，计算 detached 回报差乘 score。**最优 baseline 的解析式不意味着它可以免费获得。**

---

## 二、两层采样：先区分三个信息层

### 1. 动作切分

| 信息层 | 已固定内容 | 接下来采样 |
| --- | --- | --- |
| crop 前 | 完整 $`h`$：问题、图像、已有推理和工具历史 | crop 宏动作 $`c_i`$ |
| crop 后 | $`h_i=\mathcal T(h,c_i)`$：本次文本、坐标、工具输出及必要元数据 | 独立答案后缀 $`a_{ik}`$ |
| 答案后 | 本次答案及其真实正确性 $`R_{ik}`$ | 计算对应的权重和 score |

这里规定：

- $`c`$ 从固定 $`h`$ 后第一个策略 token 开始，到工具执行前结束，包含导致 crop 的推理文本、工具调用和坐标。
- $`a`$ 从工具结果后开始，包含到最终答案为止的全部策略后缀。
- 工具输出和已有前缀不是新增动作的 likelihood target。

只给坐标记 score，却漏掉影响该坐标的已采样推理文本，会遗漏信用。

### 2. 好 crop 偶然答错，差 crop 偶然答对

取两个 crop 等概率，真实正确率为 $`0.8,0.2`$。某批恰好各采到一个：

| crop | 真实 $`q`$ | 第1答 | 第2答 | 第3答 | 第4答 | 第5答 | 五答均值 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 好 crop | 0.8 | 0 | 1 | 1 | 1 | 1 | 0.8 |
| 差 crop | 0.2 | 1 | 0 | 0 | 0 | 0 | 0.2 |

令 crop score 为 $`+1,-1`$。

只看第一答，外层估计为

```math
\widehat g_c
=
\frac12[1(0-1)+(-1)(1-0)]
=-1.
```

五答平均后，

```math
\widehat g_c
=
\frac12[1(0.8-0.2)+(-1)(0.2-0.8)]
=0.6.
```

但真实总体 crop 梯度是

```math
g_c=\frac12(0.8-0.2)=0.3.
```

这里没有矛盾：表格已经条件化到“两个 crop 不同”。iid 抽两个 crop 时，相异概率为 $`1/2`$；同 crop 被抽到两次时 score 相同，外层样本协方差为零。整体期望才是 $`0.3`$。

重复答案的可靠性结论是

```math
\mathrm{Var}(\widehat q_i\mid c_i)
=\frac{0.16}{K}.
```

两个不同 crop 的估计差，方差由 $`0.32`$ 降为 $`0.064`$。**这降低回答运气，没有保证某一次排序必然正确。**

答案层也可以手算。好 crop 下，错误答案的 LOO 优势为 $`-1`$，每个正确答案为 $`1/4`$；差 crop 下，唯一正确答案为 $`1`$，错误答案为 $`-1/4`$。

若答案成功概率由共同参数控制，使答案 score 为 $`T=R-q`$，则好 crop 的内层梯度样本为

```math
\frac15[(-0.8)(-1)+4(0.2)(1/4)]
=0.2.
```

差 crop 对称地也得到 $`0.2`$。其真实期望是 $`q(1-q)=0.16`$，而非要求这个选定样本恰好等于期望。

这里始终估计**一次自然作答的正确率**。没有把目标换成多数投票或“$`K`$ 次中至少一次正确”。

---

## 三、两层更新为什么条件无偏？

以下固定 $`h,\theta`$，且采样分布与计算 score 的分布一致。

定义

```math
S(c)=\nabla_\theta\log\pi_\theta(c\mid h),
\qquad
T(c,a)=\nabla_\theta\log\pi_\theta(a\mid h_c),
```

```math
q(c)=E[R\mid h,c],
\qquad
v(c)=\mathrm{Var}(R\mid h,c),
\qquad
\mu=E_cq(c).
```

目标为

```math
J_h(\theta)=E_{c,a\mid h}[R].
```

联合概率分解给出

```math
\nabla J_h
=
E[(S+T)R]
=
g_c+g_a,
```

其中

```math
g_c=E_c[S q(c)],
\quad
m(c)=E[T R\mid c],
\quad
g_a=E_cm(c).
```

虽然记号省略了参数，$`q`$ 仍依赖答案策略。只更新 crop 项会漏掉 $`g_a`$。

记

```math
Y_i=\frac1K\sum_kR_{ik},
```

```math
C=\frac1G\sum_iS_i(Y_i-\overline Y_{-i}),
```

```math
W=\frac1G\sum_iW_i,
\qquad
W_i=\frac1K\sum_kT_{ik}(R_{ik}-\overline R_{i,-k}).
```

### 1. crop 项

$`S_i`$ 在给定 $`c_i,h_i`$ 后已经确定，因此

```math
E[S_iY_i\mid h]=E[S_iq_i\mid h]=g_c.
```

其他 crop 的完整采样簇独立于 $`S_i`$，且 $`E[S_i\mid h]=0`$，所以

```math
E[S_i\overline Y_{-i}\mid h]=0.
```

### 2. 答案项

答案 score $`T_{ik}`$ 要在本答案被采样后才能确定；不能把它当成仅由 $`h_i`$ 决定的量。

给定 $`h_i`$，其他答案后缀独立于本答案，故

```math
E[T_{ik}\overline R_{i,-k}\mid h_i]
=
E[T_{ik}\mid h_i]\,
E[\overline R_{i,-k}\mid h_i]
=0.
```

于是

```math
\boxed{E[C+W\mid h]=\nabla J_h.}
```

所需条件包括：同一当前策略、正确的实际采样概率、独立分支、预定 $`G,K`$、工具与奖励机制不直接依赖参数，以及允许交换求导与期望的正则性和所需矩条件。

### 3. 共享参数不破坏证明

两个 score 可以处于同一参数空间，共享全部模型参数。证明依赖条件分布与独立性，不依赖参数块分离。

训练时，回报和经验 baseline 必须作为数值权重 **detach**。工具本身没有 score，但答案概率对图像编码器、上下文表征等模型参数的导数仍属于 $`T`$。

确定性工具只保证同一完整输入和动作产生固定工具结果。它既不保证随机答案无噪声，也不保证相同像素对应相同历史。

### 4. $`K=1`$ 的合法退化

内层 LOO 不存在时，不能把答案项删掉仍声称估计联合梯度。

最轻退化是对完整分支做联合 RLOO：

```math
U_i=S_i+T_i,
\qquad
\widehat g_1
=
\frac1G\sum_iU_i(R_i-\overline R_{-i}).
```

完整分支 $`(c_i,a_i)`$ iid，$`EU=0`$，所以仍无偏估计 $`g_c+g_a`$。答案也可使用零 baseline 或独立 baseline。

固定 $`h`$ 的证明没有处理生成 $`h`$ 的前缀信用。若 $`h\sim d_\theta`$，完整目标还会出现

```math
E[J_h\nabla\log d_\theta(h)].
```

---

## 四、真正面向策略梯度的方差公式

### 1. 明确优化指标

采用

```math
\mathcal V(\widehat g)
=
\mathrm{tr}\,\,\mathrm{Cov}(\widehat g)
=
E\|\widehat g-E\widehat g\|^2.
```

它对应固定学习率 SGD 更新的平方噪声，且不需要引入 Fisher 逆矩阵。但它依赖参数化，也不自动等于 Adam 的更新度量。

### 2. 最简单的可分析情形：独立固定 baseline

令

```math
C_b=\frac1G\sum_iS_i(Y_i-b).
```

定义

```math
A_b=\mathcal V_c(S(q-b)),
\qquad
B_c=E[\|S\|^2v(c)].
```

条件方差分解直接给出

```math
\boxed{
\mathcal V(C_b)=\frac{A_b+B_c/K}{G}.
}
```

这里：

- $`A_b`$ 是不同 crop 之间的**梯度变化**；
- $`B_c/K`$ 是被 score 加权后的答案噪声。

它们一般不是裸回报的组间、组内方差。

另外，不能把答案梯度里的 $`R`$ 直接换成 $`q(c)`$：因为

```math
E[Tq(c)\mid c]=0,
```

这样会把真正的答案梯度一起消掉。

### 3. crop LOO 的精确有限样本公式

记

```math
M=E\|S\|^2,\qquad
\sigma_b^2=\mathrm{Var}_c q(c),\qquad
\sigma_w^2=E_cv(c),
```

```math
A_c=\mathcal V_c(S(q-\mu)),
\qquad
B_c=E[\|S\|^2v(c)],
```

```math
D_0=M\sigma_b^2+\|g_c\|^2,
\qquad
E_0=M\sigma_w^2.
```

则对 $`G\ge2,K\ge1`$，

```math
\boxed{
\mathcal V(C)
=
\frac{A_c+B_c/K}{G}
+
\frac{D_0+E_0/K}{G(G-1)}.
}
\qquad\text{(C)}
```

第二项来自有限 $`G`$ 下相互复用的 LOO baseline。仅把裸回报方差替换成 score 加权方差，还不足以得到完整结果。

关键恒等式为

```math
C=
\binom{G}{2}^{-1}
\sum_{i\lt j}
\frac12(S_i-S_j)(Y_i-Y_j).
```

这些样本对共享索引，不能视为 $`\binom{G}{2}`$ 个独立观测。令

```math
H_1(Z)=\frac12[S(Y-\mu)-g_c],
```

```math
H_2(Z,Z')
=-\frac12[S(Y'-\mu)+S'(Y-\mu)].
```

直接检查 $`E[H_2\mid Z]=E[H_2\mid Z']=0`$，便可使一阶项与二阶项正交，并精确计数得到式 C。这是自包含的代数证明，不借用未经核读的最优性定理。

### 4. 完整两层更新：协方差可以精确纳入

定义

```math
N(c)=E[\|T\|^2\mid c],
```

```math
F=E_c[N(c)v(c)+\|m(c)\|^2],
```

```math
A_{\mathrm{all}}
=
\mathcal V_c\!\left(S(q-\mu)+m(c)\right),
```

```math
B_{\mathrm{all}}
=
E_{c,a}\left\|(S+T)(R-q)-m(c)\right\|^2.
```

那么，对 $`G,K\ge2`$，

```math
\boxed{
\mathcal V(C+W)
=
\frac{A_{\mathrm{all}}}G
+
\frac{B_{\mathrm{all}}}{GK}
+
\frac{F}{GK(K-1)}
+
\frac{D_0+E_0/K}{G(G-1)}.
}
\qquad\text{(J)}
```

**这是题设设计下的等式，不是忽略协方差后的近似。**

其证明可分成两步：

1. 给定 crop，单答案的一阶零均值影响向量为
  
  ```math
  \xi=(S+T)(R-q)-m(c).
  ```
  
  内层 LOO 的二阶剩余与单答案函数正交，因此条件方差是 $`B_{\mathrm{all}}/K`$ 对应部分，加上内层有限样本修正。
2. 对 crop 使用条件方差分解，再加回外层 LOO 的二阶剩余，得到式 J。

若想直接看两层交叉项，令

```math
d(c)=E[T(R-q)^2\mid c].
```

则

```math
\mathrm{tr}\,\,\mathrm{Cov}(C,W)
=
\frac1G
\left[
\mathrm{tr}\,\,\mathrm{Cov}_c(S(q-\mu),m)
+
\frac{E[S^\top d]}K
\right].
```

对二元奖励，

```math
d(c)=(1-2q(c))m(c).
```

所以共享参数下的两层梯度可以同向，也可以部分抵消。

式 J 的各系数非负，因此有一个明确结论：

> **固定 $`G`$ 时，增加 $`K`$ 不增加完整两层估计器的 trace 方差；固定总计算预算时，没有这个单调保证。**

---

## 五、预算最优分配：平方根公式什么时候成立？

### 1. 标量均值公式确实解决了另一个正确的问题

在线性确定成本模型

```math
G(c_1+Kc_2)=H
```

下，普通平均回报的方差为

```math
\frac{\sigma_b^2+\sigma_w^2/K}{G}.
```

连续优化得到

```math
K^*_{\mathrm{mean}}
=
\sqrt{\frac{c_1\sigma_w^2}{c_2\sigma_b^2}}.
```

它是相应标量均值问题的正确结论，但还没有涉及 score、LOO 或答案梯度。

### 2. 真正面向 crop 梯度的限制性定理

对独立固定 baseline 的估计器，

```math
H\mathcal V(C_b)
=
(c_1+c_2K)(A_b+B_c/K).
```

在 $`A_b,B_c\gt 0`$ 时，

```math
\frac{d}{dK}
=
c_2A_b-\frac{c_1B_c}{K^2},
```

因此

```math
\boxed{
K^*_{\mathrm{grad,b}}
=
\sqrt{\frac{c_1B_c}{c_2A_b}}.
}
```

这才是面向 crop 梯度的平方根结论。

对题设 LOO，只有大 $`G`$ 且外层修正可以忽略时，才能近似使用

```math
\sqrt{\frac{c_1B_c}{c_2A_c}}.
```

当 $`A_c`$ 很小时，忽略有限 $`G`$ 项尤其危险。

### 3. 完整更新通常不再是平方根形式

仅暂时忽略外层有限 $`G`$ 修正，联合目标已经变成

```math
(c_1+c_2K)
\left[
A_{\mathrm{all}}+\frac{B_{\mathrm{all}}}K+\frac{F}{K(K-1)}
\right].
```

它一般不再给出原来的平方根解。

更直接的方案是整数枚举：

```math
G(K)=\left\lfloor\frac{H}{c_1+Kc_2}\right\rfloor,
\qquad G(K)\ge2,
```

对每个可行 $`K`$ 代入式 C 或式 J。$`K=1`$ 使用对应联合 RLOO 的方差，不能代入含 $`K-1`$ 的式 J。

这是**已知相关矩和成本时的 oracle 设计**。未知矩时，不能把它包装成免费可执行的最优算法。

### 4. 手算反例：标量公式选择错误的重复次数

取两个 crop 等概率，

```math
S_+=1,\quad S_-=-1,
\qquad
q_+=0.9,\quad q_-=0.1.
```

只看 crop 参数方向，答案分布对该方向不变。于是

```math
\mu=0.5,\quad
\sigma_b^2=0.16,\quad
\sigma_w^2=0.09,\quad
g_c=0.4.
```

但

```math
S(q-\mu)\equiv0.4,
```

因此 $`A_c=0`$，而裸回报组间方差并不为零。

取 $`c_1=c_2=1,H=600`$，式 C 为

```math
\mathcal V(C)
=
\frac{0.09}{GK}
+
\frac{0.32+0.09/K}{G(G-1)}.
```

| $`K`$ | $`G`$ | 普通平均回报方差 | 精确 crop 梯度方差 |
| --- | --- | --- | --- |
| 1 | 300 | 0.000833333 | 0.000304571 |
| 2 | 200 | 0.001025000 | 0.000234171 |
| 3 | 150 | 0.001266667 | 0.000215660 |
| 4 | 120 | 0.001520833 | 0.000211485 |
| 5 | 100 | 0.001780000 | 0.000214141 |
| 9 | 60 | 0.002833333 | 0.000259887 |

标量公式给 $`K^*_{\mathrm{mean}}=0.75`$：允许 $`K=1`$ 就选 1；要求两层 LOO 就选最小的 2。

但 $`K=4`$ 的梯度方差小于 $`K=2`$，而 $`K=9`$ 又变差。这已经反驳标量公式的普遍迁移，不需要把这张局部枚举表冒充全整数最优证明。

### 5. 重复浪费预算的反例

保持等概率和 score $`\pm1`$，改成

```math
q_+=1,\qquad q_-=0.
```

同 crop 下正确性恒定，$`v(c)=0`$。此时

```math
\mathcal V(C)=\frac{0.5}{G(G-1)}.
```

同样预算 600：

- $`K=2,G=200`$：约 $`0.00001256`$；
- $`K=4,G=120`$：约 $`0.00003501`$。

重复没有减少任何正确性噪声，却减少了不同 crop 的样本数。

---

## 六、两种收益，以及 $`\rho`$ 能说什么

### 相同 $`h`$：固定前缀难度

不同晚期历史上的 crop 差异，可能混入前缀本来就容易或困难的差别。固定完整 $`h`$，使比较明确针对该历史上的动作。

这是条件目标和比较设计的改进；不能不考虑 score，就宣称梯度方差必然下降某个比例。

### 相同 $`h_i`$：降低答案运气

固定 crop 后，重复答案将

```math
v(c)\longrightarrow v(c)/K.
```

它不增加不同 crop 的数量，也不消除 $`q(c)`$ 的跨 crop 差异。

如果根节点 GRPO 已从完全相同的 crop 前历史出发，第一种收益相对该根节点设计不是新增收益；第二种收益仍可能存在。若同题轨迹已经生成不同推理前缀，那么同题不等于同一晚期 $`h`$。

### $`\rho`$ 不是通用否决门

```math
\rho=\frac{\sigma_b^2}{\sigma_b^2+\sigma_w^2}
```

只描述当前策略下裸回报的方差比例。

若 $`\sigma_b^2=0`$，可以推出当前分布下 $`g_c=0`$；更一般地，

```math
\|g_c\|^2\le M\sigma_b^2.
```

但答案梯度未必为零。例如

```math
q_A(\phi)=\mathrm{sigmoid}(\phi),\qquad
q_B(\phi)=\mathrm{sigmoid}(2\phi).
```

在 $`\phi=0`$，两者均为 $`1/2`$，所以 $`\rho=0`$；答案梯度分别为 $`1/4,1/2`$，平均为 $`3/8`$。之后两个 crop 的价值还可能分化。

因此不能据此推出“任何信用方法都没用”。

---

## 七、哪些修改会破坏原证明？

### 1. 自包含 baseline

如果外层减去包含自己的均值，则

```math
\frac1G\sum_iS_i(Y_i-\overline Y)
=
\frac{G-1}{G}C.
```

答案层同理缩小为 $`(K-1)/K`$。联合期望变成

```math
\frac{G-1}{G}g_c+\frac{K-1}{K}g_a.
```

两层缩放不同，共享参数时可能改变方向。分别乘回校正因子即可恢复 LOO。

除以随机组标准差或随机 token 总数，通常不是这种简单的固定缩放，需要另外分析。

### 2. 根据回报筛选 crop

按 $`\widehat q`$ 只保留最好 crop，再按保留数量平均，会改变动作抽样分布。原无偏性不能自动继承。

已知且为正的纳入概率可能支持逆概率校正，但那已经是另一个估计器。

### 3. 看结果后决定重复次数

令每答 iid Bernoulli$`(q)`$：

- 先采两答；
- 有至少一答正确就停止；
- 否则补第三答；
- 直接平均已有答案。

则

```math
E\widehat q
=
q+\frac{q(1-q)^2}{3}.
```

当 $`q=1/2`$ 时，均值是 $`13/24`$，不是 $`1/2`$。这种偏差随 crop 的 $`q`$ 改变，会污染外层梯度。

可以合法使用的较简单方式是：**先用独立 pilot 决定 $`G,K`$，再用全新的生产样本。** 或在看到当前答案前，根据 crop 和独立信息预定 $`K_i`$，随后按每个 crop 等权、每个 crop 内先平均。此时共同 $`K`$ 的方差公式需重新计算。

---

## 八、最低复杂度算法、pilot 与真实计算成本

### 1. 生产更新伪代码

```
输入：固定完整历史 h、当前策略 theta、预定 G >= 2、K >= 1

冻结本批采样策略和解码分布

对每个 i：
    从同一个 h 独立采样 crop 宏动作 c_i
    执行确定性图像工具，保留完整 h_i
    从 h_i 独立采样 K 个全新答案后缀
    获取真实最终正确性 R_ik
    Y_i = 答案回报均值

若 K >= 2：
    A_crop_i   = G/(G-1) * (Y_i - 全 crop 均值)
    A_answer_ik = K/(K-1) * (R_ik - Y_i)

    loss =
      - sum_i detach(A_crop_i) * logprob(c_i | h) / G
      - sum_ik detach(A_answer_ik) * logprob(a_ik | h_i) / (G*K)

否则：
    使用完整分支的联合 RLOO
    对 logprob(c_i | h) + logprob(a_i | h_i) 使用同一合法优势

在行为参数处计算一次梯度
下一轮重新采样
```

log probability 是片段内策略 token 的**和**。工具输出和已有前缀的直接目标位置 mask。

如果将一个父 crop 复制到 $`K`$ 条叶子训练序列中，每份父 crop 的权重应为 $`1/(GK)`$，使总权重仍为 $`1/G`$。父消息只是作为孩子的输入重复，并不自动修正其作为训练 target 的计数。

计算 LOO 均值只需 $`O(GK)`$ 标量算术，不需要显式枚举所有样本对；主要成本仍在生成和训练。

### 2. 未知方差：最轻方案与最优性声明分开

不支付 pilot 时，可以预定 $`K=2`$，按预算选 $`G`$；预算不支持时用 $`K=1`$ 联合 RLOO。它们定义简单，但不保证预算最优。

如果要比较候选，可预定小集合，如 $`K\in\{1,2,4\}`$，用独立 pilot 选择，再重新采生产批次。令 pilot 为 $`P`$，则

```math
E[\widehat g_{G(P),K(P)}\mid P,h]
=
\nabla J_h.
```

估错方差会使分配次优，但不自动使独立生产梯度有偏。

仅从 0/1 回报不能识别全部 score 加权矩。一个无需逐样本完整 score 的方案是：对每个候选采预定数量的独立整树，分别求聚合梯度，再估计

```math
\widehat{\mathcal V}
=
\frac1{m-1}\sum_r
\|\widehat g_r-\overline g\|^2.
```

这仍需额外 backward 和模型梯度量级的内存。它不是廉价奖励统计，也不保证少量 pilot 就选对配置。

### 3. 成本不能只数叶子

| 成本 | 必须如何计入 |
| --- | --- |
| crop 推理与坐标生成 | 随 $`G`$ 增加，记录真实 token 和上下文长度 |
| 图像工具执行 | 通常每 crop 一次，记录像素规模、次数及耗时 |
| 图像编码与 prefill | 区分每个新 crop 的处理和每次答案是否重放 |
| 答案 decode | 记录全部 $`GK`$ 条后缀的实际长度 |
| KV 缓存 | 记录分支复制、驻留内存、缓存命中及调度 |
| 训练计算 | 单独计前向、反向、图像重编码和前缀重放 |
| pilot 与统计 | 全部额外采样和梯度计算进入预算 |

新生成 token 数为

```math
\sum_iL_{c_i}+\sum_{ik}L_{a_{ik}},
```

但同样 token 数未必对应同样 FLOPs 或延迟。

vLLM 的官方说明明确指出，prefix caching 节省的是可复用的 prefill，新 token decoding 仍需执行；训练时也不能把推理 KV 直接视为免费反向传播图。[vLLM+1](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/?utm_source=chatgpt.com)

若不能复用 post-crop KV，每次答案可能重新支付图像处理和完整前缀 prefill，这些成本应进入 $`c_2`$。如果训练按叶子展开，还可能重放 $`GK`$ 次长前缀。

因此“没有 critic”只意味着少训练一个网络，不能据此判断总计算便宜。

---

## 九、现代近邻：哪些已知，哪些并不等价？

以下均基于实际读到的论文机制，不声称检查了实现。

| 工作 | 已核读机制 | 与题设的关系 |
| --- | --- | --- |
| **VinePPO**，2024 首稿，ICML 2025 | 中间状态采辅助 continuation，以 MC 回报估值；辅助 continuation 的 token 不直接用于策略更新 | 共享精确前缀续写思想，但不是外层 crop LOO 加全部答案的内层 LOO |
| **C3**，arXiv:2603.06859v4，2026 | 同记录前缀、同角色 context 下采替代动作，每动作多次 continuation；公开配置含两个 Reasoner、每个四个 Actor 答案，并使用内层 LOO | 是完整两层采样和信用结构的直接近邻 |
| **BPO**，arXiv:2607.14171，2026 | backbone 分支、兄弟 LOO、向分支前传播信用，进入 clipped/KL 训练 | 不是固定 $`G\times K`$ 双层结构；其预算证明需单独审查 |
| **Tree-GRPO**，Ji 等，2025 首稿，ICLR 2026 | 树内和跨树的完整轨迹奖励分组标准化，结合 token ratio、长度归一化、clipping、KL | 不等于逐父节点的两层 LOO |

VinePPO 的依据为 §4 Eq.5–6 及辅助 continuation 不直接贡献 token 更新的说明；Tree-GRPO 的依据为 §3.1–3.3、Eq.6–8。[arxiv.org+2](https://arxiv.org/html/2410.01679v2?utm_source=chatgpt.com)

### C3：采样和信用很接近，层间计权仍须核对

C3 §B.2 Table 6 已展示与本题很接近的嵌套配置。其 §A.5 讨论的是单个优势的条件噪声，并明确不把该量等同于最终 objective；不能据此得到本题的联合梯度预算定理。[arxiv.org+2](https://arxiv.org/html/2603.06859v4?utm_source=chatgpt.com)

另外，如果按 Eq.10 的自然读法，假设每条独立生成消息计一次，整树共享 token 分母 $`D`$，在行为参数处只比较未加 KL 的策略项，其上升方向与

```math
\frac GD(C+KW)
```

同形，而题设为 $`C+W`$。

这个判断依赖消息计数、微批次采样和归一化方式。**它是对目标写法的条件性代数审查，不是对 C3 实现错误的断言。**

### BPO：预算证明尚不足以迁移到本问题

BPO Theorem 2 分解的是标量 LOO 优势方差。Proposition 1 虽讨论计算匹配下的梯度方差最优，所展示证明草图却把贡献方差写成回报方差相关项，并近似处理同一 backbone 上多个分支点的独立性，预算按 return 数计算。[arxiv.org](https://arxiv.org/pdf/2607.14171?utm_source=chatgpt.com)

本次审查能支持的结论是：

> 该证明草图不足以推出这里包含 score 向量、两层协方差、图像 prefill 和训练成本的预算最优性。

这不是声称已经由独立研究推翻 BPO 的全部结论。

---

## 十、保证分层与可能剩余的研究切入点

| 层次 | 本报告建立的结论 | 没有建立的结论 |
| --- | --- | --- |
| 恒等式 | LOO 与校正去均值、样本协方差的等价 | 任意形式的 LOO 都自动无偏 |
| 条件无偏 | 固定 $`h,\theta`$ 和独立设计下，估计 $`\nabla J_h`$ | 任意结果筛选、PPO、多 epoch 后仍精确无偏 |
| 方差 | 式 C、式 J；固定 $`G`$ 增加 $`K`$ 不增方差 | 固定总成本一定改善 |
| 目标保持 | 奖励仍是最终真实正确性，合法 baseline 不改期望梯度 | 已处理所有前缀信用，或另获全局最优策略定理 |
| 优化改善 | 在额外平滑条件下，可改善一步期望下界 | 实际正确率、泛化或训练稳定性必然提升 |
| 经验假设 | 缓存、成本模型、pilot 迁移有明确待核实条件 | 本项目已经更快、更准或更省 |

例如，在 $`J_h`$ 的梯度为 $`L`$-Lipschitz、估计器无偏时，SGD 上升一步满足

```math
E[J_h(\theta+\eta\widehat g)]
\ge
J_h(\theta)
+
\left(\eta-\frac{L\eta^2}{2}\right)\|\nabla J_h\|^2
-
\frac{L\eta^2}{2}\mathcal V(\widehat g).
```

降低方差改善的是这个有条件下界，不是实验结果。

**在本次核读范围内，不能把“同前缀分支、多次续写、LOO、共享参数、无 critic”本身作为新算法主体。** 但仍有三个严肃问题值得保留：

1. **完整 VLM 历史接口。** 宏动作边界、图像输入、位置与工具元数据、重放分布和 score mask 是否严格一致。
2. **目标一致的层间权重。** 父 crop 被复制多少次、每层如何归一化、答案长度是否改变训练权重，最终是否仍对应所声明的联合梯度。
3. **面向梯度的实际预算。** 把式 J 中的 score、协方差和有限样本项，与图像 prefill、KV、工具和训练成本一起用于整数分配。

报告给出了第三个问题的可审查分析起点。是否具有全领域新颖性，需要更广的 prior-art 检索；是否形成实用贡献，需要未来真实系统证据。当前推导没有替代这两类验证。
