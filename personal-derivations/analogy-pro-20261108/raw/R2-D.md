# R2-D：辅助信号的激励、更新几何与最小代理

**先纠正符号：上一轮把 $`u=\nabla L_{\mathrm{aux}}`$ 与 $`g+2u`$ 配在一起，是错误的。**以下统一使用

```math
g=\nabla J,\qquad u=\nabla L_{\mathrm{aux}}.
```

最大化 $`J-2L_{\mathrm{aux}}`$ 的方向应为

```math
g-2u.
```

取你给定的 $`g=(1,0),u=(1,1)`$，得到

```math
g-2u=(-1,-2),\qquad g^\top(g-2u)=-1.
```

而度量更新为

```math
P=(I+uu^\top)^{-1}
=\frac13
\begin{pmatrix}2&-1\\-1&2\end{pmatrix},
```

```math
Pg=(2/3,-1/3),\qquad g^\top Pg=2/3.
```

前者增加了辅助损失的下降方向；后者改变原梯度的几何。这个区别成立，**但不足以推荐 $`uu^\top`$**。本轮的判断是：任意辅助损失梯度外积应降为诊断草案；有原任务噪声依据的小块预条件器可以保留；有限结果代理优先用于测量和合法条件参照。

## 一、D1：监测值有用，不等于奖励它仍在优化真实收益

### 1. 契约结构的最小对应

经典契约模型区分行为 $`a`$、真实收益 $`B(a)`$、监测 $`(R,Z)\sim p_a`$ 与支付规则 $`T(R,Z)`$。行为响应为

```math
a^*(T)\in
\arg\max_a\{\mathbb E_a[U(T(R,Z))]-c(a)\},
```

设计者据此优化真实收益扣除支付。辅助监测的价值在于改变行为激励；多任务模型进一步要求考虑只改善监测、却挤占有用行为的方向。[personal.utdallas.edu+1](https://personal.utdallas.edu/~nina.baranchuk/Fin7310/papers/Holmstrom1979.pdf?utm_source=chatgpt.com)

迁移到这里，最少需要三个对象：

```math
J(\theta)=\mathbb E_\theta R,\qquad
Z=\text{辅助监测},\qquad
\mathcal U=\text{实际驱动参数变化的更新规则}.
```

我们检查的是 $`\mathcal U`$ 对哪些参数方向施加激励。共享 policy 的多个 rollout 是同一机制的样本；神经优化器没有自动对应的风险厌恶、货币效用或参与约束。原合同的风险分担和福利结论不能直接搬过来。

### 2. 零均值监测可以推动纯报告方向

令同一 policy 生成答案和报告：

```math
A\sim\,\mathrm{Bern}(p),\quad
Z\sim\,\mathrm{Bern}(q),\quad
p=\sigma(\alpha),\ q=\sigma(\beta).
```

真实答案固定为 $`1`$，故 $`R=A`$。两次采样条件独立，policy score 为

```math
S=(A-p,\ Z-q).
```

在 $`p=q=1/2`$ 处，冻结辅助奖励分数

```math
M=Z-\frac12.
```

虽然

```math
\mathbb EM=0,\qquad \mathbb E[M\mid R]=0,
```

但

```math
\mathbb E[SR]=(1/4,0),\qquad
\boxed{\mathbb E[SM]=(0,1/4)}.
```

用 $`R+\gamma M`$ 作 score 权重，就增加了报告方向的激励。这里 $`M`$ 是奖励分数，不是待最小化的 $`L_{\mathrm{aux}}`$。

对 $`G=3`$ 独立样本，逐组虽有

```math
\sum_i(M_i-\bar M)=0,
```

仍然有

```math
\mathbb E\!\left[\frac1G\sum_iS_i(M_i-\bar M)\right]
=
\left(1-\frac1G\right)\mathbb E[SM]
=(0,1/6).
```

手算 $`Z=(1,0,1)`$：

```math
M-\bar M=(1/3,-2/3,1/3),
```

报告方向的样本更新为

```math
\frac13\left(\frac16+\frac13+\frac16\right)=\frac29.
```

这指逐样本、对权重停止求导的 score 更新。若真的对恒为零的完整组和作联合求导，导数当然是零；两个训练入口不能混写。

### 3. 保持原梯度需要 score 正交

辅助分数均值为零不够，需要

```math
\mathbb E[S M]=0,
```

或更一般地，新增更新向量 $`C`$ 满足

```math
\mathbb E[C\mid\text{更新前信息}]=0.
```

可操作的充分条件包括：

- **动作前 baseline：**$`b_t`$ 对信息集 $`\mathcal I_t`$ 可测，且加入该信息后仍有\

```math
P(A_t\mid\mathcal I_t)=\pi_\theta(A_t\mid H_t).
```

因而 $`\mathbb E[s_tb_t]=0`$。

- **动作后条件零均值残差：**若 $`\mathbb E[M_t\mid H_t,A_t]=0`$，则 $`\mathbb E[s_tM_t]=0`$。

- **精确补偿的动作依赖控制变量：**从 $`s_tq(H_t,A_t)`$ 中减去其原 policy 下的条件期望。

自身过去的置信度可以成为后续动作的合法历史信息，但不能给生成该置信度的动作充当动作前参照，也不因此成为语义真值。闭环辨识的要求在这里体现为时序、正交和覆盖条件；稳定拟合不能替代这些条件。[www.ism.ac.jp](https://www.ism.ac.jp/editsec/aism/pdf/020_3_0425.pdf?utm_source=chatgpt.com)

---

## 二、D2：正定只是起点，必须比较信号损失与噪声减少

### 1. 谱界和冻结时序

设当前 actor 批次之前的信息为 $`\mathcal F_k`$。参数、步长 $`\alpha`$、$`\lambda`$ 和度量数据均对它可测；当前批次估计同一个总体目标 $`J`$ 的梯度。

令

```math
P=(I+\lambda uu^\top)^{-1},\qquad
0\le\lambda\le\Lambda,\quad \|u\|\le c.
```

由秩一逆公式，

```math
P=I-\frac{\lambda uu^\top}{1+\lambda\|u\|^2},
```

因此

```math
\boxed{mI\preceq P\preceq I,\qquad
m=(1+\Lambda c^2)^{-1}\gt 0.}
```

沿 $`u`$ 的特征值为 $`1/(1+\lambda\|u\|^2)`$，其余方向为 $`1`$。

其几何含义是限制

```math
\|\Delta w\|^2+\lambda(u^\top\Delta w)^2.
```

它压缩辅助损失一阶变化的幅度，连有利的下降方向也一起压缩。由于 $`P(u)=P(-u)`$，它根本不编码“辅助下降方向是否有用”。损失乘一个常数也会改变度量，说明还缺少任务依据。

Amari 的结论是相对于指定度量定义最陡方向；只有相应的 score Fisher 才有 Fisher 几何来源，不能把任意 $`uu^\top`$ 套上统计效率保证。[citeseerx.ist.psu.edu](https://citeseerx.ist.psu.edu/document?doi=5a767a341364de1f75bea85e0b12ba7d3586a461&repid=rep1&type=pdf&utm_source=chatgpt.com)

### 2. 冻结度量下的期望改善界

给定 $`\mathcal F_k`$，写成

```math
\widehat g=g+\xi,\qquad
\mathbb E[\xi\mid\mathcal F_k]=0,\qquad
\mathbb E[\xi\xi^\top\mid\mathcal F_k]=\Sigma.
```

若 $`J`$ 的梯度为 $`L`$-Lipschitz，更新 $`\Delta w=\alpha P\widehat g`$，平滑性给出

```math
J(w+\Delta w)-J(w)
\ge g^\top\Delta w-\frac L2\|\Delta w\|^2.
```

条件取期望：

```math
\boxed{
\mathbb E[\Delta J\mid\mathcal F_k]
\ge
\alpha g^\top Pg
-\frac{L\alpha^2}{2}
\left(\|Pg\|^2+\mathrm{tr}(P\Sigma P)\right).
}
```

下界为正时才得到相应期望改善。未知 $`g,\Sigma,L`$，意味着这不是免费的步长证书。

同时，

```math
\mathbb E[P\widehat g\mid\mathcal F_k]=Pg\ne g.
```

原目标可以不变，满秩共同度量下的精确梯度驻点也不变，但更新一般不是原欧氏梯度的无偏估计，更不保证每批改善。

### 3. 两种不能忽略的相关性

**同批估计。**若 $`P`$ 也由当前批次产生，定义

```math
\bar P=\mathbb E[P\mid\mathcal F_k],\qquad
b=\mathbb E[(P-\bar P)\xi\mid\mathcal F_k].
```

则

```math
\boxed{\mathbb E[P\widehat g\mid\mathcal F_k]=\bar Pg+b.}
```

令 $`\Gamma=\mathrm{Cov}(P\widehat g\mid\mathcal F_k)`$，改善界成为

```math
\mathbb E[\Delta J\mid\mathcal F_k]
\ge
\alpha g^\top(\bar Pg+b)
-\frac{L\alpha^2}{2}
\left(\|\bar Pg+b\|^2+\mathrm{tr}\Gamma\right).
```

不能把二次项直接替换为 $`\mathrm{tr}(\bar P\Sigma\bar P)`$。停止对 $`P`$ 求导也不会消除 $`b`$。

最小反例：$`g=1`$，无偏 $`\widehat g`$ 等概率为 $`4,-2`$；分别取 $`P=0.1,1`$。始终正定有界，但

```math
\mathbb E[P\widehat g]=(0.4-2)/2=-0.8.
```

**按题目改变度量。**动作前固定还不够。如果两题梯度为 $`2,-1`$，等概率总体梯度为 $`0.5`$，分别取 $`P_X=0.1,1`$，平均更新是 $`-0.4`$，与总体梯度反向。每题的 $`g_X^\top P_Xg_X\gt 0`$，不保证共享参数的平均更新提高总体目标。因此，上述界要求对总体梯度批次共同冻结 $`P`$，或者明确只讨论条件目标 $`J_X`$。

### 4. 与 $`P=I`$ 的二维手算

取局部二次目标

```math
J(w)=\frac12+w_1-\frac12(w_1^2+w_2^2),\qquad w=0,
```

以及无偏估计

```math
\widehat g=(1,\pm3),\qquad
g=(1,0),\quad \Sigma=\mathrm{diag}(0,9).
```

固定步长 $`\alpha=0.1`$：

| 度量 | 更新点 | 精确期望增益 |
| --- | --- | --- |
| $`I`$ | $`(0.1,\pm0.3)`$ | $`0.05`$ |
| $`\lambda=9,u=e_2`$：$`\mathrm{diag}(1,0.1)`$ | $`(0.1,\pm0.03)`$ | $`0.09455`$ |
| $`\lambda=9,u=e_1`$：$`\mathrm{diag}(0.1,1)`$ | $`(0.01,\pm0.3)`$ | $`-0.03505`$ |

第二行压缩纯噪声、保留信号，确实改善结果。第三行压缩真实信号、留下噪声，甚至导致期望下降。三个更新点的目标值均在 $`[0,1]`$，可作为局部成功率模型。

这说明度量设计需要原任务的信号—噪声依据；“正定”没有完成这项论证。

### 5. 两种更有依据的极简来源

**来源 A：旧批次原奖励梯度的噪声方向。**

同题、同 policy 下，独立梯度样本 $`Y_1,Y_2`$ 满足

```math
\boxed{
\mathbb E\!\left[
\frac12(Y_1-Y_2)(Y_1-Y_2)^\top\mid X
\right]=\Sigma_X.
}
```

可以在小块上估计对角或低秩噪声，再共同冻结给后续批次。它使用真实末奖，属于一般预条件器。跨题梯度差异不能一律叫噪声；高方差方向也可能有强信号，旧 policy 的估计还会漂移。

**来源 B：小块 policy-score Fisher。**

在固定参考状态分布上，

```math
F=\mathbb E[s_ws_w^\top],
```

对应局部平均 KL 的二阶项

```math
\mathbb E_h D_{\mathrm{KL}}
(\pi_\theta\Vert\pi_{\theta+\Delta})
=\frac12\Delta^\top F\Delta+o(\|\Delta\|^2).
```

它有控制行为分布变化的依据，但不保证降低奖励梯度噪声。阻尼、对角或低秩近似，也不能继承完整 Fisher 的全部性质。

**成本必须分开。**秩一 $`P`$ 的应用仅 $`O(d)`$，但取得方向未必便宜。末端小头可用缓存特征做小反传；早期参数块仍可能需要经过后续网络反传；全模型 $`u`$ 通常增加一次完整辅助梯度计算和 $`O(D)`$ 存储。逐轨迹协方差需要逐轨迹导数，普通一次聚合 backward 不会提供它；标量 log-prob 日志也不是参数 score。若只预条件小块，其余参数应照常更新；冻结其他参数时，最优性声明只能针对剩余参数族。

---

## 三、D3：有限代理的误差不能全部塞进一个“拟合误差”

### 1. 外生程序编号下的正交分解

固定接口、底层 policy 版本及共同合法程序

```math
\mathcal K=\{\kappa_1,\ldots,\kappa_m\}.
```

给定前缀 $`H`$，外生选择 $`C\sim\,\mathrm{Uniform}[m]`$，执行 $`\kappa_C`$。记

```math
p_j(H)=\mathbb E[R^j\mid H],\qquad Z=e(H),
```

并取固定确定性编码与冻结小头 $`q_j(Z)`$。定义

```math
\bar p_j(Z)=\mathbb E[p_j(H)\mid Z].
```

这里相关目标应包含程序编号，即 $`(C,R)`$；信息瓶颈保留的是指定相关目标的信息，不能由低维表示自动推出任务充分性。[arxiv.org](https://arxiv.org/pdf/physics/0004057?utm_source=chatgpt.com)

令

```math
D_2=\mathbb E_{H,C}(q_C(Z)-p_C(H))^2.
```

条件期望正交性给出

```math
\boxed{
D_2=
\underbrace{\mathbb E(p_C-\bar p_C)^2}_{D_{\mathrm{comp}}}
+
\underbrace{\mathbb E(q_C-\bar p_C)^2}_{D_{\mathrm{fit}}}.
}
```

真实 Brier 风险为

```math
\boxed{
B=\mathbb E(R-q_C)^2
=
\underbrace{\mathbb E\,\mathrm{Var}(R\mid H,C)}_{N}
+D_{\mathrm{comp}}+D_{\mathrm{fit}}.
}
```

$`N`$ 是相对于当前前缀和固定程序仍存在的随机性；$`D_{\mathrm{comp}}`$ 是编码丢失的预测信息；$`D_{\mathrm{fit}}`$ 包括头的容量限制与拟合误差。它们是总体量，不能由低训练损失或单次终奖直接分离。

### 2. 从 $`D_2`$ 到有限选择损失

令

```math
j^*=\arg\max_jp_j(H),\qquad
\widehat j=\arg\max_jq_j(Z).
```

异选时，记 $`e_j=q_j-p_j`$，有

```math
p_{j^*}-p_{\widehat j}
\le |e_{j^*}|+|e_{\widehat j}|
\le\sqrt{2\sum_je_j^2}.
```

同选时损失为零。取期望并使用 Jensen 不等式：

```math
\boxed{
\mathbb E[p_{j^*}-p_{\widehat j}]
\le\sqrt{2mD_2}
=\sqrt{2m(D_{\mathrm{comp}}+D_{\mathrm{fit}})}.
}
```

这个界只保证指定程序族内的选择质量，不保证绝对成功率，也不保证任意未来动作的状态等价。

### 3. 覆盖、漂移和利用分别处理

**分支覆盖。**若日志由 policy 按 $`e_j(H)=P(C=j\mid H)`$ 选择编号，原始风险按 $`e_j(H)`$ 加权，不是均匀程序风险。压缩后的日志条件均值还可能是

```math
\mathbb E_{\log}[R\mid Z,C=j]
=
\frac{\mathbb E[e_j(H)p_j(H)\mid Z]}
{\mathbb E[e_j(H)\mid Z]},
```

而不是 $`\bar p_j(Z)`$。

这不意味着 policy 选择必然不可识别。若编号在前缀处选择，满足条件交换性、一致性和正覆盖，则同一前缀分布下

```math
B=
\mathbb E_{\log}
\left[\frac{(R-q_C)^2}{m\,e_C(H)}\right].
```

小倾向概率会增加方差；零覆盖无法恢复。若编号是根据未来后缀事后归类，也不能直接套这个公式。覆盖首先是识别条件，不是另一个自动可估的正交平方项。

**Policy 漂移。**在相同前缀分布、冻结编码与头下，定义

```math
D_{\mathrm{drift}}
=\mathbb E(p_C^{\,1}-p_C^{\,0})^2.
```

只能直接得到

```math
\boxed{\sqrt{D_2^{\,1}}
\le\sqrt{D_2^{\,0}}+\sqrt{D_{\mathrm{drift}}}.}
```

它一般带交叉项，不应硬写成三项正交和。前缀分布、编码或头也变化时，还要分别处理，不能拿旧平均损失直接替代当前风险。

**Actor 利用。**若实际 actor 在同一程序族内选择分布 $`\alpha`$，定义

```math
U_q=\mathbb E\left[\max_jq_j(Z)-\sum_j\alpha_jq_j(Z)\right].
```

则

```math
\boxed{
\mathbb E\left[p_{j^*}-\sum_j\alpha_jp_j\right]
\le U_q+\sqrt{2mD_2}.
}
```

$`U_q`$ 是相对于预测建议的行为差，不是某条语义信息实际产生因果影响的证明。原 actor 若不是该程序族的选择器，就不能强套此式。

### 4. 三个必要反例

**常数编码。**令 $`H=Y`$ 为公平比特，两个程序分别答 0、1。常数 $`Z`$ 的理想头均为 $`1/2`$，有

```math
D_{\mathrm{comp}}=1/4,\qquad D_{\mathrm{fit}}=N=0.
```

完整历史可达准确率 1，编码后只有 $`1/2`$。若忽略 $`C`$，均匀程序下的边际 $`R`$ 本来就与 $`H`$ 独立，单头还会掩盖这项丢失。该例的 IB 目标化为 $`(1-\beta)I(H;Z)`$；$`\beta\lt 1`$ 时常数编码甚至是目标允许的最优解。

覆盖还会制造更强假象：若日志总取 $`C=H`$，全部 $`R=1`$，常数头 $`q_0=q_1=1`$ 的日志损失为零，却没有覆盖另一个程序。

**可预测失败。**两种 policy 的成功率分别为 $`0.8`$ 和 0，其最优常数预测风险为 $`0.16`$ 和 0。若优化

```math
J-6B,
```

得分分别是 $`-0.16`$ 和 0，失败更优。这与本报告统一的辅助损失负号一致。

**所有候选都差。**若所有 $`p_j=0.1`$，完美头使 $`D_2=0`$、选择遗憾为零，但仍有 $`90\%`$ 失败率。族外候选遗漏不在这条选择界中。

### 5. 更轻的现有标签诊断

可以先不训练压缩器，也不增加大 critic：

- 用预先记录的预测与真实 $`R`$ 计算 Brier 残差，并与旧数据估计的常数基准比较；

- 仅维护程序编号、选择概率、预算和版本的覆盖账本；

- 在缓存表示上训练一两个校准参数或一个线性成功头。

这些只需已有末奖。它们首先诊断当前日志分布上的预测；只有当前 policy 的覆盖时，得到的只是 $`V^\pi`$ 参照。旧头即使失准，作为合法动作前 baseline 仍可无偏；作为状态可比性证据，则不能忽略漂移和覆盖。

---

## 四、D4：访问、解码和实际利用需要独立的比较对象

令 $`L_{\le t}`$ 是决策时已存在的日志，不能包含未来答案或末奖；固定接口 $`\eta`$：

```math
H=\mathsf H_\eta(L_{\le t}),\qquad Z=e_\theta(H).
```

固定同一合法程序族和预算。对 $`X\in\{L,H,Z\}`$，定义

```math
V_X^*=\mathbb E\max_j\mathbb E[R^j\mid X].
```

信息嵌套且允许忽略额外信息时，

```math
V_L^*\ge V_H^*\ge V_Z^*.
```

再声明一个包含实际 actor 选择规则的解码族 $`\mathcal D`$，其最佳值为 $`V_{\mathcal D}^*`$。若 actor 只读 $`Z`$，则

```math
\boxed{
V_L^*-V_{\mathrm{actor}}
=
\underbrace{V_L^*-V_H^*}_{访问损失}
+\underbrace{V_H^*-V_Z^*}_{编码损失}
+\underbrace{V_Z^*-V_{\mathcal D}^*}_{解码类别限制}
+\underbrace{V_{\mathcal D}^*-V_{\mathrm{actor}}}_{利用/实现损失}.
}
```

这是定义与条件分解，不假设这些最优值可免费计算。单个训练好的 probe 只提供该解码族可达值的证据，不能当作最优 decoder；actor 有旁路时，必须纳入 $`Z`$ 或停止使用这条链。

**Probe 可解码但 actor 没用。**令 $`Y`$ 公平、$`H=Z=Y`$。Probe 输出 $`Y`$，准确率 1；actor 恒答 0，准确率 $`1/2`$。只训练 probe 不改变 actor 行为。

**接口改善但参数未变。**日志含 $`Y`$，旧接口只给 0，新接口给 $`Y`$；固定 actor 为“输出接口提供的比特”。旧接口准确率 $`1/2`$，新接口为 1，参数完全未变。

一般有

```math
J(\theta_1,\eta_1)-J(\theta_0,\eta_0)
=
[J(\theta_1,\eta_0)-J(\theta_0,\eta_0)]
+[J(\theta_1,\eta_1)-J(\theta_1,\eta_0)].
```

只有新旧两个组合的总分，没有中间比较值，就不能识别两部分。比较还需固定问题分布、预算和程序定义；probe 只能读声明的表示；其建议程序若未执行，也不能拿实际 actor 的末奖直接给它结算。二元唯一答案等结构有时允许廉价补齐，一般工具程序仍需覆盖。

---

## 五、两条值得继续的路线

| 维度 | **有限结果代理→测量与条件参照** | **原任务噪声驱动的小块度量** |
| --- | --- | --- |
| 信号 | 真实末奖、程序 ID、预测残差、覆盖与版本 | 旧批次原奖励梯度的信号与噪声统计 |
| 入口 | 独立校准或预测头；合法动作前 baseline | 对总体梯度批次共同冻结的有界 $`P`$ |
| 所需观测 | 当前程序可复用已有标签；新程序需要覆盖 | 同题、同 policy 的独立梯度样本 |
| 成本 | 可从零新前向的审计或极小校准头开始 | 应用 $`P`$ 很轻；逐轨迹导数可能昂贵 |
| 目标与梯度 | 独立头不改变 actor；合法 baseline 保持原梯度均值；回传主干另增训练方向 | 原 $`J`$ 可不变，但期望更新是 $`Pg`$，不是 $`g`$ |
| 投机与失效路径 | 未来标签泄漏、奖励可预测失败、未覆盖程序被高估、actor 不执行建议 | 同批相关、按题重加权、把真实信号当噪声压缩、旧统计漂移 |
| 当前判断 | **优先保留，先从现有标签诊断开始** | **有条件保留，限导数成本低且有任务噪声依据的小块** |

原来的任意 $`uu^\top`$ 版本不宜作为主路线：它没有把辅助方向与噪声、曲率或需要限制的行为变化连接起来。若目的只是利用辅助观测减噪，R2-A 的条件估计与控制变量更直接；若目的是限制 policy 分布变化，小块 Fisher/KL 几何更贴切；若目的是证明能力形成，应转向有真实结算和覆盖条件的预测辨识。

这些选择分别保留了可检验的正面机制。环境 $`R`$ 不变、原目标最优策略不变、梯度无偏和有限训练抗投机，仍然是四项需要分别成立的结论。
