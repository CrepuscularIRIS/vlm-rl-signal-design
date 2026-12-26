# 02　当前方案从输入到策略梯度

## 一刀的时间边界和两种题型

同题组记为 $`g`$，轨迹 $`i`$，有效回图次数 $`T_i`$，刀序号 $`t`$，策略 token 序号 $`k`$。去掉轨迹下标后，一轮是

```math
H_{t-1}\xrightarrow{a_t=(b_t,C_t,u_t,X_t)}
(H_{t-1},a_t)\xrightarrow{o_t}H_t .
```

$`b_t`$ 是行为头，$`C_t`$ 是 Caption，$`u_t`$ 是 Source，$`X_t`$ 是框，$`o_t`$ 是回图。$`H_0`$ 含原图，$`H_t`$ 在回图完整送达后、下一轮文字生成前截取。只在打分副本加立即作答前缀 $`F_t`$，当批更新前策略读分，停止梯度。分数同时受本轮文字、请求和回图影响。$`C_t`$ 会解释前图、计划本刀，解释新图的文字通常到下一轮才出现。

```math
\begin{aligned}
p_t(c)&=\pi_{\rm old}(c\mid H_t,F_t),\\[0pt]
P_t&=\frac{p_t(y^\star)}{\sum_{c\in\mathcal O}p_t(c)},\\[0pt]
L_t&=\frac1J\sum_{j=1}^J\log\pi_{\rm old}(y^\star_j\mid H_t,F_t,y^\star_{<j}),\\[0pt]
G_t&=\begin{cases}P_t&\mathrm{G2}\\ \exp L_t&\mathrm{G4}\end{cases},\qquad
\Phi_t^{\rm Hybrid}=\begin{cases}P_t&\mathrm{G2}\\ L_t&\mathrm{G4}.\end{cases}
\end{aligned}
```

G2 为合法选项内归一化，G4 只计参考答案正文。$`\exp L_t`$ 是逐 token 概率的几何均值。两种题型的分数都没有自动校准成自然交卷正确率。

## K0 的进展、归一化和写入

K0 无回拨。$`J_g`$ 收集同题所有可读刀，一刀一票，不按正误、深度或 token 数分组。$`m_g=|J_g|`$。

```math
\begin{aligned}
s_{it}&=\Phi_{it}-\Phi_{i,t-1},\qquad r_{it}=s_{it},\\[0pt]
\mu_g&=\frac{1}{m_g}\sum_{J_g}r_{it},\qquad
\sigma_g^2=\frac{1}{m_g}\sum_{J_g}(r_{it}-\mu_g)^2,\\[0pt]
z_g^{\rm old}(r)&=\operatorname{clip}\left(\frac{r-\mu_g}{\sigma_g+10^{-6}},-5,5\right).
\end{aligned}
```

上式最后一行给出旧 K0。下文 $`u_{it}`$ 表示最终过程系数，旧版取 $`z_g^{\rm old}(r_{it})`$，当前臂取下式。两者都保留常数池保护。

```math
u_{it}^{(1)}=
\begin{cases}
0 & m_g\le 1\ \text{或池内值全相等},\\[0pt]
\operatorname{clip}\left(\dfrac{r_{it}}{\sigma_g+10^{-6}},-5,5\right)&\text{其余}.
\end{cases}
```

$`V`$ 是同题有效轨迹集合，$`s_V`$ 取样本标准差。终局优势与过程项的分母和统计单位不同。有效轨迹上的主式为

```math
\begin{aligned}
Y_i&=\mathbf 1\{\hat y_i=y^\star\},\\[0pt]
A_i^Y&=\frac{Y_i-\bar Y_V}{s_V(Y)+10^{-6}},\\[0pt]
B_i^0&=0.0353553\,\mathbf 1\{\text{原始八条全对}\}(\bar T_V-T_i),\\[0pt]
A'_{ik}&=A_i^Y+B_i^0+\lambda_{\rm proc}
\sum_{t=1}^{T_i}M_{itk}\operatorname{sg}\!\left[u_{it}\right],
\qquad \lambda_{\rm proc}=1.
\end{aligned}
```

$`\operatorname{sg}`$ 表示停止梯度。每个 token 最多归属一刀。原实现中的 $`M_{i,k}u_{i,t(k)}`$ 与上面的求和等价。

```math
M_{itk}=\mathbf 1\{k\in \text{第 }t\text{ 刀 Caption 正文或四段坐标数值}\}.
```

排除显式图号、行为头、结构标签、Source、环境回执和交卷轮。环境 token 不参加策略优化。$`M=0`$ 的有效策略 token 仍有基础项。零刀、缺读分或无法对齐的路径不写过程项。空池、单值池、常数池在旧版和方案 1 中的过程项均为零。有效轨迹不足两条时基础项为零。

| 组别 | 探索内容上的优势 | 其他有效策略位置 |
|---|---|---|
| 全对 | B0 加过程项 | B0 |
| 混合成功 | 正终局优势加过程项，允许翻号 | 正终局优势 |
| 混合失败 | 负终局优势加过程项，允许翻号 | 负终局优势 |
| 全错 | 过程项 | 0 |

K0-Pure 只把 $`B_i^0`$ 置零。此处 $`M_{itk}`$ 是二值写入掩码。旧笔记的中性 Gold $`M_t=G(H_t^{\rm neutral})`$ 和双刀窗口 $`M_t^{(2)}`$ 都是另一个量。K0 使用原文历史。

[原 SG 结果和基线公式](../SG_BASELINE.zh.md) · K0 计算（本地材料） · 字段解析（本地材料） · B0（本地材料）

## 把当前主式完全展开

对一条有效、完整对齐的轨迹，记 $`n=|V|\ge2`$，$`I_g`$ 指示原始八条都正确。每个请求的局部项只加一次。下式适用于非退化的过程池。

```math
\begin{aligned}
\bar Y&=\frac1n\sum_{j\in V}Y_j,\qquad
s_Y=\sqrt{\frac{\sum_{j\in V}(Y_j-\bar Y)^2}{n-1}},\\[0pt]
A'_{ik}
&=\underbrace{\frac{Y_i-\bar Y}{s_Y+10^{-6}}}_{\text{严格终局}}\\[0pt]
&\quad+\underbrace{0.0353553\,I_g
\left(\frac{\sum_{j\in V}T_j}{n}-T_i\right)}_{\text{全对组成本}}\\[0pt]
&\quad+\sum_{t=1}^{T_i}M_{itk}\operatorname{sg}\left[
\operatorname{clip}\left(
\frac{\Phi_{it}-\Phi_{i,t-1}}
{\sqrt{\frac{1}{m_g}\sum_{(j,l)\in J_g}(s_{jl}-\mu_g)^2}+10^{-6}},
-5,5\right)\right].
\end{aligned}
```

**去均值只发生在过程项的分子。** 终局优势仍在有效轨迹间减均值，B0 仍相对有效均裁计算，过程项的标准差仍以同题平均进展为中心。$`Y`$ 按原判分器的严格规则判定。若原始组有错，但有效子集全对，终局优势为零，B0 仍关闭。零刀轨迹可以参与原有基础项，过程池里没有属于它的虚拟刀。

| 时间点 | 当前行的含义 |
|---|---|
| 收到上一刀后 | 读 $`\Phi_{t-1}`$。相邻两刀共享端点，完整 $`T`$ 刀最多对应 $`T+1`$ 个不同深度 |
| 生成本轮请求 | 保存原始采样 ID，定位 Caption 正文和 BBox 数值范围 |
| 本轮回图之后 | 在下一轮文字开始前读 $`\Phi_t`$，求差，回填本轮请求 |
| 整组生成完毕 | 计算两个统计池，先加 B0，再将局部系数写入原有优势，训练时不再二次标准化 |
| 推理时 | 使用训练后的策略，不读标准答案，不运行这套优势公式 |

例如同题全对的裁数为 $`[1,1,1,1,3,3,3,3]`$，均值为 2。一裁轨迹每个有效策略 token 得 $`+0.0353553`$，三裁得到 $`-0.0353553`$。若其中某个三裁请求的局部系数为 $`+0.20`$，该请求正文和坐标得到 $`+0.1646447`$，交卷仍为 $`-0.0353553`$。这是算术示意。

## 实际写入和梯度

令 $`d_g=\sigma_g+10^{-6}`$，$`L_i^{\rm tok}`$ 为参与损失的策略 token 数，$`n_{it}`$ 为第 $`t`$ 刀命中局部掩码的 token 数。seq-mean 下局部优势均值为

```math
\frac{1}{L_i^{\rm tok}}\sum_k(A'_{ik}-A_i^Y-B_i^0)
=\frac{\lambda_{\rm proc}}{L_i^{\rm tok}d_g}
\left(\sum_t n_{it}r_{it}-\mu_g\sum_t n_{it}\right).
```

此处给出旧 K0 在不触发限幅时的展开。方案 1 删除右侧的均值扣项，遇常数池按保护规则归零。Caption 更长就有更多位置接收该值。即使只除 RMS，按 token 加权后也未必守恒。以常规 PPO 的裁剪项说明实际目标，省略其他训练项。

```math
\begin{aligned}
\rho_{ik}&=\frac{\pi_\theta(x_{ik}\mid h_{ik})}{\pi_{\rm old}(x_{ik}\mid h_{ik})},\\[0pt]
\mathcal L_{\rm clip}&=-\mathbb E_i\frac1{L_i^{\rm tok}}\sum_{k\in\mathcal K_i}
\min\left(\rho_{ik}A'_{ik},\operatorname{clip}(\rho_{ik},1-\epsilon,1+\epsilon)A'_{ik}\right).
\end{aligned}
```

$`\mathcal K_i`$ 是有效策略 token 集。每个位置的对数概率梯度不同。逐刀系数和、token 平均优势、策略梯度是三个量。现有核算能证明第一层的长度偏移，不能把它直接换算成 B0 的每刀梯度、提前停止的概率或九榜准确率。

当前计算实现（本地材料） · 当前 B0 实现（本地材料）
