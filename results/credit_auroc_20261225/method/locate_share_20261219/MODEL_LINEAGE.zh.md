# 从四篇论文到 Signed Gold 和 K0，逐刀信用究竟改了什么

2026-12-20 · 阅读范围为四篇本地全文，重点对照算法、公式和写入流程。以下统一记号，省略与问题无关的训练项。区分论文原式、本地实现、离线复算和未训练的候选。

**结论**　局部差分决定进展何时出现，同题逐刀减均值决定持平刀会不会被罚，字段掩码决定这笔信用落到哪里。三者可以独立改变。Hybrid 只切换开放短答的读分尺度。下文讨论的长度项在原始概率版就存在。

| 来源 | 对应我们哪一部分 | 本地没有照搬的部分 |
|---|---|---|
| Beyond Pixels | 完整轮次差分、同题所有有效裁图轮统一标准化、按轮对齐 | 冻结读分模型、选择题对数后验、±3、过程奖励标量校准 |
| CounterCredit | Hybrid 按题型选读分尺度，结果与效率分开看 | 双参照验证、正确轨迹返还、逐次未验证收费 |
| MedPACT | 终局优势之外，在当前工具请求上加局部信用 | 视觉对照、重新选动作、共同历史回放、保留局部信用原尺度 |
| MedInSight | 早期 FW 的长短尺度分工、局部加法 | 自报置信度、阶段反思。SG 和 K0 已不保留长尺度定方向 |
| 导师和本地协议 | 前一刀、起点、峰值，v5.1 字段，B0，双刀分享 | 相邻两刀分享是本地假设，未识别定位因果效应 |

## 1　先还原本地 K0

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

### 1.1　进展、归一化和写入

K0 无回拨。$`J_g`$ 收集同题所有可读刀，一刀一票，不按正误、深度或 token 数分组。$`m_g=|J_g|`$。

```math
\begin{aligned}
s_{it}&=\Phi_{it}-\Phi_{i,t-1},\qquad r_{it}=s_{it},\\[0pt]
\mu_g&=\frac{1}{m_g}\sum_{J_g}r_{it},\qquad
\sigma_g^2=\frac{1}{m_g}\sum_{J_g}(r_{it}-\mu_g)^2,\\[0pt]
z_g(r)&=\operatorname{clip}\left(\frac{r-\mu_g}{\sigma_g+10^{-6}},-5,5\right).
\end{aligned}
```

$`V`$ 是同题有效轨迹集合，$`s_V`$ 取样本标准差。终局优势与过程项的分母和统计单位不同。有效轨迹上的主式为

```math
\begin{aligned}
Y_i&=\mathbf 1\{\hat y_i=y^\star\},\\[0pt]
A_i^Y&=\frac{Y_i-\bar Y_V}{s_V(Y)+10^{-6}},\\[0pt]
B_i^0&=0.0353553\,\mathbf 1\{\text{原始八条全对}\}(\bar T_V-T_i),\\[0pt]
A'_{ik}&=A_i^Y+B_i^0+\lambda_{\rm proc}
\sum_{t=1}^{T_i}M_{itk}\operatorname{sg}\!\left[z_g(r_{it})\right],
\qquad \lambda_{\rm proc}=1.
\end{aligned}
```

$`\operatorname{sg}`$ 表示停止梯度。每个 token 最多归属一刀。原实现中的 $`M_{i,k}z_{i,t(k)}`$ 与上面的求和等价。

```math
M_{itk}=\mathbf 1\{k\in \text{第 }t\text{ 刀 Caption 正文或四段坐标数值}\}.
```

排除显式图号、行为头、结构标签、Source、环境回执和交卷轮。环境 token 不参加策略优化。$`M=0`$ 的有效策略 token 仍有基础项。零刀、缺读分或无法对齐的路径不写过程项。空池、单值池、常数池的旧版过程项为零。有效轨迹不足两条时基础项为零。

| 组别 | 探索内容上的优势 | 其他有效策略位置 |
|---|---|---|
| 全对 | B0 加过程项 | B0 |
| 混合成功 | 正终局优势加过程项，允许翻号 | 正终局优势 |
| 混合失败 | 负终局优势加过程项，允许翻号 | 负终局优势 |
| 全错 | 过程项 | 0 |

K0-Pure 只把 $`B_i^0`$ 置零。此处 $`M_{itk}`$ 是二值写入掩码。旧笔记的中性 Gold $`M_t=G(H_t^{\rm neutral})`$ 和双刀窗口 $`M_t^{(2)}`$ 都是另一个量。K0 使用原文历史。

[原 SG 结果和基线公式](SG_BASELINE.zh.md) · K0 计算（本地材料） · 字段解析（本地材料） · B0（本地材料）

## 2　四篇论文各自的原式

### 2.1　Beyond Pixels — 哪个读数，哪一轮，哪一段

正文 §3，式 1–2（本地材料） · 训练与标量校准，PDF 第 15 页（本地材料）

以冻结 judge 读分，$`p_t`$ 在固定答案标签后的选项位置读取。三种目标分别为带标签答案串、正确字母和合法选项内正确字母。

```math
\begin{aligned}
B_t^{\rm tag}&=\log p_{\rm judge}(\operatorname{tag}(y^\star)\mid H_t),\\[0pt]
B_t^{\rm ans}&=\log p_t(y^\star),\\[0pt]
B_t^{\rm opt}&=\log\frac{p_t(y^\star)}{\sum_{c\in\mathcal O}p_t(c)}.
\end{aligned}
```

固定目标 $`B`$ 后，令 $`B_t^{\rm del}`$ 保留请求、删除该次返回消息，$`B_t^{\rm black}`$ 保持格式并换成同尺寸黑图。

```math
\begin{aligned}
s_t^{\rm turn}&=B_t-B_{t-1},\\[0pt]
s_t^{\rm obs}&=B_t-B_t^{\rm del},\\[0pt]
s_t^{\rm pixel}&=B_t-B_t^{\rm black},\\[0pt]
s^{\rm terminal}&=B_{\rm preans}^{\rm opt}-B_0^{\rm opt}.
\end{aligned}
```

整轮可以按参照点展开为

```math
s_t^{\rm turn}=(B_t^{\rm del}-B_{t-1})+
(B_t^{\rm black}-B_t^{\rm del})+(B_t-B_t^{\rm black}).
```

三个差值分别对应请求、加入黑图消息、黑图换真实像素。取值依赖参照，黑图也可能引入偏移。我们的差分最接近整轮。

把论文的操作写成统一符号，标准化的具体分母实现沿用其文字定义。

```math
\begin{aligned}
u_{it}&=\operatorname{clip}(\operatorname{StdGroup}_g(s_{it}),-3,3),\\[0pt]
\tilde r_{it}^{\rm aligned}&=u_{it},\quad
\tilde r_{it}^{\rm uniform}=\frac1{T_i}\sum_j u_{ij},\quad
\tilde r_{it}^{\rm shuffle}=u_{i,\pi_i(t)},\\[0pt]
R_{it}^{(v)}&=0.3\,c_v\tilde r_{it}^{(v)},\qquad
\mathcal M_v(S;c)=\frac1N\sum_i\sum_t|0.3\,c\,\tilde r_{it}^{(v)}|.
\end{aligned}
```

每题八条，裁图版在所有有效裁图轮上标准化，Terminal 版在八条交卷前增益上标准化。按轮赋给该轮策略 token，再进入优势计算。质量匹配版本在 4,096 条独立校准轨迹上用 $`c_v=\mathcal M_{\rm terminal}(S;1)/\mathcal M_v(S;1)`$。普通 Opt-Turn 取 1，匹配、均分、打乱分别取 0.7443、0.9202、0.7443。论文对齐优于均分和打乱的结果支持轮次有信息，不能确定我们的提前回拨或去中心化会提高成绩。标量绝对值总量也不等于梯度总量。

**迁移**　我们复用了整轮差分与同题逐刀标准化，选择题改用 $`P_t`$，把标准化结果直接加到优势上。冻结 judge、$`\log P_t`$、0.3 和 ±3 均未原样沿用。

### 2.2　CounterCredit — 当场回答与随机回图两道对照

正文 §3，式 1–7（本地材料） · 双通道优化（本地材料）

$`h`$ 保留调用前已生成的推理，$`a`$ 是本次调用文本。选择题 $`U=P`$，开放题 $`U=L`$。同一前缀下比较立即回答、真实回图和同尺寸随机回图，$`K=3`$。

```math
\begin{aligned}
U_{\rm now}&=U(h),\quad U_+=U(h,a,o),\quad
\bar U_c=\frac1K\sum_{\ell=1}^K U(h,a,\tilde o_\ell),\\[0pt]
D_t&=U_+-U_{\rm now},\qquad E_t=U_+-\bar U_c,\\[0pt]
q_t&=\min(D_t,E_t)=U_+-\max(U_{\rm now},\bar U_c).
\end{aligned}
```

最大值取自本刀两个对照，和历史峰值无关。令 $`e_t`$ 表示该调用可验证，$`n_i`$ 为执行调用数，$`\mathcal V_i`$ 为通过验证的集合。

```math
\begin{aligned}
v_{it}&=Y_i e_{it}\mathbf1\{q_{it}>\epsilon_{\rm type}\},\quad
\mathcal V_i=\{t:v_{it}=1\},\\[0pt]
P_i^{\rm price}&=\min\left(C,\gamma\sum_{t\in\mathcal V_i}(q_{it}-\epsilon_{\rm type})\right)
-\rho(n_i-|\mathcal V_i|),\\[0pt]
R_i&=Y_i+P_i^{\rm price},\\[0pt]
A_i^{\rm CC}&=\frac{Y_i-\bar Y_g}{\max(s_g(Y),0.15)}
+\mathbf1\{\text{组内有成功}\}(P_i^{\rm price}-\bar P_g^{\rm price}).
\end{aligned}
```

$`\epsilon_{\rm MC}=0.05`$，$`\epsilon_{\rm free}=0.44`$，$`\gamma=0.5`$，$`\rho=0.05`$，$`C=0.7`$，最多 6 次调用。式 7 与正文全错关闭规则合写。价格在轨迹间居中，不除价格标准差。全对且无验证通过时得到 $`\rho(\bar n-n_i)`$，与本地 B0 同形。论文命题 4 说明单通道标准化会抵消成本系数。

**迁移**　Hybrid 用了分题型刻度。K0 没有双参照、返还和验证门槛。尤其 $`H_{t-1}`$ 比本刀调用前已写完推理的 $`h`$ 更早，两种差分不可互换。

### 2.3　MedPACT — 在当前调用上写即时证据与后续选刀价值

正文 §3，式 1–18（本地材料） · 局部优势与策略目标（本地材料）

用当批冻结的旧策略读合法选项概率 $`U=P`$。$`h_0`$ 是本轮决策前历史，$`h_D`$ 加入本轮调用前的推理，$`h_+`$ 含真实返回，$`h_c`$ 只替换该返回。即时信用为

```math
C_{\rm imm}=\min\{U(h_+)-U(h_D),\,U(h_+)-\mathbb E_c U(h_c)\}.
```

后续动作 $`b`$ 包括下一次工具动作或 STOP。令 $`\mathcal R`$ 为执行器，$`\mathcal R(h,\mathrm{STOP})=h`$。每个后续动作最多再执行一次。

```math
\begin{aligned}
\mu_+&=\pi_{\rm old}(\cdot\mid h_+),\quad
\bar\mu_c=\mathbb E_c\pi_{\rm old}(\cdot\mid h_c),\quad
\mu_0=\pi_{\rm old}(\cdot\mid h_0),\\[0pt]
Q(h,b)&=U(\mathcal R(h,b)),\\[0pt]
G_{\rm guide}&=\mathbb E_{\mu_+}Q(h_+,b)-\mathbb E_{\bar\mu_c}Q(h_+,b),\\[0pt]
\widehat G_{\rm guide}
&=\frac1m\sum_{j=1}^m\left[Q(h_+,b_j^+)-Q(h_+,b_j^c)\right].
\end{aligned}
```

两批动作来自不同历史，评估都在同一个真实历史 $`h_+`$。若分别在各自历史评价，式 8 说明还会混入固定动作下的状态价值差。论文还要求继续确有局部收益。

```math
\begin{aligned}
J_+&=\mathbb E_{\mu_+}Q(h_+,b),\qquad J_0=\mathbb E_{\mu_0}Q(h_0,b),\\[0pt]
\Delta_{\rm cont}&=J_+-\max\{U(h_D),J_0\},\\[0pt]
C_{\rm pro}&=\min\{G_{\rm guide},\Delta_{\rm cont}\},\\[0pt]
f_\delta(x)&=\operatorname{sgn}(x)(|x|-\delta)_+,\\[0pt]
c_{it}&=f_{0.05}\!\left(\max\{C_{\rm imm},C_{\rm pro}\}\right).
\end{aligned}
```

无剩余观察预算只取即时分支。即时用 3 个视觉对照，完整前瞻在三种条件各采 8 个动作，每个符合条件的调用需 24 个后续动作样本，缓存前至多 29 个历史读分。只算即时为 5 个读分。

```math
A_{ik}^{\rm MP}=
\frac{Y_i-\bar Y_g}{\max(s_g(Y),0.1)}
+0.2\sum_t m_{itk}\operatorname{sg}(c_{it}).
```

$`m_{itk}`$ 覆盖这一刀已执行调用的生成分隔符和参数，排除调用前推理、最终答案与 EOS。若第 $`t`$ 刀改善了第 $`t+1`$ 刀的选择，前瞻信用写回第 $`t`$ 刀。成功与失败均可调整，局部信用保留读分单位，不做过程项组内标准化。论文消融比较了共同历史与分开历史，不能由单条自然路径复现这种动作对照。

本地 Immediate 版（本地材料）保留 GRPO 和 B0，只在本地调用跨度加 $`0.2 f_{0.05}(C_{\rm imm})`$，开放题扩展取 $`\exp L`$。后来的 SG 继承局部加法，把读数换成整轮进展，写入范围改成 Caption 正文和坐标数值。

### 2.4　MedInSight — 短尺度定份额，长尺度定正负

正文 §3.3–3.4，PDF 第 5–7 页（本地材料）

模型在观察后自报候选诊断置信度 $`\eta_t`$，以真实诊断相对最强错误诊断的间隔计算进展。初始各项相同。

```math
\begin{aligned}
\Phi_0&=0,\qquad \Phi_t=\eta_t(y^\star)-\max_{y\ne y^\star}\eta_t(y),\\[0pt]
\delta_t^S&=\Phi_t-\Phi_{t-1},\qquad
w_t^S=\frac{|\delta_t^S|}{\sum_{j=1}^T|\delta_j^S|}.
\end{aligned}
```

分母为零时全部置零。每次迭代 $`j`$ 的单图和跨图阶段结束后，另生成反思与置信度 $`\xi_{j,u}`$。阶段方向由反思后的间隔决定。

```math
\begin{aligned}
\Psi_{j,u}&=\xi_{j,u}(y^\star)-\max_{y\ne y^\star}\xi_{j,u}(y),
\qquad \Psi_{0,\rm cross}=\Phi_0,\\[0pt]
\Delta_{j,\rm per}^L&=\Psi_{j,\rm per}-\Psi_{j-1,\rm cross},\\[0pt]
\Delta_{j,\rm cross}^L&=\Psi_{j,\rm cross}-\Psi_{j,\rm per},\\[0pt]
\kappa_t&=\operatorname{sgn}(\Delta_{j(t),u(t)}^L)\,w_t^S,\\[0pt]
A^{\rm MI}_{ik}&=\frac{Y_i-\bar Y_g}{\operatorname{std}_g(Y)+\epsilon_{\rm adv}}
+\sum_t m^{a,o}_{itk}\kappa_{it}.
\end{aligned}
```

$`m^{a,o}`$ 在这里标识动作和生成的观察描述。置信度、反思、最终回答只收终局优势，环境回图不训练。论文式 2 的损失掩码还承担有效 token 筛选，与此处的局部写入掩码用途不同。

$`\sum_t|\kappa_t|\le1`$ 约束每刀计一次的绝对系数总量。局部下降也可能在正阶段获正信用。若一刀完全持平，权重仍为零。v5.1 缺少独立反思阶段和自报置信度，不能把原文 Gold 峰值直接当成论文的阶段反思。论文的阶段级结果也无法验证我们的两刀时间窗。

## 3　本地版本怎样演变

### 3.1　导师的三个参照点和本地双刀窗口

12 月 16 日会议（私人记录） · 四窗口方案（本地材料）

```math
S_t=G_t-G_{t-1},\quad A_t=G_t-G_0,\quad B_t=G_t-\max_{0\le j<t}G_j,\quad W_t=G_{t+1}-G_{t-1}.
```

依次是即时变化、相对起点、相对历史峰值、跨两刀的净变化。$`W_t`$ 即旧记号 $`M_t^{(2)}`$。$`B_t`$ 为负表示仍低于历史最佳，和效率项 $`B_i^0`$ 无关。

```math
d_t=\begin{cases}
\min(0.25W_t,0.5B_{t+1})&
|S_t|\le\tau,\ B_{t+1}>\tau,\ W_t>\tau,\\[0pt]
0&\text{其余}.
\end{cases}
\qquad d_0=d_T=0.
```

$`d_t`$ 从第 $`t+1`$ 刀转给第 $`t`$ 刀。SG 的 G2 容差约 0.06210，G4 为 0.01。例如 $`0.30\to0.32\to0.72`$，原进展 $`(0.02,0.40)`$ 变为 $`(0.125,0.295)`$。这条规则不覆盖仅恢复到旧峰值的路径。

### 3.2　FW 的长尺度开关与保号

早期训练方案（本地材料）限定混合组中至少两刀、正常交卷且读分完整的候选。令 $`a_i=A_i^Y+B_i^0`$，$`n_{it}=\sum_k M_{itk}`$。

```math
\begin{aligned}
e_t&=[S_t]_+,\quad L_{\rm path}=A_T\mathbf1\{A_T>\tau\},\\[0pt]
c_t&=L_{\rm path}\frac{e_t+d_t-d_{t-1}}{\sum_j e_j},\qquad
\bar c_i^{\rm tok}=\frac{\sum_t n_{it}c_{it}}{\sum_t n_{it}},\\[0pt]
A'_{ik}&=a_i+0.10\,|a_i|\sum_t M_{itk}(c_{it}-\bar c_i^{\rm tok}).
\end{aligned}
```

无可分配进展时不调整。早期只让正净增益打开开关，轨迹内部按 token 数居中，保留原符号。MedInSight 可以按阶段给负方向，FW 只借了长短分工。

### 3.3　SG、概率 K0、Hybrid 和 Pure

Signed Gold 方案（本地材料） · [读分对照](HYBRID_READOUT.zh.md) · [K0 对照](K0_COMPARE.zh.md)

SG 去掉了正部、终态开关、轨内居中、乘原优势绝对值和保号。改用第 1 节的共同 $`z_g`$ 和局部加法。

| 版本 | 选择题势能 | 短答势能 | 标准化前的 $`r_t`$ | B0 |
|---|---|---|---|---|
| B51 | 无 | 无 | 无过程项 | 开 |
| 原 SG8、16、51 | $`P_t`$ | $`\exp L_t`$ | $`S_t+d_t-d_{t-1}`$ | 开 |
| Prob-K0，原读数关分享的对照 | $`P_t`$ | $`\exp L_t`$ | $`S_t`$ | 开 |
| Hybrid-Peak，保留旧门控的对照 | $`P_t`$ | $`L_t`$ | $`s_t+\tilde d_t-\tilde d_{t-1}`$ | 开 |
| Hybrid-K0 | $`P_t`$ | $`L_t`$ | $`s_t`$ | 开 |
| Hybrid-K0-Pure | $`P_t`$ | $`L_t`$ | $`s_t`$ | 关 |

表中列的是配方，离线对照不代表有独立训练结果。Hybrid-Peak 以概率计算门控，G2 取 $`\tilde d_t=d_t`$，G4 在 $`d_t>0`$ 时取 $`\tilde d_t=(d_t/S_{t+1})(L_{t+1}-L_t)`$，否则为零。K0 将分享系数设为零。G4 的 $`\Delta L=\log(G_t/G_{t-1})`$ 更强调相对变化，可以改变不同刀的排序。G2 两版逐刀相同。

### 3.4　单参数延迟信用仍是候选

[有符号回拨](signed_transfer/NOTE.zh.md)。打开回拨时，从第二刀起转出比例 $`\eta`$ 给前一刀。用边界项保证首刀不向不存在的第零刀转出。

```math
\begin{aligned}
D_1&=D_{T+1}=0,\quad D_t=\eta s_t\quad(2\le t\le T),\\[0pt]
r_t&=s_t-D_t+D_{t+1},\\[0pt]
\sum_t r_t&=\Phi_T-\Phi_0.
\end{aligned}
```

内点为 $`(1-\eta)s_t+\eta s_{t+1}`$，首刀保留自身全部进展，单刀路径保持原值。负进展也会向前转。$`\eta=0`$ 恢复 K0。该规则改变何时记功，无法判断前刀是否导致后刀的成功。使用旧 $`z_g`$ 时仍会逐刀扣均值，守恒只在标准化前成立。用势能差记账也不提供经典 PBRS 的策略不变性保证。

## 4　到底是 M 还是 z

### 4.1　相同净进展，为什么多刀总分更低

假定读分完整、没有触发限幅，每刀只记一次，固定同题池。令 $`N_i=\Phi_{i,T_i}-\Phi_{i,0}`$，$`d_g=\sigma_g+10^{-6}`$。无回拨或采用守恒回拨时都有

```math
\begin{aligned}
\sum_t r_{it}&=N_i,\quad \mu_g=\frac{\sum_i N_i}{\sum_i T_i},\\[0pt]
Z_i=\sum_t z_g(r_{it})&=\frac{N_i}{d_g}-T_i\frac{\mu_g}{d_g},\\[0pt]
Z_i-Z_j&=\frac{N_i-N_j-(T_i-T_j)\mu_g}{d_g}.
\end{aligned}
```

当 $`\mu_g>0`$，多一刀需多取得 $`\mu_g`$ 的原始进展才能打平。$`\mu_g<0`$ 时方向相反。组均值描述已经采样到的完整轮进展，不识别继续的因果价值。$`\mu_g/d_g`$ 也不由 $`\mu_g`$ 单独决定。这个长度项在引入字段掩码前就出现了。

**算例**　只取两条轨迹构成示例池，忽略微小稳定项。两条路径都从 0.2 到 0.8，三刀进展为 0.6、0、0.6。$`\mu=0.4`$，$`\sigma=\sqrt{0.08}`$。

| 路径 | 逐刀原始进展 | 原 z 逐刀 | 原 z 合计 | 只除 RMS 合计 |
|---|---|---|---:|---:|
| 直接取得 | 0.6 | +0.707 | +0.707 | +1.225 |
| 先持平再取得 | 0，0.6 | −1.414，+0.707 | −0.707 | +1.225 |

第一刀原始进展为零，减均值后变负。去掉减均值后它回到零，依然没有获得明确的定位信用。直接取得的首刀仍高于先持平的首刀。这正是归一化与延迟分配要分开检查的原因。

### 4.2　实际写入和梯度

令 $`L_i^{\rm tok}`$ 为参与损失的策略 token 数，$`n_{it}`$ 为第 $`t`$ 刀命中局部掩码的 token 数。seq-mean 下局部优势均值为

```math
\frac{1}{L_i^{\rm tok}}\sum_k(A'_{ik}-A_i^Y-B_i^0)
=\frac{\lambda_{\rm proc}}{L_i^{\rm tok}d_g}
\left(\sum_t n_{it}r_{it}-\mu_g\sum_t n_{it}\right).
```

此处仍忽略限幅。Caption 更长就有更多位置接收该值。即使只除 RMS，按 token 加权后也未必守恒。以常规 PPO 的裁剪项说明实际目标，省略其他训练项。

```math
\begin{aligned}
\rho_{ik}&=\frac{\pi_\theta(x_{ik}\mid h_{ik})}{\pi_{\rm old}(x_{ik}\mid h_{ik})},\\[0pt]
\mathcal L_{\rm clip}&=-\mathbb E_i\frac1{L_i^{\rm tok}}\sum_{k\in\mathcal K_i}
\min\left(\rho_{ik}A'_{ik},\operatorname{clip}(\rho_{ik},1-\epsilon,1+\epsilon)A'_{ik}\right).
\end{aligned}
```

$`\mathcal K_i`$ 是有效策略 token 集。每个位置的对数概率梯度不同。逐刀系数和、token 平均优势、策略梯度是三个量。现有核算能证明第一层的长度偏移，不能把它直接换算成 B0 的每刀梯度、提前停止的概率或九榜准确率。

### 4.3　用既有账本区分三个解释

[Pure 时间对照](k0_pure_audit_20261220/timing/NOTE.zh.md) · [标准化复算](normalization_20261220/NOTE.zh.md) · 分题型明细（本地材料） · [统计定义](normalization_20261220/readouts.py)

Pure 第 11–14 步，572 个题次同时存在一裁和多裁的正常成功路径。每题先按两种长度分别取均值，以下比较过程项，每刀只计一次。

| 读分 | 可比较题次 | 多裁净进展较高 | 其中原 z 总和反而一裁较高 |
|---|---:|---:|---:|
| G2 选择题，原概率与 Hybrid 相同 | 542 | 335 | 197 |
| G4 开放短答，Hybrid | 30 | 16 | 14 |
| G4 同一批，改回原概率 | 30 | 15 | 12 |

两行 G4 使用相同路径，不相加。Hybrid 合计 211/351，改回概率仍有 209/350。选择题独占 197 个反转，足以排除“只有开放题换 log 才会出现”的解释。这里的概率对照关闭双刀，不能当作原 SG51 的训练结果。此前 73.6% 正均值只限 572 个题次，全部有读分题次为 673/1016。

用下面的共享 RMS 分母重算同一批 Pure，211/351 变成 0/351。但一裁首刀更高的题次仍是 386/572。第 1 步学习率为零时已有 80/116，一裁成功本身会筛出早得证据的路径。现有证据不足以说策略因更新学会了贪心。

### 4.4　最小改动与可选实现

若只检验减均值，保留旧常数池保护、分母和限幅，非退化池用

```math
z_g^{\rm ablate}(r)=\operatorname{clip}\left(\frac{r}{\sigma_g+10^{-6}},-5,5\right).
```

若希望去中心后仍控制量级，可用共享分母

```math
D_g^{\rm RMS}=\max\left(
\sqrt{\frac{1}{m_g}\sum_{J_g}r_{it}^2}+10^{-6},
\frac{\max_{J_g}|r_{it}|}{5}\right),\qquad
u_{it}=\frac{r_{it}}{D_g^{\rm RMS}}.
```

非零常数池在 RMS 版仍有信号。固定池内 $`\sum_t u_{it}=N_i/D_g^{\rm RMS}`$。该版本还改变分母和极值处理。已存 K0 第 2–51 步 245,760 刀复算中，旧版限幅 103 次，仅去均值并保留常数保护为 4,445 次，RMS 共享上限无需逐刀截断。RMS 后过程均值约 +0.124，也可能整体改变探索倾向。

若改为每条轨迹只扣一次平均净进展，设 $`\bar N`$ 为有读分且有刀的路径平均净进展，可写成

```math
u_{it}^{\rm path}=\frac{r_{it}-\bar N/T_i}{d_g}.
```

该式在不截断时让轨迹合计居中，但持平刀仍会受到偏移。若目标是让持平严格归零，优先检验不减均值。

**建议**　先固定 Hybrid-K0 的读分、B0、字段和零回拨，单独测试归一化。只有要回答“下一刀兑现的进展要不要分给上一刀”时才改变回拨。若要回答“模型是否借上一张图选到了更好的下一刀”，需要独立的动作对照。现有记录没有给出新归一化重训后的九榜效果。本次只整理既有证据和公式。
