# 03　四篇论文怎样读分、比较和写入

下文按本地论文正文与附录统一记号。相同字母在不同论文中独立定义，特别注意三个不同的最大值。CounterCredit 取本刀两个对照中较强者，MedPACT 取即时与前瞻中较强者，导师提出的峰值取此前所有状态中的最高值。

## 1　Beyond Pixels — 哪个读数，哪一轮，哪一段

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

每题八条，裁图版在所有有效裁图轮上标准化，Terminal 版在八条交卷前增益上标准化。按轮赋给该轮策略 token，再进入优势计算。标量绝对值总量匹配版本在 4,096 条独立校准轨迹上用 $`c_v=\mathcal M_{\rm terminal}(S;1)/\mathcal M_v(S;1)`$。普通 Opt-Turn 取 1，匹配、均分、打乱分别取 0.7443、0.9202、0.7443。论文对齐优于均分和打乱的结果支持轮次有信息，不能确定我们的提前回拨或去中心化会提高成绩。标量绝对值总量也不等于梯度总量。

**迁移**　我们复用了整轮差分与同题逐刀标准化，选择题改用 $`P_t`$，把标准化结果直接加到优势上。冻结 judge、$`\log P_t`$、0.3 和 ±3 均未原样沿用。

## 2　CounterCredit — 当场回答与随机回图两道对照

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

## 3　MedPACT — 在当前调用上写即时证据与后续选刀价值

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

## 4　MedInSight — 短尺度定份额，长尺度定正负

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

## 经典 GRPO 与这里的差别

[DeepSeekMath §4.1.3，第 14 页](https://arxiv.org/pdf/2402.03300#page=14) 的过程监督给每个推理步骤一个分数，将同题过程奖励标准化，再把当前位置以后的所有步骤分数相加。

```math
\tilde r_{ij}=\frac{r_{ij}-\operatorname{mean}(R)}{\operatorname{std}(R)},\qquad
A_{ik}^{\rm process}=\sum_{j:\operatorname{end}(j)\ge k}\tilde r_{ij}.
```

它允许后一步的得分传给所有更早 token。当前 K0 只给本刀指定字段，候选回拨最多提前一刀。这三种方式对时间依赖的假设不同。上述四篇视觉论文均未直接验证本文方案 2 的逐题 RMS 公式。
