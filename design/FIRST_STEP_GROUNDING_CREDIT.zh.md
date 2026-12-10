# 历史条件化取证信用：B0 + L3 搜索 + L4 细看 + L5 读出的联合构造

2026-12-10 · 以 `FIRST_STEP_GROUNDING_CREDIT.zh.md` §13 最新修订为准

**主线：先把效率与取证分开，再把取证过程中的“找、看清、读出”分别赋予真实结局信用。** B0 在全对组学习及时停止；混合组保留标准 GRPO，并在实际已采样的 grounding 请求和 caption 读出 token 上重新分配原有优势。三项取证机制可以合在一次训练中，不必为每个代理先安排完整训练。

全程保持严格二值终答奖励、自然 8×1、冻结视觉编码器、B5 训练预算、无新增框/过程标注、无外部 Judge、无反事实分叉。Gold 与实际执行框只用于确定信用的位置和相对份额，不作为奖励。

本文件为联合训练设计；单独 G0 已有启动回执、G2-Cov 和读出拆句已有预检，不将它们记为联合构造的训练结果。

## 1. 为什么当前集中解决 L3–L5

前序诊断将主动视觉搜索分为 L0–L7。C1@51 的自然停止配对排序有所改善，但 B11 未超过 B51：Macro 58.02% vs 58.19%，平均裁图 4.075 vs 3.100。因此本轮效率项保留 B0，不叠加 C1，重点转向取证与读出。

| 环节 | 问题 | 现有证据 | 本轮处理 |
| --- | --- | --- | --- |
| L0 / L7 | 该不该看、何时停 | B51 对同 mask A51 平均裁图 5.56→3.10，Macro +1.38pp | B0（原全对组成本） |
| L1 / L2 | 协议请求、实际回执 | 三种模型共 105,667 次成功裁图，请求与实际回执按规则一致 | 保持原协议；不做 B-proto |
| **L3 搜索** | 找不到目标、缺失证据区域 | VP-Hard 小面板错轨约 74–78% 未碰到官方目标；TreeBench 约 63% 未完整覆盖 | Grounding：新增覆盖与 Gold 共同定位 |
| **L4 放大、细看** | 找到区域但没看清，或证据绑定不足 | HR8K 真实裁图比随机 +16.67pp；20 个旧视图内放大事件中 7 个实际作答改善，物理分辨率代理常饱和 | Grounding：Gold 取证增量 |
| **L5 读出** | 证据可见仍读错或绑定错 | TreeBench 错轨 63/172 完整覆盖官方区域，约 37%；caption 可能混有后续计划 | Caption：独立读出增量 |
| L6 | 已读出但终答错误 | 原 GT 文本命中审计只确认一例读对后改错 | 保留原终答训练，仅诊断 |

官方框只用于离线评测。覆盖目标仍答错并不自动证明 caption 读错，具体失败也可能发生在推理或作答阶段。

证据来源：`STAGE_TABLE.zh.md`、`RELIABLE_MEASUREMENT_CHECKLIST.zh.md`、`measurement_replay/REPORT.zh.md`；[C1-51 正式结果](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/main/results/C1_E1_51_FORMAL_B11_AND_ALIGNMENT_20261210.zh.md)。

## 2. 底座：标准 GRPO + B0

对题目 $x$ 的自然八轨，$Y_i\in\{0,1\}$ 是严格终答奖励，$c_i$ 为环境实际交付裁图数。定义原八轨成功数 $m_x=\sum_{i=1}^8Y_i$，$V_x$ 为原 mask 保留的有效轨迹集合。

标准 GRPO 对有效集合采用含自身均值与样本标准差：

```math
A_i^Y=\frac{Y_i-\mu_x}{s_x+\epsilon},
\qquad
\mu_x=\frac{\sum_{j\in V_x}Y_j}{|V_x|}.
```

B0 只在原始 8/8 全对且有效成员不少于两条时启用：

```math
A_i^{\mathrm{B0}}=\alpha\,\mathbf{1}[m_x=8]
(\bar{c}_{V_x}-c_i),
\qquad
\bar{c}_{V_x}=\frac{\sum_{j\in V_x}c_j}{|V_x|},
\qquad\alpha=0.0353553.
```

有效组不足两条时沿用原处理，成本项置零。混合组的 B0 为零，全对及全错组的标准终答优势为零。自然基线为

```math
A_i^{\mathrm{base}}=A_i^Y+A_i^{\mathrm{B0}}.
```

原 B0 已有正式结果（[B51](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/main/results/SUCCESS_COST_B51_FORMAL_B11_20261206.zh.md)）；与 A51 同 mask、8,296 题，Macro 56.81→58.19%、Micro 53.45→54.32%、平均实际裁图 5.56→3.10。

## 3. 联合优势：一个式子，不重复计量

记 $k$ 为实际交付的视图索引，$u$ 为本轨迹的策略 token 位置，$M_{i,u}$ 为原 response mask。

- $\mathcal{G}_{i,k}$：请求该视图的自然 grounding 内容 token，包含实际图源、框参数；不含工具回执或预填。
- $\mathcal{R}_{i,k}$：收到该视图后的 caption 中可定位的读出句 token；不含下一步意图或计划句。
- $L_i$：原自然轨迹有效策略 token 数。
- $d^{\mathrm{view}}_{i,k}$、$d^{\mathrm{read}}_{i,k}$：分别在 grounding 和读出支持集内按实际 token 权重中心化的定位信号。

最终 actor 使用

```math
A_{i,u}=M_{i,u}
\left(A_i^Y+A_i^{\mathrm{B0}}
+\eta |A_i^Y|\sum_k
\left(
d^{\mathrm{view}}_{i,k}\mathbf{1}[u\in\mathcal{G}_{i,k}]
+d^{\mathrm{read}}_{i,k}\mathbf{1}[u\in\mathcal{R}_{i,k}]
\right)\right),
\qquad\eta=0.4.
```

**L3 与 L4 共同作用于 grounding，但合并为唯一视图信号；L5 作用于 caption 读出句。** 不对 L3/L4 的同一 grounding token 独立叠加两次。B0 是全对组上的成本优势，取证修正乘 $|A_i^Y|$，只在混合组有终答差时产生信号。因此 B0 与新取证修正的有效组别互斥。

| 原始组别 / token | 行为词 | Grounding | Caption 读出句 | 计划句与终答 |
| --- | --- | --- | --- | --- |
| 全对组 | B0 | B0 | B0 | B0 |
| 混合组 | GRPO | GRPO + L3/L4 纯重分配 | GRPO + L5 纯重分配 | GRPO |
| 全错组 | 0 | 0 | 0 | 0 |

表中均指原 mask 保留的策略 token；工具回执及视觉输入不参与策略 loss。

## 4. 两组独立定位信号

### 4.1 Gold 读数与时序边界

Gold 是已有标准终答的 teacher-forcing 分数。设 $a^{\ast}$ 为完整包装答案（包括 answer 标签）的规范 token 序列，$p(h)$ 为固定中性 commit 提示：

```math
B(h)=\sum_{\ell=1}^{L}
\log p_{\theta_{\mathrm{old}}}
(a_{\ell}^{\ast}\mid h,p(h),a_{1:\ell-1}^{\ast}).
```

用同一旧策略、真实前缀与实际图像栈计算，读整个序列的 logprob 总和，不取 token 均值、不对 Gold 前向反传。[前向计算协议](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/main/design/BEHAVIOR_AND_BELIEF_LOGPROB_FORWARD_20261208.zh.md)。

一张视图的三个计分位置应与真实 token 边界对齐：

| 位置 | 历史内容 |
| --- | --- |
| 取景前 | $h^{\mathrm{pre}}_{i,k}$：该次请求前，视图尚未交付 |
| 收图后 | $h^{\mathrm{view}}_{i,k}$：工具已交付视图，尚未生成新读出 |
| 读出后 | $h^{\mathrm{read}}_{i,k}$：已写完对该视图的读出段，尚未混入下一次请求 |

在两个连续区间上定义：

```math
g_{i,k}=B(h^{\mathrm{view}}_{i,k})-B(h^{\mathrm{pre}}_{i,k}).
```

```math
\rho_{i,k}=B(h^{\mathrm{read}}_{i,k})-B(h^{\mathrm{view}}_{i,k}).
```

$g$ 对应请求—交付段，$\rho$ 对应收到视图后的文字读出段；前者保留历史中此前所有视图的证据，后者尽量隔离新增读出文字。在这三个连续计分位置上，两项之和恰为末端减起点的 Gold 差：

```math
g_{i,k}+\rho_{i,k}
=B(h^{\mathrm{read}}_{i,k})-B(h^{\mathrm{pre}}_{i,k}).
```

实际文本还可能有行为头、推理、计划句以及终答。若相邻区间端点不一致，需记录其余文本段的残余变化，不能把重复或遗漏的 Gold 差当成精确望远镜分解。特别是读出评分要在下一张视图进入之前完成；这正是 L5 需要增设计分位置的原因。

### 4.2 L3：用物理新区域约束搜索定位

令 $W_{i,k}$ 为工具实际返回的第 $k$ 个裁图在原图绝对坐标中的窗口，$\mathcal{U}_{i,k-1}=\bigcup_{j=1}^{k-1}W_{i,j}$ 为此前已交付裁图窗口并集（不计原始全图概览，否则全部新增覆盖为零）。

```math
\nu_{i,k}=
\frac{|W_{i,k}\setminus\mathcal{U}_{i,k-1}|}{|W_{i,k}|}.
```

使用实际返回框的精确面积交并计算；不读取 GT 框、不需要模型前向。$\nu$ 只描述新区域，不直接测量正确性。

CPU 核验中，新增区域对同条错误轨迹内部“哪一刀增加了官方目标覆盖”的排序一致率为 0.876 / 0.903；但其在家族内区分成功失败的 AUC 只有 0.482 / 0.563。因此它适合在已有信用内部定位搜索动作，不宜直接作为外部奖励或跨轨价值。

### 4.3 L4：Grounding 共同分配，覆盖约束 Gold

定义实际 grounding 的 seq-mean 权重：

```math
q^{\mathrm{view}}_{i,k}=\frac{|\mathcal{G}_{i,k}|}{L_i}.
```

对任一有效支持集 $\mathcal{K}$，定义候选量 $e_k$ 的行内中秩（平局平均），归一至 $(-1,1)$：

```math
r_k(e)=\frac{
\sum_{j\in\mathcal{K}}\mathbf{1}[e_j\lt e_k]
-\sum_{j\in\mathcal{K}}\mathbf{1}[e_j\gt e_k]
}{|\mathcal{K}|}.
```

按实际写入 token 权重中心化：

```math
\mathrm{Center}_{q}(r)_k
=r_k-\frac{\sum_{j\in\mathcal{K}}q_j r_j}{\sum_{j\in\mathcal{K}}q_j}.
```

先对全部有可定位 grounding 的视图段 $g_{i,k}$ 排秩并中心化，得 $d^{\mathrm{gold}}_{i,k}$；只对有新增区域的刀（$\nu_{i,k}\gt 0$）按 $\nu$ 排秩、在该子集中心化，得 $d^{\mathrm{cov}}_{i,k}$。

§13 使用 Gold 为主、几何只否决的规则：

| 视图类别 | 预中心化信号 $\widetilde{d}_{i,k}$ |
| --- | --- |
| 有新增区域，Gold 和 Cov 的 centered rank 方向一致 | 保留 Gold centered rank |
| 有新增区域，Gold 和 Cov 方向不一致 | 置零 |
| 无新增区域（内裁放大或重看） | 保留 Gold centered rank，不被几何零值否决 |

若有效比较不足或无区分度，不制造排序；平局及零方向的判定应在开训前冻结。对预信号再次按全部 grounding 权重中心化：

```math
d^{\mathrm{view}}_{i,k}=
\mathrm{Center}_{q^{\mathrm{view}}}(\widetilde{d}_{i,k}).
```

这样有

```math
\sum_k q^{\mathrm{view}}_{i,k}d^{\mathrm{view}}_{i,k}=0.
```

注意否决发生在**重新中心化之前**。否决点的预信号为零，最终中心化残差未必仍为零；它承担保持本行守恒所需的共同平移。不能同时宣称所有被否决点的最终修正严格为零。若所有预信号均为零，整行 grounding 退回原 GRPO。

Gold 保留旧视图内放大和多视图组合的学习机会；几何信号只在新增区域的排序上提供约束。已有内缩事件中 7/20 的直接作答改善，说明把零新增区域等同于无用观察会压制 L4。Gold 增量仍只是定位代理：56 个 donor 家族的增益识别 AUC 为 0.636，VP 0.909，ZwZ2 0.421，MME 0.429，实际训练须核对来源方向。

### 4.4 L5：读出句之间独立分配

在视图返回后、下一次 grounding 之前，对实际描述收到视图的句子构建 $\mathcal{R}_{i,k}$：

- 引用本次收到的 `observation_k`，内容为已经观察到的事实与解释；
- 明确表示下一刀的位置、放大或回退意图的计划句不纳入。
- 缺少可唯一定位的自然读出句，则不给该段加修正。

采用同样的中秩和加权中心化，但仅在读出句支持集上计算：

```math
q^{\mathrm{read}}_{i,k}=\frac{|\mathcal{R}_{i,k}|}{L_i},
\qquad
d^{\mathrm{read}}_{i,k}=
\mathrm{Center}_{q^{\mathrm{read}}}(r(\rho))_k.
```

```math
\sum_k q^{\mathrm{read}}_{i,k}d^{\mathrm{read}}_{i,k}=0.
```

$\rho$ 越高的段获得更高的相对信用；失败轨迹中则受罚较轻。它估计读出文字对答案支持度的作用，不能从该增量单独确认文字事实正确。

当前 CPU 句子供给审计（256 条自然轨迹、818 个 post-view 轮）有 600 个含候选读出句的轮、144 条轨迹至少有两个候选段，另检出 23 个引用当前视图但含计划意图的句子。引用与事实描述并不等价，原 token 边界和拆句质量仍是联合训练前的检查项。

## 5. 纯重分配为何采用绝对值形式

统一修正算子：

```math
\mathcal{R}(A,d)=A+\eta|A|d.
```

**不是**把整轨负优势乘以随排序增大的因子，也不在 G0 基础上再加一份 GRPO。这样成功行中高定位信号的 token 更受奖励，失败行中高定位信号的 token 受罚更轻。

例如两刀权重相同，失败轨迹 $A=-1$，定位信号 $d_1=-0.5$、$d_2=0.5$，$\eta=0.4$：

| 规则 | 第一刀（较低信号） | 第二刀（较高信号） |
| --- | ---: | ---: |
| 原 GRPO | −1 | −1 |
| 乘法 A(1+eta*d) | −0.8 | −1.2 |
| **本构造 A+eta*abs(A)*d** | **−1.2** | **−0.8** |
| 旧 G0 基础上叠加 G2 | −2.2 | −1.8 |

后一刀受罚较轻，而不是额外加倍惩罚所有 grounding。两刀平均仍是 −1。较高信号不一定真正有用，故方向必须由实际评测检验。

### 5.1 保号

对于非零 $A_i^Y$，其符号记为 $s_i$：

```math
A_i^Y+\eta|A_i^Y|d
=|A_i^Y|(s_i+\eta d).
```

归一中秩在 $(-1,1)$，中心化（含否决后的一次重新中心化）仍使同一支持集内的残差绝对值小于 2。$\eta=0.4$ 时，$|\eta d|\lt 0.8$，不会改变终答优势的符号。全对组的 B0 不受修正。

### 5.2 两组独立守恒

将联合式中的各 token 优势在本行有效策略 token 上取平均：

```math
\frac{1}{L_i}\sum_u A_{i,u}
=A_i^Y+A_i^{\mathrm{B0}}
+\eta|A_i^Y|
\left(\sum_k q^{\mathrm{view}}_{i,k}d^{\mathrm{view}}_{i,k}
+\sum_k q^{\mathrm{read}}_{i,k}d^{\mathrm{read}}_{i,k}\right)
=A_i^Y+A_i^{\mathrm{B0}}.
```

因此不增加本行 seq-mean 的标量优势总量。各支持集只有一个可分配段、全部平局或无有效候选时该项置零。两类 mask 不重叠，因而同一个 token 不接收两个修正。关闭所有修正，严格退化为 GRPO+B0。

实际 PPO 仍使用原采样 action logprob、原 seq-mean 有效 token 与自然行分母、原 clip 等设置；守恒的是标量优势归约，不等于每个参数的梯度不变。训练只改进已采样请求和读出之间的信用分配；采不到正确位置或读法时仍依赖自然 G8 的探索支撑。

## 6. 已有单信号诊断与本次联合方案的边界

此前 G0 是在 grounding 再加一份原 GRPO；G1/H-act 按同组曾使用的行为词比较。冻结 B16 的 74 个混合组中，re_examine 对照覆盖 426 条轨迹，其中 302 条（71%）的行修正与原 GRPO 相同。这说明增量可能主要来自写入位置与剂量。最新 §11 将 G2 改为对原 GRPO 的纯重分配；§13 进一步一次合并 L3/L4/L5。旧 G0/G1 及各单信号分步方案仅作为诊断、已运行对照或预案保存。

当前本地可核验的工程记录：

| 项 | 状态 |
| --- | --- |
| G0 单独臂 | 有四卡独立启动回执 `g0_grounding_q4b_20261210_v1`；非本联合方案 |
| G2-Cov 真实账本 CPU 回放 | 1,376 条有 grounding 的混合轨迹中 763 条改变定位，411 正、352 负；最大归一守恒残差 9.58e-8，非 grounding token 不变 |
| 读出句供给 | 已有上节 CPU 拆句和计划词筛查结果；尚需真实 sampled IDs 对齐及 Gold 读出增益复核 |
| B0+L3/L4/L5 联合臂 | 本文登记设计；尚无联合训练及效果回执 |

G2-Cov 的真实实现 `cov.py` 采用区域新增面积、正新增区域内排名与 token 长度中心化；上述张量回放只能验证该子模块，不代表联合 Gold、否决重中心化和读出句 mask 均已训练验证。

## 7. 最新实验：一次联合训练，8 / 16 / 51 三个停靠点

从原 4K SFT 独立起训，使用 B51 的 seed、题序、学习率日程、自然 G8、冻结视觉和原 mask（overturn=0、MASK_TRUNCATED=1）。保留原 B0。C1、B-proto 和其他额外信用项不加入。不扫参数，不跑多 seed。联合构造只安排一条训练臂，预定总 step51：

| 阶段 | 验收 |
| --- | --- |
| 开训前 | 真实 grounding 与读出/计划 token 边界核验；Gold 两段前向顺序、覆盖及跨来源方向（开训前按 §13.6 核对 ZwZ2、MME 不反向）；分别核对两支持集的逐行保号和守恒 |
| Step1–2 | 首步零学习率验实际公式与耗时；记录第二步真实有限更新、冻结参数、批次与自然分母 |
| Step8 | 冻结 K8 平均新增裁图大于 B16+0.30 则停止 |
| Step16 | K8 不低于 B16、已解立即正确至少 28/36、平均新增裁图不高于 B16+0.10；未过则停在 16 |
| Step51 | 正式 B11 8,296 题对 B51 逐题比较准确率、平均裁图、各榜和机制指标 |

Gold 需在原有决策前/收图位置及新增读出末位置评分。S2-free 原训练的 Gold 前向占每步约 18–19%，联合评估预计评分次数更多，实际额外 GPU 秒与墙钟由首两步确定，不能用理论次数直接断言耗时翻倍。`prompt_logprobs` 跳过 prefix cache 的既有诊断支持评估 actor 侧批量前向。

每步分别记录：

- 有新增通过否决、被否决、无新增三类裁图的数量、实际最终 d 分布及有效 token 数；
- caption 读出句、计划句的拆分和 d 分布；
- 两支持集各自的守恒误差、优势符号、剂量、原自然 loss 分母；
- 各来源 Gold 视图/读出信号及与真实结局的诊断（不能用方向假设替代实测）。

评测按环节报告（官方框仅用于离线诊断）：

| 环节 | 指标 |
| --- | --- |
| L3 | 错轨没碰到官方目标的比例；真实首次命中目标的裁图信用是否相对 GRPO 减轻 |
| L4 | 放大敏感榜单准确率（HR8K、V* 等）；旧视图内放大后的答对率与信用 |
| L5 | 已覆盖目标仍答错的比例；读出增益与其信用分配是否一致 |
| Stop / 整体 | 已解立即正确、实际裁图、自然 K8 与 B11，冻结失败恢复面板 |

联合训练可以检验完整方法是否有效；分项账本说明哪些 token 和行被实际改变，但不单独识别 L3、L4、L5 各自的训练因果效果。若联合版失败或需要归因，再做“去掉一组定位信号”的单变量消融，不提前增加训练臂。

**最终构造：B0 在全对组保留已解效率优势；GRPO 在混合组提供真实成败方向；L3/L4 在 grounding 上共同定位取证信用；L5 在读出 token 上定位读出信用。** 不额外增加奖励或 rollout，保持每条自然轨迹的符号和 seq-mean 标量总量。

## 本地证据入口

相对本机 `ideaspark_run/condition-continue-credit/`：

| 内容 | 文件 |
| --- | --- |
| 现行完整构造原件 | `history_conditioned_credit_20261209/FIRST_STEP_GROUNDING_CREDIT.zh.md` §11、§13 |
| 环节诊断 | `history_conditioned_credit_20261209/STAGE_TABLE.zh.md`、`ACQUISITION_CREDIT_FINAL_REPORT.zh.md`、`measurement_replay/REPORT.zh.md` |
| G0 工程回执 | `grounding_g0_16_20261210/launch_receipt.json`、`seqmean_check.json` |
| G2-Cov 和读出 CPU 预检 | `g2_cov_16_20261210/cov.py`、`real_preflight.json`、`read_sentence_audit.json` |
| 标准框架 | [历史条件化信用 v2](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/main/design/HISTORY_CONDITIONED_CREDIT_PLAN_20261209.zh.md) |
