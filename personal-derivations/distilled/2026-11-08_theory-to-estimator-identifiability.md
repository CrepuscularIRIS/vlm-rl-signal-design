# PD-007：让理论重构落到估计器性质与可识别条件

收录日期：2026-11-08。状态：理论筛选原则、条件性恒等式与文献线索；尚无新方法、新颖性或实验有效性结论。

来源：[原文](../raw/2026-11-08_theory-to-estimator-identifiability.txt)及[来源说明与行号](../raw/2026-11-08_theory-to-estimator-identifiability.source.md)。“原文”指用户提供摘录；“整理补充”指本次 Codex 的解释、限定与复核。原文“多数路线已有实现”是回顾判断，本次只核对指定来源，不将其扩大为全面查新结论。

## 1. 核心意图及前序关系

原文第 1–13、239–291 行的筛选标准可提炼为：重构不仅要换一种理论语言，还应明确新的表示使哪些假设、反例、估计器性质或设计选择变得可检查。

| 前序材料 | 本次增加的检查 |
|---|---|
| [PD-001](2026-11-08_group-game-state-transitions.md) | 简化势博弈成立以后，实际梯度是否获得了额外性质？ |
| [PD-002](2026-11-08_temporal-credit-evidence-graphs.md) | 时间步骤与证据图怎样对应明确的价值估计目标？ |
| [PD-003](2026-11-08_cost-aware-exploration-voi.md) | 观察互补性要求考虑什么后续策略和比较集合？ |
| [PD-004](2026-11-08_reliable-belief-updates-evidence-dependence.md) | 压缩历史、重复证据和错误信念怎样影响条件价值？ |
| [PD-005](2026-11-08_decision-relevant-surrogates-value-equivalence.md) | 状态比较需要何种等价范围，价值近似误差进入哪里？ |
| [PD-006](2026-11-08_evidence-to-decision-capability-audit.md) | 新信号是否代数抵消，outcome 比较能否识别局部作用？ |

可保留的候选主问题是：**在何种采样、历史条件、价值近似与优化入口下，局部信号能估计指定策略的工具动作 Advantage？**该问题尚未被确认为新贡献，也未选择 A/B/C 中任何路线。

## 2. Group → Game 与统计估计分别回答什么

原文第 31–63 行重述 PD-001：奖励各只依赖自身轨迹、不作标准差归一化、允许独立单方偏离时，$`u_i=R_i-\bar R`$ 对应 $`\Psi=(1-1/G)\sum_jR_j`$ 的 exact potential。其单方改进等价于提高自身奖励，尚不产生真实共享策略 GRPO 的收敛或梯度性质。

Game 视角关注效用与优化结构；U-statistics / control variates 视角关注同题随机样本构成的估计量。哪个更有用取决于待回答问题，不能仅凭理论名称排序。

### 一个明确范围的估计器复核

**整理补充：**固定同一道题，$`G\gt 1`$ 条完整轨迹由固定当前策略条件独立同分布采样。记整条策略动作序列的 score 为 $`S_i=\nabla_\theta\log p_\theta(\tau_i)`$，环境机制与奖励不额外依赖 $`\theta`$。假设可交换求导与期望，相关矩存在，$`\mathbb E[S_i]=0`$；不加入标准差、clipping、长度权重或 KL。

定义包含自身的组均值估计器与对称核：

```math
\widehat g_{\mathrm{center}}=\frac1G\sum_i S_i(R_i-\bar R),\qquad
k_{ij}=\frac12(S_i-S_j)(R_i-R_j),\qquad
U_G=\binom{G}{2}^{-1}\sum_{i\lt j}k_{ij}.
```

展开可得

```math
\widehat g_{\mathrm{center}}=\frac{G-1}{G}U_G,\qquad
\mathbb E[U_G]=\nabla_\theta\mathbb E[R].
```

故该 centered 版本的期望是 $`(1-1/G)\nabla J`$；使用 leave-one-out 均值的 $`G^{-1}\sum_i S_i(R_i-\bar R_{-i})`$ 则等于 $`U_G`$。这里“等价”包含明确的比例因子，不是实际 AdamW 更新必然可用一个学习率变换精确替代。

[Zhou 等人的论文 v3](https://arxiv.org/html/2603.01162v3)主分析正使用 leave-one-out 简化，并单独讨论其与含自身均值的缩放关系；附录对归一化版本给出带条件的渐近 U-statistic 结果。不能把简化二阶核的精确恒等式直接推广到完整生产 GRPO。

**范围提醒：**共享前缀分支、相关采样、拒绝采样/过滤、不同旧策略、随机归一化和 token 长度权重都会改变上述前提或目标。降低方差、无偏、有限样本 MSE 更小、实际优化更好也分别需要论证。

## 3. 时间价值增量：先固定策略与信息集合

对应原文第 107–177 行。固定策略 $`\pi`$、固定环境与终局可积奖励 $`R`$，暂不引入中间奖励、折扣或额外成本。令完整历史生成递增信息集 $`\mathcal F_t`$，且动作和后续观察进入 $`\mathcal F_{t+1}`$。定义

```math
M_t=V^\pi(h_t)=\mathbb E_\pi[R\mid\mathcal F_t],\qquad
\Delta_t=M_{t+1}-M_t.
```

这是条件期望构成的 Doob martingale，故

```math
\mathbb E[\Delta_t\mid\mathcal F_t]=0.
```

再令 $`\mathcal G_t=\sigma(\mathcal F_t,a_t)`$，有 $`\mathcal F_t\subseteq\mathcal G_t\subseteq\mathcal F_{t+1}`$。以

```math
Q^\pi(h_t,a_t)=\mathbb E[R\mid\mathcal G_t]
```

定义目标，则塔式法则给出原文恒等式

```math
\mathbb E[\Delta_t\mid\mathcal G_t]
=Q^\pi(h_t,a_t)-V^\pi(h_t)=A^\pi(h_t,a_t).
```

**整理补充：**这两个条件期望没有冲突：动作前平均了策略随机性；给定具体动作后可以得到非零 Advantage。可进一步写成

```math
\Delta_t=A^\pi(h_t,a_t)+\xi_{t+1},\qquad
\mathbb E[\xi_{t+1}\mid\mathcal G_t]=0.
```

一次增量包含动作相对价值与观察/环境随机创新，不能直接当作该次动作的唯一因果信用。最直接用到的是 Doob 条件期望鞅，不需要声称已建立一个新的通用 Doob 分解算法。

在固定有限时域、终止信息集确实揭示最终奖励时，$`M_T=R`$，因而

```math
\sum_{t=0}^{T-1}\Delta_t=R-V^\pi(h_0).
```

若终止历史只含答案、未揭示随机判分结果或相关隐藏真值，则右端应先写成 $`\mathbb E[R\mid\mathcal F_T]-M_0`$，不能省去末端残差。随机终止也需相应可积/停止条件；本次不主张任意 stopping time 的结论。

## 4. 把真实价值换成模型分数，误差进入哪里

**整理补充：**原恒等式依赖真实的固定策略条件价值。设近似函数 $`\widetilde V(h)=V^\pi(h)+e(h)`$，则

```math
\mathbb E[\widetilde V(h_{t+1})-\widetilde V(h_t)\mid h_t,a_t]
=A^\pi(h_t,a_t)
+\mathbb E[e(h_{t+1})\mid h_t,a_t]-e(h_t).
```

如果全域 $`|e|\le\epsilon`$，局部条件期望偏差至多 $`2\epsilon`$；该上界只来自三角不等式，没有证明当前 VLM 满足误差条件。邻步误差结构也可能抵消或放大。

teacher 的 gold-answer 概率/对数概率是一个特定预测分数，不自动等于当前策略实际继续执行并成功的概率。分数可用于 shaping 或学习，但需要重新说明目标与条件；其上升不自动证明获得了真实视觉信息。

若只用会遗忘信息的压缩表示 $`Z_t=f(h_t)`$，$`\sigma(Z_t)`$ 未必随时间递增，不能直接沿用完整历史过滤的塔式关系。这把 PD-004 的可靠更新与 PD-005 的状态充分性重新带入估计器分析。训练中策略变动、off-policy 数据、折扣、中间成本和 token/tool 时钟差异也需分别处理。

[Jia & Zhou，JMLR 2022](https://www.jmlr.org/papers/v23/21-0947.html)研究连续时间与连续空间中的 martingale policy evaluation / TD；它是相关理论背景，不能直接作为本段离散 VLM 的全部保证。RUDDER 的回报重分配和 PBRS 的目标保持也分别有其条件，不能由差分形式相似就当作同一估计器。

## 5. Shapley 的互补信用与联盟定义

原文第 178–214 行用观察联盟 $`S`$ 的任务价值 $`v(S)`$ 定义

```math
\phi_i=\sum_{S\subseteq N\setminus\{i\}}
\frac{|S|!(n-|S|-1)!}{n!}
\big[v(S\cup\{i\})-v(S)\big].
```

这是一种在给定 coalition value 下分配交互收益的方式；它与条件于当前历史、当前动作的 $`A^\pi`$ 是不同目标，不能互称替代。

**整理补充：**先说明联盟表示保留像素、允许动作还是提供记忆；明确缺失观察的替代、后续策略、预算、外部随机性与基线价值。后一步 crop 若依赖被移除的旧观察，直接删除图像却保留原来的后续动作，可能泄漏信息或形成不可能的轨迹。

对任意定义好的完整联盟函数，Shapley 的总分配可对应 $`v(N)-v(\varnothing)`$；这不自动证明联盟干预具有因果含义，也不自动保持重分配后的折扣目标。参考 [Counterfactual Shapley Credit Assignment，RLC/RLJ 2026 页面](https://rlj.cs.umass.edu/2026/papers/Paper45.html)：其因果构造、奖励重分配与策略保证属于具体设定，本次未完整审核。

互补观察意味着贡献依赖已获证据集合，呼应 PD-003 的多步 VOI 反例。但标准时间价值在正确历史与后续策略下也可以表达互补性；不能因此断言 Shapley 普遍优于 TD / GAE。

## 6. 状态对齐、优势目标与因果贡献分开定义

原文第 215–238 行指出：两条 trajectory 一对一的结果差不只包含某个 crop 的作用。**整理补充：**进行局部比较时至少列明：

- 目标前缀：完整历史、当前可见输入、环境状态、剩余预算；哪些条件相同，哪些只是近似匹配？
- 比较动作及采样概率：从同一条件状态选取哪些替代动作，是否有必要的支持覆盖？
- 后续机制：同一后续策略是否重新响应，环境与工具如何返回，是否控制随机性？
- 目标量：$`Q^\pi`$、$`A^\pi`$、两个动作的 $`Q`$ 差、实际结果差，还是某种 coalition contribution？
- 估计方式：匹配误差、有限样本噪声、off-policy 校正与总成本如何处理？

同前缀分支可减少一类差异，不自动消除后续采样方差、裁判误差或全部因果问题。不同历史也并非永远不能比较：若建立了相关策略范围内的充分状态/等价关系，可以讨论合并；语义相近文字、同一 crop 坐标或相同 Observation ID 本身不完成该证明。

原文关于“现有协议已记录这些字段”的说法本次未检查；只保留为可能可用的审计输入，不能认定当前日志已足以识别局部作用。

## 7. 已有工作：来源定位与未解决的核对项

核对日期：2026-11-08。下表主要定位原文简称并核对摘要/有限定义，不能代替逐篇算法、证明、代码和实验验收，也不能据此判断整个方向被覆盖。

| 原文线索 | 一手来源 | 本次保留的关系与边界 |
|---|---|---|
| GRPO U-statistics | [Zhou 等，v3](https://arxiv.org/html/2603.01162v3) | 简化模型精确结论与归一化版本渐近结论分开；未验证完整生产优化器。 |
| Hidden Objective Biases | [ACL 2026 论文](https://aclanthology.org/2026.acl-short.11.pdf) | 摘要讨论组权重、AdamW 与 clipping；不据此认定本项目实际更新已偏离目标。 |
| TIPS | [ICLR 2026 正式页面](https://proceedings.iclr.cc/paper_files/paper/2026/hash/fd881d3b625437354d4421818f81058f-Abstract-Conference.html) | teacher 正确答案 likelihood 的 turn shaping；未审核其边界处理或视觉迁移。 |
| TRACE | [arXiv:2607.13988](https://arxiv.org/abs/2607.13988) | 冻结模型 gold-answer log-probability / log-ratio 状态值与 TD；已区分同名其他论文。 |
| SALT | [EACL Findings 2026](https://aclanthology.org/2026.findings-eacl.247/) | 同题轨迹图上的步骤优势；未审核状态匹配在视觉条件下是否充分。 |
| GraphGPO | [arXiv:2605.26684](https://arxiv.org/abs/2605.26684) | 轨迹合图与到目标距离的局部信号；不是默认等同于真实 advantage。 |
| GRAFT | [arXiv:2609.28963](https://arxiv.org/abs/2609.28963) | 图上 Bellman 值恢复与 Graph GAE；摘要的 faithful 声明未在本次逐项验证。 |
| GiGPO | [arXiv:2505.10978](https://arxiv.org/abs/2505.10978) | episode 与 anchor-state step grouping；不是由同题采样自动获得状态可比性。 |
| CounterCredit | [When Should a VLM Look?，arXiv:2609.22910](https://arxiv.org/abs/2609.22910) | 论文摘要区分调用需要性与实际像素使用，使用 policy gold-answer score；不等于已获得 oracle 真实成功价值。 |
| CFPO | [ICML 2026 页面](https://proceedings.mlr.press/v306/yu26at.html) | 视觉线索抑制下的跨模态策略差异；不将该干预直接写成所有 crop 动作的总因果效应。 |
| GLANCE | [arXiv:2605.03782](https://arxiv.org/abs/2605.03782) | 语言预测与视觉表示差异的好奇心；不自动等于任务 VOI。 |
| OPO / PerceptRL | [OPO](https://arxiv.org/abs/2611.04943)、[PerceptRL](https://arxiv.org/abs/2610.37471) | 延续 PD-003–004 的有限核对；未复现视觉分支或 coordinate drift 结果。 |
| Martingale PE | [Jia & Zhou，JMLR 2022](https://www.jmlr.org/papers/v23/21-0947.html) | 连续时空 policy evaluation 背景，区别于离散时间恒等式。 |
| Counterfactual Shapley | [RLC/RLJ 2026 页面](https://rlj.cs.umass.edu/2026/papers/Paper45.html) | 页面标注 pre-proceedings；核对方法定位，未全面审核估计器与因果假设。 |

相关工作确实已覆盖多个宽泛构思，但“名称/模块相似”与“同一问题及贡献已被解决”仍需逐项比较。本次不把原文“已有直接碰撞”升级为完整查新判决。

## 8. A/B/C 路线与最小反例

原文给出三条候选优先级；以下为整理者对应的检验建议，均未运行。

| 候选路线 | 先冻结的目标 | 最小区分案例或反例 |
|---|---|---|
| A：Group / U-statistics / Control Variates | 指定采样条件下估计哪个梯度，保留哪种无偏或误差性质？ | 区分含自身均值与 leave-one-out 的比例，再单独加入相关分支、归一化、过滤或长度权重，检查原证明哪一步不再成立。 |
| B：Martingale / Return Decomposition | 估计固定策略的价值增量，还是可用于新策略的局部信用？ | 分别在真实历史价值、带已知误差的预测器、信息遗忘表示下分析条件期望；条件不满足时不能继承同一恒等式。 |
| C：State Alignment / Attribution | 哪些历史与动作可作有意义的局部对照？ | 两个表面状态相同但保留不同关键事实的 toy 历史；若动作相对价值相反，合并后统一局部优势就不代表各自目标。 |

合适的下一份理论草案应写出：现象 → 目标量 → 假设 → 恒等式/误差项 → 最小反例 → 与最接近工作区别 → 将进入哪一处实际训练计算。只到候选讨论，不据此自动启动实现、文献全面审核或新实验。

## 9. 本次状态

已保存原文并关联前六份材料；完成有限文献定位、未归一化组均值估计器和条件价值增量的代数复核，补充终止信息、过滤结构与匹配条件。没有提出已验证的新算法，没有训练、实验、协议变更或 ResearchStudio / IdeaSpark 流程执行。
