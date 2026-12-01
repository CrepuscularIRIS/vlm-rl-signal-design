# Condition Continue：从 11月8–14日个人推导回看两项训练的设计接口

日期：2026-11-30 EST。用户提出的复盘主张：POMDP 是合适的问题定义；Exp1 的真实风险是把停/看或路线间的信用用于了路线内执行，Exp2 已接近同前缀路线辨识但物理分叉与信用覆盖不足。本文保留该主张及其可验证的设计后果，同时分开数学恒等式、实际观察、候选解释和未执行设计。**不把模型意见、负结果或理论恒等式写成已证实的失败原因。**

全套公式、成立条件、前因后果与候选设计的统一阅读正文：[个人推导综合正文](CORE_DERIVATIONS.zh.md)。

## 1. 11月8–14日原推导中的直接对应

| 经典对象 / 原始文件 | 核心结构 | 在本任务中的作用与边界 |
|---|---|---|
| [G12 POMDP（附录A全部31项）](game-potential-credit-20261114/APPENDIX_A_31_objects.zh.md) | 完整历史/信念状态、观测及贝叶斯更新 | 局部图片不是全状态；动作改变可见证据。POMDP形式本身不保证策略表示或可辨识性 |
| [G02 PBRS、G03 COMA/差分回报、G04 LOO](game-potential-credit-20261114/REPORT.zh.md) | 势差望远镜、历史依赖基线、相对组效用 | 各自保持性质条件不同；PBRS恒等式不直接保证局部advantage替换及PPO/GRPO更新等价 |
| [FABLE52_PICK](game-potential-credit-20261114/FABLE52_PICK.zh.md) | G03 WLU，null=STOP，回合baseline | Exp1工程方向；曾明确为候选，未证明新颖性或实验效用 |
| [FABLE_PICK](game-potential-credit-20261114/FABLE_PICK.zh.md) | G07 精确补偿控制变量；优先只改门token | 另一条选择；有限可读动作支持、真实采样和完整补偿是成立条件 |
| [Matched-prefix Pro 01/03](matched-prefix-pro-20261109/SUMMARY.zh.md) | 同前缀门选择与两臂内部执行的策略梯度分解 | 直接指出不能把两臂差无区别广播给全部token |
| [R2-C、G08 Options、G10 条件短计划](analogy-pro-20261108/SUMMARY.zh.md) | 停止、局部精查、重新搜索可以是依赖历史的条件程序 | 一次观察后立即作答不能代表两步条件计划的未来价值 |
| [G23 闭环辨识](game-potential-credit-20261114/APPENDIX_A_31_objects.zh.md) | 同前缀比较路线，核对真实执行与结果 | 路线名称不等于真实执行；依赖相同可见历史与对照的有效支持 |
| [R2-B、G14 ATMS支持/撤回](analogy-pro-20261108/SUMMARY.zh.md) | 区分证据、支持关系、冲突与撤回 | 旧错误文字若仍在实际模型上下文，侧面账本不能自动让模型不使用它 |
| [11月15日决策拆分草案](game-potential-credit-20261114/DESIGN_decision_split_20261115.zh.md) | 把决策词与其余策略token区分，列出失效条件及准入量 | 已有更贴近实现的设计候选；历史草案，不代表现行运行公式 |

所有对象与前提还可使用 [31项原始机械登记](groundedness-20261109/claims/) · [Groundedness矩阵](groundedness-20261109/GROUNDING_MATRIX.zh.md) · [经典对象六份综述](classical-objects-20261109/SUMMARY.zh.md) · [独立Pro理论推导全文](matched-prefix-pro-20261109/01-rollout.response.md) 逐项核读。

## 2. 数学对象：门选择与分支执行的分解

固定完整历史 h，门政策决定 LOOK 的概率 pθ(h)，STOP 概率为 1−pθ(h)。Q_L、Q_S 是各臂条件执行策略的真实终答期望。V=pQ_L+(1−p)Q_S，按乘积法则：

```math
\nabla_\theta V(h)
=
\underbrace{\nabla_\theta p\,(Q_L-Q_S)}_{\text{门：选择看或停}}
+
\underbrace{p\nabla_\theta Q_L+(1-p)\nabla_\theta Q_S}_{\text{分支执行：选框、推理、回答}} .
```

这是固定 h 下的策略梯度分解，不是“共享参数下仅修改门损失对其他输出必然无影响”的隔离定理。若有自然 LOOK/STOP 后缀，分支内部的原终答信用可保留；两臂差用于门评分的学习对象不同。GRPO 的组标准化、裁剪、序列归一和选择性过滤是另外的 surrogate，不能从上述恒等式推出其无偏性。

对任意有限路线集合 M（例如提交、局部精查、回宽视图重新定位），相应分解：

```math
V_\theta(h)=\sum_{m\in M}p_\theta(m|h)Q_\theta(h,m),
\quad
\nabla V=\sum_m\nabla p_m(Q_m-b(h))+\sum_m p_m\nabla Q_m.
```

b 必须是动作前且对当前动作独立的基线。路线门/源选择概率与分支内 source、bbox、文字、answer 是不同的因子；source 只有在它实际决定路线时才归入门，否则它属于执行。模型仍自然调用相同工具，无需部署额外行为头。

G07的精确动作相关控制变量形式（原文条件性推导）：

```math
\hat g(h,A,R)=s_\theta(A|h)[R-b(h)-q(h,A)]
  +\sum_{a\in\mathcal A}\pi_\theta(a|h)s_\theta(a|h)q(h,a),
\qquad s_\theta(a|h)=\nabla_\theta\log\pi_\theta(a|h).
```

在给定历史、q与b冻结且不依赖本次采样后噪声、补偿覆盖全部支持、真正on-policy且未用会改变期望的组标准化/裁剪时，动作相关项精确抵消。只在门token上实施局部GRPO加项不自动等价于G07。二元门logit在真实Q可得时为 p(1−p)(Q_L−Q_S)；任意q的方差下降并非保证。完整G07原文见 [FABLE_PICK §2–3](game-potential-credit-20261114/FABLE_PICK.zh.md)。

## 3. Exp1：哪里与门/执行区分冲突？

[实际Exp1公式](../results/shadow_commit_loo_b11_20261130/METHOD.zh.md) 使用当前动作前同历史一次greedy强制立即作答 S，剩余回报 Δ=Y−S；同题同轮有效到达者全量LOO中心化后，把新标量覆盖整自然策略回合。这含行为词、坐标及source、描述和末轮自然答案。到达历史不一定相同，S=0初始根的LOO还带来根开销尺度。完整结果：[B11九榜](../results/shadow_commit_loo_b11_20261130/FORMAL_B11.zh.md)。

| 已观测项目 | 标准GRPO | Shadow |
|---|---:|---:|
| B11 Micro / Macro |53.87% / 57.80%|53.13% / 56.64%|
| B11 真实平均裁图 |4.248|4.950|
| VP-Hard 严格正确/106 |46|39|
| VP-Hard 有实际第二裁的题 |104|104|
| 其中第二裁的声明/实际回执来源 observation_1 |50/104|30/104|
| 其中第二裁严格处于首裁内部且面积更小（原图坐标） |56/104|58/104|
| VP-Hard 总实际裁图 |672|816|

两类几何读数来自已有 [服务器账本复算](CONDITION_CONTINUE_REPLAY_EVIDENCE_20261130.json)。source引用下降20题是实际行为变化，**不能将其直接等同于物理框嵌套或取景精度下降**：按同一数据的严格嵌套数反而多2题，尚无逐图真值/目标框精度对照。当前VP25受控回放只在翻转25题上，固定标准读者换Shadow图栈净少6题，固定Shadow读者换其图栈净少5题；换回答器的净差较小，但这一选样设计不能推断九榜总体或特定信用机制因果。

[全51步LOO复算](../results/condition_continue_two_experiments_20261130/LOO_AUDIT.zh.md) 进一步区分大小与方向：同一Δ普通中心化→LOO使绝对优势量+15.00%，0符号变化；Δ中心化相对标准GRPO正负反转3,861,329个token。末轮自然commit且Y=S=1的28,010次中4,841变负、10,106归零，LOO和普通中心化一致。

**可证伪的解释**：Exp1 将继续/停止参照用于执行与答案的回合信用，可能给这些因素带来错误的局部训练权重；LOO使任何已有方向放大。这一风险与历史推导相符，但不构成“已知这是VP-Hard失分唯一原因”的证明。只把新信用限于门，可能避免直接把该局部差广播给坐标及答案，却不能保证共享权重更新不会影响它们，也不能保证B11会提升。

## 4. Exp2：它是否在做 Conditional Continue？

[实际两实验设计](../results/condition_continue_two_experiments_20261130/EXPERIMENTS.zh.md) 中 Exp2 独立从4K SFT起点，以同一首裁结束后完整历史进行一条相反行为头辅助续写。其公式为

```math
A^{(2)}_{i,t}=A_i^Y+\mathbf{1}_{t=2}I_i\frac{Y_i^{nat}-Y_i^{alt}}{2d_g}.
```

只修改合法目标轨迹的自然第二轮、保留原GRPO底数、仅强化原符号；首轮与末轮答案未被直接替换。方向确实对应**已经继续时如何选择路线**，不等于完整三路Continue/Stop策略；附加项仍投给整个第二轮（包括框），尚非门-only版本。

真实第1批actor张量重放结果（来源 [独立账本回执](CONDITION_CONTINUE_REPLAY_EVIDENCE_20261130.json)）：

- 256根组、173候选、170个首裁前缀检查、110个有效异窗；21自然独胜、15辅助独胜、74同分，合计36个非零差分配对。
- 仅3,805/869,436策略token改变（0.44%）；在自然第二轮token中为3,805/192,355（1.98%）。这个剂量是第一批观测，不能预设后续每步恒定，也不是梯度范数。

| 36个异奖配对实际第二裁source（自然/辅助） | 对数 |
|---|---:|
| observation_1 / original_image | 11 |
| original_image / observation_1 | 5 |
| original_image / original_image |20 |
| 两侧source不同 |16/36（44.4%） |
| 两侧均original_image |20/36（55.6%） |

因此行为词干预并未恒等于物理路线干预。这是**异奖36对的统计**，不外推全部110对或其余未异奖配对。两侧original_image也可能因框不同而产生真实视觉差异；不能把这20对一律称为无效。已有记录还提示共享 grid list 后续可能被延长；fork前两个grid/view哈希和位置签名仍可检，未来必须单独冻结fork证据，避免把终局grid误当起始prefix。当前停止在第8步的配置避免触及最后192题尾批的硬编码审计问题，若将来续至51需另核尾批。

当前正在运行的gate8先完成原冻结配置；不在运行中改系数、source约束、选槽、mask或额外采样。第8步实测仍待回执，未授权新增训练。

## 5. 一个更干净的设计备选（未实施）

### 5.1 先冻结决策门与真实执行的定义

同一个自然首裁后历史 h，明确可行动作菜单：commit（终答）、local（从当前观察依法逐级放大）、wide（回到可用更宽原图或上级视图重新搜索）。若只研究 Continue 的内部选择，则明确条件于继续，先做二路 local/wide，不声称同时解决停止。local/wide 是物理执行约束而不只是字符串，至少记录来源视图、canonical bbox、实际面积/包含关系、像素呈现和是否交付；同source或同框但实际缩放不同需分开判断，不能强制每例都必适合某条路。

**识别决策位置是先决条件**：若模型在前面自由文本已经决定路线，后出的关键词或source可能只是在报告既成决定。需核对实际tokenizer、共享前缀、完整标签序列概率与有效支持；有多token共享前缀时使用完整条件序列概率或真正第一个可区分位置，不能把任意字符串片段当门。对未覆盖的自然其他行为（如locate、abstain）保留处理边界；若条件化在两路子支持，必须明确其与全策略梯度的区别。

### 5.2 最小隔离对照：只移动已有局部加项的位置

先不把G07完整补偿、新的物理source干预、提高覆盖率三件事一起改。若 gate8 显示局部信号作用不足，先允许单变量对照之一：

```math
A^{gate}_{i,k}=A_i^Y+
\mathbf1[k\in G_i]\,I_i\frac{Y_i^{nat}-Y_i^{alt}}{2d_g},
\qquad A^{gate}_{i,k}=A_i^Y\quad(k\notin G_i).
```

G_i 是已经验证的自然门/必要source决策token span。坐标数值、描述、分支推理以及终末答案始终采用原A^Y系数；环境、辅助分支、工具回执无actor loss。这个式子是带门mask的pairwise GRPO surrogate，而非G07精确补偿；只改变信用投放范围时，锁定原自然与辅助轨迹、回退/分母、系数和mask外loss。若改成直接约束物理路线，需单列控制，仅在同历史下确保合法source与实际尺度，不用gold挑分支。反事实两臂胜负差只能估计给定强制路线、固定续写策略下的对比，单次随机续写有噪声。

提高每组覆盖或从1个候选扩大到全混合组，会改变探针数与视觉生成成本，不能与“保持8路独立根及等总算力”同时无条件成立；先记录覆盖/计算、真正异窗率与异奖率，再选预算内独立对照。不默认全组加枝，不改变当前执行作业。

若之后研究G07精确补偿，另建立可读的完整有限action support、与时序一致的score及冻结q，逐项实现补偿和验证，不把门-only回合mask自动称为已证明的无偏G07。

### 5.3 R2-B作为另一个独立轴

ATMS支持撤回针对的是旧错误假设在新证据出现后如何失效。VP25的Clean/Full对照没有证明清空旧think普遍有利；不能一律删除所有历史。若未来要构造对照，固定图像/视图顺序、预算与当前权重，仅改变已有可核的错误命题与正确历史保留。SEU与Condition Continue面板分开，不把上下文改写与信用改写混作一项训练变量。

## 6. 以后如何避免因遗漏而错误设计

以下是从已存个人推导抽出的**拟议设计核查表**，用来在写训练工作包前明确条件，非新增当前run的停机规则。

| 需要核对的问题 | 对应源 | 可核对的输出 |
|---|---|---|
| 任务、路线、完整历史与剩余预算是否明确定义 | G12/G08/G10 | POMDP历史与条件程序；停止与两种继续不混用 |
| 哪个token真正控制决定、哪个token执行 | matched-prefix / G07 | tokenizer与mask；门/分支条件概率；真实执行分离 |
| 用的是基线、反事实差、还是PBRS势差 | G02/G03/G04/G07 | 写清对象、期望条件、假设和实际loss；数值反例 |
| 同前缀可执行替代行动是否有支持 | G23及R2-C | 真实前缀指纹、source/geometry、分支闭环、NA与替代覆盖 |
| 估计差值的噪声与计算是否有账 | matched-prefix 03 / G10 | 自然/辅助生成和视觉输入，根宽度不缩水、信息覆盖 |
| 局部信用是否不小心影响了首/末轮或答案 | Gate分解、G07 | stock/masked逐token复算，零系数、缺测、纯组、无效分支、尾批 |
| 新观察是否解决问题还是旧假设继续污染 | ATMS/G14 | 独立前缀受控干预，不把自然错误当语义否定 |
| 最终能力与行为指标是否分母可比 | B11、Behavior Testbed | 同题九榜与独立面板；严格正确、成本、有效配对、缺测 |
| 理论、实现、学习与最终效果是否分开 | [方法论目录](methodology/) | 数学条件、运行代码SHA、真实训练回执、测评、待验证分列 |

所有参考窗口、mask及候选公式在进入训练前应与服务器真实协议逐项对齐。第8步以已经冻结的自然与条件行为读数为证据，如果信号剂量或真实分叉覆盖未达到可用程度，再由研究负责人从上述独立方向选择下一工作包。没有新实现、GPU训练或新颖性审核已被本次归档授权或完成。

关联：[双实验与LOO](../results/condition_continue_two_experiments_20261130/REPORT.zh.md) · [Behavior Testbeds](../results/behavior_testbeds_20261130/REPORT.zh.md) · [完整个人推导索引](INDEX.zh.md)。
