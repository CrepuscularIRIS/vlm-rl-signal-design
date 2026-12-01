# 18 个候选的逐项 Verifier 审核

本文件由 authored 原子主张生成；证据锚点、精确片段和文件哈希见 [来源注册表](sources/registry.json)。没有百分制“成功率”。
所有未来检验均为 PROPOSED_NOT_RUN。REFUTED只作用于卡片指定的过强解释，不能自动扩大到整个启发式家族。

## C01 · 共享前缀兄弟 crop + observation token 局部优势

**BASELINE_ONLY / UNDETERMINED**；模式 `prospective`。

**目标与主对照：** 比普通 GRPO 更有效探索与观察信用；基线应包含 OPO，而不只是 outcome-only GRPO。

**主要约束：** 差异化目标量与新信息来源缺失。

- **a · SUPPORTED_CONDITIONALLY**（关键）：这几个核心构件已由 OPO 明确提出。 UOB+ELAA 方法直接重合；这是查重约束，不是方法无效证明。
  前提：以共享前缀 crop 比较和局部 mask 为贡献核心。实现签名：prefix branch + sibling standardization + observation mask。可观察含义：单凭这些构件无法区分新方法与 OPO。来源：OPO [supporting file retained locally]。

- **b · NOT_ESTABLISHED**（关键）：可不加 judge、保持原奖励，仍得到同等级局部证据质量。 OPO 的局部质量依赖 GT-conditioned frozen visual judge，不能免费删除后继承其性质。
  前提：新增无 judge 估计器确实可识别相关质量。实现签名：保留 estimand、额外信息和成本账本。可观察含义：需显示替代信号与真实终端改善的关系。来源：OPO [supporting file retained locally] · ROUTE [supporting file retained locally]。

**最强反例/失效情形：** 同一个 outcome 可对应好 crop+错推理或坏 crop+幸运猜对，仅终奖不能自动区分。

**适用边界：** 只降为对照；不否定 OPO，也不声称所有 crop 信用被覆盖。

**至多两项次要问题：** 8 条预算不等于等 token/等 judge 成本

**改变判断所需证据：** 一个清楚区别于 ELAA 的估计目标及实际支持。

**最小检验（未执行）：** 先画新方法与 OPO 的逐项信息/目标量/动作支撑对照，缺任一新增可检验性质就不作为创新主张。

**实现审核：** {"status": "NOT_SCORED", "reason": "未实现该候选或无可审核的目标实现；不评分实现忠实度"}

## C02 · ANB/ANF：answer-now 历史 baseline

**CONDITIONAL_BASELINE / PLAUSIBLE_CONDITIONAL**；模式 `prospective`。

**目标与主对照：** 在原终奖下改善估计噪声；对照 LOO 与便宜 history baseline。

**主要约束：** baseline 目标合法性及方差收益尚不明确。

- **a · SUPPORTED_CONDITIONALLY**（关键）：合法动作前历史 baseline 可保持线性 on-policy 梯度均值。 E[s b(H)]=0；ANF 的 leave-one-out 选择旨在避免自己结果进入 gate。
  前提：同策略 score；baseline 不依赖待评分动作/自身随机结果；停止梯度。实现签名：在动作之前按完整历史生成 b，保留真实 R。可观察含义：固定协议下均值相同，不承诺降方差。来源：ROUTE [supporting file retained locally] · ANF [supporting file retained locally] · CL_06 [supporting file retained locally]。

- **b · CONTRADICTED**：forced-answer 字母概率就是自然 STOP 的终端成功率。 forced 前缀、合法 closing/停止和剩余预算改变目标事件。
  前提：仅当强制分布与自然 STOP 事件完全等价且覆盖完整终止。实现签名：区分 q_forced、q_letter 与 q_terminal。可观察含义：同一状态可有不同 forced/natural 结果分布。来源：CA [supporting file retained locally] · CD_CODE [supporting file retained locally]。

- **c · NOT_ESTABLISHED**：当前 ANB 一定更轻、更好或有新颖性。 额外前向、相关性、随机 std/clip 和 TIPS 相邻均未解决。
  前提：需实际测量与完整邻近方法对照。实现签名：成本与更新差异单独记录。可观察含义：可能与简单 baseline 打平或更差。来源：ROUTE [supporting file retained locally] · CL_06 [supporting file retained locally]。

**最强反例/失效情形：** baseline 若由本次动作的未来正确性挑选，detach 不会消除统计泄漏。

**适用边界：** 均值论证仅线性 on-policy；不自动扩展到完整 GRPO/PPO。

**至多两项次要问题：** 强制作答不是自然 STOP；与已有 baseline/potential 工作相邻

**改变判断所需证据：** 交叉拟合合法、比 LOO 更降噪且便宜的实际测量。

**最小检验（未执行）：** 静态追踪 baseline 的输入和 gate；未来仅在授权时比较同批线性梯度与额外前向成本。

**实现审核：** {"status": "NOT_SCORED", "reason": "未实现该候选或无可审核的目标实现；不评分实现忠实度"}

## C03 · 自然答案边界的条件平均信用

**KEEP_CREDIT / PLAUSIBLE_CONDITIONAL**；模式 `prospective`。

**目标与主对照：** 只平均原 GRPO 前段信用，降低终点抽样噪声；基线原 GRPO。

**主要约束：** 自然尾部随机性与单位计算收益未知。

- **a · SUPPORTED_CONDITIONALLY**（关键）：对完整合法终止分布积分，可平均原标准化前段信用。 n=8 时枚举 256 个二值奖励向量，分别平均正负 clipped 分支。
  前提：完整 h、冻结正确行为法则、独立根/尾部；固定 θ、布局和归约。实现签名：cplus/cminus 只写 prefix，答案及 closing 保留原 Y。可观察含义：K=0 回退；A(EY) 通常不等于 E A(Y)。来源：CA [supporting file retained locally]。

- **b · SUPPORTED_CONDITIONALLY**（关键）：少量独立自然尾部可给系数无偏估计。 c 对各 q 分别多线性；独立无偏尾袋平均可代入。
  前提：固定样本数，跨行独立；不只保留合法或成功尾部。实现签名：原 parser/budget；辅助尾部不进 actor batch。可观察含义：有限 K 可估计条件信用，不代表全 trainer 无偏。来源：CA [supporting file retained locally]。

- **c · NOT_ESTABLISHED**（关键）：实际有足够噪声空间并值得成本。 已有 forced letter probe 不足以测完整 terminal noise。
  前提：终点自然分布非确定、同预算对照成立。实现签名：终点噪声、激活质量、token/时间账本。可观察含义：若 q≈0/1，新增计算几乎不改信用。来源：CA [supporting file retained locally] · CD_REPORT [supporting file retained locally]。

**最强反例/失效情形：** 若 caption 已把答案及终止确定，q∈{0,1}，平均毫无空间。

**适用边界：** 条件平均的局部系数/损失；不承诺整体 Adam、总梯度方差或语义正确性。

**至多两项次要问题：** 真实 token 边界与终止概率覆盖；future-length 分母/mini-batch 参数依赖

**改变判断所需证据：** 自然尾部的可恢复性、实质激活和等计算预算收益证据。

**最小检验（未执行）：** 先限定恢复与法则一致性；授权后少量冻结状态测 η 和系数变化，不先跑整轮训练。

**实现审核：** {"status": "NOT_SCORED", "reason": "未实现该候选或无可审核的目标实现；不评分实现忠实度"}

## C04 · 第一轮决定后同状态独立续写袋

**KEEP_CREDIT / PLAUSIBLE_CONDITIONAL**；模式 `prospective`。

**目标与主对照：** 把前段决定与一次后续运气解耦；对照更多独立根采样与原 GRPO。

**主要约束：** 额外完整续写是否值得成本。

- **a · SUPPORTED_CONDITIONALLY**（关键）：同完整状态独立续写可估计决定的 continuation value。 同一 P 下对真实合法终奖取平均，而非把甲的 suffix 粘到乙。
  前提：状态恢复一致、冻结行为法则、独立续写与原剩余预算。实现签名：保留 8 独立根；新增尾部仅估计信用。可观察含义：学习对象是完整首轮决定，不是单独 bbox 因果效应。来源：CA [supporting file retained locally]。

- **b · SUPPORTED_CONDITIONALLY**（关键）：固定前段分量的条件方差可受控降低。 对 m 个独立奖励向量再作袋间排列平均，条件协方差不大于原分量/m。
  前提：固定 P、θ、归约；相同原估计器的条件平均。实现签名：保留原 std，符号分支分别积分。可观察含义：不推出总梯度/Adam 方差降低。来源：CA [supporting file retained locally]。

- **c · NOT_ESTABLISHED**（关键）：比已有 MC/tree 方法更新、更轻且更有效。 VinePPO/TreeGRPO 等邻近；本轮仅核摘要，未完成新颖性审查。
  前提：需方法全文级区分与等计算对照。实现签名：计入全部新增续写；不叫仍只采8条。可观察含义：固定预算下更多独立根可能更好。来源：CA [supporting file retained locally]。

**最强反例/失效情形：** 基础模型从该状态稳定错，Q=0；反复续写只重复错误。

**适用边界：** 保留一个切点的一阶决定信用；不是已实现逐步因果分解。

**至多两项次要问题：** 与 MC/tree 方法高度相邻；全训练器随机归约不在证明内

**改变判断所需证据：** 足够延续噪声与同预算收益、清楚方法差异。

**最小检验（未执行）：** 与 C03 共用同一条件平均研究问题；先比切点成本与信号，不拆成两条大训练线。

**实现审核：** {"status": "NOT_SCORED", "reason": "未实现该候选或无可审核的目标实现；不评分实现忠实度"}

## C05 · 精确补偿 action-dependent 控制变量

**RESERVE_ESTIMATOR / PLAUSIBLE_CONDITIONAL**；模式 `prospective`。

**目标与主对照：** 让不完美辅助 q 改善原终奖梯度估计；对照最佳可实现 history baseline。

**主要约束：** 可实现精确补偿的动作空间与实际方差收益。

- **a · SUPPORTED_CONDITIONALLY**（关键）：精确补偿后 q 不必是真 Q 也可保持均值。 g=s(R-b-q(A))+Σ_a π(a)s(a)q(a)，两个 q 项期望相消。
  前提：q 条件固定、独立合法构造、正确行为 score/支持及精确补偿。实现签名：detach q，不 detach 补偿中的 π；覆盖全动作支持。可观察含义：线性 on-policy 均值保持，非语义信用识别。来源：CL_01 [supporting file retained locally] · CV_TUTORIAL [supporting file retained locally]。

- **b · CONTRADICTED**：任意辅助 q 都降方差或不被利用。 q=-R 的玩具构造可显著增方差；保持均值不等于有限训练无风险。
  前提：降噪需 q 与 score-weighted 残差匹配。实现签名：估计协方差与成本，不只看 proxy accuracy。可观察含义：均值相同仍可更差。来源：CL_01 [supporting file retained locally]。

- **c · NOT_ESTABLISHED**（关键）：可直接无缝移植当前 GRPO/PPO。 随机 std、clip、参数更新与大动作支持的精确补偿未解决。
  前提：需目标 trainer 级推导或明确限缩保证。实现签名：先处理小有限动作/router，再谈全语言动作。可观察含义：不允许把线性 proof 当全 trainer proof。来源：CL_01 [supporting file retained locally] · CA [supporting file retained locally]。

**最强反例/失效情形：** 差 q 可使方差上升；同样本 R 拟合 q 的泄漏不因 stop-gradient 消失。

**适用边界：** 数学工具保留，不命名为已验证新步骤信用算法。

**至多两项次要问题：** 大动作空间求和成本；随机 std/clip 的目标差异

**改变判断所需证据：** 有限动作可计费实现、合法交叉拟合与优于简单 baseline 的结果。

**最小检验（未执行）：** 先在纸面明确 score、支持和补偿；不以 q 的预测准确率代替梯度噪声评价。

**实现审核：** {"status": "NOT_SCORED", "reason": "未实现该候选或无可审核的目标实现；不评分实现忠实度"}

## C06 · SAPC：交换配对的条件平均实现

**PARK_CURRENT_IMPLEMENTATION / UNDETERMINED**；模式 `hybrid`。

**目标与主对照：** 在原 GRPO 下减少前缀信用噪声；主对照 GRPO。

**主要约束：** 有成本的当前估计器几乎不改系数，且强证明不对齐。

- **a · CONTRADICTED**（关键）：当前实现满足设计最强的精确采样与 batch 闭合条件。 实际 actor old-logprob 重评分不等于完整 transformed decoder law；缺完整 hypothetical batch gate。
  前提：设计要求精确行为条件分布及交换事件闭合。实现签名：精确采样概率、对角/交叉项和两方向全 batch 追踪。可观察含义：当前运行不能继承强精确性保证。来源：SAPC_DESIGN [supporting file retained locally] · SAPC_CODE [supporting file retained locally] · CREDIT_RUN [supporting file retained locally]。

- **b · SUPPORTED_CONDITIONALLY**：现有实现的系数变化小而额外评分成本高。 32记录重聚合：均值mass ratio .00033008，42.23M cross tokens，5184.8秒。
  前提：日志字段含义与代码一致，系数代理不当作参数梯度。实现签名：mass_changed 为 clip 前净系数差。可观察含义：不能说整个参数更新只变.033%。来源：SAPC_LOG [supporting file retained locally] · SAPC_CODE [supporting file retained locally]。

- **c · NOT_ESTABLISHED**（关键）：E1 已证明该方法有效或无效。 1416 vs1411；宏差+.50pp区间跨0，未分辨。
  前提：单seed/现配方，未重跑与复现。实现签名：分清机制、执行与效果。可观察含义：不足支持收益，也不足全盘证伪。来源：SAPC_RESULT [supporting file retained locally]。

**最强反例/失效情形：** 某 suffix 在 top-p 截断后行为概率为0，而 actor raw score 非0，可改变交换权重。

**适用边界：** 否定当前最强保证，暂缓这个估计器；不反驳所有条件平均。

**至多两项次要问题：** 行为法则不精确；完整交换 batch 条件未实现

**改变判断所需证据：** 精确法则/闭合的修正及实质激活与单位成本收益。

**最小检验（未执行）：** 先修对齐论证和使用价值，未证明值得前不继续扩大计算。

**实现审核：** {"status": "MATERIAL_GAP", "comparison": "own_design_to_implementation_not_OPO_paper_code", "findings": [{"kind": "Difference", "dimension": ["D2", "D3"], "sources": ["SAPC_DESIGN", "SAPC_CODE", "CREDIT_RUN"], "finding": "decoder-law vs actor old-logprob"}, {"kind": "Code Omission", "dimension": ["D2", "D4"], "sources": ["SAPC_DESIGN", "CREDIT_RUN"], "finding": "完整 hypothetical swap/batch-layout 两方向 gate 未实现"}], "score": null, "reason": "定性 hybrid 审核；不冒充 SA-Bench 盲评得分；critical gap 不等于整个算法已证伪"}

## C07 · Closure A：声明依赖闭包加权

**PARK_CURRENT_IMPLEMENTATION / UNDETERMINED**；模式 `hybrid`。

**目标与主对照：** 仅沿 source/citation 闭包保留更多信用；主对照普通 GRPO。

**主要约束：** 闭包是否对应真实必要步骤。

- **a · SUPPORTED_CONDITIONALLY**：实现确实改写到闭包外 token。 闭包外 |A| 约12%，两臂改写已生效；不是无触发实验。
  前提：当前 source/citation parser 与 mask 连续段匹配。实现签名：A_it=w_t A_i；无额外模型前向。可观察含义：驱动账本可见约11%行 touched。来源：A_CODE [supporting file retained locally] · A_PATCH [supporting file retained locally] · A_RUN [supporting file retained locally]。

- **b · CONTRADICTED**：声明闭包就是真实因果依赖。 未显式引用的定位记忆可影响 recrop/答案；source tree 不覆盖全部推理依赖。
  前提：只能在显式依赖真实且完整时成立。实现签名：区分 declared_graph 与 actual_dependency。可观察含义：移除未声明步骤也可能影响结果。来源：A_DESIGN [supporting file retained locally] · AF_CODE [supporting file retained locally]。

- **c · NOT_ESTABLISHED**（关键）：已获得明确 E1 收益。 1383/1406 vs1411，宏差−.64/−1.06pp均跨0，成本上升。
  前提：单seed现配方，不把不显著写为同等。实现签名：同时报告准确率与成本。可观察含义：支持暂缓，不证明所有依赖方法无效。来源：A_RUN [supporting file retained locally] · A_METRICS [supporting file retained locally]。

**最强反例/失效情形：** 先从 observation1 定位，再从原图 recrop；若未显式引用1，窄闭包可误删关键准备轮。

**适用边界：** 可作声明结构诊断；不是因果贡献估计。

**至多两项次要问题：** 删除隐含准备步骤；当前结果未支持收益

**改变判断所需证据：** 真实必要性核对与等成本任务改善。

**最小检验（未执行）：** 先核对已有病例的显式/隐式依赖，不再仅换λ重跑。

**实现审核：** {"status": "IMPLEMENTED_CONDITIONAL", "sources": ["A_CODE", "A_PATCH", "A_RUN"], "finding": "可确认 w*A 闭包改写机制存在；未逐云端代码hash复核全部训练路径。语义依赖真实性不由实现存在证明。", "score": null}

## C08 · DECOMP_L1 粗路线分解的无偏主张

**KILL_TARGET_CLAIM / REFUTED**；模式 `prospective`。

**目标与主对照：** 审查“首决策Q_d−V，其余Y−Q_d保持原梯度”这一强解释。

**主要约束：** 粗类别不是对首决策价值充分的统计量。

- **a · CONTRADICTED**（关键）：粗类信用拆分保持原策略梯度。 同粗类两个实际动作R不同；Q_d=V使首决策系数0，而真实动作梯度非0。
  前提：目标原梯度；类内仍存在动作相关回报差。实现签名：首决策必须补回类内残差或有充分性证明。可观察含义：标量相加为A不能推出 score 加权和相同。来源：DECOMP [supporting file retained locally]。

- **b · NOT_ESTABLISHED**：作为带偏置正则化启发式可能有效。 反例只击败无偏解释，不决定经验性能。
  前提：必须明示改变更新、充分性和偏置。实现签名：不要命名为exact credit decomposition。可观察含义：另需任务证据。来源：DECOMP [supporting file retained locally]。

**最强反例/失效情形：** A~Bern(.5)，两个动作同属d，R=A；Q_d=V=.5，局部估计0，真logit梯度.25。

**适用边界：** 若类别一一对应完整动作且条件值正确，或保留残差，结论需重推。

**次要问题：** 无需额外假设即可给出上述反例。

**改变判断所需证据：** 类内残差不影响 score 的充分性证明，或显式无偏残差补偿。

**最小检验（未执行）：** 纸面二动作反例已足以否定该无偏主张；不用训练。

**实现审核：** {"status": "NOT_SCORED", "reason": "未实现该候选或无可审核的目标实现；不评分实现忠实度"}

## C09 · PGSC：稳定答案→证据充分的等同

**KILL_TARGET_CLAIM / REFUTED**；模式 `prospective`。

**目标与主对照：** 审查稳定正确 argmax 能否证明之后观察无价值。

**主要约束：** 输出稳定和证据充分不可互相识别。

- **a · CONTRADICTED**（关键）：稳定 argmax 充分识别证据充分性。 无证据靠先验持续猜同答案，与证据充分可有完全相同的 argmax 序列。
  前提：将输出稳定当作充分性的充分条件。实现签名：需要独立证据/自然续写价值，不能只看输出标签。可观察含义：同样稳定历史下继续观察价值可不同。来源：ROUTE [supporting file retained locally]。

- **b · NOT_ESTABLISHED**：该事后信号不改变原正确性目标。 在全对组给晚 crop 负信用引入停止/效率偏好；正误奖励没改不等于更新目标没改。
  前提：保留原目标的强解释需要证明。实现签名：额外成本效用与采样选择单列。可观察含义：可能更省也可能误停。来源：ROUTE [supporting file retained locally]。

**最强反例/失效情形：** 目标答案A先验很高；无证据也一直输出A；一次观察在真实歧义子群却能排除B。

**适用边界：** 否定充分性证书，启发式停止策略仍是未验证候选。

**至多两项次要问题：** 事后全对选择与效率目标

**改变判断所需证据：** 对自然终端收益或真实证据支持的独立校验。

**最小检验（未执行）：** 构造两种相同argmax、不同可访证据的状态即可；无需训练。

**实现审核：** {"status": "NOT_SCORED", "reason": "未实现该候选或无可审核的目标实现；不评分实现忠实度"}

## C10 · VNPC：视觉置空似然差→路线收益的等同

**KILL_TARGET_CLAIM / REFUTED**；模式 `prospective`。

**目标与主对照：** 审查 visual sensitivity 能否等同 STOP vs继续观察的终端收益差。

**主要约束：** 代理的目标量不匹配。

- **a · CONTRADICTED**（关键）：null-view 似然增益等于路线收益。 前者是固定文本读出的敏感性，后者改变动作与未来状态；两个不同干预/目标。
  前提：要求两种量普遍相等。实现签名：固定上下文读出与自然 continuation 必须分列。可观察含义：读出有变化不必改变最终收益。来源：ROUTE [supporting file retained locally] · CD_CODE [supporting file retained locally]。

- **b · CONTRADICTED**：组内中心化该信号保持原梯度。 Σproxy=0 但与 action score 相关仍产生非零梯度。
  前提：均值保持要有独立baseline或补偿。实现签名：中心化不是 action-dependent CV 的补偿。可观察含义：零和不等于零期望梯度。来源：ROUTE [supporting file retained locally]。

**最强反例/失效情形：** 图已看过且正确答案将稳定输出；置空降低正确词似然但argmax和收益均不变，继续再看也无收益。

**适用边界：** 保留视觉敏感性诊断；不称步骤因果或 route value。

**至多两项次要问题：** 置空视图与强制文本可能分布外

**改变判断所需证据：** 与真实自然续写回报差建立可检验的校准关系。

**最小检验（未执行）：** 先分别定义两个干预和结局，不能靠相关性改成等式。

**实现审核：** {"status": "NOT_SCORED", "reason": "未实现该候选或无可审核的目标实现；不评分实现忠实度"}

## C11 · 严格 PBRS 加整轨迹 Group Advantage

**KILL_TARGET_CLAIM / REFUTED**；模式 `prospective`。

**目标与主对照：** 审查正确边界 PBRS 是否给当前整轨迹 group A 提供新差异。

**主要约束：** 所提改动在指定 group estimator 中被代数消去。

- **a · CONTRADICTED**（关键）：严格势能 shaping 后整轨迹 group A 新增差异。 同起点且终端势能正确处理时 Rprime=R−Φ(s0)，同组共同平移被中心化消掉。
  前提：折扣匹配；终端0或吸收边界正确补偿；同起点同组。实现签名：完整shaped return再作同一组std。可观察含义：逐组A逐样本不变。来源：CL_02 [supporting file retained locally]。

- **b · SUPPORTED_CONDITIONALLY**：它仍可提供构造约束与 history baseline。 RTG 的历史势能可作为 baseline；不是凭空新增真实步骤信息。
  前提：历史可测性与同策略条件。实现签名：不把不同截断终端残差当严格保持。可观察含义：保留教学/结构设计价值。来源：CL_02 [supporting file retained locally]。

**最强反例/失效情形：** R=(0,1)，Φ0任意：两项减同常数，标准化结果完全不变。

**适用边界：** 不同起点、未补偿终端、截断处理不同会变，但那不自动继承相同保持定理。

**次要问题：** 无需额外假设即可给出上述反例。

**改变判断所需证据：** 明确换目标/改估计器并单独证明，而不是继续声称同一构造有新信号。

**最小检验（未执行）：** 共同平移不变性是无实验否定证明。

**实现审核：** {"status": "NOT_SCORED", "reason": "未实现该候选或无可审核的目标实现；不评分实现忠实度"}

## C12 · 任意学习势能/Doob 预测差作为精确步骤信用

**KILL_TARGET_CLAIM / REFUTED**；模式 `prospective`。

**目标与主对照：** 审查望远镜守恒能否替代真实条件创新。

**主要约束：** 真实条件均值性质不能由任意预测继承。

- **a · CONTRADICTED**（关键）：只要差分总和等于R就保持步骤梯度。 错误冻结预测仍可总和守恒，但局部梯度反号。
  前提：把任意Mhat差分当真实条件创新。实现签名：须对齐动作时序并保证真实条件期望，或加MC残差。可观察含义：守恒仅路径标量性质。来源：CL_06 [supporting file retained locally]。

- **b · SUPPORTED_CONDITIONALLY**：真实 Doob/action innovation 有条件信用恒等式。 真实条件期望和正确过滤使交叉项消失。
  前提：真实M、动作前/后过滤正确。实现签名：动作Q−V和观察W−Q不能错配。可观察含义：理论正确但未知M不是免费标签。来源：CL_06 [supporting file retained locally]。

**最强反例/失效情形：** A~Bern(.5),R=A,Mhat0=.5,Mhat1=1−A,Mhat2=R；D1+D2=R−.5，但E[sD1]=−.25，E[sR]=+.25。

**适用边界：** 补齐MC残差可回到合法baseline；完整图像已知时crop不增加世界σ信息。

**次要问题：** 无需额外假设即可给出上述反例。

**改变判断所需证据：** 残差校正或目标条件均值与时序的有效论证。

**最小检验（未执行）：** 二动作枚举已足够；不把value回归精度当作精确创新。

**实现审核：** {"status": "NOT_SCORED", "reason": "未实现该候选或无可审核的目标实现；不评分实现忠实度"}

## C13 · Möbius/Shapley 由终奖恢复反事实步骤贡献

**KILL_TARGET_CLAIM / REFUTED**；模式 `prospective`。

**目标与主对照：** 审查依赖图+一次终奖是否足以唯一确定步骤贡献。

**主要约束：** 欠缺反事实值，属于不可识别。

- **a · CONTRADICTED**（关键）：图结构与终奖能识别所有反事实子程序值。 多个F在完整程序相同、在合法子程序不同，会得到不同Möbius系数。
  前提：没有额外反事实或结构假设。实现签名：只能在合法ideal上定义F；不可执行集合不能补0。可观察含义：同一观测数据允许多套贡献。来源：CL_04 [supporting file retained locally]。

- **b · SUPPORTED_CONDITIONALLY**：完整F已知时 Möbius 系数唯一。 有限偏序上的代数唯一性成立；不等于每步公平分摊唯一。
  前提：全体所需合法F可得。实现签名：分开已知F、求逆和如何分配交互项。可观察含义：数据成本可能远高于计算成本。来源：CL_04 [supporting file retained locally]。

**最强反例/失效情形：** legal programs={empty,u,uv}；只知F(uv)=1，F(u)可为0或1，u/v增量分别完全不同。

**适用边界：** 可保留依赖可行域与交互分析；不作为免费RL标签。

**至多两项次要问题：** 信用守恒也不推出策略梯度保持

**改变判断所需证据：** 可执行、计费的子程序结局观测，或可证伪的结构假设。

**最小检验（未执行）：** 给出两套与观测相容的F即可否定识别主张；无需训练。

**实现审核：** {"status": "NOT_SCORED", "reason": "未实现该候选或无可审核的目标实现；不评分实现忠实度"}

## C14 · 熵下降/置信度上升/单步收益的通用探索规则

**KILL_TARGET_CLAIM / REFUTED**；模式 `prospective`。

**目标与主对照：** 审查这些单步代理能否普遍判断值得继续看。

**主要约束：** 代理没有包含任务相关性和动作互补性。

- **a · CONTRADICTED**（关键）：降熵/提高置信度足以保证任务价值。 无关属性可大降熵却不影响答案；错误证据也能提高置信度。
  前提：普遍充分性主张。实现签名：分别量测决策相关价值与一般不确定性。可观察含义：不确定性代理不能当回报定理。来源：CL_03 [supporting file retained locally] · OPO [supporting file retained locally]。

- **b · CONTRADICTED**（关键）：单步无答案收益就意味着应停止。 定位先开启可读性，直接答不变；随后读取的条件计划有正收益。
  前提：存在互补动作。实现签名：菜单必须含合法两步条件计划和STOP。可观察含义：myopic停止可丢失有价值路径。来源：CL_03 [supporting file retained locally]。

**最强反例/失效情形：** 先定位后读取：定位单步毛收益0，但条件短计划正确率.60→.75；教学成本后净增益.11。

**适用边界：** 否定通用规则；不否定 OPO 熵分叉这一经验启发式及其报告结果。

**次要问题：** 无需额外假设即可给出上述反例。

**改变判断所需证据：** 限制任务类并证明 myopic/entropy 指标与终端效用对应。

**最小检验（未执行）：** 已有合法短计划反例足以否定通用性；实际出现频率仍待核对。

**实现审核：** {"status": "NOT_SCORED", "reason": "未实现该候选或无可审核的目标实现；不评分实现忠实度"}

## C15 · 有条件短计划的 VOC/router 探索与停止

**KEEP_EXPLORATION / PLAUSIBLE_CONDITIONAL**；模式 `prospective`。

**目标与主对照：** 在同预算/执行器中提升真实终端正确性；基线固定策略与简单STOP阈值。

**主要约束：** 现有支持能否识别短计划的真实价值。

- **a · SUPPORTED_CONDITIONALLY**（关键）：条件短计划可表达单步指标漏掉的探索价值。 locate成功后read、失败STOP的计划保留互补价值。
  前提：场景事实固定，重复读取不伪造独立信息。实现签名：冻结actor，在明确节点选择少量完整合法计划。可观察含义：表达能力强于仅比较下一步即时读出。来源：CL_03 [supporting file retained locally]。

- **b · NOT_ESTABLISHED**（关键）：小router就能学到有效计划价值。 需真实终端标签、计划覆盖和选择机制可识别；当前forced读出不是该标签。
  前提：日志支持与观测混杂可处理。实现签名：模型输入只能含决策前历史，GT仅末端评分。可观察含义：小MSE不保证所有计划价值误差小。来源：CL_03 [supporting file retained locally] · CD_REPORT [supporting file retained locally]。

- **c · CONTRADICTED**：加入成本仍是完全不改原目标。 R−cost是新效用；新增预算也改变可行域。
  前提：若声明保留原任务应固定既定预算下比准确率。实现签名：成本作为报告/原有约束，或明确新效用。可观察含义：不可隐藏目标变化。来源：CL_03 [supporting file retained locally]。

**最强反例/失效情形：** 日志只在难状态继续看、易状态STOP，朴素比较会把选择偏差当计划好坏。

**适用边界：** 这是router层改进，不自动训练全actor，也不创造新读取能力。

**至多两项次要问题：** 压缩历史可能遗漏决策信息；预算/效用必须明确

**改变判断所需证据：** 存在真实互补探索病例，合法计划有支持并产生可验证收益。

**最小检验（未执行）：** 先核对少量自然轨迹的“定位开启读取”案例及支持覆盖；无此现象就只留教学模型。

**实现审核：** {"status": "NOT_SCORED", "reason": "未实现该候选或无可审核的目标实现；不评分实现忠实度"}

## C16 · 证据→字段绑定→决策：无judge可靠信号的问题线

**KEEP_PROBLEM_NOT_READY_ALGORITHM / PLAUSIBLE_CONDITIONAL**；模式 `hybrid`。

**目标与主对照：** 先确认取证后的错误发生在哪里，再设计轻量学习信号；基线G1/L2与原GRPO。

**主要约束：** 可靠字段身份与视觉支持能否被便宜地确认。

- **a · SUPPORTED_CONDITIONALLY**（关键）：已有资料支持取证后瓶颈值得单独诊断。 V*几何覆盖的对错配对、完整历史probe差异只是线索，不是像素或因果证明。
  前提：条件配对分母；geo覆盖不等于read/use。实现签名：分开acquire、keyed binding、value、use四层。可观察含义：若读后瓶颈真实存在，可能区别于局部crop充分性。来源：D0_CODE [supporting file retained locally] · D0_RESULT [supporting file retained locally] · CD_REPORT [supporting file retained locally]。

- **b · CONTRADICTED**：当前G1数值命中等于字段读对；A+F同证据等于证据集合相同。 G1不校验row/column身份；A+F只需任意一对crop重叠。
  前提：审查代理的强语义解释。实现签名：字段键与值绑定、全证据集合/实际因果依赖各自校验。可观察含义：无关数值或共享辅助crop会造成假阳性。来源：G1_CODE [supporting file retained locally] · G1_CALL [supporting file retained locally] · AF_CODE [supporting file retained locally]。

- **c · NOT_ESTABLISHED**（关键）：当前可靠信号已足够广覆盖并改善任务。 G1净+1；L2混合组仅61/2624非零；同质组A=0无法由|A|门控激活。
  前提：未知不能标错；修规则后的独立复核缺失。实现签名：报告信号支持、误标与更新支持三种覆盖。可观察含义：结构缺口尚未补齐。来源：G1_RESULT [supporting file retained locally] · G1_RAW [supporting file retained locally] · L2_RESULT [supporting file retained locally] · L2_CODE [supporting file retained locally]。

**最强反例/失效情形：** 引用{a,b}与{a,c}共享a但关键b/c不同；commit含无关正确数值而目标值写错仍得分。

**适用边界：** 保留问题，不声称已证明所有错误都是reasoning，更不把旧rl4k问题转移到新17K池。

**至多两项次要问题：** 现有代理误归因；信号支持密度低

**改变判断所需证据：** 原图与真实显示视图逐案支持读后绑定/使用错误，且信号独立复核和覆盖足够。

**最小检验（未执行）：** 先审少量现有对错配对的图像、字段键、读数、使用链；不先扩大正则或reward。

**实现审核：** {"status": "PROXY_SEMANTIC_GAP", "sources": ["G1_CODE", "G1_CALL", "AF_CODE", "L2_CODE"], "finding": "确认G1奖励调用与值匹配缺字段身份；确认A+F任意重叠定义；新信号尚未实现，未为其打实现分。", "score": null}

## C17 · ATMS/支持撤回账本作为观察一致性工具

**PARK_AS_RL_METHOD / PLAUSIBLE_CONDITIONAL**；模式 `prospective`。

**目标与主对照：** 可靠维护已有声明的依赖与撤回；不是自动产生步骤奖励。

**主要约束：** 缺像素真值和与学习目标的连接。

- **a · SUPPORTED_CONDITIONALLY**（关键）：给定真实原子和规则可维护支持/冲突。 标签传播与nogood维护是结构推理。
  前提：输入原子、规则与版本身份正确。实现签名：小typed ledger及有界依赖链。可观察含义：能追踪何结论依赖何读法。来源：CL_05 [supporting file retained locally]。

- **b · CONTRADICTED**：一致性维护本身保证视觉事实正确或给RL信用。 两个自洽假读数仍能构成一致错误世界；结构不提供真值。
  前提：像素事实需要独立支持。实现签名：区分事实来源与推导结构。可观察含义：一致不等于真实。来源：CL_05 [supporting file retained locally]。

- **c · NOT_ESTABLISHED**：完整ATMS天然轻量。 支持集可指数膨胀；截断可能漏冲突。
  前提：图规模/截断可控。实现签名：优先少量确定规则sidecar。可观察含义：不作为新actor学习算法。来源：CL_05 [supporting file retained locally]。

**最强反例/失效情形：** 同一错误OCR读数被多次复制，所有结论可完全一致但仍错。

**适用边界：** 保留诊断/harness用途，暂停把它当独立RL创新。

**至多两项次要问题：** 支持集规模成本

**改变判断所需证据：** 小账本可纠正真实错误且不会引入新语义judge的证据。

**最小检验（未执行）：** 先用既有病例检查支持撤回规则是否实际有用；无需完整ATMS或训练。

**实现审核：** {"status": "NOT_SCORED", "reason": "未实现该候选或无可审核的目标实现；不评分实现忠实度"}

## C18 · BFT：有界最后段信用倾斜

**PARK_CURRENT_IMPLEMENTATION / UNDETERMINED**；模式 `hybrid`。

**目标与主对照：** 保持行内系数质量，把部分信用移到最后助手段；主对照必须为R。

**主要约束：** 没有证据表明最后段倾斜优于R本身。

- **a · SUPPORTED_CONDITIONALLY**：实现保行内ΣA、Σ|A|与符号。 w=1+β(F−f)，Σ(F−f)=0，0≤β<1；单段不变。
  前提：原A同行标量、mask正确、β范围合法。实现签名：compute_advantage后新张量，不inplace破坏returns。可观察含义：守的是系数质量，不是参数梯度。来源：BFT_CODE [supporting file retained locally] · CREDIT_RUN [supporting file retained locally]。

- **b · CONTRADICTED**：守质量意味着原梯度或语义信用正确。 不同位置score不同，重排系数一般改变梯度方向；这是方法变量不是定理保证。
  前提：需另有score加权抵消条件。实现签名：不要把ΣA当ΣA score。可观察含义：不能从守号/守质量推无偏。来源：BFT_CODE [supporting file retained locally] · CL_04 [supporting file retained locally]。

- **c · NOT_ESTABLISHED**（关键）：已有实验支持额外BFT收益。 R+BFT1421 vsR1450，宏差−1.17pp区间跨0。
  前提：同配方主对照R；不只比GRPO。实现签名：准确率、裁图、token分开。可观察含义：未支持，未证明必然有害。来源：BFT_RESULT [supporting file retained locally]。

**最强反例/失效情形：** 最后段只是高度确定的格式，而真正不确定决定在早期，转移系数可无效或伤害方向。

**适用边界：** 有界偏好/控制变量实验已可归档；不靠改β恢复优先级。

**至多两项次要问题：** 系数质量与实际梯度贡献不同

**改变判断所需证据：** 明确新机制及超过R的可复查任务收益。

**最小检验（未执行）：** 用已有E1主对照已足以暂缓；不是再开一轮默认网格。

**实现审核：** {"status": "FORMULA_IMPLEMENTED", "sources": ["BFT_CODE", "CREDIT_RUN"], "finding": "静态确认公式和包装调用；现有日志可支持历史触发，未运行repo测试或新训练。", "score": null}

