# iVLM Agentic RL 无 Judge 研究交接

**先做一个逐轮 PBRS 对照。用同一批轨迹研究模型拿到可读的正确证据后，还有多少错误来自错绑对象或没有用上证据。** PBRS 提供贯穿多轮训练的信用接口，跨视图证据绑定提供一个可以直接核验的失败现象。两者共享题目、视图和终答验证器，各自有独立对照。

硬前提是全程零 LLM/VLM-as-judge，自评、摘要后评价、多模型投票、在线证据充分度评分均排除。可用信号来自既有金标、确定性工具回执与渲染、已有问题关联区域或结构化事实。冻结同一个被测模型作答并由程序和金标评分，属于测被训练的能力，仍须计入额外前向或续写开销。完全零额外模型前向时，只能使用已有轨迹、缓存分数和确定性字段。已有人工图审可以作为少量诊断样本的证据，规则无法核验的样本记为未知。

## 主问题与两条文献线

设 `h` 为题目、原图、已经实际送入模型的历史视图、工具回执及剩余预算。在模型已有可用裁图与读图能力、同一类状态下也采得到有用备选动作的条件下，**终答相同的轨迹中，哪些行为改变了取得或使用证据的质量？这些差异在哪一步没有传到对应的训练决策？** 这是 Idea Spark Phase 1 的条件性问题。原产物按能力与渲染、采样、标注可观测性、评分区分、分组、信用接收者和实际更新列出七个竞争解释。将其用于定位故障，不为每个环节增加模块。Phase 1 原始结果 [private/local source not published] · [Phase 0–1 复核](ivlm-exploration-bottleneck-20261116/PHASE01_REVIEW.zh.md)

| 工作 | 已做的事 | 对本项目的含义 |
| --- | --- | --- |
| OPO | V* 的错误审查把取得足够证据前的失败与有足够证据仍答错分开。UOB 用 bbox token 熵分配同前缀分叉预算。ELAA 用冻结视觉 judge 的局部证据分取代观察动作 token 上的全轨优势。 | 可复用真实裁图、同前缀局部比较和精确选框 token 边界。原 ELAA 的 judge 分数不适用本交接。当前视图的充分度与它相对历史新增的东西也要分开。 [原文 §§3–4](https://arxiv.org/html/2611.04943v1#S3) |
| ZwZ2 | EvidenceConnect 用特权裁图构造跨区域比较、聚合和链式问题，合成与筛题包含多模型核验及区域消融。策略在全图上用选择题规则奖励训练。 | 复用现有多区域题、对象标记和金标。分别验证正确对象是否到达、所问事实是否可读、模型能否绑定与组合。公开数据的终答金标不等于各中间事实的金标。 [原文 §§3–4](https://arxiv.org/html/2610.37037v1#S3) |
| TIPS 与 CounterCredit | TIPS 把标准答案的可预测性写成逐轮势差。CounterCredit 在同前缀比较现在答、真实返回和置换返回的标准答案得分。 | 答案读出、前后差、同前缀比较均有直接先例。论文价值要由项目中的具体失败、可区分的干预和同预算训练收益来支撑。 [TIPS §3](https://arxiv.org/html/2603.22293#S3) · [CounterCredit §3](https://arxiv.org/html/2609.22910v1#S3) |

## 六个经典切入点

| 切入点 | 对应到项目里的问题 | 当前用途 |
| --- | --- | --- |
| 状态与观测 · POMDP、PSR | 以前看过什么、每张图从哪来、当前指的是哪个对象、还剩多少预算？ | 原图坐标和实际回执可确定核对。对象语义要由已绑定的数据或可核验事实支持。 [POMDP 原作者技术报告](https://cs.brown.edu/research/pubs/techreports/reports/CS-96-08.html) · [PSR](https://proceedings.neurips.cc/paper_files/paper/2001/file/1e4d36177d71bbb3558e43af9577d70e-Paper.pdf) |
| 看哪里、何时停 · VOI、Active Perception | 与现在答相比，多看一次或执行一个短计划，能提高多少终答成功率、花多少预算？ | 用同前缀终答和全程成本测收益。先返回原图再找再读的价值可能在第二步才出现。 [Howard](https://doi.org/10.1109/TSSC.1966.300074) · [Bajcsy](https://people.eecs.berkeley.edu/~yang/courses/cs294-6/papers/Bajcsy.active%20Perception.pdf) · [项目 VOI 推导](distilled/2026-11-08_cost-aware-exploration-voi.md) |
| 训练时探索 · Posterior Sampling、Deep Exploration | 采样能否覆盖一条连贯的取证路线？首裁随机性与整条恢复路线的覆盖不同。 | 用于解释候选支持不足。如果诊断回到取证，做同计算预算的目标明确分支采样。 [Posterior Sampling](https://arxiv.org/abs/1306.0940) · [Bootstrapped DQN](https://arxiv.org/abs/1602.04621) |
| 价值估计 · TD、Horde/GVF | 估计的是现在作答成功、按策略继续成功，还是预算内取得某个可验证事实？ | 明确预测事件和续行策略。即时正确率作为首版便宜参照，复杂 critic 后置。 [TD](https://ics.uci.edu/~dechter/courses/cs295/fall-2019/papers/Sutton-td.pdf) · [Horde](https://sites.ualberta.ca/~pilarski/docs/papers/Sutton_2011_Horde_AAMAS.pdf) |
| 时间信用 · PBRS、GAE、RUDDER | 终局反馈怎样进入取证、读取和答复各轮？ | 优先测逐轮 PBRS。GAE 和回报重分配留作后续比较，先记录动作实际收到的 advantage。 [PBRS](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf) · [GAE](https://arxiv.org/abs/1506.02438) · [RUDDER](https://proceedings.neurips.cc/paper_files/paper/2019/file/16105fb9cc614fc29e1bda00dab60d41-Paper.pdf) |
| 策略更新与动作支持 · PPO、GRPO、DAgger | 有效动作可执行、可采样、进入 loss 后，策略是否学到了？ | 核对组过滤、归一化、assistant mask 与 clipping。DAgger 提醒应在模型自己访问的状态上测能力。策略更新算法本身先维持为对照接口。 [PPO](https://arxiv.org/abs/1707.06347) · [GRPO](https://arxiv.org/abs/2402.03300) · [DAgger](https://proceedings.mlr.press/v15/ross11a.html) |

独立 classical 推导进一步把六个数学对象分开。**PBRS** 保持边界正确时的路径回报。**精确补偿控制变量**保持理想未裁剪梯度的期望，效果取决于代理能否解释残差。**元推理/VOC**给有限预算下的继续与停止一个比较对象。**Möbius**可审计合法分支的依赖与缺失，估计各步贡献需要分支量。**ATMS**维护声明、支持和撤回，视觉真值要另有来源。**Doob**明确什么时候出现对终局量的条件期望更新，任意预测器之差只满足代数上的望远镜条件。先前的四问题族、八份报告与六份独立推导均有原文、复核和完成记录。[四问题族与两轮报告](analogy-pro-20261108/README.md) · [六个数学对象对照](classical-objects-20261109/SUMMARY.zh.md) · [PD-001 至 PD-007](distilled/README.md) · [同前缀梯度推导评审](matched-prefix-pro-20261109/REVIEW.zh.md)

## 当前证据怎样改变优先级

- **新 SFT 修好了部分能力，标准 GRPO 仍有显著行为变化。** 4kch 在 T2b 已见目标后重定位的有效首裁命中从 39.87% 到 86.92%，T2c 偏窗条件从 64.49% 到 58.56%。从 4kch 出发的 GRPO@51，全量 B5 严格正确率从 49.05% 到 54.68%，平均裁图从 2.39 到 3.31。52 个自然首裁前缀复放也从 234/416 到 273/416，处理 token 增约 34%。能力、有效取证与成本分开记录。 SFT 交接 [private/local source not published] · 全量 B5 [private/local source not published] · 同前缀复放 [private/local source not published]
- **通用换区和固定早停两条已有实测。** 选源限制和候选重排几乎没改变实际裁图。后来的换对象提示在 28 对中有 21 对第二裁 IoU ≤0.5，严格答对从 20/28 到 14/28。STOP 留出 596 条中 563 条触发，计入试答与回落后省了 60.98% 全程处理 token，精度差 −2.09 pp，95% 区间 [−5.51,+1.38] pp，未达到 −2 pp 门槛。本批正式诊断已结项，训练更新为零。最新两项原始账本在服务器 `[project]/evidence/stop_recovery_policy_20261119/` 下的 `REPORT.zh.md`、`holdout_pairs.csv`、`recovery_pairs.csv` 和 `recovery_review/FINDINGS.zh.md`。 早期选源审计 [private/local source not published] · 候选重排行为 [private/local source not published]
- **证据后的错误值得优先区分。** GRPO 在 14 个漏关键证据前缀的 56 条自然续写中，18 条终答错误，12 条后来覆盖过证据代理区。复算有 10/14 个前缀至少采到一次覆盖且答对的路线，只有 3/14 个自然续写组同时存在对和错。小样本来自审查子集，组规模是 4，不能外推为正式 GRPO 的组率。17 号柜台被 16 号替代是具体绑定错误，其他几何命中仍需检查送入像素是否足以读值。 配对汇总 [private/local source not published] · 逐槽位表 [private/local source not published] · 逐图案例 [private/local source not published]
- **旧过程信号已有负面先例。** G1 的读数过程分上升，E1 严格正确只比 GRPO 多 1/2208 且多裁图。旧 L2 的规则提取覆盖窄，结构上也存在同终局缺少可用差异的问题。G3/G4 分别与折扣目标、TCR 共改，不能独立归因于 PBRS。导师曾建议按题目目标覆盖及接近度定义奖励，并指出已找到目标后继续扫图会误获新颖性奖励。 [旧方法审查](opo-verifier-20261109/REPORT.zh.md) · 现行臂定义 [private/local source not published] · 导师原话 [private/local source not published]

## 先跑什么与如何接入 GRPO

**共同条件。** 冻结同一 SFT 起点、任务奖励和裁图协议。设严格终答 $`Y\in\{0,1\}`$。比较时核对实际图像输入、组准入、无效终止与损失归约。报告严格正确率、成本前沿、恢复与冗余行为，以及每个信号实际覆盖多少题、在哪一轮非零。统计按原图家族聚类，探针、补采、回退与预填充均计成本。

### 逐轮 PBRS 作为通用对照

内部轮次使用一个冻结的历史势 $`\Phi(h_t)`$。首选可在闭集题上用同一被测模型的金标作答读出，或少量即时作答采样加规则验真。它衡量当前历史的可作答性。选项分数与真实续行准确率先做离线校准，多步恢复另由固定策略和预算下的真实续写测。严格零额外前向时，势的另一个候选是数据已有确切目标区域上的累计几何量，需按可测子集单列。没有可靠标记的题可对整条轨迹使用 $`\Phi=0`$，并报告这个覆盖缺口。几何势只承诺量到几何。

```math
r'_t=r_t+\alpha[\Phi(h_{t+1})-\Phi(h_t)],\qquad
G'_t=Y-\alpha\Phi(h_t).
```

取 $`\gamma=1`$，所有任务终态势为零，起点也置零便逐轨得到 $`\sum_t r'_t=Y`$。工具预算导致的合法终止与系统截断要按同一任务定义处理。若接回整轨 GRPO，组中心化会消掉共同平移。逐轮剩余回报才把势送入各轮 actor 系数。对照是原 GRPO，以及同一逐轮接口下 $`\alpha=0`$ 和非零。先用固定批次核对零系数、组准入和 assistant mask，再比较自然输出。势只读动作前历史时，在理想线性 on-policy 梯度中相当于状态基线。原目标保持的定理不能外推成有限步 clipped GRPO 更新保持。对于从同一前缀发出的两个框，动作前势相同，这一项没有新增的框排序。 [PBRS 独立推导](classical-objects-20261109/reports/02-potential-shaping.review.zh.md) · 现有逐轮接口交接 [private/local source not published]

### 两个可核对事实如何组合

先从已有多区域题挑一小批读数比较或求和题。题目明确指 A、B，两处的正确值能从现有结构化标记或少量人工核对得到，且程序 $`f(v_A,v_B)`$ 能复算原题金标。已有同图区域索引只用于找题。以图像家族划分训练来源与诊断留出。对同一冻结模型做两组对照：

1. 从同一自然历史分叉。一个条件让模型正常选区，另一个在对应工具轮交付经核验、可读且保留对象上下文的目标视图。对齐剩余预算与渲染规格，记下额外开销。此对照只用原题金标，测正确证据交付能救回多少题。
2. 在同样的可读视图里，让模型同时输出两个 `对象→值` 和答案。程序核对身份、值、运算以及选项。如果给定视图后仍失败，比较读值错误、两个值读对却互换对象、两个绑定都对但终答错。若需要进一步区分读取与后续运算，可在这类多事实题上补一个给定正确键值的诊断条件，并提供相同答案空间。 **程序核验的是输出的键值与答案。** 自然轨迹内部采用了哪条推理路线仍需独立证据。

首轮检验固定可读证据时是否仍有可复现的错绑或组合错误，以及同题、同起点、同终答的轨迹里有多少这种可核验的过程差异。如果找齐证据就能救回多数错误，具体切口应转为取证或尺度。如果确实经常读到正确信息却用错对象，首选只在实际到达且标注可核验的状态对正确绑定给局部监督，终答由原 verifier 评分。候选差做动作级 advantage 是同一问题下的另一个独立实现，需要确认差异能归到相应动作。额外过程目标和动作奖励可能改变最优策略集合。 两区域题索引 [private/local source not published] · [证据到决策的旧推导](distilled/2026-11-08_evidence-to-decision-capability-audit.md) · [分层干预与状态监督草案](Pro.md)

### 保留的其他训练方向

| 实际看到的结果 | 一个可独立比较的方向 |
| --- | --- |
| 正确视图能救回，普通采样很少取得 | 在同样的模型与终奖下，把部分 rollout 预算写给一个指向具体缺失证据的短计划。首选固定分配，熵候选留到证明有实际不同的视图之后。 |
| 两个合法兄弟裁图已存在，且冻结模型的金标读出能稳定排对 | 直接比较两张图的作答分数，将组内中心化差只给 `source` 和 bbox token。这个 ELAA 风格的更新是 PBRS 的独立比较，用同一分叉采样做对照。 |
| 同分结果组常有可靠过程差异，但现有过滤丢掉这类组 | 先复算过滤前后的有效组数和更新系数。过程信号已在进入 loss 前消失时，单改 token 权重没有输入。 |
| 正确率有余量且能准确认出证据已够 | 把停止作为准确率和成本的独立对照。严格正确率目标自身允许同样正确但成本不同的策略并存。 |

旧 Idea Spark A（续写重放估计继续成功势）和 B（整轮信用区间）仍是候选。A 先要用直接续写核对跨历史支持与复用成本，B 要证明优于同信息的点估计。两张卡通过了提案流程和有限 CPU 公式检查，效果尚无训练实证。首轮优先试最简单逐轮接口，复杂估计、区间、依赖图保留为有明确缺口时的对照。 [Idea Spark A/B 对照与交付](ivlm-training-two-routes-20261116/COMPARISON.zh.md) · [18 个候选的 OPO 对照审查](opo-verifier-20261109/CARDS.zh.md) · [Groundedness 原文核验](groundedness-20261109/REPORT.zh.md)

## 可粘贴到新会话的任务说明

> 继续 iVLM Agentic RL 研究。请先阅读这份交接和其中的 Phase 1、classical 推导、OPO/ZwZ2、最新 audit。硬约束是全程零 LLM/VLM-as-judge，以 GRPO 或其变体为训练接口，以现有严格终答和确定性记录为主。我们先保留一个纯逐轮 PBRS 对照，同时只找一个具体问题。请检验「证据已可读但跨裁图绑定或组合失败」是否比通用探索更值得优先；给一个能用已有金标和程序验真的小对照。要说明若给齐正确视图就答对、或视图齐全后仍错，分别选择哪个单一训练干预。交付一个问题、一种信号、一个匹配计算预算的证伪实验，注明可用数据与仍未核验的假设。先完成研究设计，新的训练和诊断执行另定。
