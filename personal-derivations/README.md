# Personal Derivations

个人推导与方法论积累。以聊天原文为基础，逐步沉淀后续可能的研究思路、切入点和可复用方法。

**后续工作入口：** [从经典理论Recall到轻量算法：头脑风暴与流程手册](methodology/2026-11-09_classical-theory-recall-playbook.zh.md)。汇总本轮问题演进、Group→Game／PBRS核心、三个瓶颈、17类经典对象、细步推导与文献/groundedness收敛；配有[单对象卡片](methodology/templates/classical-object-card.zh.md)和[Pro提示词组](methodology/templates/pro-classical-recall-prompts.zh.md)。

**经典建模质量标准：** [2011年前高质量A会优先、奠基期刊保留、原问题与关键构造深读](methodology/2026-11-09_classical-theory-recall-playbook.zh.md#42-高质量经典建模的显式要求)。已同步到对象卡与Pro提示词，含1996–1999年经典来源示范及实际核查层级。

**独立重想与排序：** 交给Claude Fable 5.2的完整提示词：[中文版](fable-review-20261109/PROMPT.zh.md)／[English](fable-review-20261109/PROMPT.en.md)，自包含主要推导、全部31条登记及近邻文献线索，允许推翻此前势函数路线的优先级；[原文来源地图](fable-review-20261109/SOURCE_MAP.zh.md)供有本地访问的环境深读。仅已准备，尚未调用模型。

**用户补充报告后的对照：** [Fable与Independent Reassessment的区别及权衡](fable-review-20261109/COMPARISON.zh.md)。共同方向为同前缀LOOK/STOP真实续写；分列补跑/分层采样、Level I/II和两层信用，不将报告一致当作项目验证。

**沿共同方向的经典重构：** [匹配前缀真实续写的三个独立Pro对话](matched-prefix-pro-20261109/README.md)，分别推导局部门控信用、探索与能力的学习循环、两层crop/答案信用及计算预算。按用户确认的方向授权；完成状态见该目录回执。

## 目录

| 目录 | 保存内容 |
|---|---|
| [raw/](raw/) | 聊天记录原文、原始导出文件及来源说明 |
| [distilled/](distilled/) | 从原文中提炼的问题、推导、候选思路与切入点 |
| [methodology/](methodology/) | 用户自己的方法论，以及经讨论逐步形成的可复用原则 |

目录与文件名使用英文；正文沿用材料本身的语言。

## 网页 Pro 类比工作包

[经典理论重构：2026-11-08](analogy-pro-20261108/README.md)已完成两轮8份网页Pro报告，覆盖14个细问题，保存提示词、完整原文、完成回执与分别评审。见[跨题汇总](analogy-pro-20261108/SUMMARY.zh.md)与[后续图解问题](analogy-pro-20261108/NEXT_DERIVATIONS.zh.md)；未进入实现或实验。

[经典对象的独立推导：2026-11-09](classical-objects-20261109/README.md)：六个独立 Pro 对话均已回收评审，允许原始文献检索。从[精确补偿控制变量逐步讲解](classical-objects-20261109/CONTROL_VARIATES_TUTORIAL.zh.md)开始，另有[共同挑选比较表](classical-objects-20261109/SUMMARY.zh.md)和[步骤信用小例子](classical-objects-20261109/STEP_CREDIT_EXAMPLE.zh.md)；未实现研究算法、未实验。

## 后续整理方式

[OPO 对照与 18 个候选的 Verifier 审核：2026-11-09](opo-verifier-20261109/README.md)：回看已有探索/信用设计、实际实现与历史 E1，按主张分别保留、暂缓或给出反例；包含来源哈希、原子主张和已有日志重新聚合。没有启动新训练或 Pro。

**后续纠偏与当前筛选入口：** [全部个人推导的Groundedness门：2026-11-09](groundedness-20261109/README.md)。完整覆盖24份源文，将31个条目隔离审核；以Group→Game／势函数构造为固定核心，分列建模保留、机械PASS/CHECK与教学/负对照。上一轮C11不作整条PBRS路线的淘汰依据。

1. 先将提供的聊天记录完整放入 `raw/`，保留角色、顺序、公式、代码和原有措辞。只有片段时，明确标记覆盖范围，不称为完整记录。
2. 在 `distilled/` 建立对应笔记，链接原文并标记具体轮次、段落或原文已有的定位信息。区分用户原始想法、助手提出的延伸和整理者的解释。
3. 提炼时保留关键推导链、前提、分歧与未解问题；列出可能的研究切入点、竞争解释、可证伪预测及最小区分检验。信息不足时明确留空或标记未知。
4. 将可复用的方法与原则整理到 `methodology/`，注明来源、适用条件和局限。后续修订保留与旧版本的关系。
5. 每次增加材料时更新下方索引。原文不因蒸馏而被覆盖；纠错和补充放在单独说明或新版本中。

候选思路不代表已验证的方法，也不代表已获实验执行授权。观察、假设、预测与实际结果分别记录；尚未进行文献核查的想法不作新颖性结论。

建议命名：`YYYY-MM-DD_topic`；同日同主题可追加序号。聊天原文保留原始格式，整理笔记使用 Markdown。

## 材料索引

| ID | 日期 | 主题 | 原文 | 蒸馏 | 方法论 | 状态 |
|---|---|---|---|---|---|---|
| PD-001 | 2026-11-08（收录） | 信息状态转移、Group → Game 与问题优先推导 | [原文](raw/2026-11-08_group-game-state-transitions.txt) · [来源](raw/2026-11-08_group-game-state-transitions.source.md) | [思路与切入点](distilled/2026-11-08_group-game-state-transitions.md) | [方法论草案](methodology/2026-11-08_problem-first-derivation.md) | 已归档与蒸馏；条件性代数复核；未实验 |
| PD-002 | 2026-11-08（收录） | 时间尺度、依赖与引用图、经典信用分配路线 | [原文](raw/2026-11-08_temporal-credit-evidence-graphs.txt) · [来源](raw/2026-11-08_temporal-credit-evidence-graphs.source.md) | [思路与切入点](distilled/2026-11-08_temporal-credit-evidence-graphs.md) | [方法论补充](methodology/2026-11-08_relations-before-credit.md) | 已归档与蒸馏；有限来源核对；未实验 |
| PD-003 | 2026-11-08（收录） | 有成本探索、VOI、暂定假设与停止 | [原文](raw/2026-11-08_cost-aware-exploration-voi.txt) · [来源](raw/2026-11-08_cost-aware-exploration-voi.source.md) | [思路与切入点](distilled/2026-11-08_cost-aware-exploration-voi.md) | [方法论补充](methodology/2026-11-08_decision-value-before-exploration.md) | 已归档与蒸馏；有限来源核对及手工反例；未实验 |
| PD-004 | 2026-11-08（收录） | 可靠状态更新、证据依赖与信念修正 | [原文](raw/2026-11-08_reliable-belief-updates-evidence-dependence.txt) · [来源](raw/2026-11-08_reliable-belief-updates-evidence-dependence.source.md) | [思路与切入点](distilled/2026-11-08_reliable-belief-updates-evidence-dependence.md) | [方法论补充](methodology/2026-11-08_evidence-aware-revision.md) | 已归档与蒸馏；有限来源核对及代数复核；未实验 |
| PD-005 | 2026-11-08（收录） | 决策相关 Surrogate、Value Equivalence 与轻量评价信号 | [原文](raw/2026-11-08_decision-relevant-surrogates-value-equivalence.txt) · [来源](raw/2026-11-08_decision-relevant-surrogates-value-equivalence.source.md) | [思路与切入点](distilled/2026-11-08_decision-relevant-surrogates-value-equivalence.md) | [方法论补充](methodology/2026-11-08_minimal-models-explicit-guarantees.md) | 已归档与蒸馏；有限来源与定义核对；未实现或实验 |
| PD-006 | 2026-11-08（收录） | Evidence-to-Decision Gap、Harness 与能力归因 | [原文](raw/2026-11-08_evidence-to-decision-capability-audit.txt) · [来源](raw/2026-11-08_evidence-to-decision-capability-audit.source.md) | [思路与切入点](distilled/2026-11-08_evidence-to-decision-capability-audit.md) | [方法论补充](methodology/2026-11-08_audit-access-attribution-and-signal-effect.md) | 已归档与蒸馏；代数及有限来源/代码核对；未实验 |
| PD-007 | 2026-11-08（收录） | 理论重构、U-statistics、鞅与局部信用可识别性 | [原文](raw/2026-11-08_theory-to-estimator-identifiability.txt) · [来源](raw/2026-11-08_theory-to-estimator-identifiability.source.md) | [思路与切入点](distilled/2026-11-08_theory-to-estimator-identifiability.md) | [方法论补充](methodology/2026-11-08_reframing-must-yield-testable-properties.md) | 已归档与蒸馏；条件性代数复核及有限来源核对；未实验 |
| PD-008 | 2026-11-08（启动） | 经典原问题、结构映射、辅助信号与轻量性 | [Pro原文/提示词/回执](analogy-pro-20261108/README.md) | [两轮汇总](analogy-pro-20261108/SUMMARY.zh.md) | [两轮建模工作法](methodology/2026-11-08_classical-theory-modeling-workflow.md) | 两轮8份已回收评审；来源分级；未实现或实验 |
| PD-009 | 2026-11-09 | 单一经典对象、独立建模与图解推导 | [六份Pro原文/提示词/回执](classical-objects-20261109/README.md) | [比较汇总](classical-objects-20261109/SUMMARY.zh.md) · [控制变量讲解](classical-objects-20261109/CONTROL_VARIATES_TUTORIAL.zh.md) | [独立对象建模法](methodology/2026-11-09_single-classical-object-independent-modeling.md) | 六份已回收评审；未实现研究算法、未实验 |
| PD-010 | 2026-11-09 | OPO × 探索/信用：18 个候选逐项审核 | [原论文/仓库快照与来源](opo-verifier-20261109/README.md) | [筛选报告](opo-verifier-20261109/REPORT.zh.md) · [逐项证据卡](opo-verifier-20261109/CARDS.zh.md) | [原子主张与判定门禁](opo-verifier-20261109/audit.json) | 已完成定制静态审核与历史日志聚合；未运行新模型或实验 |
| PD-011 | 2026-11-09 | 全部Pro/个人推导的groundedness：势博弈核心与三类构件 | [24份源文覆盖](groundedness-20261109/sources/COVERAGE.zh.md) | [筛选结论](groundedness-20261109/REPORT.zh.md) · [31项独立审核](groundedness-20261109/GROUNDING_MATRIX.zh.md) | [核心推导与后续要求](groundedness-20261109/CORE.zh.md) | Groundedness阶段；建模核心保留、机械判决另列；未训练 |
| PD-012 | 2026-11-09 | 跨领域agent训练正反证据：group/game、信用、探索与观察一致性 | [四份Pro原文/提示词/回执](cross-domain-evidence-pro-20261109/README.md) | [跨题汇总](cross-domain-evidence-pro-20261109/SUMMARY.zh.md) · [Codex评审与校正](cross-domain-evidence-pro-20261109/reviews/ERRATA.zh.md) | [训练/推理/理论与迁移分账](cross-domain-evidence-pro-20261109/SUMMARY.zh.md) | 四份已回收评审；40张核心卡含跨题重复；13项独立来源核读；未实验 |
| PD-013 | 2026-11-09 | 本轮头脑风暴与经典理论Recall工作法总整理 | [既有材料来源导航](methodology/2026-11-09_classical-theory-recall-playbook.zh.md#10-来源与归档入口) | [流程、对象地图与三个小例子](methodology/2026-11-09_classical-theory-recall-playbook.zh.md) | [单对象卡](methodology/templates/classical-object-card.zh.md) · [Pro提示词组](methodology/templates/pro-classical-recall-prompts.zh.md) | 汇总与待用模板；未新增模型调用、审核或实验 |
| PD-014 | 2026-11-09 | Claude Fable 5.2独立重审：建模、势函数近邻与候选排序 | [中文主要推导及31项登记](fable-review-20261109/PROMPT.zh.md) · [English](fable-review-20261109/PROMPT.en.md) · [完整原文定位](fable-review-20261109/SOURCE_MAP.zh.md) | [使用说明](fable-review-20261109/README.md) | 要求独立排序、实质覆盖比较与前两名完整重推 | 中英文完整提示词已准备；未调用Claude，未产生新判决或实验 |
| PD-015 | 2026-11-09 | 两份重审报告的共同方向与实质分歧 | [用户提供的两份报告](fable-review-20261109/README.md#用户提供的报告与当前对比) | [对比与权衡](fable-review-20261109/COMPARISON.zh.md) | 分离估计器、训练动力学与保证；Level II条件性数学复核 | 已比较；原报告未改；新Pro未提交；未实现或实验 |
| PD-017 | 2026-11-10 | 全目录主线整理与“现在作答价值”方法草案 | — | [主线整理](MAINLINE_20261110.zh.md) | 主线问题 / Fable 拆解 M1–M4 / 势函数＝路线比较＝baseline | Claude 建议；未查重、未实现、未实验 |
| PD-016 | 2026-11-09启动；11-10完成 | 匹配前缀真实续写的经典建模 | [三个新Pro对话与提示词](matched-prefix-pro-20261109/README.md) | [三份汇总](matched-prefix-pro-20261109/SUMMARY.zh.md) · [Codex评审](matched-prefix-pro-20261109/REVIEW.zh.md) | 原问题→关键构造→精确映射→手算反例→轻量算法 | 三份已完成回收；条件性解析复核；未实现或实验 |

此目录于 2026-11-08 建立。索引日期如无特别说明为收录日期；原始对话日期另见来源记录。
