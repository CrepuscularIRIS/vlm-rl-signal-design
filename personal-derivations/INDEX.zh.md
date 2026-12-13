# Personal Derivations · 完整研究推导公开归档

**2026-12-13 · 唯一研究主线** [Conditional Continue 与条件化恢复](CONDITIONAL_CONTINUE_RECOVERY_20261213.zh.md)。下文归档保留此前的推导和阶段记录。

**2026-12-01 补充构造：** [信念更新驱动的 Conditional Continue（清晰度场、认知信念、同前缀信用与Physical-LCA）](BELIEF_CONDITIONED_CONTINUE_20261201.zh.md)。

**2026-11-30 EST**。来源为原工作区 personal-derivations/，含 11月8–14日的完整个人推导和之后追加的11月16/19日衍生研究框架。历史公式、方案分歧、原始咨询文本、评审和未完成状态按原目录保留；不因当前实验失败而覆盖原推导。

**主阅读入口（完整连续正文，不需逐篇查阅）：** [个人推导综合正文：发现、定理、公式、反例及训练设计](CORE_DERIVATIONS.zh.md)。

**详细复盘：** [Condition Continue 设计复盘、G03/G07、两项训练失效风险及门控设计核查表](CONDITION_CONTINUE_RETROSPECTIVE_20261130.zh.md)。对应数据：[两项实验和LOO](../results/condition_continue_two_experiments_20261130/REPORT.zh.md) · [Behavior Testbeds](../results/behavior_testbeds_20261130/REPORT.zh.md)。当前复盘不是新方法已验证；无新实验。

## 1. 理论核心（全部31项，不只选择当前相关条目）

- [G01–G31 原始附录](game-potential-credit-20261114/APPENDIX_A_31_objects.zh.md) · [31项原始登记JSON](groundedness-20261109/claims/) · [31项第一轮soundness](groundedness-20261109/soundness/) · [二轮复核](groundedness-20261109/rechecks/)
- [11-14 势能/博弈推导总报告](game-potential-credit-20261114/REPORT.zh.md)：PBRS条件、组博弈及GRPO、31对象。
- [G03 WLU（Fable 5.2挑选）](game-potential-credit-20261114/FABLE52_PICK.zh.md) 与 [G07 精确补偿控制变量（另一份挑选）](game-potential-credit-20261114/FABLE_PICK.zh.md)：并存，不以历史模型判断代替实测。
- [两阶段决策分解草案（11-15）](game-potential-credit-20261114/DESIGN_decision_split_20261115.zh.md) · [QS候选计划](game-potential-credit-20261114/PLAN_QS_credit_20261114.zh.md) · [PBRS来源核查](game-potential-credit-20261114/PAPERS_PBRS_VERIFIED.zh.md)
- [认证/groundedness 总报告](groundedness-20261109/REPORT.zh.md) · [评分矩阵](groundedness-20261109/GROUNDING_MATRIX.zh.md) · [核心保留对象](groundedness-20261109/CORE.zh.md)

## 2. 全部个人推导系列（按原目录）

| 系列 | 入口 | 内容 |
|---|---|---|
| 11-08 初始个人推导 | [distilled](distilled/README.md) · [原始研究文本](raw/README.md) | 七个问题的推导、证据与可检验边界 |
| 11-08 Classical Analogy | [汇总](analogy-pro-20261108/SUMMARY.zh.md) · [目录](analogy-pro-20261108/README.md) | 两轮经典对象迁移；决策短计划、支持撤回、成本与理论 |
| 11-09 Classical Objects | [汇总](classical-objects-20261109/SUMMARY.zh.md) · [教程](classical-objects-20261109/CONTROL_VARIATES_TUTORIAL.zh.md) | 六个独立经典对象与反例 |
| 11-09 Cross-domain Evidence | [汇总](cross-domain-evidence-pro-20261109/SUMMARY.zh.md) · [校正](cross-domain-evidence-pro-20261109/reviews/ERRATA.zh.md) | 多领域信用、潜势、探索、一致性证据 |
| 11-09 Matched Prefix | [三报告汇总](matched-prefix-pro-20261109/SUMMARY.zh.md) · [评审](matched-prefix-pro-20261109/REVIEW.zh.md) | 门控与分支执行分解，探索/能力耦合，嵌套信用方差 |
| 11-09 Fable Review | [报告对照](fable-review-20261109/COMPARISON.zh.md) · [完整独立重审](fable-review-20261109/README.md) | 中英原报告与完整31项问题；非独立实验 |
| 11-09 OPO Verifier | [报告](opo-verifier-20261109/REPORT.zh.md) | 局部观测与过程反馈近邻 |
| 11-10 主线 | [主线和Q_S草案](MAINLINE_20261110.zh.md) · [问题回看](Casual.md) · [重构意见](Pro.md) · [研究问题](Questions.md) | 历史决策及分层分析 |
| 11-14 Game/Potential | [总报告](game-potential-credit-20261114/REPORT.zh.md) · [G01–G31](game-potential-credit-20261114/APPENDIX_A_31_objects.zh.md) | 全部对象、相反候选、理论与实现边界 |
| 11-16 iVLM exploration | [Phase0/1诊断](ivlm-exploration-bottleneck-20261116/PHASE01_REVIEW.zh.md) · [边界](ivlm-exploration-bottleneck-20261116/DIAGNOSTIC_BOUNDARIES.zh.md) | 采样及信用瓶颈分析 |
| 11-16 iVLM two routes | [比较](ivlm-training-two-routes-20261116/COMPARISON.zh.md) · [状态](ivlm-training-two-routes-20261116/STATUS.md) | 两条路线与独立来源复核 |
| 11-19 CAVE credit | [入口](cave-credit-20261119/README.zh.md) | 证据归因及主线缺口 |
| PBRS inverse design | [入口](pbrs-inverse-design/README.zh.md) | 势函数逆向设计 |
| 11-19 reward shaping | [文献分析](reward-shaping-entry-20261119/CODEX_LITERATURE_BRIEF.zh.md) | 奖励塑形入口 |
| 方法论 | [方法论总入口](methodology/README.md) · [经典理论Recall手册](methodology/2026-11-09_classical-theory-recall-playbook.zh.md) | 研究问题、理论映射、识别和审查，而非训练结果 |

其他根目录记录：[冻结视觉优先级](FROZEN_VISION_BINDING_PRIORITY.zh.md) · [无Judge研究交接](IVLM_NO_JUDGE_RESEARCH_HANDOFF.zh.md) · [原始索引](README.md) · [对齐推导（公开分析摘录）](LARK_ALIGNMENT_20261110.zh.md)。

## 3. 公开归档范围与核验

原目录564个文件。公开370个实质推导及支持文件，含159个Markdown、全部31项原始JSON；175个文件字节完全一致，195个按公开需要规范数学排版、私人链接、机器路径、私会原文节选或未公开附件引用。9个未公开Markdown是复制的内部上下文/会谈快照，非独立推导；另外未发布原网页逐帧证据、浏览器HTML/截图、会话身份、重复PDF/Word导出、第三方论文PDF/全文及中间执行日志。个人报告的完整文字公式版本保留。原本地目录不修改。

- [完整文件级映射及原始/公开SHA-256](ARCHIVE_MANIFEST.json)：原564条均列明，未公开194个的原因明示，避免把公开学术推导等同原始浏览器取证包。历史子目录的校验和是原始材料的来源凭据；公开规范文本用本归档清单的 published_sha256 核对。
- 31条原始登记均字节一致；历史报告及选案推导保留。Markdown 的数学定界符已按 GitHub MathJax 兼容格式统一；本地原始文本不变。
- 本归档只保存历史论证、来源、已做及未做的界线；数学模型和 toy 数字不代表真实VLM训练结果或已经证明新颖性。公共链接不能访问的附件仍留本地。
