# Personal Derivations · Groundedness Gate

2026-11-09，按用户纠偏，以 Group→Game→势函数构造为核心，筛选此前全部Pro与个人推导原文。

- [结论、纠偏与核心保留池](REPORT.zh.md)
- [Group→Game与PBRS核心推导](CORE.zh.md)
- [31项逐项矩阵、两轮判决与源文定位](GROUNDING_MATRIX.zh.md)
- [24份源文的完整覆盖说明](sources/COVERAGE.zh.md)
- [机械门聚合JSON](soundness_gaps.json) · [作者侧建模选择](selection.json)
- 结构、规则、源文与版本校验 [supporting file retained locally]
- 数学小例子回执 [supporting file retained locally]

31项包括一个原Pro已否定命题的负对照、一个教学图景集合；不是31个独立创新算法。原始聊天与Pro回答保持不变，伴随稿不算独立证据，中断/修订版本分别记录。

流程采用Open Scientist的soundness阶段：每项fresh验证席，只给独立claim、目标、代码地图；不提供项目跑分或旧判决。CHECK补一次代码/文献材料后重新隔离审查。模型按项目映射使用6.1 Sol；原始输出保存在 `soundness/` 和 `rechecks/`，不由主会话改分。

用户认可的**建模核心**与**机械门PASS**分列：一个经典模型已成立，不代表其完整GRPO适配、学习入口与覆盖份额已经指定；CHECK应变成推导要求，不自动淘汰。机械资格不扩展ICML实验授权。

仅运行groundedness阶段。没有完成/声称完整IdeaSpark phase0–4、质量收据流程或算法效果验证；没有网页Pro新调用、训练、GPU或CC执行。旧E1结果没有被用来给本轮idea打分。

可复查构建：`build_intake.py`准备作者输入；`build_supplements.py`准备一次盲材料补充；`evidence/check_core.py`核对有限算术；`aggregate.py`只聚合、不改判决。勿将重新准备输入误当重新执行模型审查。
