# Classical Objects: Independent Derivations

2026-11-09：按用户要求，每个经典对象使用一个全新的 Chrome ChatGPT Pro 对话，允许检索经典原始论文；先形象化原问题，再数值推导，最后判断轻量算法与适用边界。没有实现或实验。

先读 [精确补偿控制变量：逐步讲解](CONTROL_VARIATES_TUTORIAL.zh.md)。这是 Codex 教学推导，数值为教学设定；Pro 原文另存，不能混为实验结果。

| 对象 | 提示词 | 原文 / Codex评审 | 独立网页对话 |
|---|---|---|---|
| 动作相关控制变量与精确补偿 | [01](prompts/01-control-variates.txt) | [原文](raw/01-control-variates.md) · [评审](reports/01-control-variates.review.zh.md) | Pro [private conversation, local only] |
| PBRS 势差构造 | [02](prompts/02-potential-shaping.txt) | [原文](raw/02-potential-shaping.md) · [评审](reports/02-potential-shaping.review.zh.md) | Pro [private conversation, local only] |
| 理性元推理与继续观察/停止 | [03](prompts/03-metareasoning.txt) | [原文](raw/03-metareasoning.md) · [评审](reports/03-metareasoning.review.zh.md) | Pro [private conversation, local only] |
| 合法依赖程序上的 Möbius 分解 | [04](prompts/04-mobius-credit.txt) | [原文](raw/04-mobius-credit.md) · [评审](reports/04-mobius-credit.review.zh.md) | Pro [private conversation, local only] |
| ATMS 支持与撤回维护 | [05](prompts/05-atms-consistency.txt) | [原文](raw/05-atms-consistency.md) · [评审](reports/05-atms-consistency.review.zh.md) | Pro [private conversation, local only] |
| Doob 鞅创新与步骤信用 | [06](prompts/06-doob-step-credit.txt) | [原文](raw/06-doob-step-credit.md) · [评审](reports/06-doob-step-credit.review.zh.md) | Pro [private conversation, local only] |

实时状态见 [manifest.json](manifest.json)。仅提交成功不代表报告完成；须回收完整回复及页面完成证据。

本轮六份均已完成并回收评审。先读[共同挑选用的比较表](SUMMARY.zh.md)，再按需要进入各原文；步骤信用另有[极简手算对照](STEP_CREDIT_EXAMPLE.zh.md)。归档检查 [supporting file retained locally]只验证材料一致性，不验证算法效果。

本轮是 [2026-11-08 两轮报告](../analogy-pro-20261108/README.md) 的新一轮细化：按本次用户偏好改为每个对象独立对话，未向新对话粘贴旧报告或原始项目文件。网页侧是否仍使用账号级记忆无法由“新建对话”完全排除；提示词要求只按当前明确抽象问题建模。

名称匹配的 VLM-PBRS 候选为 [arXiv:2606.27180](https://arxiv.org/abs/2606.27180)。其 ICML 2026 归属与是否就是用户所指文献需单独核实，暂不认定。

[来源核查范围](SOURCE_CHECKS.zh.md) · [会话授权与边界](SESSION.md)。Möbius 报告暂时只能支持分析与覆盖审计，因此追加第六个更直接针对逐步条件期望的独立对象，未重复提交旧问题。

[本轮方法论整理](../methodology/2026-11-09_single-classical-object-independent-modeling.md) · [进度回执](PROGRESS.zh.md)。汇总后停在共同挑选，未实现研究算法、未启动实验。
