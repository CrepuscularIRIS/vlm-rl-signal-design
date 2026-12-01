# Cross-domain Training Evidence · Web Pro

2026-11-09。按用户要求，在已登录 Chrome 的四个独立 Pro 对话中查找 coding、web、search/tool agent 的训练正反证据，补充此前groundedness审核的跨领域实证依据。

| 主题 | 对话 | 提示词 |
|---|---|---|
| 势博弈／PBRS／辅助信号保持性 | 网页 [private conversation, local only] | [01](prompts/01-potential.txt) |
| 步骤信用与条件估计 | 网页 [private conversation, local only] | [02](prompts/02-credit.txt) |
| 探索、完整短计划与停止 | 网页 [private conversation, local only] | [03](prompts/03-exploration.txt) |
| 领域通用观察／状态更新一致性 | 网页 [private conversation, local only] | [04](prompts/04-consistency.txt) |

**四份报告均已完成回收与Codex评审。** 先读[跨题汇总](SUMMARY.zh.md)，再按主题读原文；共40张核心证据卡，跨题有重复。当前状态以 [manifest.json](manifest.json) 为准。提交、生成中、完整回答回收和独立文献复核分别记录，不能混称完成。

输出位置：`raw/` 保存网页原文，`reviews/` 保存Codex的阅读与复核，`evidence/` 保存实际完成状态与网页证据；最终跨题汇总在 `SUMMARY.zh.md`。

本轮只发送新写的非敏感研究问题，没有上传仓库文件、旧评审、E1或训练日志。Pro报告是文献咨询结果；作者论文的结果也不等于本项目复现。没有新训练或GPU执行。

## 完整产物

| 主题 | 原文 | Codex评审 | 完成截图 |
|---|---|---|---|
| 势博弈/PBRS | [原文](raw/01-potential.md) | [评审](reviews/01-potential.zh.md) | 截图 [supporting file retained locally] |
| 步骤信用 | [原文](raw/02-credit.md) | [评审](reviews/02-credit.zh.md) | 截图 [supporting file retained locally] |
| 探索/停止 | [原文](raw/03-exploration.md) | [评审](reviews/03-exploration.zh.md) | 截图 [supporting file retained locally] |
| 观察一致性 | [原文](raw/04-consistency.md) | [评审](reviews/04-consistency.zh.md) | 截图 [supporting file retained locally] |

另见[上轮检索范围](PREVIOUS_SEARCH_SCOPE.zh.md)、13项独立来源核读 [supporting file retained locally]、[数值与版本校正](reviews/ERRATA.zh.md)、结构验收 [supporting file retained locally]。`.partial.*`与`.progress.*`是生成过程快照，完整交付以`raw/`和`.complete.*`为准。
