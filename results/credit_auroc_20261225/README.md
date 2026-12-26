# 视觉智能体的信用分配实验与 AUROC 总表

2026-12-25 · 归档已有实验，没有新增训练

**[逐项速查 · 每种测试的一句话、公式、结果和适用范围](FINDINGS.zh.md)**　[23 个历史来源与 45 个 SFT 来源](SOURCES.zh.md)

| 想知道什么 | 最直接的证据 | 判断 |
|---|---|---|
| 哪些位置容易出现分歧？ | 旧 B51 提案上，不确定性 U 判真图与换图结果不同为 .806，真图自身切半也有 .832 | 能筛出容易波动的位置，尚未隔离出视觉引导 |
| 前刀帮忙还是误导？ | SFT 九榜换图后自然续裁，U 判有无分歧 .664，去平后判方向 .543 [.444, .638] | 正负方向未稳定识别 |
| 哪些刀可能被错罚或错奖？ | 同一九榜面板，失败中疑似错罚 .751，成功中疑似错奖 .521 | 失败组值得抽查，成功回拨没有相同证据 |
| 哪一刀带来答案证据？ | 九榜 G 判当前可答 .859，ΔG 判当刀强答改善 .621 | 当前状态和进展可测，前刀的因果贡献仍待验证 |

**从问题找实验**　[低清首图、后刀似然差与回拨手算](LOGP.zh.md) · [SFT 九榜](method/sft_latest_auc_20261225/REPORT.zh.md) · [Full 与 Latest](method/latest_auc_20261225/REPORT.zh.md) · [74 个问题与处理记录](method/ISSUE_LOG_20261225.zh.md) · [300 份原文目录](CATALOG.md)

**结论**　SFT 的 Gold 可以识别当前可答性。加入后刀增益后，等裁数条件下首刀分数对路径成败的排序从 0.519 提升到 0.595，单用第二刀正增益为 0.617。这个差异不能证明前刀促成了后刀收益。低清干预的对数概率差及其与正增益的乘积均有离线结果。根据该差值决定是否回拨 25% 的完整训练尚未做过。

## 一、按实验版本查数据

| 范围 | 行数 | 原始报告与协议 | 查表 |
|---|---:|---|---|
| 历史构造，23 个来源 | 11,286 | [可靠性与用法](method/RELIABLE_AUROC_20261224.zh.md) · [标签与构造清单](method/gold_echo_20261224/INVENTORY.zh.md) | [历史 CSV](method/gold_echo_20261224/historical.csv) |
| 同一批历史项目的 Latest 对照 | 11,286 | [报告](method/latest_auc_20261225/REPORT.zh.md) · [协议](method/latest_auc_20261225/PROTOCOL.zh.md) · [状态计数](method/latest_auc_20261225/coverage_counts.csv) | [对照 CSV](method/latest_auc_20261225/coverage.csv) · [离线查询](method/latest_auc_20261225/AUROC.html) |
| 强答与自然续裁、重选等补充项 | 24,524 | [构表程序](method/latest_auc_20261225/supplement.py) · [配对覆盖](method/latest_auc_20261225/supplement_counts.csv) | [补充 CSV](method/latest_auc_20261225/supplement.csv) · [离线查询](method/latest_auc_20261225/supplement.html) |
| SFT × Latest，九榜与辅助面板 | 118,601 | [报告](method/sft_latest_auc_20261225/REPORT.zh.md) · [协议](method/sft_latest_auc_20261225/PROTOCOL.zh.md) · [覆盖及未测项](method/sft_latest_auc_20261225/COVERAGE.zh.md) | [索引 CSV](method/sft_latest_auc_20261225/index.csv) · [离线查询](method/sft_latest_auc_20261225/AUROC.html) |

下载仓库后在浏览器本地打开 HTML，可按面板、标签和分数筛选。大表超过 GitHub 预览范围时，下载原文件即可。CSV 保留原始精度，展示页面会四舍五入。四表有重叠，行数不能相加当作独立实验。

- 历史对照含 10,155 行 Latest、567 行沿用固定终局、552 行历史归档、12 行输入相同。未重测的旧项没有冒充新读数。
- SFT 索引的 45 个来源有 116,382 行可计算数值，其余 2,219 行保留缺值。汇总表按可估计榜等权，单项的样本、正例、图族、配对和区间在原表中。查分时需同时看标签、读者、动作来源和分层。
- SFT 主面板在 8,296 题的旧九榜清单按每榜 48 题抽样。432 题、415 图族、3,456 条自然路径，另有 15,068 次强答和 3,416 条自然干预后缀。与另行发布的 8,548 题新九榜、整榜 RL 评测分开使用。

![同一道题、相同总裁数的时序分析](method/sft_latest_auc_20261225/timing.png)

## 二、按研究问题查方法

| 问题 | 读法与主要对照 | 详细实验 |
|---|---|---|
| A、B、C 的定义和演变 | 终局信息、归属与真实更新分开 | [信用构造](ideaspark_run/vlm-agent-credit-loss/CREDIT_AC.zh.md) · [阶段交接](ideaspark_run/vlm-agent-credit-loss/ABC_HANDOFF.zh.md) · [74 项表](method/ISSUE_LOG_20261225.csv) |
| 当前是否能答对，是否会继续 | Gold、Commit、Horizon 与预算 | [七类读出](method/probe_suite_20261218/REPORT.zh.md) · [同题 G8](method/horizon_g8_20261218/auc/REPORT.zh.md) · [三类读数](method/three_readouts_20261218/REPORT.zh.md) · [受控命中](method/sft_latest_auc_20261225/control_auc.csv) |
| 哪一刀带来证据 | ΔG、对数差、赔率、熵、Brier、JS、模板、文字和像素 | [逐刀复测](method/action_likelihood_20261221/retest/REPORT.zh.md) · [Caption](method/caption_auc_20261221/REPORT.zh.md) · [九榜强答](method/sft_latest_auc_20261225/nine_auc.csv) · [有效强答对照](method/sft_latest_auc_20261225/forced_valid_auc.csv) |
| 探索的成败信息在哪里 | 视觉塔、Hidden State、H/X/U/T/P/G、计划和坐标、Δlogp | [视觉](method/visual_sibling_20261222/REPORT.zh.md) · [隐状态](method/hidden_sibling_20261222/REPORT.zh.md) · [同位置六核](method/choice_kernel_20261222/TABLES.zh.md) · [共同计划](method/bbox_plan_20261222/REPORT.zh.md) · [SFT 留对复核](method/sft_latest_auc_20261225/kernel_auc.csv) |
| 是否利用了上张图 | 固定实际第二刀请求，改变首刀清晰度，按字段重算似然 | [手算](LOGP.zh.md) · [原始报告](method/action_likelihood_20261221/REPORT.zh.md) · [七种组合](method/delay_logp_lookup_20261225/summary.csv) |
| 改变观察会怎样 | 首刀引导、稀疏分支、强答和自然续裁、独立分半 | [152 图族](ideaspark_run/condition-continue-credit/behavior_testbed/next_action_20261222/expand152/REPORT.zh.md) · [稀疏分支](method/sparse_fork_20261222/REPORT.zh.md) · [自然续裁](method/gold_echo_20261224/REPORT.zh.md) · [最新换图](method/sft_latest_auc_20261225/fork_auc.csv) |
| 能否找出疑似误奖、误罚 | 绝对敏感性、正负方向、成功和失败分开，原位和重选分开 | [不确定性](method/uncertainty_credit_20261224/SCORE.zh.md) · [位置实验](method/gold_location_20261224/REPORT.zh.md) · [200 位置](method/sft_latest_auc_20261225/paired_auc.csv) · [重选 226 位置](method/sft_latest_auc_20261225/reselected/paired_auc.csv) · [噪声复核](method/sft_latest_auc_20261225/noise.csv) |
| 是否要回拨、回拨多少 | Immediate、Delay、Positive、Signed、固定门控、回波、同题置换和等长度对照 | [延迟归属](method/delay_credit_auc_20261222/REPORT.zh.md) · [交叉读分](method/evidence_return_20261224/METHOD.zh.md) · [正增益](method/positive_evidence_20261224/AUROC.zh.md) · [时序对照](method/sft_latest_auc_20261225/timing_control.csv) |
| 训练中实际改变什么 | B0、I51、D51、Positive Delay，B5 与 B11 分开 | [训练回顾](method/rl_review_20261224/REPORT.zh.md) · [I51/D51](../pair_credit_51_20261224/REPORT.zh.md) · [Positive Delay](../positive_delay_b5_20261225/REPORT.zh.md) · [观察价值](method/observation_values_20261225/REPORT.zh.md) |

## 三、原文与复核

[逐文件来源与 SHA-256](FILES.csv) · [原文 ZIP](DOCUMENTS.zip) · [原文哈希对照](DOCUMENTS.csv) · [复核程序](verify.py) · [完整性清单](SHA256SUMS)

在本目录执行 `python verify.py`，只需 Python 标准库。程序检查完整性，沿四份索引定位到 124 个不同的来源文件，核对 225,486 个 CSV 分数字段，另有 516 处 JSON 引用核对源文件哈希。四张总表和 124 个来源文件与本地逐字节一致。另查两臂各 51 步的实际回拨参数和七组历史通过率。该检查没有重新生成轨迹或重估置信区间。

- 原文 ZIP 保留原目录与原始链接，包括仅在实验机器存在的参考项。300 份文档中 278 份原样保留，22 份替换了机器路径或主机标识。网页阅读版另将未发布的附件标为本地材料。不同日期的计划、阶段报告和最终回执均保留，遇到状态变化请按日期及回执判断。
- 研究脚本保留原方法与统计口径。原始图片、题面、模型权重、完整训练输入和运行环境不随库发布。12 份辅助明细的题面或长文本字段做了隐藏，保留原行次与分数。九榜样本索引保留题号及排重信息。示例后缀只保留结构化结果。训练回执只取 step 和 gf 字段。目录中的原始实验指令可能依赖本地环境，本文给出的公开核验命令可独立运行。
- 发布前已在副本上重建 SFT 索引、HTML 和七组低清门控汇总，逐字节核对一致。三个查表页已通过离线浏览器筛选与翻页检查。私人通信、原始图像和第三方论文未随包公开。详见[仓库公开范围](../../RIGHTS.md)。
