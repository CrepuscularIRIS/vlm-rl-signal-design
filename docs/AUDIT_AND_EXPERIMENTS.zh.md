# Conditional Continue｜实验结果、行为审计与服务器回执

更新于 2026-12-14。研究问题是模型拿到当前视图以后，能否知道何时停止，何时细看，何时回到更适合的区域并找回证据。**当前正式结果最清楚的是 B0 降低了裁图成本。C1、E3a 和 H 暂未在 B51 之上同时提高准确率和效率。** 研究主线和待做的同题正常/错误前缀对照在主线文档中登记。 [Conditional Continue 主线](../personal-derivations/CONDITIONAL_CONTINUE_RECOVERY_20261213.zh.md)

## 1. 已完成的训练与评测

| 阶段 | 可支持的结论 | 数据与依据 |
| --- | --- | --- |
| 近期五臂完整 51 步 | B51 相对 A51 多答对 72 题，均裁从 5.563 降到 3.100。C1、E3a、H 相对 B51 的 Macro 分别低 0.17、1.44、0.26pp，均裁分别多 0.975、0.184、0.534。 | [51 步完整报告](../results/step51_comparison_20261213/REPORT.zh.md) · [九榜 CSV](../results/step51_comparison_20261213/B11_by_benchmark.csv) · [训练指标 CSV](../results/step51_comparison_20261213/training_metrics.csv) |
| Step16 冻结历史短训 | 14 个可比模型的 152 家族 K8 主表，记录单次、Pass@8、追加刀、立即正确和续训决定。另附 FR-LOO 的独立历史面板、Gate8 和未结算的短训。 | [16 步统一结果](../results/step16_comparison_20261213/REPORT.zh.md) |
| 多轮 Gold 势差 P 与单步特例 | 原 P 恢复后完成第 5 步更新，现暂停。单步后继估值减裁前基线仅已离线回算。P 第 2–4 步首刀占绝对信用 29.52%，后续刀的条件化恢复尚缺直接支持。 | [完整公式与审计](../design/HOW_TO_CONTINUE_20261214.zh.md) · [原 P 与 P+Ans](../design/GOLD_POTENTIAL_CONDITIONAL_CONTINUE_20261214.zh.md) |
| Reset 与 overturn 屏蔽 | 原 Reset 的自然 B11 Macro 57.22%，关闭屏蔽后 58.84%；不同 Reset 路线和无 Reset A51 的配置单列。 | [原 Reset B11](../results/RESET_LOO_R51_B11_FINAL_20261203.zh.md) · [两组 GRPO 与两组 Reset](../results/FORMAL_B11_FOUR_ARM_COMPARISON_20261205.zh.md) · [单开关与耗尽复放](../results/FINAL_B11_OVERTURN_UNMASK_20261204.zh.md) |
| Shadow-Commit 与 Paired | Shadow-Commit 在 B11 的 Macro 56.64% 对标准 57.80%，均裁 4.950 对 4.248。Paired 在 8 步结束，实际物理异路覆盖只有 10.47%。 | [Shadow 51 步报告](../results/shadow_commit_loo_b11_20261130/REPORT.zh.md) · [Paired Gate8](../results/physical_route_gate8_table_a_20261201/REPORT.zh.md) |
| 历史 B4/B1/B2、TreeOPO 与其他底座 | B5、正式 B11、快速混合 B11、旧 E1 各自有题集和接口合同。历史模型用于定位问题。 | [十模型 Formal B11](../results/4b_history_20261128/FORMAL_B11.zh.md) · [历史 B5/训练日志](../results/4b_history_20261128/REPORT.zh.md) · [早期实验总表](../results/RESULTS.md) |

## 2. 行为与信用 Audit

| 要回答的问题 | 已审计的现象 | 证据入口 |
| --- | --- | --- |
| 是否应该停，以及协议是否影响读数 | 12 家族的 C 清晰、B 模糊、M 错区、T 截断面板各采 8 次，记录终答、继续率、合法完成和实际裁图。九模型扩展按各自接口报告。另有 45 家族的物理路线面板，坐标兼容复放让 102 个请求合法完成，其中 29 个救回正确。 | [核心 Testbed](../results/core_behavior_testbed_20261203/REPORT.zh.md) · [九模型扩展](../results/core_behavior_testbed_20261203/EXTRA_MODELS.zh.md) · [严格与兼容表](../results/physical_route_gate8_table_a_20261201/REPORT.zh.md) |
| 模型有无在观察变化后重新考虑继续 | 行为词 log-prob 直接从协议首决策位置读取。独立 Gold 读出量区分正确答案支持程度。SFT 到旧 GRPO 的 40 题首裁后继续饱和数 18→40，双方自然前缀可能不同。C1 固定 Stop 对排序 36→40，同步 B11 裁图反而增加。 | [行为与 Gold 前向](../design/BEHAVIOR_AND_BELIEF_LOGPROB_FORWARD_20261208.zh.md) · [饱和诊断与 BDR](../design/BELIEF_DECISION_ALIGNMENT_20261208.zh.md) · [C1 训练与机制](../results/C1_E1_51_FORMAL_B11_AND_ALIGNMENT_20261210.zh.md) |
| 跳出当前框是否真的找回证据 | H16 的固定遗漏历史中，下一刀补漏从 94/376 到 128/376，终答同为 140/376。H51 对同进度 B51 时补漏 130/376 对 149/376，终答 148/376 对 146/376。换区、几何补中与最终答对分别计数。 | [51 步与机制摘要](../results/step51_comparison_20261213/REPORT.zh.md) · [同题普通/错区对照定义](../personal-derivations/CONDITIONAL_CONTINUE_RECOVERY_20261213.zh.md) |
| 失败来自采样供给还是局部信用 | 27 个困难家族中，B51 同首裁自然采样从 8 增至 64 次，至少一次答对从 5 个家族增至 13 个。FR-LOO/G2 的独立短训恢复口径未通过门槛。全错组仍缺借助正后缀区分动作的对照。 | [Step16 的独立恢复面板](../results/step16_comparison_20261213/REPORT.zh.md) · [最小 B0/FR-LOO 构造](../design/MINIMAL_CONSTRUCTION.zh.md) |
| 代理信号能否定位该轮贡献 | 新增区域比率适合查搜索覆盖。整轮 Gold 把回图、文本、计划和读出一起纳入；冻结强制作答用来检查可答性方向。E3a 的 941 题参考区子集，尚有遗漏时的后续补中率 31.49%→21.48%。 | [覆盖与 Gold 实验计划](../design/TRAINING_PLAN_20261210.zh.md) · [E3a 配对及审计](../results/step51_comparison_20261213/REPORT.zh.md) |
| 看到了仍答错，还是根本没看见 | 历史 B4/B1 联合检查把实际取证、上下文、证据读出与终答拆开。Oracle 1–8 保留固定历史上的强制作答、去污染、参考窗等诊断，对照训练得分单独报告。 | [行为样本库](../results/4b_history_20261128/B4_B1_BEHAVIOR_REGISTRY.zh.md) · [Oracle 1–8](../results/4b_history_20261128/ORACLE_1_8.zh.md) · [CrossBench 困难题](../results/4b_history_20261128/CROSSBENCH_GAP.zh.md) |
| 更新到底用了哪些样本和 token | 对服务器回执核对 mask、全对/混合/全错门控、运行 estimator、梯度写入、日志分母、 恢复与验收。源内案例及可执行检查由各实验回执定位。 | [近期服务器 Audit](SERVER_TRAINING_AUDIT.zh.md) · [旧组更新与优势平衡审计](../results/audit_signal_20261105/AUDIT_SIGNAL.zh.md) · [旧曲线字段审计](../results/ALGORITHM_CURVE_AUDIT.md) |

## 3. 数据、公式与复核入口

- 自然 B11 用 8,296 道真实自然闭环题，Micro 按题加权，Macro 对九榜等权。固定 K8 用共享首裁与剩余四裁，按家族配对。C/B/M/T 和 F0/F4、强制 Stop、图栈兼容复放各有自己的分母。训练 Reward 用训练题的真实二值终答均分。
- 当前构造与历史推导有各自的状态。B0 是已正式评测方案；C1、E3a、H 是有对应训练回执的增量；MC-PBRS、Forked-GiGPO 及不同 Reset/Retry/RS 设计按实际预检和训练状态阅读。 [训练/信用公式入口](../design/HISTORY_CONDITIONED_CREDIT_PLAN_20261209.zh.md) · [个人推导汇编](../personal-derivations/CORE_DERIVATIONS.zh.md) · [Forked-GiGPO 方案](../design/FORK_ADASTEP_MULTILEVEL_CREDIT_PLAN_20261203.zh.md)
- [审计与报告台账](AUDIT_INVENTORY.csv) 保留仓库现有结果文档和近期本地主要审计报告的文件级定位，标明公开路径或工作区相对路径。早期归档沿用原口径。配对统计、文件哈希、退出码和截图各自支持其对应的检查范围。 [历史版本入口](README_history_through_20261213.zh.md) · [复现与公开范围](../REPRODUCIBILITY.md)

## 4. 待确认的研究问题

同题受控比较固定普通和错误首裁，再分别比较局部细看、切换历史视图、直接作答的实际终答与成本。先核对是否采到能找回证据并答对的路线，再核对训练信用是否给到这类动作。正式 B11 给出总体收益，固定首裁旧结果支持现象定位，同题普通/错误前缀的增量交互仍待验证。 [对应的实验定义](../personal-derivations/CONDITIONAL_CONTINUE_RECOVERY_20261213.zh.md)
