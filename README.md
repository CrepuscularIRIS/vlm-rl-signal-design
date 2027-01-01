# VLM 多轮裁图 RL

**[8B Evidence-TRACE 与标准 GRPO｜B11 十二榜完整成绩](results/evidence_trace8b_b11_20270102/README.md)** · Full 与 Latest2 的准确率、裁图成本、提交率及同题配对

**[Evidence-TRACE｜从逐刀取证到延迟信用分配](design/evidence_trace8b_20261231_v1/METHOD.zh.md)** · Fast Mask 双对照、时间回波、动作优势写入与 K=1–5 离线分析

**[8B 每刀证据与三刀时间回波 · 完整方案](results/evidence_trace8b_20261231_v1/PLAN.zh.md)** · [训练代码与复核](results/evidence_trace8b_20261231_v1/README.md) · [剂量回放](results/evidence_trace8b_20261231_v1/README.zh.md)

8B SFT620 单臂，B0 关闭，双 Mask 开启，计划 51 步。使用真实请求和概率尺度，保留自然 rollout。此处发布训练前快照。

**[8B 延迟信用方案 · Fast Mask 定总额，标准化 TRACE 定回拨比例](results/trace_share_20261230/README.md)** · [4B 离线复算](results/trace_share_20261230/EVIDENCE.zh.md) · [脚本](results/trace_share_20261230/inspect_share.py)

建议先关闭 B0，保留等量 Immediate 对照。4B 的 182 个窗口只用于离线诊断，新 8B 方案尚未训练。

**[一次额外前向估计证据互补 · MedPACT 双路径提案](results/immediate_delay_20261230/FOUR_STATE.zh.md)** · [公式实现](results/immediate_delay_20261230/four_state.py) · [算术检验](results/immediate_delay_20261230/test_four_state.py)

**[即时证据与延迟信用 · Fast Mask 和统一单框 TRACE](results/immediate_delay_20261230/README.md)** · [复算脚本](results/immediate_delay_20261230/verify.py) · [延迟读分](results/immediate_delay_20261230/delay.csv)

**[RD8B+B0 · Latest2 六榜完整成绩](results/rd8b_b0_latest2_20261231/README.md)** · [裁图与提交](results/rd8b_b0_latest2_20261231/scores.csv) · [同题变化](results/rd8b_b0_latest2_20261231/paired.csv)

**[8B Latest2 六榜阶段成绩 · 严格分、交卷、裁图与同题配对](results/latest2_8b_20261229/README.md)** · [子任务](results/latest2_8b_20261229/scores.csv)

**[4B 两榜轨迹复核 · 错在哪里](results/meeting4b_two_bench_20261228/trajectory/README.md)** · [图例与逐题回放](results/meeting4b_two_bench_20261228/trajectory/CASES.md) · [24 题错例表](results/meeting4b_two_bench_20261228/trajectory/necessary_24.csv)

**[4B 五榜总表 · 严格分、宽松分、裁图与交卷](results/meeting4b_two_bench_20261228/SCORECARD.md)** · [子任务 CSV](results/meeting4b_two_bench_20261228/scorecard.csv) · [裁图分布](results/meeting4b_two_bench_20261228/crop_histogram.csv) · [答案复核](results/meeting4b_two_bench_20261228/RELAXED.md)

**[4B 跨榜对照 · 11 个 B5 榜与两个新榜](results/meeting4b_two_bench_20261228/README.md)** · [六模型逐榜增减](results/meeting4b_two_bench_20261228/COMPARISONS.md) · [Aperture 与 DocGallery 小分（阶段结果）](results/meeting4b_two_bench_20261228/SUBTASKS.md)

**[8B 延迟信用分配 · Log P 连续回拨的推导与实现](design/history8b_20261227/README.md)** · [前 7 步实写剂量与离线 AUROC](design/history8b_20261227/EVIDENCE.zh.md)

两组共享后刀证据预算，Full 最多转出 25% 给一张历史图。当前只训练 Full，已核对 14,336 条轨迹，尚无等量 Immediate 性能对照。

**[B5 Full 主榜 · 延迟信用与子任务小分](results/relative_delay_b5_20261227/subtasks/README.md)**　|　[Latest 附榜](results/relative_delay_b5_20261227/subtasks/LATEST.md)　|　[离线筛选表](results/relative_delay_b5_20261227/subtasks/B5.html)

A51、B51、Fixed Delay、Positive Delay、Relative Delay。共 11 榜、12,296 题。按评测集展开小分，含 MME 感知与推理、39 个细类、MMStar 18 个二级任务和 MMMU Pro 30 个学科。

**[2026-12-27 · Relative Delay 51 步 B5 同题评测](results/relative_delay_b5_20261227/README.md)**

原九榜 8,296 题，Relative Delay 对 B51 的 Macro 为 58.20% 对 58.04%，净增 2 题。补测 ChartQA 净增 55 题、MMStar 净增 24 题。附六模型分榜成绩、均裁、满 5 和[逐题复算](results/relative_delay_b5_20261227/verify.py)。

**[2026-12-26 · 低清图对照与延迟信用分配](design/relative_delay_51_20261225/README.md)**

一张低清对照图如何决定两次裁图的过程信用。含冻结参数、SFT 强度对齐、首步实际开销和两种 AUROC，附匿名数据与复核脚本。[训练前方案](design/relative_delay_51_20261225/PLAN.zh.md)

**[2026-12-25 · 视觉信用分配实验与 AUROC 总表](results/credit_auroc_20261225/README.md)**

从低清首图干预到九榜 SFT，收录历史测试、Full 与 Latest 配对、自然续裁、同题时序与失败案例。四份总表可追溯到 124 个原始来源文件。

[一句话、公式与结论](results/credit_auroc_20261225/FINDINGS.zh.md) · [实验目录](results/credit_auroc_20261225/CATALOG.md) · [低清与 BBox 手算](results/credit_auroc_20261225/LOGP.zh.md) · [九榜 SFT](results/credit_auroc_20261225/method/sft_latest_auc_20261225/REPORT.zh.md) · [历史协议对照](results/credit_auroc_20261225/method/latest_auc_20261225/REPORT.zh.md) · [原始文档包](results/credit_auroc_20261225/DOCUMENTS.zip) · [复核](results/credit_auroc_20261225/verify.py)

**[2026-12-25 · B5 新九榜｜五个 RL 检查点 × 旧回图与旧框四种条件](results/b5_history_rl_full9_20261225/REPORT.zh.md)**

五个 Step 51 检查点，各四种条件、8,548 题。B51 Full 遮旧框的 Macro 最高（62.24%），Delay Latest 遮旧框的 Micro 最高（63.32%）。Delay 在四种条件下均裁最少。新九榜含 BLINK、MMStar、ChartQA，与旧版 8,296 题分开报告。

[得分与裁数](results/b5_history_rl_full9_20261225/summary.csv) · [分榜成绩](results/b5_history_rl_full9_20261225/benchmarks.csv) · [配对差值](results/b5_history_rl_full9_20261225/pairs.csv) · [敏感性分析](results/b5_history_rl_full9_20261225/sensitivity.csv) · [复算](results/b5_history_rl_full9_20261225/DATA.md)

**[2026-12-25 · B5 四组同题对照｜Qwen 与 InternVL 4B、8B SFT ＋ GLM-5.4](results/b5_api_sft_history_20261225/REPORT.zh.md)**

五个模型在同一批 128 题上完成 Full、Full 遮旧框、Latest、Latest 遮旧框，共 2,560 条后缀。原 16 题与补测 112 题分别列示。另附 Qwen 4B 和 8B 从原图开始的九榜 Full 记录，各 8,296 题。

[四组逐题表](results/b5_api_sft_history_20261225/by_question.csv) · [分榜得分和裁数](results/b5_api_sft_history_20261225/scores.csv) · [4B Full 全量](results/b5_api_sft_history_20261225/qwen4b_full.csv) · [8B Full 全量](results/b5_api_sft_history_20261225/qwen8b_full.csv) · [复算](results/b5_api_sft_history_20261225/DATA.md)

**[2026-12-25 · B5 九榜｜Full 与 Latest](results/latest_full_b5_20261225/REPORT.zh.md)**

五个 Step 51 检查点各测 8,296 题。Latest 保留题图和最新一张裁图，累计输入 token 减少 12.59%，但五组均裁都增加，Macro 变化的 95% 区间均跨零。建议主评测保留 Full。

**Full → Latest**。Macro 按九榜等权，Micro 和均裁按题等权。均裁含零裁题，满五裁指用完 5 次裁图的题数。

|模型|Macro %|Micro %|均裁（次/题）|满五裁（题）|
|---|---:|---:|---:|---:|
|A51|55.91 → 55.60|53.19 → 53.19|3.721 → 3.752|3,023 → 3,290|
|B51|58.04 → 57.43|54.27 → 53.45|2.726 → 2.793|718 → 840|
|I51 · Immediate|57.44 → 57.07|53.83 → 53.03|3.137 → 3.194|1,755 → 1,979|
|D51 · Delay|57.49 → 56.67|53.91 → 53.77|2.584 → 2.628|753 → 897|
|PD51 · Positive Delay|55.86 → 56.18|52.83 → 52.52|3.417 → 3.533|2,484 → 2,997|

[对照报告](results/latest_full_b5_20261225/REPORT.zh.md) · [分榜热图](results/latest_full_b5_20261225/change.png) · [跑分与裁图次数](results/latest_full_b5_20261225/scores_crops.csv) · [45 组成绩](results/latest_full_b5_20261225/bench.csv) · [逐题数据与复算](results/latest_full_b5_20261225/REPORT.zh.md#verify)

**2026-12-25 · [Positive Delay 第 51 步 B5 九榜与轨迹分析](results/positive_delay_b5_20261225/REPORT.zh.md)**

Positive Delay 答对 4,383 / 8,296 题，Micro 52.83%，Macro 55.86%，均裁 3.417。对 A51 少答对 30 题，未观察到稳定的恢复收益。

[逐榜成绩](results/positive_delay_b5_20261225/scores.csv) · [训练曲线](results/positive_delay_b5_20261225/training.png) · [目标覆盖与后续补救](results/positive_delay_b5_20261225/REPORT.zh.md#ability) · [复算](results/positive_delay_b5_20261225/REPORT.zh.md#verify)

**2026-12-24 · [Positive Evidence Gain｜按正增益回拨 25%](design/positive_delay_20261224/README.md)**

已从 SFT 完成 51 步单臂训练。关闭全对组 B0，从第二刀起把每次正增益的 25% 分给前刀。[分配代码](design/positive_delay_20261224/path_credit.py) · [复算示例](design/positive_delay_20261224/check.py) · [离线 AUROC](design/positive_delay_20261224/comparison_auc.csv)。

**2026-12-24 · [第 51 步正式 B5 九榜汇总](results/formal_b5_51_20261224/REPORT.zh.md)**

[四组构造](results/formal_b5_51_20261224/REPORT.zh.md#method) · [训练曲线](results/formal_b5_51_20261224/training.png) · [逐榜成绩](results/formal_b5_51_20261224/scores.csv)

正式 B5 九榜 Macro 为 A51 55.91%、B51 58.04%、Immediate 57.44%、Delay 57.49%。四组均完成 8,296 题。

**2026-12-24 · [Immediate 与 Delay 第 51 步 B11 实验日志](results/pair_credit_51_20261224/REPORT.zh.md)**

九榜 8,296 题，Delay 对 Immediate 三升一平五降，Macro 57.44% → 57.15%，均裁 3.846 → 3.251。B51 为 58.19%。

[公式与逐榜数据](results/pair_credit_51_20261224/REPORT.zh.md) · [训练曲线](results/pair_credit_51_20261224/figures/training.png) · [熵](results/pair_credit_51_20261224/figures/entropy.png) · [本地首图诊断](results/pair_credit_51_20261224/REPORT.zh.md#local) · [复算](results/pair_credit_51_20261224/REPORT.zh.md#verify)

**2026-12-21 · [多轮裁图信用分配实验汇总｜第 16 步与第 51 步](results/credit_16_51_20261221/REPORT.zh.md)**

[51 步九榜](results/credit_16_51_20261221/REPORT.zh.md#full) · [16 步固定千题](results/credit_16_51_20261221/REPORT.zh.md#subset) · [固定首裁](results/credit_16_51_20261221/REPORT.zh.md#recovery) · [Caption、BBox 与 Source 对照](results/credit_16_51_20261221/REPORT.zh.md#action) · [历史版本](results/credit_16_51_20261221/REPORT.zh.md#history)

**2026-12-21 · [逐刀 Gold 信用分配遇到的问题](design/action_gold_20261221/README.md)**

[第 42 步训练快照](design/action_gold_20261221/README.md#step42) · 只给 BBox 和可选图源加过程信用后，第 33–42 步的训练答对率比 B0 低 5.21 个百分点。10.92% 的轨迹在第一张裁图返回前就被截断，无法从总体差距判断画框是否变差。[实验记录与曲线数据](design/action_gold_20261221/EVIDENCE.zh.md#training42)

**2026-12-20 · [导师讨论稿｜视觉探索的延迟信用应该分给哪一刀？](design/sg_hybrid_20261219/METHOD.zh.md)**

主比较固定分题型 Gold、写入字段与 B0，对照即时 K0 和相邻回拨 25% 的 Delay。文内汇总条件分享、错位、长短尺度、历史回放与黑盒选框诊断。探索效率与 Probe 单列为后续消融。

**2026-12-19 · SG-NS 历史方案（已暂停）**　[双刀分享、同题标准差下限与实验设计](design/sg_ns_20261219/PLAN.zh.md) · [公式自检](design/sg_ns_20261219/check.py) · [SG51 历史计数](design/sg_ns_20261219/counts.json)

**2026-12-19 · SG51**　[九榜、优势公式与 B0 干扰问题](results/signed_gold_51_20261219/REPORT.zh.md) · [训练曲线](results/signed_gold_51_20261219/figures/training.png) · [分榜对比](results/signed_gold_51_20261219/figures/evaluation.png) · [数据与复算](results/signed_gold_51_20261219/REPRODUCE.zh.md)

同一批 8,296 题，B51 → SG51 的九榜 Macro 从 58.19% 到 56.82%，Micro 从 54.32% 到 53.85%，均裁从 3.100 到 2.268。尚缺单独使用 Signed Gold 的对照。

**2026-12-18 · 逐刀 Gold 差分**　[固定千题与恢复验收](results/signed_gold_20261218/REPORT.zh.md) · [B0、保号 FW 与有符号 SG 公式](results/signed_gold_20261218/METHOD.zh.md) · [训练曲线](results/signed_gold_20261218/figures/training.png) · [数据与复算](results/signed_gold_20261218/REPRODUCE.zh.md)

同一步数的两组对照中，SG@8 比 FW@8 每题少裁 0.781 刀。SG@16 比 B0@16 多答对 25 题，净省 100 刀。第 16 步准确率与均裁差的区间均跨零，恢复覆盖非劣性未确定。

在 Caption v5.1 的单图主动视觉任务中，模型每轮根据已收到的图像和文字选择继续裁图或提交答案。当前研究问题是 **Conditional Continue**。证据充分时及时停，细节模糊时局部放大，走错区域或丢失上下文时回到合适的视图。 [当前研究主线](personal-derivations/CONDITIONAL_CONTINUE_RECOVERY_20261213.zh.md)

## [Conditional Rent · Depth + How 的公式、审计与第 16 步结果](design/CONDITIONAL_RENT_20261216.zh.md)

同题成功轨迹在每个深度分摊继续成本，同样裁数再比较交卷前的 Gold。固定第四裁历史上，继续概率下降 3.67 个百分点。自然 B11 千题答对 506 → 503，均裁 2.596 → 2.572。固定首裁的 Macro Pass@8 未通过非劣检验。

## [Caption v5.1 的记忆、观察动作与 Gold 价值分解](docs/caption_v51_gold_20261215/README.md)

从真实路径逐轮读到交卷。对照 288 段 Caption、原历史与中性 Gold、同成本路径信用及 EH16 的结果。文中区分了历史记忆、当前计划、工具执行与事后测量。

## [统一 Gold 基线 MC · 2026-12-15](design/MC_UNIFIED_GOLD_BASELINE_20261215.zh.md)

独立文档从 Gold 评分模板与逐 token 概率推到混合组的逐轮优势，附手算示例、运行代码和同批审计。MC 取 λ=1，首轮与 GRPO 一致，后续每轮共用动作前基线。旧批次回放中，交卷平均优势从 −0.3099 变为 −0.0498，差异来自组中心变化。新作业从 4K SFT 独立起步，最多 16 步。

[前序 B/C 推导与 B-raw 记录](design/NEUTRAL_GOLD_POTENTIAL_20261215.zh.md) 保留 λ=0.8 的构造及离线首刀对照。该作业在零学习率预热后已手动停止。

## [模型在下一刀之前写了什么 · 2026-12-15](docs/caption_pairs_20261215/CAPTIONS.zh.md)

144 道题各取两条自然轨迹。先读 288 段英文 Caption，再核对图源和坐标，最后展开看 Gold、F4 与自然终局。公开版省去题面和图像，适合对照模型的描述、计划与实际请求。

建议从 [Q011 定位后细看与错区回退](docs/caption_pairs_20261215/CAPTIONS.zh.md#q011) 开始，再看 [Q046 回到历史视图](docs/caption_pairs_20261215/CAPTIONS.zh.md#q046)、[Q123 补表格行列信息](docs/caption_pairs_20261215/CAPTIONS.zh.md#q123) 和 [Q108 数量判断与下一步计划](docs/caption_pairs_20261215/CAPTIONS.zh.md#q108)。

## [Conditional Continue 实验总报告 · 2026-12-14](docs/CONDITIONAL_CONTINUE_EXPERIMENTS_20261214.zh.md)

报告按 **42 个研究问题** 串起假设、对照、实测分母和结论，收录 15 组固定首裁的 16 步结果、五组 51 步九榜与训练曲线。第 3 节推导 GiGPO 式同题参照，第 5 节定位 One16 后段多裁，第 9–10 节区分冻结梯度和混合组成本回放。建议先读开头的审计队列，再按问题跳到公式和结果表。

## 早期五组完整结果 · 2026-12-13

五组均在训练 51 步后完成 Formal B11，同题九榜共 8,296 题。Micro 按题汇总，Macro 对九榜等权。

| 模型 | 训练改动 | 答对 | Micro | Macro | 平均裁图 |
| --- | --- | ---: | ---: | ---: | ---: |
| A51 | 标准 GRPO，overturn-off | 4,434 | 53.45% | 56.81% | 5.563 |
| B51 | A51 + 原始八条全对组的成功成本 B0 | 4,506 | 54.32% | **58.19%** | **3.100** |
| C1-51 | B0 + 自然停止排序 | 4,485 | 54.06% | 58.02% | 4.075 |
| E3a-51 | B0 + 新区域覆盖与整轮 Gold | 4,380 | 52.80% | 56.75% | 3.283 |
| H51 | B0 + 同轨 Gold 坐标排序 | 4,517 | 54.45% | 57.93% | 3.634 |

B0 相对同 mask 基线 A51 的裁图数下降 44.3%。三个增量方案都比 B51 多裁。H51 的 Micro 多对 11 题，配对区间跨零，Macro 点估计低 0.26 个百分点。后续要核验的是普通首裁和错区首裁下的恢复收益，以及额外观察的成本。 [完整九榜、题间区间和训练曲线](results/step51_comparison_20261213/REPORT.zh.md)

## 结果和证据

| 想看的内容 | 入口 |
| --- | --- |
| 分榜准确率、裁数、token、满裁及终止 | [正式 B11 报告](results/step51_comparison_20261213/REPORT.zh.md) · [分榜 CSV](results/step51_comparison_20261213/B11_by_benchmark.csv) |
| 训练 Reward、Entropy、loss、梯度和耗时 | [51 步曲线](results/step51_comparison_20261213/training_curves.png) · [255 行逐步 CSV](results/step51_comparison_20261213/training_metrics.csv) |
| 16 步冻结同历史读数与停训/续训决定 | [Step16 统一结果](results/step16_comparison_20261213/REPORT.zh.md) |
| 行为诊断、Testbed、公式回放与全部报告定位 | [实验与 Audit 总表](docs/AUDIT_AND_EXPERIMENTS.zh.md) · [审计与报告台账 CSV](docs/AUDIT_INVENTORY.csv) |
| 实际运行配置、梯度写入、掩码、检查点和服务器验收 | [服务器 Audit](docs/SERVER_TRAINING_AUDIT.zh.md) |
| 历史 B5/B11/E1、Reset、Shadow、Paired 和早期方法 | [历史概览](docs/README_history_through_20261213.zh.md) · [历史结果目录](results/RESULTS.md) |
| 方法、原始推导和代码 | [方法设计](design/) · [个人推导汇编](personal-derivations/CORE_DERIVATIONS.zh.md) · [实现快照](code/README.md) |

自然 B11、固定 K8、C/B/M/T 和强制作答各有独立的历史、预算和分母。使用 [阅读说明](START_HERE.md)、[Caption v5.1](protocol/CAPTION_V51.md) 与 [复现说明](REPRODUCIBILITY.md) 核对评测口径和证据级别。
