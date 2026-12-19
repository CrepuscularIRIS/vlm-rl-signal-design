# 结果索引

**2026-12-19 · SG51**　[九榜、优势公式与 B0 干扰问题](signed_gold_51_20261219/REPORT.zh.md) · [训练曲线](signed_gold_51_20261219/figures/training.png) · [分榜对比](signed_gold_51_20261219/figures/evaluation.png) · [数据与复算](signed_gold_51_20261219/REPRODUCE.zh.md)

同一批 8,296 题，B51 → SG51 的九榜 Macro 从 58.19% 到 56.82%，Micro 从 54.32% 到 53.85%，均裁从 3.100 到 2.268。尚缺单独使用 Signed Gold 的对照。

**2026-12-18 · 逐刀 Gold 差分**　[固定千题与恢复验收](signed_gold_20261218/REPORT.zh.md) · [B0、保号 FW 与有符号 SG 公式](signed_gold_20261218/METHOD.zh.md) · [训练曲线](signed_gold_20261218/figures/training.png) · [数据与复算](signed_gold_20261218/REPRODUCE.zh.md)

[近期 51 步正式 B11](step51_comparison_20261213/REPORT.zh.md) · [近期 Step16 结果](step16_comparison_20261213/REPORT.zh.md) · [行为与服务器 Audit 总表](../docs/AUDIT_AND_EXPERIMENTS.zh.md)

**2026-12-02 · Conditional Continue 最终能力指标与七模型 Gap：** [五项指标组与实测汇总](conditional_continue_metrics_20261202/REPORT.zh.md)。固定45家族＋30同题配对独立诊断；CER-miss（GRPO 0.42%，API 21.48%/32.17%）、CRS/CSR、Late-G、SEU 分项、严格/兼容表均保留。180新增本地臂、120原臂复用，零训练。

**2026-11-30 · Behavior Testbeds：** [v1–v5 设计、实测与冻结状态](behavior_testbeds_20261130/REPORT.zh.md)。v5 148候选（SEU43、Dual50、Fallback55），Dual/Fallback固定参考151次读数已结算，分别18/50、4/55符合本轮数值资格；SEU待核、正式面板未冻结。


**2026-11-30 · Condition Continue 双实验总况：** [统一 B11 结果及正在训练的 Exp2](condition_continue_two_experiments_20261130/REPORT.zh.md) · [两实验公式与实现](condition_continue_two_experiments_20261130/EXPERIMENTS.zh.md) · [LOO 51步复算](condition_continue_two_experiments_20261130/LOO_AUDIT.zh.md)。Exp1 B11 Macro 56.64% vs 标准GRPO 57.80%；仅 LOO 相比同一 Δ 普通中心化的绝对优势量 +15.00%，0 符号变化。Exp2 已完成第1步 warmup，B11 未测。


**2026-11-30 · Shadow Commit LOO-PBRS（Formal B11，51步完整训练）：** [方法、训练与正式 B11 汇总](shadow_commit_loo_b11_20261130/REPORT.zh.md) · [公式](shadow_commit_loo_b11_20261130/METHOD.zh.md) · [B11 九榜对照](shadow_commit_loo_b11_20261130/FORMAL_B11.zh.md)。Shadow Commit Micro 53.13%、Macro 56.64%、4.950 裁/题；标准 GRPO 53.87%、57.80%、4.248 裁/题；同题净 −61，未获得总体收益。


**2026-11-28 · [LOOK/STOP 研究主线汇报](4b_history_20261128/LOOK_STOP_RESEARCH_FOCUS.zh.md)**：仅介绍 Oracle 2 同首裁 Commit/Re-examine、Oracle 6 历史前缀强制 Commit、Oracle 3 自然八抽的具体行为及实测结果；不新增训练或推理。

**2026-11-28 · [Oracle 1–8 零训练诊断](4b_history_20261128/ORACLE_1_8.zh.md)**：360 个不同题目、3,301 个完整请求；固定图栈历史文本、首裁行为切换、自然八抽、8B 读栈、官方参考窗、Best-Prefix、视图剪枝及空间 overlay。附配对、分层和验收回执；与 B5/B11 正式成绩分开。

**2026-11-28 · [Formal B11 严格全量九榜](4b_history_20261128/FORMAL_B11.zh.md)**：10 个模型各8,296题，共82,960个真实 B11 唯一 model×UID；含完整精度聚合表、同题 B5 配对、真实裁图分布及来源核验。

**2026-11-28 B5 补充：** [主线设计与 Recover](4b_history_20261128/METHODS_AND_RECOVERY.zh.md) · [关键词和 0–5 裁行为全量表](4b_history_20261128/B5_BEHAVIOR.zh.md)。TreeOPO 完成 8,296 题；[Formal B11 已完成](4b_history_20261128/FORMAL_B11.zh.md)。


**2026-11-28 · [4B 历史训练曲线与 13K ZwZ2 总入口](4b_history_20261128/REPORT.zh.md)**：逐文件数值日志与当前冻结视觉主线，旧协议单独归档。


每个实验一个目录。E1 分数与相对底座的配对差集中在 [README §2 总表](../README.md#2-结果总表e1step-32)；本页只说明每个目录是什么、主文件在哪。行按类别排列，类内按时间。

> **更正（2026-11-04）**：11-03 的 oracle Probe A 计分有误（正则把冠词 “A” 当作选项字母），依赖 Probe A/B 的结论（读取层 43%、单图读不对 8.3%、G1 回填实锤）作废；复核见 [rereview_20261104](rereview_20261104/RESULTS.zh.md)。相关报告正文已移至 [`_superseded_20261106/`](_superseded_20261106/)，原始探针数据仍在原目录。

## 正式训练线 formal_v1（2026-11-10 起）

| 目录 | 内容 |
|---|---|
| [ideaspark_b4_b1_b2_20261123](ideaspark_b4_b1_b2_20261123/REPORT.zh.md) | 冻结视觉塔 `4K SFT → 标准 GRPO / GRPO + B4 v5` 第 51 步全量九项（8,296 题，Tools B5：`54.12%` vs `53.53%`，`MMMU-Pro +1.62 pp`、`O3 +1.16 pp`、`VP-Hard −13.21 pp`）、`B1` 90 题答案槽校准信息差审计（过门 `7/90`，`65/90` 原图已高置信）、`B2` 控制视图与整栈金标读出 `T` 复放（88 轨）及后续路线请示；配套推导见 [`design/IDEASPARK_DERIVATION_AND_FALLBACK_ROADMAP_20261123.zh.md`](../design/IDEASPARK_DERIVATION_AND_FALLBACK_ROADMAP_20261123.zh.md) |
| [formal_v1_grpo_diagnosis_20261114](formal_v1_grpo_diagnosis_20261114/REPORT.zh.md) | 标准 GRPO 两臂（SFT 起点 / Base 起点，13k 池 51 步）、等裁图预算评测（B11：SFT→GRPO 55.73%、Base→GRPO 56.25%）、轨迹拆解与工具定位诊断：SFT 系在放大图里看到目标后回原图定位命中减半，SFT 语料缺少对应示范 |
| [formal_v1_rl_20261110](formal_v1_rl_20261110/REPORT.zh.md) | 新的呈现规则、重做的 SFT 与四个 SFT 模型的 E1、12k RL 数据池（四个来源、各阶段筛选题数、任务构成）、Mini-o3 式 RL 配方与 4 卡吞吐 |

以下各节都属于 11-08 之前的旧呈现口径。

## 基线与评测协议

| 目录 | 内容 |
|---|---|
| [baseline_classes_20261031](baseline_classes_20261031/REPORT.md) | 三类基础 baseline：Base / A-SFT（直答、CoT、原生工具）/ outcome-only GRPO |
| [native_zoom_normalized_20261031](native_zoom_normalized_20261031/REPORT.md) | A-SFT 走原生 zoom 工具：坐标换算修正后 32.16% → 44.88%；取消累计生成上限后不变 |
| [CONDITIONS.md](CONDITIONS.md) · [PAIRED_RESULTS.md](PAIRED_RESULTS.md) · [paired/](paired/) · [data/](data/) | 25 个已发布条件的目录、同题得失表与原始汇总数据 |
| [TRAINING_SIGNALS.md](TRAINING_SIGNALS.md) · [ALGORITHM_CURVE_AUDIT.md](ALGORITHM_CURVE_AUDIT.md) | 早期训练信号与六算法曲线核对 |

## 优化器对照

| 目录 | 内容 |
|---|---|
| [po_review_20261030](po_review_20261030/REPORT.md) · [po_diagnostic_20261031](po_diagnostic_20261031/RESULTS.md) · [po_final32_20261031](po_final32_20261031/REPORT.md) | PO 两方法（SP / CA）：中期审查、轨迹对照、32 步终点 E1 与逐图审查 |
| [dtpo_e1_20261103](dtpo_e1_20261103/RESULTS.zh.md) | DTPO（中间 / 最终回合 loss 权重 .5:1）32 步 E1、配对与训练记录 |
| [sapo_vlm_20261102](sapo_vlm_20261102/REPORT.md) | SAPO（单 rollout、turn 级 GAE）32 步 E1 57.70% |

## GRPO 底座的方法

| 目录 | 内容 |
|---|---|
| [rread_admission_20261103](rread_admission_20261103/RESULTS.zh.md) → [g1_rread_20261103](g1_rread_20261103/RESULTS.zh.md) | G1 读值一致性奖励：离线准入与训练报告（E1 .6395，与 GRPO 持平） |
| [bsftc_grpo_20261103](bsftc_grpo_20261103/RESULTS.zh.md) | 因果叙事 SFT + GRPO（起点 .4543 → .6033；该线已停） |
| [sg_20261104](sg_20261104/RESULTS.zh.md) | A+B、A+B+C（[结果](sg_20261104/RESULTS.zh.md)）与 GRPO+A（[报告](sg_20261104/REPORT_sg_a.zh.md)）；冻结记录 [FREEZE](sg_20261104/FREEZE.zh.md) |
| [sgv3_20261105](sgv3_20261105/REPORT.zh.md) | strat：同结果层中心化的过程 advantage；[两例逐图审查](sgv3_20261105/CASE_REVIEW.zh.md) |
| [sgv2_max2_20261105](sgv2_max2_20261105/REPORT.zh.md) | max2：奖励中加 psi v2 的 S；含 psi 参考实现与对 GRPO 的差距拆分 |
| [entry_ab_20261106](entry_ab_20261106/REPORT.zh.md) | 进入更新拆解：R（回放补满，1× rollout）与 P（混合题追加一组，1.56×）；[设计与预登记](entry_ab_20261106/DESIGN.zh.md) |

## DAPO 底座的方法

| 目录 | 内容 |
|---|---|
| [htau_training_20261102](htau_training_20261102/PROTOCOL.zh.md) | Hτ：DAPO + τ 门控的 bbox 覆盖奖励（冻结与启动记录） |
| [sb_20261104](sb_20261104/REPORT.zh.md) | DAPO-SB：停止相对 advantage；[冻结](sb_20261104/FREEZE.zh.md)、[advantage 实际分配](sb_20261104/CREDIT_FACTS.zh.md) |

## 离线准入、诊断与审计

| 目录 | 内容 |
|---|---|
| [d1_b_offline_20261102](d1_b_offline_20261102/RESULTS.zh.md) · [d2_offline_20261102](d2_offline_20261102/RESULTS.zh.md) | 按题几何奖励（D1-B）与覆盖 + 引用（D2）的冻结协议与离线结果 |
| [rereview_20261104](rereview_20261104/RESULTS.zh.md) | 11-03 oracle 探针 / V\* 分解 / G1 audit 链的重审（含更正） |
| [behavior_20261104](behavior_20261104/BEHAVIOR_TABLE.zh.md) | 期待行为清单实测表（DAPO step 32，rl4k）；[绑定审计](behavior_20261104/BIND_AUDIT.zh.md) |
| [audit_signal_20261105](audit_signal_20261105/AUDIT_SIGNAL.zh.md) | 各方法学习信号审计：进入更新的数据 / 奖励 / 组内 advantage / 信用分配 |
| [diag_d0_20261105](diag_d0_20261105/D0_REPORT.zh.md) | 组内对比诊断（D0）与 [psi 审计及 v2 改写](diag_d0_20261105/AUDIT_PSI.zh.md) |
| [l2fact_20261105](l2fact_20261105/ADMISSION.zh.md) | L2 事实抽取器离线准入 |
| oracle_g1_20261103 · oracle_probes_20261103 | 11-03 oracle 探针原始数据（报告正文已撤回，见顶部更正） |

## 跨实验汇总

| 目录 | 内容 |
|---|---|
| [main_table](main_table/main_table.md) | README 总表：生成脚本 [make_main_table.py](main_table/make_main_table.py) 与成本表 [costs.csv](main_table/costs.csv) |
| [e1_by_bench_20261106](e1_by_bench_20261106/table.md) | E1 按 benchmark 与四 bench 不加权平均、相对各自底座的配对差（脚本与图） |
| stage_report_20261104 · stage_report_20261105 | 阶段报告用图（family 曲线、S / gate、DAPO-SB 探针、分源） |
| [_superseded_20261106](_superseded_20261106/) | 已撤回的报告正文（G1 后 audit、oracle probes、感知差距简报） |
