# 历史概览｜原仓库入口快照

**2026-12-13 · 当时的主线记录** [Conditional Continue｜走错后能否回到合适的视图重新判断？](../personal-derivations/CONDITIONAL_CONTINUE_RECOVERY_20261213.zh.md) 当前只研究条件化恢复。H16 更常换区，尚未证明恢复成功率提高。下一项判别依据是同题普通首裁与错误首裁的对照。

各段陈述沿用原记录日期。 [返回现行首页](../README.md)

## 历史记录

以下条目的阶段安排仅反映各自记录日期。

**2026-12-03 · Conditional Continue 核心行为 Audit（历史记录）：** [构造、指标与初始四模型实测](../results/core_behavior_testbed_20261203/REPORT.zh.md) · [九模型扩展表](../results/core_behavior_testbed_20261203/EXTRA_MODELS.zh.md) · [自然九榜](../results/core_behavior_testbed_20261203/table_natural.csv)。O3官方布局原子事实，12同题C/B/M/T家族，n=8；只保留终答、继续请求、完成、成本；不同接口分报。旧几何代理从主指标撤回。

**2026-12-02 · 历史代理指标（已停用为能力主表）：** [旧记录](../results/conditional_continue_metrics_20261202/REPORT.zh.md)。原数据保留；当前定义与结论以下一日核心 Audit 为准。

**2026-12-01 · POMDP 信念更新驱动的 Conditional Continue：** [完整构造与最新审计](../personal-derivations/BELIEF_CONDITIONED_CONTINUE_20261201.zh.md)。物理清晰度场、目标/答案信念、同前缀条件决策梯度与 Physical-LCA 分离；4×2已部署基线与后续候选明确区分。

**2026-12-01 · Gate8 与本地 Table A 已结算：** [完整报告](../results/physical_route_gate8_table_a_20261201/REPORT.zh.md) · [严格表](../results/physical_route_gate8_table_a_20261201/table_A.csv) · [坐标兼容诊断](../results/physical_route_gate8_table_a_20261201/table_A_compat_sensitivity.csv)。45家族、5个本地权重840臂；102个坐标请求复放合法、29救回正确。Paired8物理 L/R 102/974（10.47%），非零35/336，固定82家族ΔC=−0.00635（95%CI[−0.1332,0.1363]）；第8步结束。

**2026-11-30 · Personal Derivations 全集：** [统一阅读正文：发现、定理、公式及训练设计（11月8–19日、31项对象）](../personal-derivations/CORE_DERIVATIONS.zh.md) · [原始材料索引](../personal-derivations/INDEX.zh.md) · [Condition Continue 设计复盘与门/执行公式](../personal-derivations/CONDITION_CONTINUE_RETROSPECTIVE_20261130.zh.md)。保留历史相反方案及所有原31项登记；结合真实Exp1/2数据，区分理论恒等式、实际观测、待证伪解释和备选设计。


**2026-11-30 · Behavior Testbeds：** [v1–v5 设计、实测与冻结状态](../results/behavior_testbeds_20261130/REPORT.zh.md)。v5 148候选（SEU43、Dual50、Fallback55），Dual/Fallback固定参考151次读数已结算，分别18/50、4/55符合本轮数值资格；SEU待核、正式面板未冻结。


**2026-11-30 · Condition Continue 双实验总况：** [统一 B11 结果及正在训练的 Exp2](../results/condition_continue_two_experiments_20261130/REPORT.zh.md) · [两实验公式与实现](../results/condition_continue_two_experiments_20261130/EXPERIMENTS.zh.md) · [LOO 51步复算](../results/condition_continue_two_experiments_20261130/LOO_AUDIT.zh.md)。Exp1 B11 Macro 56.64% vs 标准GRPO 57.80%；仅 LOO 相比同一 Δ 普通中心化的绝对优势量 +15.00%，0 符号变化。Exp2 已完成第1步 warmup，B11 未测。


**2026-11-30 · Shadow Commit LOO-PBRS（Formal B11，51步完整训练）：** [方法、训练与正式 B11 汇总](../results/shadow_commit_loo_b11_20261130/REPORT.zh.md) · [公式](../results/shadow_commit_loo_b11_20261130/METHOD.zh.md) · [B11 九榜对照](../results/shadow_commit_loo_b11_20261130/FORMAL_B11.zh.md)。Shadow Commit Micro 53.13%、Macro 56.64%、4.950 裁/题；标准 GRPO 53.87%、57.80%、4.248 裁/题；同题净 −61，未获得总体收益。


**2026-11-28 · 历史方案：When to Stop vs Continue。** [Oracle 2、6、3 的具体行为与实测结果](../results/4b_history_20261128/LOOK_STOP_RESEARCH_FOCUS.zh.md)。同首裁的96个前缀中，13题仅 Commit 对、6题仅 Re-examine 对；最佳固定 Commit 51/96，事后两臂选择57/96。结合最佳前缀与八抽覆盖，优先验证状态条件化的看停决策；暂不宣称新训练收益。

**2026-11-28 · Oracle 1–8 零训练机制诊断（全部完成）：** [八项设计、实测结果、反例与复现回执](../results/4b_history_20261128/ORACLE_1_8.zh.md)。360 个不同题目、3,301 个冻结生成请求；文本去污染 +4.17pp，re_examine 相对 commit −7.29pp，Pass@1 46.67%→Pass@8 73.33%，事后任一前缀正确 90/144（末端强制 58/144）；参考窗、剪枝与空间 overlay 的完整对照单列。该诊断不是新训练成绩或正式 B11 榜单。

**2026-11-28 · Formal B11 严格全量九榜（10 模型全部完成）：** [分榜成绩、B5 同题变化、实际裁图成本与来源核验](../results/4b_history_20261128/FORMAL_B11.zh.md)。每个模型 8,296 题，共82,960条真实 B11；4B 标准 GRPO 53.87%、B4 v5 52.53%、CoordFull 54.28%、TreeOPO 52.60%、SFT 49.52%，Qwen8B GRPO51 56.23%。原 B5 与快速混合 B11 保留为独立记录。

**2026-11-28 · 四组 4B 快速混合 B11 补评（非 Formal B11）：** [九项成绩、复用/新补组成及裁图分布](../results/4b_history_20261128/QUICK_MIXED_B11.zh.md)。GRPO 54.04%、B4 v5 53.33%、CoordFull 54.46%、TreeOPO 52.75%；各8,296题。CoordFull +0.42pp 但多裁约26%，严格正式结果已另行完成并单列。

**2026-11-28 · B4/B1 取证×用证联合诊断：** [行为样本库与正确/错误对照](../results/4b_history_20261128/B4_B1_BEHAVIOR_REGISTRY.zh.md)。CrossBench-140（100全错+40对照），完整题型切片并集887个去重UID，并保留全部8,158题的行为切片统计；优先区分实际取证覆盖和后续证据使用。

**2026-11-28 · 新发现的待验证 Gap：** [CrossBench-100：分散视觉证据搜集与整合](../results/4b_history_20261128/CROSSBENCH_GAP.zh.md)。九项基准中筛得100道同题五模型严格全错的多区诊断题（94题主集，59题计数/算术）；已有B5显示多数RL困难轨迹用满五裁预算，机制仍待区分。

**2026-11-28 · 主线设计及 B5 行为补充：** [设计谱系、协议关键词与 Recover](../results/4b_history_20261128/METHODS_AND_RECOVERY.zh.md) · [五模型 B5 关键词、裁图分布与同题配对](../results/4b_history_20261128/B5_BEHAVIOR.zh.md)；TreeOPO 全九项 B5 52.48%，3.657 裁/题，快速混合 B11 已单列；[Formal B11 已完成](../results/4b_history_20261128/FORMAL_B11.zh.md)。


**2026-11-28 · 4B 历史训练日志与曲线总入口：** [4B / SFT / 13K ZwZ2 / 标准 GRPO / B4 / TreeOPO 汇总](../results/4b_history_20261128/REPORT.zh.md)。冻结视觉标准 GRPO 与各 B4/TreeOPO 训练分段、分源 rollout 曲线、既有九项 B5 固定结果以及历史逐文件曲线。


Qwen3-VL-4B 在 caption v5.1 协议下多轮裁图后回答选择题。本仓库记录 RL 阶段的全部实验：同一 SFT 起点（A-SFT）、同一题池（rl4k）、同一评测（E1），比较不同的优化器、奖励、advantage 与信用分配。每个实验按“设定 / 定性 + 定量 / 训练 Log”三部分报告。

- **结果总表与图**：本页 §2；逐个结果目录：[results/RESULTS.md](../results/RESULTS.md)
- **完整阶段报告**（各方法公式、分源与配对表、案例、训练曲线、审计）：[docs/README_stage_20261106.md](../docs/README_stage_20261106.md)
- **代码**：[code/README.md](../code/README.md)　**协议**：[protocol/CAPTION_V51.md](../protocol/CAPTION_V51.md)　**实验流程**：[protocol/EXPERIMENT_LIFECYCLE.zh.md](../protocol/EXPERIMENT_LIFECYCLE.zh.md)

> **最新阶段进展与路线请示（2026-11-23 · 冻结视觉塔 + 4K 行为 SFT 底座）**：
> - 完成同起点 51 步全量九项 Benchmark（8,296 题，Tools B5）对照：`4K SFT` **`49.05%`** $\to$ `标准 GRPO` **`54.12%`** $\to$ `GRPO + B4 v5`（逐步边际空间势能）**`53.53%`**（`MMMU-Pro +1.62 pp`、`O3-Bench +1.16 pp`，`VisualProbe-Hard −13.21 pp`）；
> - 完成 `B1` 90 题答案槽校准冻结 4B 信息差审计（`7/90` 过门，`65/90` 原图已高置信）与 `B2` 控制视图 / 整栈金标读出 `T` 真实轨迹复放（88 轨，`VP-Hard` 翻转题整栈 `T` 排对 `22/28` vs `B2` `17/28`）；
> - **导师汇报主稿（含三段式数据、图表与四大请示问题）**：[results/ideaspark_b4_b1_b2_20261123/REPORT.zh.md](../results/ideaspark_b4_b1_b2_20261123/REPORT.zh.md) · **IdeaSpark 全系列推导与回退路线图**：[design/IDEASPARK_DERIVATION_AND_FALLBACK_ROADMAP_20261123.zh.md](../design/IDEASPARK_DERIVATION_AND_FALLBACK_ROADMAP_20261123.zh.md)。

> **正式训练线 formal_v1（2026-11-10）**：
> - 新的视图呈现规则：环境呈现、模型实际所见、回执像素说明三者一致，像素上限 2M；
> - 重做 SFT（Qwen3-VL-4B / 8B、InternVL3.5-4B / 8B）；
> - 重新筛选 12k RL 数据池：DeepEyes 8k + VisualProbe 4k，即 G1 V\* 3,000 / G2 图表 2,000 / G3 ThinkLite 3,000 / G4 VisualProbe 4,000；
> - 4 × RTX PRO 6000 上按 Mini-o3 配方训练，数据过一遍即停。
>
> 设定与数据见 [results/formal_v1_rl_20261110/REPORT.zh.md](../results/formal_v1_rl_20261110/REPORT.zh.md)。下面 §1–§2 的结果都属于 11-08 之前的旧呈现口径（数据加载器默认 589,824 像素二次缩小、A-SFT 起点、rl4k 题池），不能和 formal_v1 的数字直接比较。

## 1. 阶段记录（2026-11-06）

- **新底座 GRPO + R（回放补满）**：只改“哪些组进入更新”——本步全对 / 全错组换成上一步的混合组，每次更新的混合组 72 → 126；rollout 与 GRPO 相同（时长 1.02×）。E1 1450/2208（GRPO 1411、DAPO 1465）。多采 56% 新轨迹的 P（1438）未高于 R。[报告](../results/entry_ab_20261106/REPORT.zh.md)
- **GRPO 底座上点估计高于 GRPO 的方法**：A+B（奖励 + advantage 按任务尺度归一）、DTPO（中间 / 最终回合 token 权重）、R、P；95% 区间均含 0。
- **进行中**：坐标刻度检验——A-SFT 数据与协议改为 Qwen3-VL 原生 [0,1000] 整数坐标后重训 SFT，与现 A-SFT（[0,1]）在 E1 上比较。
- **下一步候选（未开训）**：在 R 上按首轮观察决策做条件基线分解，只用 L1 证据框判断首裁是否覆盖目标。

## 2. 结果总表（E1，step 32）

| 方法 | 底座 / 改动层 | rollout | MME-RW | V\* | WorldBench | MMMU-Pro | **4 bench 不加权** | 相对底座（不加权）[95% 区间] | 合并 /2,208 | 裁图 / 条 | 生成 token / 条 | 处理 token / 条 |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| A-SFT 起点（无 RL） | —（SFT） | — | 57.1 | 81.2 | 27.8 | 28.8 | 48.75 | — | 1252 | 0.994 | — | 5,015 |
| GRPO | 优化器（对照） | 1× | 66.4 | 84.4 | 33.5 | 31.4 | 53.92 | — | 1411 | 1.905 | 261 | 8,125 |
| **R：回放补满** | GRPO 底座 · 进入更新 | 1× | 67.8 | 86.6 | 38.7 | 29.5 | 55.66 | +1.74 [-0.97, +4.36] | 1450 | 2.161 | 264 | 9,100 |
| P：混合题追加一组 | GRPO 底座 · 进入更新 | 1.56× | 67.5 | 86.4 | 32.7 | **35.3** | 55.44 | +1.52 [-1.51, +4.48] | 1438 | 1.927 | 248 | 8,136 |
| DTPO | GRPO 底座 · 信用分配 | 1× | 68.0 | 86.4 | 35.5 | 32.1 | 55.48 | +1.55 [-1.48, +4.57] | 1447 | 3.357 | 395 | 15,579 |
| A+B | GRPO 底座 · 奖励 + advantage 归一 | 1× | 66.6 | 83.7 | **39.5** | 34.0 | 55.95 | +2.02 [-0.84, +4.81] | 1429 | 2.404 | 342 | 10,047 |
| A+B+C | GRPO 底座 · A+B + 续答行 | 1× | 65.6 | **87.3** | 33.9 | 30.1 | 54.23 | +0.30 [-2.46, +3.04] | 1412 | 2.337 | 326 | 10,181 |
| GRPO+A | GRPO 底座 · 奖励 | 1× | 66.9 | 85.3 | 33.5 | 31.4 | 54.26 | +0.33 [-2.49, +3.14] | 1421 | 4.020 | 440 | 18,034 |
| G1（读值一致性） | GRPO 底座 · 奖励 | 1× | 66.4 | 85.3 | 32.7 | 30.8 | 53.79 | -0.14 [-3.06, +2.84] | 1412 | 2.308 | 374 | 10,063 |
| strat | GRPO 底座 · advantage | 1× | 66.5 | 82.6 | 31.9 | 30.8 | 52.93 | -0.99 [-3.93, +1.85] | 1399 | 2.473 | 321 | 10,793 |
| max2 | GRPO 底座 · 奖励（psi v2） | 1× | 65.6 | 85.5 | 32.7 | 32.7 | 54.10 | +0.18 [-2.76, +3.04] | 1404 | 3.540 | 431 | 14,727 |
| DAPO | 优化器（动态采样） | 1.92× | **68.8** | **87.3** | 34.7 | **35.3** | **56.50** | +2.58 [-0.33, +5.52] | **1465** | 2.092 | 287 | 8,930 |
| Hτ（bbox 覆盖奖励） | DAPO 底座 · 奖励 | DAPO 式补采 | 67.9 | 85.7 | 33.1 | 32.1 | 54.69 | -1.82 [-4.37, +0.70] | 1437 | 2.546 | 305 | 10,872 |
| DAPO-SB | DAPO 底座 · advantage | 1.95× | 68.0 | 83.3 | 29.0 | 31.4 | 52.92 | -3.58 [-6.60, -0.58]\* | 1416 | 1.631 | 222 | 7,055 |
| GSPO | 优化器 | 1× | 66.2 | 83.5 | 35.1 | 34.0 | 54.69 | +0.77 [-2.04, +3.68] | 1412 | 2.263 | 278 | 9,756 |
| GiGPO | 优化器 | 1× | 63.4 | 83.0 | 37.5 | 29.5 | 53.36 | -0.56 [-3.20, +2.00] | 1371 | 1.998 | 275 | 8,506 |
| RLOO | 优化器 | 1× | 65.6 | 84.6 | 30.2 | 33.3 | 53.43 | -0.49 [-3.39, +2.51] | 1395 | 1.992 | 278 | 8,535 |
| RLOO + 首动作分叉 | RLOO 底座 · 辅助损失 | 约 2× | 60.8 | 81.9 | 30.6 | 25.0 | 49.60 | -3.83 [-7.13, -0.71]\* | 1307 | 1.372 | 203 | 6,266 |
| SAPO（单 rollout） | 优化器 | n=1 | 58.2 | 81.2 | 29.4 | 30.8 | 49.91 | -4.01 [-7.29, -0.84]\* | 1274 | 1.063 | 171 | 5,292 |

- 每个方法只与自己的优化器底座比较（GRPO 底座 vs GRPO，DAPO 底座 vs DAPO，RLOO 底座 vs RLOO）。区间：同一 (uid, sample_idx) 配对，来源内按题重采样 10,000 次（seed 20261105）；`*` = 区间不含 0。
- 粗体 = 该准确率列最高（不含 A-SFT）。“4 bench 不加权”= 四个来源准确率的平均；“合并”按题数加权（MME-RealWorld 占 61%），仅作旧口径参考。行按底座分组，不按分数排序。
- 表由 [make_main_table.py](../results/main_table/make_main_table.py) 从 [e1_by_bench_RP.json](../results/entry_ab_20261106/e1_by_bench_RP.json) 与 [costs.csv](../results/main_table/costs.csv) 生成。

![E1 by benchmark vs own base](../results/e1_by_bench_20261106/e1_by_bench_vs_base.png)
![R / P vs GRPO / DAPO](../results/entry_ab_20261106/entry_e1.png)

## 3. 设定与评测口径

| 项 | 值 |
|---|---|
| 起点 | A-SFT：Qwen3-VL-4B-Instruct，LoRA SFT（6,953 条逐轮样本 / 3,983 题，2 epoch），E1 .5670 |
| 协议 | caption v5.1：每轮 `<think>`（首行 `Step N \| WORD`）+ 一个动作（`<grounding>` 裁图，坐标为所选视图上的 [0,1] 相对值；或 `<answer>`）；最多 8 次裁图 |
| 奖励 | V·Y：合法终答且答对为 1，其余为 0（另加过程项的方法见各自报告） |
| RL | rl4k 4,096 题单遍；n=8；32 步 × 128 题；actor mini-batch 32 题；lr 1e-6；max_grad_norm 1.0；clip .2/.3；无 KL；seed 42 |
| E1 | 552 题 × 4 次采样 = 2,208 条：MME-RealWorld 339、V\* 112、WorldBench 62、MMMU-Pro 39 题；T=0.7、top_p 1；max_pixels 589,824；失败留分母；统一评分器 |

评测口径的已知差异：E1 的分辨率上限（约 576 个视觉 token / 图）远低于 Qwen3-VL-4B processor 默认上限（约 16,384），且为 4 次采样平均而非 greedy。基座直接作答 V\* 67.4，其他论文报告 Qwen3-VL-4B 无工具 V\* 78.5–80.1（[来源汇总](../literature/QWEN3VL_EVAL_PRACTICE.md)）。所有方法在同一 E1 口径下比较；与其他论文报告值不可直接比较。

## 4. 方法（公式见 [阶段报告 §1.4](../docs/README_stage_20261106.md)）

| 层 | 方法 |
|---|---|
| 优化器 | GRPO、DAPO（动态采样 + clip-high）、GSPO、GiGPO、RLOO、SAPO（单 rollout） |
| 进入更新 | R 回放补满、P 混合题追加一组 |
| 奖励 | G1 读值一致性、GRPO+A（尺度门控证据分 S）、max2（psi v2）、Hτ（bbox 覆盖） |
| advantage | A+B（任务尺度归一）、strat（同结果层中心化）、DAPO-SB（停止相对） |
| 信用分配 | DTPO（中间 / 最终回合权重） |
| 辅助损失 | RLOO + 首动作分叉 |

## 5. 目录

| 路径 | 内容 |
|---|---|
| [results/](../results/RESULTS.md) | 每个实验一个目录：报告、图、长表、匿名配对数据、复算脚本 |
| [code/](../code/README.md) | 各方法实际运行代码快照与 MANIFEST（sha256） |
| [protocol/](../protocol/) | caption v5.1 协议全文、外部模型协议、实验 14 阶段流程 |
| [design/](../design/) | 方法设计稿与冻结记录（含未实施的草案） |
| [docs/](../docs/) | 阶段报告全文快照（[11-06](../docs/README_stage_20261106.md)、[11-04](../docs/README_stage_20261104.md)、[更早](../docs/README_before_stage_20261104.md)） |
| context/、observations/、literature/、prompts/、cards/ | 导师要求整理、现象记录、文献摘记、给外部模型的提示词、方法卡片 |
| data/、figures/、scripts/、provenance/ | 早期汇总数据与图、绘图脚本、来源指纹 |

公开内容不含原始图像、题面与机器路径；原始轨迹与权重不在本仓库。复算说明见 [REPRODUCIBILITY.md](../REPRODUCIBILITY.md)。
