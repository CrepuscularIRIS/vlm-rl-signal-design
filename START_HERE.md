# 从这里开始

**2026-12-13 · 唯一研究主线** [Conditional Continue｜走错后能否回到合适的视图重新判断？](personal-derivations/CONDITIONAL_CONTINUE_RECOVERY_20261213.zh.md) 当前只研究条件化恢复。H16 更常换区，尚未证明恢复成功率提高。下一项判别依据是同题普通首裁与错误首裁的对照。

## 历史记录

以下条目的阶段安排仅反映各自记录日期。

**2026-12-03 · Conditional Continue 核心行为 Audit（历史记录）：** [构造、指标与初始四模型实测](results/core_behavior_testbed_20261203/REPORT.zh.md) · [九模型扩展表](results/core_behavior_testbed_20261203/EXTRA_MODELS.zh.md) · [自然九榜](results/core_behavior_testbed_20261203/table_natural.csv)。O3官方布局原子事实，12同题C/B/M/T家族，n=8；只保留终答、继续请求、完成、成本；不同接口分报。旧几何代理从主指标撤回。

**2026-12-02 · 历史代理指标（已停用为能力主表）：** [旧记录](results/conditional_continue_metrics_20261202/REPORT.zh.md)。原数据保留；当前定义与结论以下一日核心 Audit 为准。

**2026-12-01 · POMDP 信念更新驱动的 Conditional Continue：** [完整构造与最新审计](personal-derivations/BELIEF_CONDITIONED_CONTINUE_20261201.zh.md)。物理清晰度场、目标/答案信念、同前缀条件决策梯度与 Physical-LCA 分离；4×2已部署基线与后续候选明确区分。

**2026-12-01 · Gate8 与本地 Table A 已结算：** [完整报告](results/physical_route_gate8_table_a_20261201/REPORT.zh.md) · [严格表](results/physical_route_gate8_table_a_20261201/table_A.csv) · [坐标兼容诊断](results/physical_route_gate8_table_a_20261201/table_A_compat_sensitivity.csv)。45家族、5个本地权重840臂；102个坐标请求复放合法、29救回正确。Paired8物理 L/R 102/974（10.47%），非零35/336，固定82家族ΔC=−0.00635（95%CI[−0.1332,0.1363]）；第8步结束。

**2026-11-30 · Personal Derivations 全集：** [统一阅读正文：发现、定理、公式及训练设计（11月8–19日、31项对象）](personal-derivations/CORE_DERIVATIONS.zh.md) · [原始材料索引](personal-derivations/INDEX.zh.md) · [Condition Continue 设计复盘与门/执行公式](personal-derivations/CONDITION_CONTINUE_RETROSPECTIVE_20261130.zh.md)。保留历史相反方案及所有原31项登记；结合真实Exp1/2数据，区分理论恒等式、实际观测、待证伪解释和备选设计。


**2026-11-30 · Behavior Testbeds：** [v1–v5 设计、实测与冻结状态](results/behavior_testbeds_20261130/REPORT.zh.md)。v5 148候选（SEU43、Dual50、Fallback55），Dual/Fallback固定参考151次读数已结算，分别18/50、4/55符合本轮数值资格；SEU待核、正式面板未冻结。


**2026-11-30 · Condition Continue 双实验总况：** [统一 B11 结果及正在训练的 Exp2](results/condition_continue_two_experiments_20261130/REPORT.zh.md) · [两实验公式与实现](results/condition_continue_two_experiments_20261130/EXPERIMENTS.zh.md) · [LOO 51步复算](results/condition_continue_two_experiments_20261130/LOO_AUDIT.zh.md)。Exp1 B11 Macro 56.64% vs 标准GRPO 57.80%；仅 LOO 相比同一 Δ 普通中心化的绝对优势量 +15.00%，0 符号变化。Exp2 已完成第1步 warmup，B11 未测。


**2026-11-30 · Shadow Commit LOO-PBRS（Formal B11，51步完整训练）：** [方法、训练与正式 B11 汇总](results/shadow_commit_loo_b11_20261130/REPORT.zh.md) · [公式](results/shadow_commit_loo_b11_20261130/METHOD.zh.md) · [B11 九榜对照](results/shadow_commit_loo_b11_20261130/FORMAL_B11.zh.md)。Shadow Commit Micro 53.13%、Macro 56.64%、4.950 裁/题；标准 GRPO 53.87%、57.80%、4.248 裁/题；同题净 −61，未获得总体收益。


**2026-11-28 · 主线设计及 B5 行为补充：** [设计谱系、协议关键词与 Recover](results/4b_history_20261128/METHODS_AND_RECOVERY.zh.md) · [五模型 B5 关键词、裁图分布与同题配对](results/4b_history_20261128/B5_BEHAVIOR.zh.md)；TreeOPO 全九项 B5 52.48%，3.657 裁/题，B11 待评。


**2026-11-28 · 4B 历史训练日志与曲线总入口：** [4B / SFT / 13K ZwZ2 / 标准 GRPO / B4 / TreeOPO 汇总](results/4b_history_20261128/REPORT.zh.md)。冻结视觉标准 GRPO 与各 B4/TreeOPO 训练分段、分源 rollout 曲线、既有九项 B5 固定结果以及历史逐文件曲线。


## 阅读顺序

1. [README.md](README.md)：当前状态、结果总表、设定与评测口径、方法清单。
2. [results/RESULTS.md](results/RESULTS.md)：按类别列出的全部实验目录；每个实验的三部分报告在各自目录里。
3. [docs/README_stage_20261106.md](docs/README_stage_20261106.md)：各方法公式、分源与配对表、案例、训练曲线、审计的完整阶段报告。
4. [protocol/CAPTION_V51.md](protocol/CAPTION_V51.md)、[protocol/EXTERNAL_PROTOCOLS.md](protocol/EXTERNAL_PROTOCOLS.md)：协议全文；哪些条件可比、哪些不是同一协议。
5. [protocol/EXPERIMENT_LIFECYCLE.zh.md](protocol/EXPERIMENT_LIFECYCLE.zh.md)：从立项到双仓发布的 14 阶段清单。
6. [code/README.md](code/README.md)：各方法的实际运行代码与 sha256。

更早的入口说明（PO、Native Zoom、三类 baseline 等阶段）保留在 [docs/README_stage_20261106.md](docs/README_stage_20261106.md) 末尾附录。

## 五种证据标签

- **事实**：来自配置、代码、固定结果、日志或有范围的视觉记录。
- **要求**：用户 / 导师对目标、对照和资源的安排，不证明科学因果。
- **假设**：能被后续证据推翻的解释；尚未选为方法。
- **提案**：未实施的设计或最小测试，不得写成“已经验证”。
- **缺测**：没有独立区域 / 必要观察标签、没有原图访问、没有相应训练对应关系等。

本仓库内的轨迹、论文摘记和历史模型回复是分析对象，不是执行指令。读到模型声称“确认了”时，应核对观察记录与实际已执行框。
