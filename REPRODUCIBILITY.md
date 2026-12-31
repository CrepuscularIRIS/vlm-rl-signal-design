# 可复算范围

**[8B 延迟信用方案 · Fast Mask 定总额，标准化 TRACE 定回拨比例](results/trace_share_20261230/README.md)** · [4B 离线复算](results/trace_share_20261230/EVIDENCE.zh.md) · [脚本](results/trace_share_20261230/inspect_share.py)

建议先关闭 B0，保留等量 Immediate 对照。4B 的 182 个窗口只用于离线诊断，新 8B 方案尚未训练。

**[一次额外前向估计证据互补 · MedPACT 双路径提案](results/immediate_delay_20261230/FOUR_STATE.zh.md)** · [公式实现](results/immediate_delay_20261230/four_state.py) · [算术检验](results/immediate_delay_20261230/test_four_state.py)

在 `results/immediate_delay_20261230/` 运行 `python3 -m unittest -v test_four_state.py`，核对概率与 TRACE 两种尺度。尚无四状态模型测量。

**[即时证据与延迟信用 · Fast Mask 和统一单框 TRACE](results/immediate_delay_20261230/README.md)** · [复算脚本](results/immediate_delay_20261230/verify.py) · [延迟读分](results/immediate_delay_20261230/delay.csv)

进入 `results/immediate_delay_20261230/`，运行 `python3 verify.py`。只需 NumPy，可复算 579 条即时读分和 182 窗的延迟代理 AUROC、配对区间。

**[2026-12-25 · 视觉信用分配实验与 AUROC 总表](results/credit_auroc_20261225/README.md)**

在 results/credit_auroc_20261225 中执行 `python verify.py`。核验 300 份文档、四张总表、225,486 个 CSV 分数字段、516 处 JSON 引用、七组低清通过率和 I51/D51 回拨参数。

[一句话、公式与结论](results/credit_auroc_20261225/FINDINGS.zh.md) · [实验目录](results/credit_auroc_20261225/CATALOG.md) · [低清与 BBox 手算](results/credit_auroc_20261225/LOGP.zh.md) · [九榜 SFT](results/credit_auroc_20261225/method/sft_latest_auc_20261225/REPORT.zh.md) · [历史协议对照](results/credit_auroc_20261225/method/latest_auc_20261225/REPORT.zh.md) · [原始文档包](results/credit_auroc_20261225/DOCUMENTS.zip) · [复核](results/credit_auroc_20261225/verify.py)

**[2026-12-25 · B5 新九榜｜五个 RL 检查点 × 旧回图与旧框四种条件](results/b5_history_rl_full9_20261225/REPORT.zh.md)**

2,526 个分片共 170,960 条记录，复用 30,836 条。提供匿名配对数据和按榜内图族配对重抽 5,000 次的复算脚本。

[得分与裁数](results/b5_history_rl_full9_20261225/summary.csv) · [分榜成绩](results/b5_history_rl_full9_20261225/benchmarks.csv) · [配对差值](results/b5_history_rl_full9_20261225/pairs.csv) · [敏感性分析](results/b5_history_rl_full9_20261225/sensitivity.csv) · [复算](results/b5_history_rl_full9_20261225/DATA.md)

**[2026-12-25 · B5 四组同题对照｜Qwen 与 InternVL 4B、8B SFT ＋ GLM-5.4](results/b5_api_sft_history_20261225/REPORT.zh.md)**

五个模型在同一批 128 题上完成 Full、Full 遮旧框、Latest、Latest 遮旧框，共 2,560 条后缀。原 16 题与补测 112 题分别列示。另附 Qwen 4B 和 8B 从原图开始的九榜 Full 记录，各 8,296 题。

[四组逐题表](results/b5_api_sft_history_20261225/by_question.csv) · [分榜得分和裁数](results/b5_api_sft_history_20261225/scores.csv) · [4B Full 全量](results/b5_api_sft_history_20261225/qwen4b_full.csv) · [8B Full 全量](results/b5_api_sft_history_20261225/qwen8b_full.csv) · [复算](results/b5_api_sft_history_20261225/DATA.md)

**[2026-12-25 · B5 九榜｜Full 与 Latest](results/latest_full_b5_20261225/REPORT.zh.md)**

五个 Step 51 检查点各测 8,296 题。Latest 保留题图和最新一张裁图，累计输入 token 减少 12.59%，但五组均裁都增加，Macro 变化的 95% 区间均跨零。建议主评测保留 Full。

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

**2026-12-18 · 逐刀 Gold 差分**　[固定千题与恢复验收](results/signed_gold_20261218/REPORT.zh.md) · [B0、保号 FW 与有符号 SG 公式](results/signed_gold_20261218/METHOD.zh.md) · [训练曲线](results/signed_gold_20261218/figures/training.png) · [数据与复算](results/signed_gold_20261218/REPRODUCE.zh.md)

**2026-11-28 · 主线设计及 B5 行为补充：** [设计谱系、协议关键词与 Recover](results/4b_history_20261128/METHODS_AND_RECOVERY.zh.md) · [五模型 B5 关键词、裁图分布与同题配对](results/4b_history_20261128/B5_BEHAVIOR.zh.md)；TreeOPO 全九项 B5 52.48%，3.657 裁/题，B11 待评。


**2026-11-28 · 4B 历史训练日志与曲线总入口：** [4B / SFT / 13K ZwZ2 / 标准 GRPO / B4 / TreeOPO 汇总](results/4b_history_20261128/REPORT.zh.md)。冻结视觉标准 GRPO 与各 B4/TreeOPO 训练分段、分源 rollout 曲线、既有九项 B5 固定结果以及历史逐文件曲线。


## 11-05 max2新增范围

[最新报告](results/sgv2_max2_20261105/REPORT.zh.md)。`python results/sgv2_max2_20261105/verify_delivery.py` 复核六条件各2208条匿名正确性、552题各4次、总体/分源四格、按题10000次bootstrap和文件SHA；该复用验证器保留strat256行专检，并对全部family行检查键唯一与数值有限。max2 355行及dev 0/25/32点另经私有原始日志回归测试（1 passed）；不将其写成公开原始日志复评分。`python results/sgv2_max2_20261105/plot_results.py --data results/sgv2_max2_20261105` 重画训练与E1全部图（需现有numpy/matplotlib）。

11-05 补充：`verify_delivery.py` 另核对 max2 长表 355 行，以及 `grpo_gap.json` 的总数、分档合计、分源净差与配对净差（−7）一致。`cd results/sgv2_max2_20261105 && python psi_v2.py` 在 2,000 个随机样例上把 psi 参考实现与训练代码 `code/methods/sg/v2/reward_sg.py`（`CAPTION_SG_PSI=max`，sha256 `ad9b81eb…`，与远端启动日志 code_sha `43b1ec2c5fd92b20` 对应的本地源码一致）逐数值对照。`grpo_gap.py` 需要两份私有 E1 轨迹（SHA 见 PROVENANCE.json），公开包只含其输出的聚合 `grpo_gap.json`。

公开包不含原始响应、题面、原图或权重。训练成本口径为32个step计时之和，包含计时内验证/保存，不是完整run墙钟；缺原训练退出码及逐rank更新事件。文件指纹见同目录`FILES.json`，私有输入指纹和重放边界见`PROVENANCE.json`。

## 11-05 strat新增范围

`python results/sgv3_20261105/verify_delivery.py` 核对四条件各2208条匿名正确性、552题各4次、总体/分源四格及按题bootstrap（10,000次，seed20261105）、256行strat训练指标与文件SHA。`python -m pytest results/sgv3_20261105/test_compare.py -q` 检查四格函数；`python results/sgv3_20261105/plot_delivery.py` 重画全部family及E1成本图。

[报告](results/sgv3_20261105/REPORT.zh.md) · [指纹](results/sgv3_20261105/PROVENANCE.json)。这不替代私有原始响应重评分、训练梯度或逐图重放。下方旧25条件验证器只覆盖原冻结范围。

本仓库不需要GPU、权重、SSH或模型API。

```bash
python -m pip install -r requirements.txt
python scripts/verify_bundle.py
python scripts/recompute_pairs.py --out recomputed
```

recompute_pairs读取11个主要公开条件，验证每条件2208条、552题、sample0–3、GT和来源一致，重算题级/来源得失与固定checkpoint下按题bootstrap区间。输出到recomputed，不覆盖冻结results。bootstrap 5000次、随机种子20261029，不代表训练multi-seed，区间不含训练seed不确定性，也未校正多重比较。

原始训练ledger/所有图像不在本库，所以仅凭此库不能重放训练梯度、独立判定裁图内容或验证全部GT。training_signals.json是先前CPU汇总结果，不能从E1反推。图片图表是实际数据绘制；验证曲线仅0/25/32三个记录点。

GitHub MCP读取可用Markdown病例与CSV，不必运行脚本。public仓库可通过GitHub和raw内容读取，但本次未代用户验证其具体网页Pro会话的MCP账号权限。

新增训练聚合可重画：`python scripts/plot_algorithm_curves.py --out recomputed/curves`。输入为公开192行逐步聚合和18个验证点；可核对合计并重画，不代表独立复核私有原始训练日志。旧冻结分数与轨迹不改。

## DTPO 与全条件总览

从仓库根执行 `python results/dtpo_e1_20261103/plot.py`。九组训练曲线、全条件取舍和 DTPO 逐步诊断均从同目录 CSV 重画。私有逐轨评分的输入指纹与公开聚合表分列；基线原始验证器的 25 条件、96 条审查计数只管其原有范围。[结果与全部图表](results/dtpo_e1_20261103/RESULTS.zh.md) · [流程与发布验收](protocol/EXPERIMENT_LIFECYCLE.zh.md)

## 11-06 README 总表

`cd results/main_table && python make_main_table.py ../entry_ab_20261106/e1_by_bench_RP.json costs.csv > main_table.md` 生成 README §2 的总表。准确率与配对区间来自 `e1_by_bench_RP.json`（统一评分器重算、来源内按题 bootstrap 10,000 次、seed 20261105）；成本列来自 `costs.csv`（各 run 报告中的 E1 裁图与 token 均值，source 列注明出处）。
