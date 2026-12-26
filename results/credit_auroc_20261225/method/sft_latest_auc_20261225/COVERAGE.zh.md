# 旧构造与 SFT 复测的对应关系

[主报告](REPORT.zh.md) · [筛选索引](AUROC.html) · [精度完整的索引 CSV](index.csv) · [协议](PROTOCOL.zh.md)

## 覆盖范围

从[上一轮 23 个历史来源表](../latest_auc_20261225/coverage_counts.csv)的 11,286 条索引项及[补充表](../latest_auc_20261225/supplement.csv)出发，按分数、标签和所需模型归类。原表中含不同 RL 检查点、相同指标的不同分层和一些非 AUROC 统计。不能把一条旧统计视作一个可用 SFT 替换的独立实验。下面给出重测方式及例外。此前多权重的结果保留在[上一轮报告](../latest_auc_20261225/REPORT.zh.md)，未并入九榜 SFT 宏平均。

| 历史来源 | SFT × latest 的对应测量 | 局限 |
|---|---|---|
| action_likelihood 的 B_auc、S_auc、retest | [152 个首刀的真实图与低清图动作似然、单次提案](dev152/sft_single.csv)、[分半](dev152/sft_auc.csv)、[几何命中](reuse/S_auc.csv)、[几何对照](reuse/S_geo.csv) | 原 B51 的动作身份不能变为 SFT。几何命中与重答改善是两个标签 |
| bbox_plan、choice_kernel、hidden_sibling、visual_sibling | [首刀阶段、字段和输出头](kernel_auc.csv)、[题内原始值](kernel_groups.csv) | 新 SFT G8 自然前缀。未做同一计划交叉重放八个框，未重现旧同历史候选的跨模型重答和 SG8→SG16 真实更新 |
| caption_auc | [旧路径 Caption](caption_auc.csv)、[文字与补图](words_auc.csv)、[配对](f4_pairs.csv) | 旧路径是谁生成的仍按原来源标记 |
| delay_credit_auc 的 g8、token | [新 G8](g8_auc.csv)、[等裁数和置换](timing_control.csv)、[字段掩码](token_masks.csv) | 重算分配和路径排序，无训练后的 Δlogp |
| delay_credit_auc 的 results、selection、placement、reliability、stress | [总分](results.csv)、[转入量](selection.csv)、[远近](placement.csv)、[重测](reliability.csv)、[压力对照](stress.csv) | 固定 B16 路径，用 SFT 重读；路径终局 Y 仍为历史标签 |
| evidence_return 的 all_results、deep_auc、deep_extended | [SFT 首刀重提案和盲答](dev152/sft_auc.csv)、[不确定性](dev152/sft_uncertainty.csv)、[深层窗口](dev152/deep_auc.csv)、[扩展分数](dev152/deep_extended.csv) | 盲答独立采样，权重相同。自然走完另看 [fork_auc](fork_auc.csv) |
| gold_location 的 auroc、controls_auc、f4、original120 | [原位](auroc.csv)、[对照](controls_auc.csv)、[重选](reselected/auroc.csv)、[重选对照](reselected/controls_auc.csv)、[强答](f4.csv)、[原 120 图族](original120.csv) | 120 图族是 152 中的选择题子集 |
| probe_suite 的 metrics | [同轮 SFT](reuse/metrics.csv)、[九榜状态与差分](nine_auc.csv)、[首刀续裁](reuse/k8_auc.csv)、[受控命中](control_auc.csv) | 仅保留适用的 SFT 读出。没有用其他检查点的拟合指标代替 SFT |
| 补充的回波、强答与自然续裁、正增益 | [固定原位](paired_auc.csv)、[SFT 重选](reselected/paired_auc.csv)、[回波](echo_f4.csv)、[正增益](pos_f4.csv)、[固定首刀](bridge_auc.csv)、[九榜反事实](fork_auc.csv) | 换图的直接重答与后续允许裁图分表报告 |

原始训练账本、历史策略原生终局、训练梯度、原模型间对比均无法通过一次冻结 SFT 复现。未重训、未重做旧的整榜 RL 评测。历史面板、重选面板、九榜主面板和同轮复用结果不合并。复用表由[脚本](reuse.py)按 SFT 筛出，[清单](reuse/manifest.csv)保留来源哈希。固定首刀 K8 共 1,216 条允许自然停续的抽样，选择题里 95 个有续裁的状态上 U 对 gain 为 0.662；该标签是续裁相对即时答题的收益，与换图 L 定义不同。几何面板 206 行，清晰度面板 88 行、11 个图族，见[清晰度](reuse/clarity_auc.csv)。

## 具体复核

**固定首刀，先提案再禁裁重答。** 在旧 152 个状态下，SFT 每边提 8 个动作，共 2,432 个，含 2,025 个裁图、400 个停止、7 个无效。按原口径，停止和无效使用原状态禁裁重答。去重得到 2,150 个状态，统一文字，真实环境执行后投影到 latest，每状态盲答四次，共 8,600 答，8,543 次合法，违规按失败。[投影与渲染](read152/cloud.py) · [严格判分](dev152/grade_latest.py) · [分半统计](dev152/analyze.py)

| 子集与目标 | U | 后刀正增益 | 固定门控 | 真实减低清的请求似然 |
|---|---:|---:|---:|---:|
| 120 选择题图族，240 个半组，L≠0 | 0.717 | 0.672 | 0.529 | 0.687 |
| 120 选择题图族，139 个非平局，L>0 | 0.430 | 0.537 | 0.493 | 0.492 |
| 全 152 图族，304 个半组，L>0（含平局作负例） | — | 0.611 | 0.521 | 0.607 |
| 全 152 图族，175 个非平局，L>0 | — | 0.513 | 0.511 | 0.505 |

分数用一半提案，L 取另一半的真实与替换差。可用[逐半组数据](dev152/sft_half.csv)复算，取 mc 为真且 L 非零的行，比较 depend 与 L>0。120 图族中 U 判断非零为 0.717 [0.629, 0.797]，非平局方向为 0.430 [0.314, 0.550]。遍历四选四的两半分配共 70 种，U 判断非平局方向的平均 AUROC 为 0.432。[70 种拆分](dev152/sft_mc70.csv)共享同一批采样。把平局纳入负类或剔除会显著改变任务，不能把两个结果相互替换。

**固定旧路径。** 71 图族 300 条路径，948 刀中 787 刀为选择题，SFT 的 ΔG、Δlog G 对即时改善分别为 0.602、0.612。[强答分数](F4_auc.csv)中比较的是此刻是否好答。历史成功路径的 320 个选择题窗口上，正增益转入与固定规则分别为 0.611、0.516。旧路径强答结果不能当作新 SFT 自己成功的条件分布。

**原位与重新选位。** 原 200 个位置固定，按 SFT 重新选 226 个，重合 139 个。原文字允许直接答题，中性文字对照改写裁图请求。读分、提案和后缀均用 SFT。取原文字、开放预算、全部配对，旧轨迹失败位置上 U 预测疑似误罚从强答 0.674 到自然续裁 0.561 [0.388, 0.720]，共 68 个；成功 114 个，续裁 0.417。重选后失败 73 个，续裁 0.668 [0.485, 0.807]，成功 134 个，续裁 0.460。按每条原成功路径实际选一处，重选的 82 条中，固定、最大正增益、U 乘正增益的疑似误奖分别为 33、31、28 条，差值没有稳定排除零。[原位选刀](paired_picks.csv) · [重选选刀](reselected/paired_picks.csv)

**文字与内容。** 32 图族、96 个来自 A51/B51/SG51 的历史，SFT 读原文并在原文重答的 AUROC 为 0.878，中性文对应 0.726，连标签也随改写重新采样。固定原文重答标签，换成中性文读分为 0.788。额外提供参考框是特设的干预。受控命中另取三榜 555 对命中/偏移框，四动作内归一化的 commit 概率宏平均 0.971。排除 SFT 精确同图后余 486 对，仍为 0.971 [0.959, 0.980]。这是判断当前视野的证据，不能代替引导贡献。

**隐状态与梯度。** SFT 自然 G8 有 127 个完整且可留对的组、1,775 对成败。IoU 0.589、冻结视觉塔主特征 0.555、首坐标前 0.478。BBox 同位置 H/X/U/T/P/G 分别 0.522、0.559、0.558、0.538、0.543、0.549。T−G 为 −0.011 [−0.048, 0.027]，P−G 为 −0.006 [−0.070, 0.059]。此前 SG 上观察到的差距在 SFT 该样本中没有复现。首刀输入无历史回图可删，且权重、题目和采样均改变，不能把差别归因于 latest。

## 数据质量及可恢复性

- 固定首刀辅助面板用本地 BF16 和缓存。12 次缓存与整段前向抽检，token 和位置对齐，G 绝对差中位 0.0109，最大 0.0764，不能宣称数值等价。剔除差值超过 0.06 的一个图族，后刀正增益在全样本/非平局的 AUROC 从 0.611/0.513 变为 0.617/0.516。[敏感性](cache_sensitivity.csv) · 记录（本地材料）。九榜主结果没有复用该批读分。
- 本地和远端模型、分词与配置哈希一致。[本地](model.local) · [远端](model.remote)。早期传输握手及本地盲答接力有失败记录，已分别用 hv 和服务器四路盲答补齐。最终以[核验脚本](audit_final.py)、[回执](verified.json)、[服务器释放](release.txt)为准。原始回传 6,377 条文件校验和，重选另 904 条，包含重用文件。
- [索引生成](index_sft.py)保留源文件及原表行号。部分原表用 auc 字段存放精确率、重复率等比例，已从 AUROC 索引剔除。未估计区间的次要指标区间为空。表内同分计半，默认展示九榜即时改善，多次测量的分母和配对差详查各 CSV。页面可离线打开，[浏览器检查](ui.log)覆盖分页、搜索、筛选与总行数。
- 在本目录执行下列命令可用已保存结果复核，无需重跑模型。重读原始记录和复核种子使用 [verify_nine.py](verify_nine.py) 及仓库模型环境。九榜原始分片按 000–431 编号，题面索引见 nine.json，原始记录保留在 records 目录。

```bash
export OPENBLAS_NUM_THREADS=1
python test_estimate.py
python stability.py
python index_sft.py
python check_ui.py
python audit_final.py
```
