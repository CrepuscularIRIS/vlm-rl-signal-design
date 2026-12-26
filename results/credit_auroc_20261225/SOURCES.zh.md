# 逐表核对 AUROC 的来源

[一句话、公式与判断](FINDINGS.zh.md) · [归档入口](README.md) · [全部原文目录](CATALOG.md)

下表按原索引首次出现的次序列出每一个来源。行数是索引条目数，同一实验可有多种读者、目标、筛选和配对口径。空值沿用原表。各表不独立，不合并求平均。

## 历史构造 · 23 个来源，11,286 行

[索引 CSV](method/gold_echo_20261224/historical.csv)。点击测试名打开具体文件，按索引内的 line 定位原始行或 JSON 记录。

| 序号 | 测试 | 面板 | 索引行数 | 有值行数 |
|---:|---|---|---:|---:|
| 1 | [逐刀概率、分布与强答改善](method/action_likelihood_20261221/retest/all_auc.csv) | action_likelihood | 2,097 | 2,097 |
| 2 | [B51 低清干预与几何命中](method/action_likelihood_20261221/B_auc.csv) | action_likelihood | 480 | 480 |
| 3 | [SFT 低清干预与几何命中](method/action_likelihood_20261221/S_auc.csv) | action_likelihood | 532 | 532 |
| 4 | [状态、停续、长度与恢复探针](method/probe_suite_20261218/metrics.csv) | probe_suite | 174 | 174 |
| 5 | [Caption、回图与新增细节](method/caption_auc_20261221/auc.csv) | caption_auc | 381 | 381 |
| 6 | [同题路径成败](method/delay_credit_auc_20261222/g8.csv) | delay_credit_auc | 320 | 320 |
| 7 | [即时、延迟与最终入账](method/delay_credit_auc_20261222/results.csv) | delay_credit_auc | 406 | 406 |
| 8 | [按 token 分摊后的读数](method/delay_credit_auc_20261222/token.csv) | delay_credit_auc | 6 | 6 |
| 9 | [等量信用移到不同距离](method/delay_credit_auc_20261222/placement.csv) | delay_credit_auc | 32 | 32 |
| 10 | [重答与标签稳定性](method/delay_credit_auc_20261222/reliability.csv) | delay_credit_auc | 54 | 54 |
| 11 | [窗口门控与转入](method/delay_credit_auc_20261222/selection.csv) | delay_credit_auc | 30 | 30 |
| 12 | [标签与分层敏感性](method/delay_credit_auc_20261222/stress.csv) | delay_credit_auc | 70 | 70 |
| 13 | [真图和替换图的下一步提案](method/evidence_return_20261224/all_results.csv) | evidence_return | 1,422 | 1,422 |
| 14 | [深轮分数及附加对照](method/evidence_return_20261224/deep_extended.csv) | evidence_return | 266 | 266 |
| 15 | [深轮改善](method/evidence_return_20261224/deep_auc.csv) | evidence_return | 180 | 180 |
| 16 | [前刀选位与疑似错配](method/gold_location_20261224/auroc.csv) | gold_location | 3,948 | 3,948 |
| 17 | [选位对照与稳健性](method/gold_location_20261224/controls_auc.csv) | gold_location | 396 | 396 |
| 18 | [固定首刀的换图分歧与方向](method/gold_location_20261224/original120.csv) | gold_location | 144 | 144 |
| 19 | [逐刀四答改善](method/gold_location_20261224/f4.csv) | gold_location | 176 | 176 |
| 20 | [请求与回图隐藏状态](method/hidden_sibling_20261222/receipts/stats.json) | hidden_sibling | 26 | 26 |
| 21 | [冻结视觉塔与几何基线](method/visual_sibling_20261222/receipts/results.json) | visual_sibling | 24 | 24 |
| 22 | [同位置选择、期望和输出头梯度](method/choice_kernel_20261222/receipts/stats.json) | choice_kernel | 42 | 42 |
| 23 | [共同计划与 BBox 增量](method/bbox_plan_20261222/receipts/stats.json) | bbox_plan | 80 | 80 |

## SFT × Latest · 45 个来源，118,601 行

[索引 CSV](method/sft_latest_auc_20261225/index.csv)。点击测试名打开具体文件，按索引内的 line 定位原始行或 JSON 记录。

| 序号 | 测试 | 面板 | 索引行数 | 有值行数 |
|---:|---|---|---:|---:|
| 1 | [当前可答性、行为、逐刀改善](method/sft_latest_auc_20261225/nine_auc.csv) | 九榜 · 自主探索 | 23,470 | 23,209 |
| 2 | [排除无效强答](method/sft_latest_auc_20261225/forced_valid_auc.csv) | 九榜 · 自主探索 | 96 | 96 |
| 3 | [换图后自然续裁与疑似错配](method/sft_latest_auc_20261225/fork_auc.csv) | 九榜 · 换图续裁 | 36,054 | 34,096 |
| 4 | [同题同裁数，首刀分数对终局的排序](method/sft_latest_auc_20261225/g8_auc.csv) | 九榜 · 同题首刀 | 960 | 960 |
| 5 | [视觉、隐藏状态与选择核](method/sft_latest_auc_20261225/kernel_auc.csv) | 九榜 · 同题首刀 | 730 | 730 |
| 6 | [受控目标命中](method/sft_latest_auc_20261225/control_auc.csv) | 受控题 · 命中目标 | 168 | 168 |
| 7 | [强答改善的不同分数](method/sft_latest_auc_20261225/F4_auc.csv) | 固定旧路径 · SFT 重答 | 376 | 376 |
| 8 | [延迟改善](method/sft_latest_auc_20261225/delay_auc.csv) | 固定旧路径 · SFT 重答 | 126 | 126 |
| 9 | [当刀、后刀及入账](method/sft_latest_auc_20261225/results.csv) | 固定旧路径 · SFT 重答 | 310 | 310 |
| 10 | [等量错位与距离](method/sft_latest_auc_20261225/placement.csv) | 固定旧路径 · SFT 重答 | 32 | 32 |
| 11 | [转入量选窗](method/sft_latest_auc_20261225/selection.csv) | 固定旧路径 · SFT 重答 | 30 | 30 |
| 12 | [重复测量](method/sft_latest_auc_20261225/reliability.csv) | 固定旧路径 · SFT 重答 | 54 | 54 |
| 13 | [改标签与分层](method/sft_latest_auc_20261225/stress.csv) | 固定旧路径 · SFT 重答 | 72 | 72 |
| 14 | [后刀进展](method/sft_latest_auc_20261225/dev152/deep_auc.csv) | 固定旧路径 · SFT 重答 | 180 | 180 |
| 15 | [后刀读分扩展](method/sft_latest_auc_20261225/dev152/deep_extended.csv) | 固定旧路径 · SFT 重答 | 266 | 266 |
| 16 | [文字和图像增量](method/sft_latest_auc_20261225/caption_auc.csv) | 固定旧路径 · SFT 重答 | 363 | 363 |
| 17 | [同题及同轨比较](method/sft_latest_auc_20261225/f4_pairs.csv) | 固定旧路径 · SFT 重答 | 208 | 208 |
| 18 | [回波和误配代理](method/sft_latest_auc_20261225/echo_f4.csv) | 固定旧路径 · SFT 重答 | 2,160 | 2,160 |
| 19 | [正增益转入](method/sft_latest_auc_20261225/pos_f4.csv) | 固定旧路径 · SFT 重答 | 14 | 14 |
| 20 | [前后刀改善](method/sft_latest_auc_20261225/f4.csv) | 固定旧路径 · SFT 重答 | 176 | 176 |
| 21 | [换图差与信用错配](method/sft_latest_auc_20261225/auroc.csv) | 固定位置 · 200 | 3,948 | 3,948 |
| 22 | [换图控制项](method/sft_latest_auc_20261225/controls_auc.csv) | 固定位置 · 200 | 396 | 396 |
| 23 | [提案引导与贡献方向](method/sft_latest_auc_20261225/guide.csv) | 固定位置 · 200 | 6,930 | 6,930 |
| 24 | [强答和自然续裁配对](method/sft_latest_auc_20261225/paired_auc.csv) | 固定位置 · 200 | 10,560 | 10,560 |
| 25 | [深轮续裁收益](method/sft_latest_auc_20261225/deep_auc.csv) | 固定位置 · 200 | 2,605 | 2,605 |
| 26 | [相邻窗口评分对比](method/sft_latest_auc_20261225/comparison_auc.csv) | 固定位置 · 200 | 70 | 70 |
| 27 | [换图差与信用错配](method/sft_latest_auc_20261225/reselected/auroc.csv) | 重新选位 · 226 | 3,948 | 3,948 |
| 28 | [换图控制项](method/sft_latest_auc_20261225/reselected/controls_auc.csv) | 重新选位 · 226 | 396 | 396 |
| 29 | [提案引导与贡献方向](method/sft_latest_auc_20261225/reselected/guide.csv) | 重新选位 · 226 | 6,930 | 6,930 |
| 30 | [强答和自然续裁配对](method/sft_latest_auc_20261225/reselected/paired_auc.csv) | 重新选位 · 226 | 10,560 | 10,560 |
| 31 | [深轮续裁收益](method/sft_latest_auc_20261225/reselected/deep_auc.csv) | 重新选位 · 226 | 2,605 | 2,605 |
| 32 | [相邻窗口评分对比](method/sft_latest_auc_20261225/reselected/comparison_auc.csv) | 重新选位 · 226 | 70 | 70 |
| 33 | [120 族换图分歧](method/sft_latest_auc_20261225/original120.csv) | 固定首刀 · SFT 提案和重答 | 24 | 24 |
| 34 | [跨读数对照](method/sft_latest_auc_20261225/bridge_auc.csv) | 固定首刀 · SFT 提案和重答 | 36 | 36 |
| 35 | [分半交叉读分](method/sft_latest_auc_20261225/dev152/sft_auc.csv) | 固定首刀 · SFT 提案和重答 | 712 | 712 |
| 36 | [单请求和低清干预](method/sft_latest_auc_20261225/dev152/sft_single.csv) | 固定首刀 · SFT 提案和重答 | 198 | 198 |
| 37 | [不确定性与留出方向](method/sft_latest_auc_20261225/dev152/sft_uncertainty.csv) | 固定首刀 · SFT 提案和重答 | 420 | 420 |
| 38 | [文字和补图](method/sft_latest_auc_20261225/words_auc.csv) | 文字和补图 · SFT | 15 | 15 |
| 39 | [八条自然后缀与继续价值](method/sft_latest_auc_20261225/reuse/k8_auc.csv) | 同轮复用 · SFT 首刀 | 580 | 580 |
| 40 | [状态、成功和长度](method/sft_latest_auc_20261225/reuse/metrics.csv) | 同轮复用 · SFT 首刀 | 40 | 40 |
| 41 | [请求似然与目标位置](method/sft_latest_auc_20261225/reuse/S_auc.csv) | 同轮复用 · SFT 几何与清晰度 | 624 | 624 |
| 42 | [几何和覆盖对照](method/sft_latest_auc_20261225/reuse/S_geo.csv) | 同轮复用 · SFT 几何与清晰度 | 532 | 532 |
| 43 | [清晰度](method/sft_latest_auc_20261225/reuse/clarity_auc.csv) | 同轮复用 · SFT 几何与清晰度 | 1 | 1 |
| 44 | [即时、延迟、置换与单用后刀](method/sft_latest_auc_20261225/timing_control.csv) | 九榜 · 首刀时序与置换 | 300 | 300 |
| 45 | [随机翻转与分歧噪声](method/sft_latest_auc_20261225/noise.csv) | 九榜 · 换图噪声复核 | 256 | 256 |

## 历史索引换协议后怎样对应

[逐行覆盖](method/latest_auc_20261225/coverage.csv)沿用 11,286 行历史分母，10,155 行使用 Latest，567 行沿用固定终局，552 行留档，12 行输入相同。另有[补充表](method/latest_auc_20261225/supplement.csv) 24,524 行，包含原始、固定与重新选位的不同对照。两张表与上面的清单有交集。

[覆盖统计](method/latest_auc_20261225/coverage_counts.csv) · [补充对照计数](method/latest_auc_20261225/supplement_counts.csv) · [SFT 复用与缺项](method/sft_latest_auc_20261225/COVERAGE.zh.md) · [验证程序](verify.py)
