# 复算与口径

[返回综合报告](REPORT.zh.md) · [总分](summary.csv) · [180 组分榜分数](benchmarks.csv)

## 范围与验收

本轮于 2026-12-26 01:16 UTC（美东 12 月 25 日）完成，队列退出码 0。按最终冻结清单，原计划在首次计分前去掉 MME Lite、MMMU Pro 和 WorldBench。实际九榜为 VisualProbe Hard 106、O3Bench 345、V* 191、TreeBench 405、HRBench 4K 与 8K 各 800、MMStar 1,500、ChartQA 2,500、BLINK 1,901。五模型各四种输入，共 20 条件。

- 核对完成回执、队列状态、2,526 个分片、逐题键唯一性和各模型的输入图文件摘要。逐题核对严格评分、可解析状态、终止原因、协议、裁数、复用与是否进入可改变历史的轮次。再核对逐榜及整体正确数、均裁、用满预算数、未交卷数等与原始结果汇总一致。
- 复用的 30,836 条都来自 Full 和 Latest。其中共同六榜合计 26,470 条，MMStar 4,366 条。其余 140,124 条为新结果。复用分片按原记录 SHA-256 核对。分片表给出文件摘要与条数，未发布原始题图、原始题号、标准答案、模型原文或私有路径。
- 运行中旧框替换器曾遇到合法动作后仍有尾随文字并停止。修复后按执行解析器定位坐标，Full 与 Latest 各 3,270 次原有投影一致，两档遮框各 3,269 次一致、各修复 1 次，随后续跑。缓存配置变更的 A51 抽检为 32 题、128 条采样轨迹一致，未验证所有模型逐项等价。
- 终止状态为 answer 150,667、invalid 19,821、truncated 448、budget_no_answer 24。无效、截断、未交卷均留在分母内。协议不干净、没有可解析答案、终止状态不是 answer 是三个不同的计数。

## 评分与生成

按题和轮次派生随机种子，基础值 20261017，温度 0.7，top-p 1，每条件每题 1 条。B5 最多执行 5 刀，常规 6 轮，第五刀后允许 1 次预算恢复轮。生成总上限 8,192 token，上下文 32,768。Full 与 Latest 的差异仅涉及旧回图可见性。后缀 mask 表示将旧请求的 bbox_2d 值和旧回执的归一化范围替换为 hidden。四种条件的历史可见性处理均不改环境真实坐标。

ChartQA 采用原评测的宽松判分。首尾空白去除后，带百分号的数除以 100。双方均为有限数字时，绝对误差不超过标准值绝对值的 5% 即算对，标准值为零时要求数值相等。其他文本去首尾空白并忽略大小写作精确比对。其余八榜采用项目严格判分。MMStar 保留原评测中 5 道参考图缺失记录，敏感性分析中可只保留其余 1,495 道。

## 文件与指标

- [paired.csv.gz](paired.csv.gz) 每行是一个匿名 item 在指定 model 和 mode 下的结果。bench 为榜名。family 是单榜内共享任一相同图像文件的题目经传递合并后的编号，按原始字节哈希匹配，不合并不同编码或分辨率。images 为初始图数。missing_ref 标记 MMStar 已知缺图。reuse 标记复用。
- correct 是主判分，strict 是项目严格判分。crops 为成功裁数。end 是终止类型，valid 为提取到严格答案，clean 为协议通过。ref_error 表示最后一次无效请求记录了不可用的参考图来源，invalid_turn 为无效轮次，其余记 0。prompt、gen 是全轨累计输入和生成 token 数。
- exposed_turns 是已有至少两次成功裁图后的输入轮数。prefix_id 是前两轮生成文本及执行框组合的匿名等价类，0 表示没有进入后续输入。仅在同题内比较。相同编号不保证后续采样耦合。
- [summary.csv](summary.csv) 和 [benchmarks.csv](benchmarks.csv) 的 micro、macro 为百分数。crops 为均裁，crop_total 为总裁数，cap5 为用满五刀的题数，zero 为零裁题数，exposed 为进入可改变历史的轮次的题数。分榜 micro 即单榜正确率。
- [pairs.csv](pairs.csv) 与 [pairs_by_bench.csv](pairs_by_bench.csv) 均按 target 减 base，比同模型的六对条件或同条件的十对模型。wins 指原错现对，losses 指原对现错，net 为两者之差。net_when_either 系列是满足所列条件的配对贡献的净增题数，子集可能重叠。delta_hits_pp 等于该行的逐题正确率差，delta_crops 为均裁差。no_blink 表示统一去掉 BLINK。
- [effects.csv](effects.csv) 中 mask_full、latest_visible、both_vs_full 分别为仅遮框、仅丢旧图、同时改变两者相对 Full 的配对差。mask_mean 与 latest_mean 是对应因素在另一因素两档下的平均差。interaction 为 Latest 下遮框收益减 Full 下遮框收益。equal_weight 是五个固定检查点的等权平均。后缀 lo、hi 是 95% 区间端点。pp 表示百分点。
- [sensitivity.csv](sensitivity.csv) 分别给出剔除 BLINK、BLINK 只留单图题、MMStar 只留参考图可用题、所有榜统一项目严格判分四种口径，其他榜均保留。[blink.csv](blink.csv) 按输入图数细分。[prefix.csv](prefix.csv) 按前缀是否相同及是否有后续输入细分。
- [provenance.json](provenance.json) 记录范围、协议和原始文件校验值。[shards.csv](shards.csv) 记录分片摘要。原始文件留在实验存档，公开包可复算统计，不含重新生成或重新判答所需的私有输入。

## 在本目录复算

验证环境为 Python 3、NumPy 2.2.6、pandas 2.3.2、Matplotlib 3.10.9。表格仅需前两个库。绘图的字体和渲染环境可能影响图像文件摘要。

```bash
sha256sum -c SHA256SUMS
OPENBLAS_NUM_THREADS=1 python reproduce.py
python plot.py
```

复算脚本在各榜内对 6,053 个图族分层有放回抽样，种子 251225。每次抽取与该榜原图族数相同的图族，保留族内所有题，同一套抽样权重用于全部 20 条件。每次用实际抽到的总题数计算 Micro 和均裁，再对单榜正确率取等权均值得到 Macro。报告 5,000 次配对差的 2.5% 与 97.5% 分位数。八榜区间在每次抽样中一起移除 BLINK。跨榜重复图和近似重复图可能仍有关联。

## 报告图表

[绘图脚本](charts.py) 从总分和分榜 CSV 生成总览、九张逐榜对照和一张 Full 下的延迟信用比较。运行 `python charts.py` 可重建 figures 目录。使用 CairoSVG 2.9.0、Noto Sans CJK SC 和 DejaVu Sans。正确率和均裁从未舍入计数计算，分别四舍五入到两位和三位小数。报告中的 20 组总表和九榜明细可直接展开阅读。
