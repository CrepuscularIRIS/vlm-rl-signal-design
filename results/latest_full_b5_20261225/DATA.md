# 数据字典与复算说明

[返回比较报告](REPORT.zh.md)

## 输入

- [paired.csv.gz](paired.csv.gz) 含 41,480 行。每行是一道题在同一检查点下的 Full 和 Latest 两条轨迹。主键为 `item`、`arm`。`item` 为[上次 Full 匿名表](../positive_delay_b5_20261225/paired.csv)不计表头、从 1 开始的行号。`family` 是本表内重编码的图族，不能直接和旧表的编号连接。`arm` 采用 A、B、I、D、PD，旧表的 P 对应 PD。`bench` 为榜名。
- `base_` 表示 Full，`new_` 表示 Latest。`y` 为严格答对标志，`crops` 为成功裁图次数，`gen` 为累计生成 token，`prompt` 为逐轮输入 token 之和，`end` 为结束类型，`trunc` 为截断标志，`invalid` 为严格答案字段为空的标志。汇总中的未交卷按结束类型不等于 answer 计，与答案为空口径不同。
- `matched` 指两边都至少裁两次且前两轮请求全文和执行框一致。`exposed` 表示 Latest 至少一轮删掉了旧回图。其余无前缀字段仅指 Latest。`requests` 是生成轮次数，`hidden_requests` 是发生删图的轮次数，`removed` 是各轮少显示的回图张数之和，`old_source` 统计成功裁图使用隐藏图作来源的次数。`hidden_mentions` 和 `final_hidden` 分别标记任意轮正文和交卷轮正文是否提及已隐藏的 observation 编号。提及不等于视觉使用。
- [third_crop.csv.gz](third_crop.csv.gz) 含 7,480 行，限 matched 且两边都执行第三刀。`f_` 与 `l_` 对应 Full、Latest。以第三刀面积为分母，`ex1`、`ex2`、`shared`、`outside` 依次为只被首框覆盖、只被第二框覆盖、被两框同时覆盖、未被两框覆盖的份额。`iou12` 是前两框的交并比，`overlap1`、`overlap2` 是第三框相对前两框各自的交并比。均基于原图坐标，不含实际图片。

## 输出与来源

- [得分与裁图次数](scores_crops.csv)有 5 行总分和 45 行分榜。all 的 Macro 按九榜等权，Micro 按题等权，单榜两者相等。crops 为每题平均成功裁图次数，分母含零裁题。total_crops 是裁图总数，extra_crops 为 Latest 总数减去 Full 总数，cap5 为用满五次的题数。

- [summary.csv](summary.csv) 与 [bench.csv](bench.csv) 分别给出 5 组汇总与 45 组逐榜成绩。正确率与相对输入变化以百分数计，差值和区间以百分点计。wins 与 losses 是相对于 Full 的转对和转错题数，net 为两者之差。cap5 和 truncated 是题数，crops、prompt 和 gen 按题平均。
- [contrasts.csv](contrasts.csv) 中 change 表示两个模型之间的 Macro 差从 Full 到 Latest 改变了多少。[geometry.csv](geometry.csv) 的 all 是第三刀配对集，separate 限前两刀交并比低于 0.1。分臂区间留空，未估计。
- [provenance.json](provenance.json) 记录正式评测参数、来源版本及校验值，run 中的哈希指内部原始账本。[shards.csv](shards.csv) 保存 385 个分片的新旧原始文件指纹。公开文件自身的校验值见 [SHA256SUMS](SHA256SUMS)。
- [reproduce.py](reproduce.py) 默认只读验证四份统计表。传入 `--export` 可重新生成四表。[plot.py](plot.py) 从汇总表与分榜表绘制 [change.png](change.png)。在本目录执行 `python plot.py`，需要 Matplotlib 和中文字体。可使用环境变量 `CJK_REGULAR` 与 `CJK_BOLD` 指向字体文件。
