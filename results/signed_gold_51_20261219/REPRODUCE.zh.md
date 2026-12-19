# SG51 复算与计量边界

[返回导师汇报](REPORT.zh.md) · [统计脚本](reproduce.py) · [绘图脚本](plot.py) · [信用标量参考](../signed_gold_20261218/credit.py)

本目录在 Python 3、NumPy 2.2.6、pandas 2.3.2、Matplotlib 3.10.9 与 Noto Sans CJK JP 下验证。进入本目录后运行以下命令。脚本只读公开数据，不下载权重，不启动训练。

```bash
set -eu
sha256sum -c SHA256SUMS
out=$(mktemp -d)
python reproduce.py "$out"
for f in scores changes intervals contrast depth_means
do
    cmp "data/$f.csv" "$out/$f.csv"
done
python plot.py "$out" "$out/figures"
ls -lh "$out/figures"
```

## 评测

- [匿名逐题记录](data/panel.csv) 含 8,296 题。两臂均取第 51 步。77 个分片逐一检查完成状态、运行编号、归属、重复和错误，题目集合与榜别严格配对，汇总与评测器相互核查。两份计划仅模型路径不同。B51 的自动指纹清单少列预算适配器，另行逐字节核对两份适配器相同，调度脚本仅替换模型路径。每题采样一次，温度 0.7，top-p 为 1，种子 20261017，最多 12 轮、11 刀。保留异常终止与截断。字段依次包括匿名题号、图像家族、榜别、既有 SFT 精确图像重合标记和千题标记。各模型的 correct、crops、end、gen_tokens 分别为严格正确性、实际裁图次数、终止类型和生成长度。第 16 步只填原千题面板。匿名编号不跨文件关联。
- [各臂读数](data/scores.csv) 的 Macro 是各出现榜准确率等权平均，Micro 是逐题准确率，单位均为百分数。no_exact_sft_image 仅排除题单中已有精确同图标记的题，无法排除近重复或其他来源的重合。exact_sft_image 也不能断言见过同一问题。两子集榜别组成可能不同。
- [配对分解](data/changes.csv) 中 B、SG 为两臂的正确性。saved 是 B 减 SG 的总刀数，fewer、same、more 按 SG 相对 B 的变化计题数。切片依赖两臂结果，仅作描述。
- [区间](data/intervals.csv) 按原图文件 SHA-256 连通分量分组，共 6,455 个家族，多图题可连接不同题。固定千题有 938 个家族。按家族有放回配对抽样 10,000 次，每次重算九榜等权均值，取 2.5% 和 97.5% 分位数。差值统一为 SG 减 B，准确率差为百分点。本次随机种子 20261219，和前次千题报告略有不同。区间只反映当前题集的重采样波动，不包括训练、解码、重复看榜或多重比较的不确定性。

## 训练与诊断

- [逐步训练](data/training.csv) 两臂各 51 行。reward 为严格答对比例，n0 至 n5 为各裁图数的轨迹数，entropy_C 为该频数分布的自然对数熵，entropy_loss 为采样响应的负对数似然。后者受采样内容变化影响。step_s 为步骤计时，gold_critical_s 是估计值。未计排队、暂停、恢复、导出和评测。四卡每步梯度有限，冻结部分检查一致。首步零学习率，后 50 步有参数更新。
- [逐步冲突](data/overlap.csv) 含第 1 步，正文统计排除此步。all_turns 为合格刀，ac_turns 为全对组合格刀。overlap 要求 B0 与 z 均非零。oppose 中 b_sign_wins 表示加总后与 B0 同号，gold_sign_wins 表示与 z 同号。原日志 sign_flips 的参照是基础优势，不可当成 B0 盖过 Gold 的次数。caption_l1 与 box_l1 是分字段的绝对信用量，不等于实际梯度。
- [长短路径](data/length.csv) 每行是同题同终答类别，至少一个不同长度的合格配对。每对按短减长计算每刀平均 z、逐刀 z 之和、终点相对起点的增量、整轨 B0 与起始读分的差，再题内等权平均。[分组结果](data/contrast.csv) 按题等权，先判定题内平均差的符号。该方法不等于在同一中间状态下重新采样。0.01 仅为事后敏感性描述。
- [深度](data/depth.csv) 取合格多刀轨迹，在每条轨迹内先平均第二刀及后续刀的 z，再与首刀对比。[汇总](data/depth_means.csv) 按轨迹等权。深度和长短路径统计均用第 2–51 步。
- [训练输入指纹](data/training_sha256.json) 和[评测输入指纹](data/evaluation_sha256.json) 用于追溯内部账本及汇总文件。公开包可复算报告统计与图表，不含原始题文、图像、模型权重或逐 token 私有轨迹，无法据此重跑训练和原始账本检查。
