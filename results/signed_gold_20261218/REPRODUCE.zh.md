# Signed Gold 数据与复算

[导师汇报](REPORT.zh.md) · [优势定义](METHOD.zh.md) · [文件校验](SHA256SUMS)

## 在本目录复算

制作环境使用 Python 3、NumPy 2.2.6、Matplotlib 3.10.9、DejaVu Sans 和 Noto Sans CJK JP。推荐 Python 3.11 以上。以下命令使用当前目录的公开计数，不需要模型和网络。统计复算与绘图可独立执行，绘图默认读随附的汇总表。不同数学库和字体版本可能改变浮点尾数与图像字节。

```bash
set -eu
sha256sum -c SHA256SUMS
out="$(mktemp -d)"
python credit.py
OPENBLAS_NUM_THREADS=1 python reproduce.py "$out"
for f in summary paired by_source cost
do
    cmp "data/$f.csv" "$out/$f.csv"
done
python plot.py "$out"
ls -lh "$out"
```

[统计代码](reproduce.py) 校验题数、聚类数、裁图分布、K8 和训练各步计数。[绘图代码](plot.py) 输出三组 PNG 和 PDF。[标量参考](credit.py) 实现可写轮上的 FW 与 SG 运算和简化分支，假定上游已提供合格路径、基础优势和 token 数。未提供重训环境、模型权重、原图、原始题文和逐 token 私有轨迹。

## 表的单位与来源

- [千题面板](data/panel.csv) 每行同一题，匿名编号仅在本表有效。`cluster` 为图像家族。B16 即 B0@16。每个模型有严格正确性、实际回图次数、生成 token 数和结束类型。无正常提交仍列入分母。
- [分榜统计](data/summary.csv) 的 `sixth`、`full11`、`zero`、`one`、`first`、`answer` 依次为至少六刀、满十一刀、零刀、一刀、至少一刀、正常交卷比例。`extra` 为扣掉首刀后每题平均新增刀数。`tokens` 是每题平均生成量。Macro 行的 n 为覆盖的总题数，每个榜等权。
- [差值区间](data/paired.csv) 按 938 个家族有放回整簇抽取，同次抽样各模型使用相同权重，每次重新计算九榜 Macro。种子 20261218，10,000 次，取 2.5% 和 97.5% 分位数。准确率差使用比例，乘 100 得百分点。FW8 对 B16 跨步数，仅供描述。另见[逐榜转对与转错](data/by_source.csv)和[按结果拆分成本](data/cost.csv)。
- [恢复面板](data/k8.csv) 每行一个固定首裁家族，每模型 8 条后缀。`solved` 标出冻结的 SFT 已解子集。`correct`、`immediate_correct`、`new_crops`、`full` 分别为成功数、立即成功数、后缀新增刀数之和、用满剩余预算的次数。先在榜内配对重采样，再五榜等权，种子 20261215，20,000 次。主表 B11 与这个面板各自独立计量。
- [训练记录](data/training.csv) 为 B0 第 1–16 步、FW 第 1–10 步、SG 第 1–16 步。每步 256 题各 8 条。训练用数据顺序种子 42，采样种子 1。统计取自逐轨迹账本、训练日志及四卡验收记录，包含第八步后恢复的日志。原始日志值保留其打印精度。零至五刀各档记录轨迹条数。
- [来源指纹](data/source_sha256.json) 记录内部训练日志、账本、验收、B11、K8 及核心源码的 SHA-256。仅用于追溯，不能据此还原模型。公开包另用 SHA256SUMS 校验。

### 训练列

| 字段 | 定义 |
|---|---|
| right / reward / mean_crops | 严格正确数、正确比例、平均回图数，按完整批次 |
| policy_tokens / excluded / mixed_groups | 策略 token 数、屏蔽行数、混合题组数 |
| base_pos / base_neg / base_zero | 终局加 B0 后三种符号的轨迹数 |
| entropy_loss / entropy_C | 更新时采样响应 NLL 与完整批次裁图次数经验熵，单位 nat |
| pg_loss / grad_norm / ppo_kl / pg_clipfrac_* / lr | 策略损失、梯度范数、近似 KL、两侧裁剪比例与学习率的日志值 |
| old_max | 四卡 old logprob 核验最大绝对误差，与 Gold Max 无关 |
| step_s / gen_s / actor_s / gold_s | 单步、生成、更新、估计的 Gold 关键路径耗时，单位秒，各项不可直接相加 |
| diff_reward_pp / diff_crops / diff_nll | 实验臂减同一步 B0，分别为百分点、刀/轨迹、nat |
| turns / mix_turns / adjusted / transfers | 读分刀数、其中混合组刀数、非零修正刀数、收到双刀分享次数 |
| pos / neg / neutral / from_zero | 读分后正、负、零优势刀数及基础为零转非零的刀数 |
| neg_to_pos / pos_to_neg | 混合组最终优势相对基础优势严格翻号的刀数 |
| abs_delta / mix_abs_delta | 全体或混合组逐刀绝对修正之和，均值除以对应刀数 |
| max_error | 逐步复算与账本最终可写优势的最大绝对差 |
| no_share_* / no_peak_* | 仅 SG 有值。分别令分享为零，或将峰值替换成上一步读数，保留其他规则并重算整题 |

离线替换列后缀 `groups` 指至少有一刀变化超过百万分之一的题组数，`change` 为相应刀数，`flip` 为严格异号刀数，`sign` 包含经过零的符号变化，`abs` 为绝对变化总和。以 float32 还原实际写入的最终优势。FW 与 SG 每步复算的最大误差均为零。公开记录支持汇总这些统计。逐刀重算仍需内部历史读数、掩码及实际修正，故不把汇总表验证视为独立复现训练。

### 解释边界

本轮只整理既有结果，没有新增训练或评测。千题面板至少用于 B16、BG8、FW8、SG8、SG16。恢复面板也曾用于其他臂，未穷尽历史使用次数。重复查看、训练随机性及多重比较没有计入区间。训练耗时取步骤内记录，不含排队、权重导出和评测。未测完整九榜、独立新面板、跨种子重训、推理端到端时延、纯翻号单因素对照和去峰值重训。未逐图判定证据位置。本轮按探索实验解释。
