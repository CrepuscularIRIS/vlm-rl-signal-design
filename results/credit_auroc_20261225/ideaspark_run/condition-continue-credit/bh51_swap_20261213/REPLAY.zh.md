# 复核范围

工作目录为本文件所在目录。只复算统计无需 GPU。依赖同一工作区中的原面板、协议和既有结果，以及 Python 与 NumPy。保留原始回执，只输出衍生文件。

1. 完整性检查用 `sha256sum --check --quiet SHA256SUMS`。原始面板筛选与请求模板在 select_panel.py（本地材料）。本地 `B11.gz`、`H11.gz` 为两份归档用 compact_b11.py（本地材料） 提取，均与原 paired.csv（本地材料） 的 UID、榜、正确性、总刀数逐项核对。compact_train.py（本地材料） 在服务器 evidence 目录只读逐行校验 H 训练账本，压缩为 train.gz，含步骤、组、原行号、Y、深度、图源、行为词、d、增益、实际加权修正、原始质量。B11 区间在本次附加行为统计中按题重抽，分榜 5,000 次，合并 20,000 次。正文正式性能区间使用既有按榜内配对结果。
2. 冻结四卡回执在 receipt/。不要直接重跑服务器脚本。第一轮使用 run.sh 与 run.py，第二轮用 gold.sh 与 gold_run.py 补同批历史的教师强制分数。Gold 取自然预算历史，采用固定 commit 前缀，含 answer 包装符的平均 logp。与预算归零的 F4 输入通过统一的零预算历史 SHA 对齐。第二轮日志中的 CPU verified 最后一列沿用第一轮的四倍打印，实际前向计数以每个 JSON 的 results 去重为准。服务器端 hold 在选择题字典上迭代键，正式筛选在本地依 B16 shared_audit 的做法改用选项文本，保留 server_hold 列复核。筛选未检查训练时 token 对齐，不能替代真实训练掩码。
3. 本地复算次序如下。

```bash
set -e
python select_panel.py
python natural.py
python source.py
python geometry.py
python b11.py
python train.py
python analyze.py
python opportunity.py
python check_gold.py
python transfer.py
python tiers.py
python verify.py
```

来源缩写 global 表示从原图请求，local 表示从已经交付的 observation 请求。std 表示统一请求文字，raw 表示原文。交换表中首字母为出框者，第二个字母为读图器。分组混合/全错取原八条自然终局；Y 和尾部成本取原轨迹。F4 从未作为训练奖励。未执行新训练、M9 同题随机前缀干预或新的 B11 生成。
