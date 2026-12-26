# Positive Delay 单臂启动记录

2026-12-24 美东 06:46:22 启动训练入口。服务器 GPU_HOST，screen 会话 pos_delay51_1224_v1。目标 51 步，未排其他任务。状态快照见 训练进程日志（本地材料），实时查询可在本目录执行 `bash status`，只读一次。

- [配置和停止条件](PLAN.zh.md) · 实际启动变量（本地材料） · 服务器预检（本地材料）
- [优势写入](runtime/formal_v1/code_grpo/path_credit.py) · 回拨公式（本地材料） · 每步检查（本地材料） · 最终验收（本地材料）
- 本地测试（本地材料） 19 项通过，含尾批、零增益、首刀、连续回拨、浮点舍入和纯组保护。历史重放（本地材料） 共 207,872 行，使用历史 Gold、原始 GRPO 优势与各字段长度，位置按长度重建。整批张量与独立公式相同。历史 Delay 和 Immediate 分别有 302、239 个请求的极小增量舍入为零。真实写入将在新训练的 cost_rollouts.jsonl 记录。
- 布局（本地材料） 3,729 / 3,731 可解析。两条布局不合格。短答读分器（本地材料） 10 项参考误差最大值 0。此检查与实际首步 29 个状态的在线核对分开。
- 训练程序已配置每步检查并保存日志。第 1 步为零学习率预热，第 2 步起应出现非零更新。后台程序最终写入 check51.json、milestone51.path、checkpoint_51.sha256 和 sequence.exit。该记录只证明启动，尚无 51 步完成回执或评测结论。

## 2026-12-25 · 训练与正式 B5 已完成

训练 sequence.exit 和 train51.exit、评测 run.exit 和 queue.exit 均为 0。第 51 步验收（本地材料） 核对 103,936 条训练轨迹。正式 B5 回执（本地材料） 和配对回执（本地材料） 核对 77 个分片、8,296 个新预测，历史四组未重跑。Positive Delay 答对 4,383 题，Micro 52.83%，Macro 55.86%，平均 3.417 裁。B11 未测。

本地完整分析（本地材料） · [GitHub 报告](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/c644c46391919e042d8199728b71769af0196c3d/results/positive_delay_b5_20261225/REPORT.zh.md) · [轨迹仓库入口](https://github.com/CrepuscularIRIS/vlm-caption-trajectories/commit/93cb18b055c9987140b3aa5599827a68d0fa4ee1) · 渲染检查（本地材料）。两仓 main 已核对。轨迹仓库旧行为覆盖门槛仍未通过，快照校验只证明归档一致性。

本地在 b5_audit 下依次执行 train.py、prep.py、extra.py，发布子目录内的 reproduce.py 和 plot.py 重建统计与图。合并时将 world_category 从 method/b5_51_20261224/paired.csv.gz 的 cat 列按 UID 带入 WorldBench。原始图文和含题号记录不公开。
