# 第 42 步训练快照 · §4.4 主终点未新增，A 的九榜全量待测

[导师讨论稿](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/2202651fa4fdad024898c0ac3e6d5cffe2b5c030/design/action_gold_20261221/README.md#step42) · [四臂数据和检查](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/2202651fa4fdad024898c0ac3e6d5cffe2b5c030/design/action_gold_20261221/EVIDENCE.zh.md#training42)

2026-12-21 美东。最后检查时训练处于第 43 步采样，4 个 rank 各已有 171 个 Gold 批次，完整 gate 为第 42 步。只读复核，没有更改训练和线上记录。原始图像、输入、轨迹和服务器信息未发布。GitHub main 在提交后与上述固定版本一致，核对了七个发布对象、曲线引用、两个锚点以及 13 个公式的原生 HTML。没有向导师发送消息。

本目录 python3 -B measure.py 可对冻结的 snapshot.jsonl.gz、tokens.jsonl.gz 及项目历史 B0 和 SG 逐条复算。每臂每步题号对齐，A 的长度记录和过程记录交叉核对。第 33–42 步 A 在 20,480 条中少答对 1,066 条，2,236 条没有首张裁图即长度截断，均为 640 个生成 token、0 个策略损失 token。缺少截断正文。按 A 的截断标签分组为事后诊断，不能估算修复收益。
