# 执行信用讨论稿发布回执

2026-12-21 修订 · [导师讨论稿](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/8edf9f80d8c4571f94bcd782ae2dee495869d09b/design/action_gold_20261221/README.md) · [公式附页](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/8edf9f80d8c4571f94bcd782ae2dee495869d09b/design/action_gold_20261221/EVIDENCE.zh.md)

已对照 A 的运行实现，更新 Caption 的角色与限制。GitHub 原生 HTML 与源文 13 组公式逐项比对通过。Chrome 中固定提交的正文 1 个、附页 12 个均显示为数学元素，无残留公式源码或原报错。

## 首次发布记录

2026-12-21 美东 · [讨论稿](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/c240da8de5f0eccbee30a964427d9517d323fa30/design/action_gold_20261221/README.md) · [证据附页](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/c240da8de5f0eccbee30a964427d9517d323fa30/design/action_gold_20261221/EVIDENCE.zh.md) · [提交](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/commit/c240da8de5f0eccbee30a964427d9517d323fa30)

父提交 30011a9bb0fc9d6b9acb0b17dfc8c35b209cc96a，发布时 main 已指向上述提交，逐文件核对 6 个 Git blob 与本地一致。根目录 README 和 START_HERE 增加入口，历史段落原样保留。检查相对路径、表格列数与公开范围，复核八条后缀和千题分榜总数。未逐页检查浏览器渲染。没有向导师发消息，没有修改训练。只发布技术解释、统计及汇总复算脚本，不含机器路径、原图、题面和原始训练日志。
# 第 42 步训练快照 · §4.4 主终点未新增，A 的九榜全量待测

[导师讨论稿](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/2202651fa4fdad024898c0ac3e6d5cffe2b5c030/design/action_gold_20261221/README.md#step42) · [四臂数据和检查](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/2202651fa4fdad024898c0ac3e6d5cffe2b5c030/design/action_gold_20261221/EVIDENCE.zh.md#training42)

2026-12-21 美东。最后检查时训练处于第 43 步采样，4 个 rank 各已有 171 个 Gold 批次，完整 gate 为第 42 步。只读复核，没有更改训练和线上记录。原始图像、输入、轨迹和服务器信息未发布。GitHub main 在提交后与上述固定版本一致，核对了七个发布对象、曲线引用、两个锚点以及 13 个公式的原生 HTML。没有向导师发送消息。

本目录 python3 -B measure.py 可对冻结的 snapshot.jsonl.gz、tokens.jsonl.gz 及项目历史 B0 和 SG 逐条复算。每臂每步题号对齐，A 的长度记录和过程记录交叉核对。第 33–42 步 A 在 20,480 条中少答对 1,066 条，2,236 条没有首张裁图即长度截断，均为 640 个生成 token、0 个策略损失 token。缺少截断正文。按 A 的截断标签分组为事后诊断，不能估算修复收益。
