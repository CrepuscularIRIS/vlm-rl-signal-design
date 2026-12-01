# Shadow Commit LOO-PBRS：51 步训练完成回执

Run ID: `shadow_commit_gate_loo_warmup1_20261130T050936Z`。按 EST 日期 2026-11-30 归档。**下面是训练端自然 rollout 统计，不是 B11 固定测试集分数。** 固定评测仅汇报 Formal B11。

## 配置与改进

- 起点：`sft_fv2beh4kch_q3vl4b`（Qwen3-VL-4B 4K SFT）；视觉编码器冻结，caption v5.1。训练同题 8×1，通常 256 题组/步，最后一步 192 组，共 12,992 组次、103,936 条自然轨迹；目标 51 步、1 pass。
- 训练最大裁图数 5、自然采样 T=1.0、lr=1e−6、warmup 1 步、clip low/high=0.2/0.3、KL 系数 0、seed=42（rollout 配置 seed=1）。执行 4 张 RTX PRO 6000 Blackwell Server Edition。固定 B11 评测的采样和裁图上限另见评测页。
- 实际方法：全量 `loo_delta`，见 [公式与代码](METHOD.zh.md)。纯根组过滤、自然 rollout 后混合组探针、探针 block 24。冷启动保留完整 8 路根采样；深轮无需额外的图像工具调用，仍有原历史多模态输入和额外文本生成。
- 复用现有顺序 prefetch、冻结特征缓存（16 GB 配置）、精确 old / actor mask、direct vision miss、actor forward prefetch、update/experience micro-batch=2。不能仅根据缓存开关宣称零 ViT 重算或推导具体吞吐收益。
- 训练途中进程异常消失，未见 user stop marker、退出码、新 traceback 或 cgroup OOM kill；原因未确定。按第16步完整 checkpoint 恢复，保留 optimizer/状态、题流与实际配置，撤回未提交的后续账本，重跑第17步；第51步退出码为 0，四分片权重合并得到两份 safetensors。每4步保存、滚动保留最新两个完整 checkpoint，最终步保存。已检索运行记录中的完成凭据，不发布权重或逐题轨迹。

## 训练统计

| 指标 | 实际值 |
|---|---:|
| 完整训练步 | 51/51 |
| 自然轨迹（含被 mask 过滤者） | 103,936 |
| 严格终答正确 | 62,945 / 103,936（60.56%） |
| 平均实际裁图 | 3.750 / 轨迹 |
| 被排除轨迹 | 762 |
| 混合组 | 7,957 / 12,992（61.25%） |
| 优势改写 token | 29,763,285 / 49,303,982（60.37%） |
| Shadow 探针请求 / 合法 | 247,329 / 244,090（98.69%） |
| 自然生成 token | 49,875,563 |
| Shadow 额外生成 token | 19,609,543（自然生成量的39.32%） |
| 探针 / 环境 actor loss token | 0 / 0 |
| 完整自然训练步平均时长 | 21.40 分钟 |
| 第一开始至第51步完成闸门（含故障恢复） | 19.00 小时 |
| 4 rank 优化器调用次数 | 各406 |

首步/末步训练终答正确率 55.08% / 65.04%，平均裁图 3.296 / 3.993，非同批题目且最后一步样本更小，不能解释为固定测试提升。四 rank 51 个完整 step 的 finite grad 与视觉权重 unchanged 闸门通过；第1步实际 LR=0、训练参数 delta=0，第2步 LR=1e−6，探测的训练参数最大绝对变化量为 7.63e−6。参数 delta 是抽样参数探针最大变化，不是全模型权重差。

首批独立信用 replay：256 组（174 混合），869,436 个策略 token；改写 592,477 个，max replay error 4.77e−7，mask 外不变，探针进入训练 batch 的 token 为 0；first_turn_unchanged=false，实际运行首轮也使用 LOO。不能与“首轮不变”的旧方案合并。

![实际训练日志曲线](training_curves.png)

图源：严格 Y 从自然 rollout ledger 按步重算、Runner reward 为日志四舍五入数据；`entropy_loss`、`pg_loss`、`ppo_kl`、`grad_norm` 保留日志原名和精度，不能把 `entropy_loss` 擅自解释为全词表熵。第16步后恢复点以虚线标注；`max-rank probe time` 是并行 rank 最大值且包含在 generation 时间内，不加总计费。重画：`python plot.py`。

- [训练步 CSV](training_steps.csv) · [训练聚合和来源 SHA-256](training_aggregate.json) · [曲线 PDF](training_curves.pdf)
- [实际运行 advantage 代码](shadow_credit.py) · [实际运行探针代码](shadow_probe.py)

只公开聚合、可复算表、已检查的源代码快照与 hash。未公开数据、图像、题号、模型权重及机器路径；无独立同等 GPU-hours 训练对照，不能声称学习效率提升。训练期间没有中间固定 B11 评测曲线，未测项不插值。
