# 8B 每刀证据与三刀时间回波

[完整训练方案](PLAN.zh.md) · [回放与算力估算](README.zh.md) · [逐刀优势](runtime/formal_v1/code_grpo/path_credit.py) · [读分器](runtime/formal_v1/code_grpo/trace_reader.py) · [训练入口](chain.sh)

这份训练前快照记录 8B SFT620 单臂探索，关闭 B0，保留截断和越界屏蔽。每次自然裁图都比较当前、前态与屏蔽当前图片的答案支持度。用当刀及随后最多两刀的正证据做折扣平均。保持终局奖励不变。早期标准化请求和固定 25% 回拨不用于本次运行。

## 工程修订

第一次尝试在第 1 步更新前停机，开放短答 3 个状态超过原阈值。修订后对所有短答真图状态采用完整因果前向，在对应的 KV 缓存上做当前图像 Mask。选择题仍使用倒序缓存。回放页中的预填充节省比例仅适用于原选择题样本。见[训练方案末节](PLAN.zh.md)。

## 读代码

1. [组内调度](runtime/formal_v1/code_grpo/fw_rollout.py) 先判定混合组，保留 Caption v5.1 的实际请求。
2. [字段对齐](runtime/formal_v1/code_grpo/fw_layout.py) 从采样 token 还原 Caption、BBox 和 Source 的有效位置。
3. [GRPO 接线](runtime/formal_v1/code_grpo/update_ledger.py) 在组内优势计算后处理有效位置。[剂量表](doses.csv) 给出阈值选择依据。
4. [逐步核验](runtime/formal_v1/code_grpo/stage_gate.py) 和 [终点核验](verify_step.py) 区分物理前向、逻辑请求和实际写入。test.log 中的四卡记录来自模拟测试。

## 复核范围

在当前目录运行 `sha256sum -c SHA256SUMS` 校验公开文件。运行 `python check_formula.py` 可在只安装 PyTorch 的 CPU 环境核对回波算例。训练依赖项目的 EasyR1 补丁、Qwen3-VL-8B SFT620、原始题池、题序、预检面板和四卡运行环境。私有图片、答案轨迹、凭据及模型权重不随代码分发。全量回放测试还需要工作区的 tokenizer、历史轨迹与逐刀读数。

公开脚本中 `@DATA_ROOT@`、`@EASYR1_ROOT@` 代替机器目录。原始 runner.sha256 和 runtime.sha256 用于对应训练现场，恢复原路径后校验。所用协议文件 present.py、crop_geometry.py 与 ref/caption_v51.py 是现场依赖的实体副本。改用别的环境须重新生成环境清单，单独核实依赖、路径与权限。此快照无独立派发能力。

实验仅授权 51 步单臂。离线选刀主检验尚未通过。此处不含训练完成或下游收益声明。
