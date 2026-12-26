# PAIR 特征复用、Gold 成本与 InternVL 迁移

2026-12-18。已有日志复算、公开实现核对和小型 CPU 验证。没有训练、访问 GPU 或修改线上实现。

## PAIR 缓存在哪一层

[论文附录 F、表 7](https://arxiv.org/pdf/2605.17877v3) 把特征视为生成副产物，给出 A6000 上约 0.2 ms 的两阶段线性计算时间。以下是公开仓库 03e41ad 的实际路径。无法据此确认论文计时用的私有运行环境。

- [策略](https://github.com/wonjoong-kim/PAIR/blob/03e41ad6e5ce69b288a2cb14ac541b088ea1d3d9/grpo/training/policy.py#L66-L166) 指定 eager，先 generate，再把生成结果连同上下文送入一次 no_grad 前向，默认上下文上限 4096。没有向这次调用传入上一步生成的 past_key_values。把各层隐藏状态和注意力按 FP32 拷回 CPU。复用生成的 token，额外支付特征前向。
- [奖励函数](https://github.com/wonjoong-kim/PAIR/blob/03e41ad6e5ce69b288a2cb14ac541b088ea1d3d9/grpo/rewards/pair.py#L117-L156) 读取特征，算分后释放大数组。[训练循环](https://github.com/wonjoong-kim/PAIR/blob/03e41ad6e5ce69b288a2cb14ac541b088ea1d3d9/grpo/training/grpo_loop.py#L129-L181) 把结果放进 _cached_reward，计算优势时命中后跳过重复评分。采集负担进入 rollout，单看 reward 计时会漏掉这一段。
- [特征定义](https://github.com/wonjoong-kim/PAIR/blob/03e41ad6e5ce69b288a2cb14ac541b088ea1d3d9/grpo/rewards/features.py) 只需最后一层本轮末 token，以及各层每个查询头对本轮所有 query 行的四种统计。对每行先求最大概率、总体标准差、前缀质量占比、本轮质量占比，再在本轮平均。前缀包含原图、问题、过去生成文本、回图等，不能直接解释为对回图的依赖。
- 截到 4096 时还要校正轮次位置。原实现中 full_ids 在 _capture_internal 内截断，外部 turn_start/end 仍取原序列坐标。长上下文直接套用有错位风险。

## 账本对比

[复算脚本](cost.py) · 输出（本地材料） · 计时原始记录（本地材料） · 口径（本地材料）

SG8 八步平均总耗时 1,403.3 s，old logprob 阶段 213.7 s。每步 8,091 次逻辑 Gold、去重后 6,402 次。各块取最慢卡再求和，Gold 估计 198.3 s，占 14.13%。如果先按卡求和再取最大则为 171.6 s。两者都是工作线程计时聚合，未做关闭 Gold 的同轨配对测试，不能视为实际可节省时间。

选择题和短答路径（本地材料） 使用当批策略。选择题由 vLLM 读分，短答由同批同步 HF（本地材料） 重新处理视图及上下文并只取需要的答案位置。每步平均 840 个短答请求，占 13.1%，四卡累计读分时间中占 59.0%。逐块最慢卡上的短答耗时平均合计 144.5 s，其他约 53.8 s。去掉短答后最慢卡可能变化。cached_tokens 占全部输入 token 的 84.49%，分母包括 HF 短答，分子只有 vLLM 报告的命中。没有切回固定 SFT。

## 注意力代价

[Qwen3-VL-4B](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/blob/main/config.json)、[InternVL3.5-4B-HF](https://huggingface.co/OpenGVLab/InternVL3_5-4B-HF/blob/main/config.json) 和 [8B-HF](https://huggingface.co/OpenGVLab/InternVL3_5-8B-HF/blob/main/config.json) 的公开文本配置均为 36 层、32 个查询头、8 个 KV 头。只计语言解码器，单条序列，全矩阵形状为 36 × 32 × L × L。L 已含视觉 token。表内 BF16 是按两字节估的张量体积，具体后端可能保留 FP32 或临时工作区。

| L | 全层 BF16 | FP32 回传 | 仅本轮 128 行，单层 FP32 |
|---:|---:|---:|---:|
| 2048 | 9 GiB | 18 GiB | 32 MiB |
| 4096 | 36 GiB | 72 GiB | 64 MiB |
| 8192 | 144 GiB | 288 GiB | 128 MiB |

8192 用于本地长上下文情景，超过公开 PAIR 默认截断范围。表中各列为不同对象的体积，不相加作为 GPU 峰值。假设 6,402 个位置都按 4096 上下文整图回传，四卡均摊，仅拷贝想在 198 秒内完成就需每卡约 582 GiB/s。这是等数量情景，Gold 状态与 PAIR 动作数量、长度实际不同。每轮最终 36 × 32 × 4 个 FP32 统计量仅 18 KiB。取最后一层一个 BF16 隐状态为 5 KiB 或 8 KiB。

## 可复用方案和验证边界

优先在当前批次的 old-policy logprob 前向取特征。隐藏状态从最后归一化层按位置挑选。标准高效注意力通常不返回完整权重，可通过 [AttentionInterface](https://huggingface.co/docs/transformers/en/attention_interface) 在应用位置编码后取得 Q/K，保留原 SDPA 或高效注意力，再按本轮 query 行与本轨已见 key 分块重算 QK、softmax 并立即归约。这样省掉额外完整模型前向，仍需额外计算、读写和调度。仅取末行或少数层会改变原版特征，需要重训探针。KV cache 没有保存历史所有 query 的注意力概率。

[CPU 验证代码](check_reuse.py) · 输出（本地材料）。运行 python -B check_reuse.py。环境为 Transformers 5.10.2、PyTorch 2.9.1，随机小模型、两张合成图片、两个动作轮，FP32，batch=1，未打包。将两次逐轮 eager 的末隐藏状态和注意力特征与一次整轨 SDPA 加分轮 QK 重算对齐。对 Qwen3VLForConditionalGeneration 和 InternVLForConditionalGeneration（Qwen3 解码器）均通过 1e-5 容差，最大误差分别不超过 4.77e-7 和 1.20e-7。测试日志中的两条 Qwen 文档字段告警来自安装包导入。参考与优化路径使用同一模型权重。没有验证正式检查点或 GPU 耗时。

整轨提取时本轮标准差只算到本轮结束，包含本轮内的因果遮罩零，不能混入后续轮的零。自然动作末 token 在回图之前，适合 PAIR 这类动作判断。导师关心的回图后状态需另取下一次决策前的位置。自然前向看不到强制提交分支的完整答案，不能直接等同 Gold。正式训练须核查打包边界、原始 token、位置编码、策略版本、每步 old 前向覆盖率与优势写入顺序。

本地 InternVL 适配现状（本地材料）。复用层限于语言端的取数定义。InternVL 使用原生动态切块和缩略图，Qwen 使用自己的网格与多模态位置编码。适配时需按各自实际占位符和图像跨度取位置，按骨干重训探针。特征量相同不保证标签含义、速度或判别力相同。现有 Qwen 专用短答 Gold 读取器也需移植。
