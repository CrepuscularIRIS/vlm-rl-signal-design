# Shadow Commit LOO-PBRS · Formal B11（2026-11-30 EST）

训练 51/51 步正常结束（第16步完整恢复后续训）；正式 B11 8,296/8,296 UID、9榜、77/77分片完成。所有固定评测数字均为实际 B11。下列历史对照使用同一冻结题集与 B11 预算；训练端五裁与固定评测十一裁分别记录。

## 1. 方法

[实际公式与改进](METHOD.zh.md) · [优势代码](shadow_credit.py) · [探针代码](shadow_probe.py)。同题自然八路、严格终答 Y；动作前同历史强制 greedy commit 获 S。使用完整 Δ=Y−S 的组轮 leave-one-out，分母保留根组 Y 的样本标准差。首轮 S=0，实际也按 LOO 放大根优势；不是此前的“首轮不变”。无额外视觉行动/外部 Judge，额外生成计成本。

## 2. 正式 B11 结果

| 条件 | 正确 / 8296 | Micro | Macro | 裁图/题 |
|---|---:|---:|---:|---:|
| SFT | 4108 | 49.52% | 51.62% | 2.683 |
| 标准 GRPO | 4469 | 53.87% | 57.80% | 4.248 |
| Shadow Commit LOO-PBRS | 4408 | 53.13% | 56.64% | 4.950 |

相对标准 GRPO，825 错→对、886 对→错，净 −61 题；Micro −0.74pp、Macro −1.16pp，裁图 +0.702/题。O3-Bench 36.81%（GRPO 32.46%），VisualProbe-Hard 36.79%（GRPO 43.40%）。**没有实现总体准确率或裁图效率改善。** 差异不独立证明原因；同题原图及轨迹未做新的人审，不能声称用证或决策机制已改善。

[所有 4B/8B Formal B11 对照、逐榜成本与配对结果](FORMAL_B11.zh.md)。

## 3. 训练日志和验证

[51 步训练记录、工程配置与曲线](TRAINING.zh.md)；完成 103,936 条自然轨迹、247,329 次 shadow probe（244,090 合法），无 probe/environment actor loss token；全程 51 个四 rank 闸门均通过，第一开始至第51步闸门约19小时（含恢复）。训练分母与固定 B11 分开。

- [完整 B11 聚合及来源哈希](formal_b11_summary.json) · [训练聚合及来源哈希](training_aggregate.json)
- [复算图](plot.py) · [公开聚合校验](verify_aggregates.py) · [CPU 公式回归](test_shadow_credit.py) · [文件清单](FILES.sha256)

本次范围为既有训练和 B11 评测归档；未发布 B5 对照，未新增 GPU 工作，未公开题面、图片、逐题轨迹、UID 或权重。
