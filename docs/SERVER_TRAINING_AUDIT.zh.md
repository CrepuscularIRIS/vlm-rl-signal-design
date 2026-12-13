# 服务器训练 Audit｜实际配置、信用写入与恢复

本页依据服务器阶段回执、已接受的训练日志、逐步 rollout、检查点清单和离线复算。它回答模型收到了什么梯度、训练完成到了哪一步。模型是否学会恢复，以固定前缀试验和 B11 数据回答。[实验与审计总表](AUDIT_AND_EXPERIMENTS.zh.md)

## 1. 近期 51 步全量核对

| 核对项 | A51、B51、C1-51、E3a-51、H51 |
| --- | --- |
| 底座和采样 | 4K SFT，冻结视觉，训练自然 G8。Caption v5.1，最多 5 裁，合法终答二值评分。 |
| 终止掩码 | `CAPTION_MASK_OVERTURN=0`，`MASK_TRUNCATED=1`。预算耗尽后仍请求裁图的合法解析请求按 0 分进入组内统计；已登记截断终止仍屏蔽。 |
| 训练步和分母 | 51 步连续。50 步各 256 题，末步 192 题，共 12,992 题组与 103,936 条自然轨迹。按题组身份汇总，每步五臂题目集合一致。 |
| 日志绑定 | 从分段日志筛选与同一步服务器 stage gate 耗时一致的记录。逐步核对每题八条轨迹、实际裁图范围及三个终答奖励日志字段的舍入。首步 lr 为 0 的回执用于 warmup 复核。 |
| 评测 | 五臂正式 B11 各 8,296 条，同题逐一配对。A51/B51 基线行在多份回执中逐字段一致。 |

第 51 步缩小批次，H51/E3a 记录末批每卡六次更新。C1、E3a、H 的第 17 步有从第 16 步检查点恢复的回执，含模型、优化器和相应的数据状态复核。训练题集合匹配与逐行生成顺序是两个不同的检查。H 与 E3a 的第 51 步检查点按文件清单和 ZIP 结构验收，未做新的恢复加载。 [255 行逐步日志](../results/step51_comparison_20261213/training_metrics.csv) · [B11 分榜数据](../results/step51_comparison_20261213/B11_by_benchmark.csv)

## 2. 实际训练的新增信用

| 运行 | 结算依据 | 实际写入与回执 |
| --- | --- | --- |
| B0 / B51 | 读原始同题八条是否全对，再在有效成功者间比较实际裁图数 | 奖励仍是终答正确性。用成功成本形成轨迹优势差，混合组保留原 GRPO。实验基线 A51 同 mask，B51 对比见正式报告。 |
| C1-51 | 同题同裁图深度、自然 Stop 且终答异果 | 固定 `omega=1` 的 Stop log-odds 排序 loss，原 GRPO+B0 仍在。逐格限幅只进入离线回放与设计记录。 |
| E3a-51 | 混合组、同轨的合格继续轮 | Cov 写新区域的 grounding，遇 Gold/Cov 秩异号固定为零。整轮 Gold 写旧区域 grounding 与合格继续 caption。实际 PPO 采样 log-prob 导数调整中，Gold caption / Gold 旧框 / Cov 新框分别占 77.53% / 9.99% / 12.48%。账本有 7,720 个混合组、3,683 个全对组、1,589 个全错组。 |
| H51 | 混合组、相邻决策点的正确答案 log-prob 增量在同轨排序 | 只写合格的 bbox 数字。H16 账本有 34,051 刀合格，27,484 刀非零修正；4,666 次显式 `fallback` 请求的附加项均为零。第 2 步相对全策略 log-prob 导数改变量 1.67%，相对合格坐标 37.60%；最大行均守恒残差在 1.06×10⁻⁸ 内。 |
| H+V16 / Soft 首两步 | H+V 加同题同结局的纵向信用；Soft 换连续的同轨排序核 | H+V 首两步复核行与 H 的同批次内容一致、权重守恒层级由同轨改为同组同结局。Soft 第二步合格坐标相对剂量 33.13%，行均守恒最大误差 1.02×10⁻⁸；首步 HF/vLLM 排序 33/34 一致。短训结果见独立面板。 |

以上局部导数、调整量和守恒误差都有各自分母。它们支持实现核验。参数梯度范数另列在训练表中。 [B51 正式记录](../results/SUCCESS_COST_B51_FORMAL_B11_20261206.zh.md) · [C1 正式记录](../results/C1_E1_51_FORMAL_B11_AND_ALIGNMENT_20261210.zh.md) · [Step16](../results/step16_comparison_20261213/REPORT.zh.md)

## 3. 对解释影响最大的历史服务器 Audit

| 现场核查 | 事实及适用边界 |
| --- | --- |
| Reset R51 的估计器 | 实际为标准 GRPO，使用含自身组均值和样本标准差。共享 Reset 起点是改动的主体，早期文件名中的 LOO 是历史称呼。 |
| Reset R51 的越界学习信号 | 51 步账本共 129,792 条、16,224 组。2,995 条为已用完 5 裁又申请裁图，得 0 且被排除。仅关 overturn 屏蔽的确定性回放中，2,009 条进入有正确兄弟的组而获得负优势，283 个原有效成员全对组变混合。 |
| 改单开关的正式结果 | Reset overturn-off 在自然 B11 上 Macro 58.84%、均裁 5.090。A51 是无 Reset 的同 mask 标准 GRPO；用它作 B0 的直接对照。旧 mask-on 模型的 VP-Hard、V* 共 297 道题在新评测管线逐题复现。 |
| 预算耗尽固定图栈强制提交 | 上轮 Reset 的 294 个预算耗尽样本，89 个直接交卷后答对，160 个正常答错、45 个仍未答。这里按专项回放样本计数，正式 B11 的终止字段和分母单列。 |
| Shadow / Paired 的线上公式复算 | Shadow 的 LOO 对齐比较只看同一差值下的普通中心化与 LOO，51 步绝对优势量 +15.00%、0 符号变化。Paired 单靠行为词分支的物理转化最终为 102/974，只有 35 对真实异路且非零信用。 |

[Reset 实际构造](../design/RESET_LOO_R51_COMPLETE_CONSTRUCTION_20261203.zh.md) · [越界单开关 B11](../results/FINAL_B11_OVERTURN_UNMASK_20261204.zh.md) · [正式四臂对照](../results/FORMAL_B11_FOUR_ARM_COMPARISON_20261205.zh.md) · [Shadow 与 Paired 公式审计](../results/condition_continue_two_experiments_20261130/LOO_AUDIT.zh.md)

## 4. 回执定位

本地来源相对项目证据目录定位。C1 的退出和恢复见 `c1_efficiency_51_20261209/receipts/train51.json`、`step17.json`。E3a 的回执见 `e3a_cov_gold_20261211/receipts51/` 下的 `stage_gate.jsonl`、`selected_b11.json` 与 `paired_diagnosis.json`。H 见 `gold_axes_20261212/receipts/README.zh.md`、`h/step17/verify.json` 和 `h/step51/`。H 后续审计、Soft 首两步和正式 B11 定位在 `h51_followup_20261213/`。 [全部已登记审计](AUDIT_INVENTORY.csv)
