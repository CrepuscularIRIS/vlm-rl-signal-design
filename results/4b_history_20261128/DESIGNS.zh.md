# 设计标识和运行对应表（4B）

完整的机制解释、重叠关系、协议和 Recover 见 [设计谱系与 Recover](METHODS_AND_RECOVERY.zh.md)；固定评测行为读数见 [B5 表](B5_BEHAVIOR.zh.md)。本页只作为设计标签与实际 run 账本。

每一个来源在 [设计索引 CSV](design_index.csv) 有独立 `design_id`、设计名、改动位置、实际运行别名 `variant_alias`、状态边界和 SHA；同一家族下的失败、冒烟、恢复和不同超参不拼成一个 run。标识是本次归档导航，不是新方法名称。`L-` 是旧呈现口径；`R13-` 是 13K 正式线相关阶段；没有完整回执的旧条目仅按已保存日志登记。

## 现行主线：SFT → 13K → R=Y → 优势/采样设计

| ID | 具体设计与改变的位置 | 观测记录 / 状态 |
|---|---|---|
| SFT-4K | `fv2beh4kch` 4K 行为冷启动，ZwZ2 A/A_obs 回原图或子图重框、B 单裁即停、C 截断补全；MME 多裁优先。改变 SFT 数据，不改变 RL 奖励。 | 4K、15,158 轮、620 steps。 |
| R13-GF | 冻结视觉塔与 projector 的标准 GRPO：独立 G8、终答 Y=0/1、组内归一优势；同轨有效 token 共享优势、零优势组跳过，seq mean。 | 51 steps；正式恢复段按既有审计 1–8、9–40、41–51。全量 B5 54.12%。 |
| R13-G | Cropheavy 原始标准 GRPO（非上述冻结视觉最终对照），同样以终答奖励为主。 | 独立日志 51 steps；不要拿它替代 R13-GF。 |
| R13-B4-INIT | 早期 pruned B4 几何信用接线及 resume8_to12；改变局部信用，不是已完成 v5。 | 每个 attempt 单独记录，具体历史接线以当时原始日志为准。 |
| R13-B4-V4 | 整轨几何覆盖高水位：根据终态覆盖差、同终奖层内中心化，等幅给予本轨各 grounding 区间；保留终答优势符号。 | step24；三困难集 856 题已有评测，不能和 step51 九项直接当同预算结论。 |
| R13-B4-V5 | 逐轮几何边际：覆盖×呈现倍率的连续空间潜势；每轮新增覆盖 g，按同终奖层 grounding token 占比中心化，保号乘性调制对应 grounding token；Y 不变。 | 原始、OOM 后恢复、switch 三个片段分别列出，51 steps 全九项 53.53%。[公式、实现与结果](../ideaspark_b4_b1_b2_20261123/REPORT.zh.md) |
| R13-B4-C9 | Coord-Only 原池冻结题流短训，将信用限定坐标 token，不扩散 grounding 其他内容。 | 曾计划 9 步，实际停止在 2 个完整 Runner steps；下一步 rollout 记录不代表更新完成。 |
| R13-B4-C24 | Coord-Only 24px 双框准入版本；R=Y、保号优势，严格/自动证据卡。 | 因准入密度不足在第一个完整步前停止。不是已完成的 51 步。 |
| R13-B4-CFULL | CoordFull，完整本地双框几何卡；按事实 context/detail 双框与 typed 32/48px 可读性尺度，坐标 token 局部信用，不使用 matched-dose offset；保留 Y、冻结视觉、零优势跳过。 | 13K 中 11,153 几何候选、6,195 潜在组；51 steps；全九项 54.01%。 |
| R13-TREE | TreeOPO，两个独立四叶树组成名义 G8。同树先自然首轮、固定第二轮 LOOK 行为头，从同一精确 token 前缀采两个执行，各续写两次；终止吸收用代表行质量 1/2/4；名义叶均值和样本 std 分别计算 `(Vtree−Vgroup)/std`、`(Vexec−Vtree)/std`、`(Y−Vexec)/std` 三段信用，仅写对应生成 token，回执零信用；仍是严格终答 Y。 | trainer exit 0, step51，12,992 题组实际参与更新；树有效名义叶与物理轨迹数不同，不是独立 G8 无偏等价。训练审计可用；本次重新核对 B5 终点评测完整，52.48% / 3.657 裁。[名义训练对照](tree_nominal_matched.png)。 |
| R13-P / R13-BASE / R13-BF | fv2prim SFT 起点标准 GRPO、Base/native 起点标准 GRPO、以及 Base 冻结视觉对照；区别为初始化、工具协议与冻结设置。 | 各自源日志与 [正式线对照报告](../formal_v1_grpo_diagnosis_20261114/REPORT.zh.md)。 |
| R13-PBRS-Q | 固定 forced-answer Q_S 势函数，按回合势差分信用。 | smoke 记录，不当正式终点。 |
| R13-PBRS-D | V7：PBRS Q_S turn credit + beta=0.25 中心化 delta，固定 sigma_tool=0.2436。 | 原正式尝试 OOM 停于第9步附近；保留 smoke。 |
| R13-GAMMA | G3：gamma=0.95 每次工具调用折扣，以 gamma^n Y 和同 gamma PBRS。 | 10-step 样本日志，不自动标完整51。 |
| R13-TCR / R13-PBRS-STEP | TCR 及 step-level PBRS，时间信用实验和配套控制。 | 记录到的各自原始 Runner/call；不混入 B4 主表。 |

B1（冻结模型读值二选一门控）和 B2/T（控制视图与整栈金标读出）在既有记录是离线诊断或候选，不自动标为正式 51 步训练；与 Coord-Only 路由中曾使用的 B2 标签不是同一个实验。详见 [B4/B1/B2 方法报告](../ideaspark_b4_b1_b2_20261123/REPORT.zh.md)。

![树状名义叶对照](tree_nominal_matched.png)

## 历史设计标签（11-08 前旧口径；具体超参按原 run 别名）

| ID | 改变对象 / 具体设计 | 既有说明 |
|---|---|---|
| SFT-A / SFT-B / SFT-C1000 | v2.2 answer-only、因果 BSFT、coord1000 坐标训练 | 早期 SFT stdout；每个 attempt 按实际 epoch。 |
| SFT-FV1 / SFT-FV1C5 / SFT-PRIM / SFT-5K | 正式线不同数据选择、cap5 或行为 5K SFT | [正式线 SFT 结果](../formal_v1_rl_20261110/REPORT.zh.md)；5K 为独立归档，不是当前正式 4K 起点。 |
| L-GRPO / L-DAPO / L-GSPO / L-GIGPO | 标准优化器或算法对照；DAPO 动态采样，GSPO 序列优化，GiGPO 信用对照。 | [六算法曲线](../ALGORITHM_CURVE_AUDIT.md)；各 v52/v52mc 运行、吞吐或短试分开。 |
| L-FLOOR / L-COST / L-RLOO | std floor（`l000/l025/l050`）、裁图代价以及 leave-one-out 基线（`l000/l010/l050/l100`）。 | 旧 v3 日志具体变体列于 CSV；原始设置不合并。 |
| L-V53 | `control/decision`：R=Y(1−0.01N)、RLOO；decision 再增加首动作同前缀 4+4 续写收益差辅助损失，control 不加。 | [方法历史](../../design/METHOD_HISTORY.md)，两组32步 E1。 |
| L-PO | PO SP/CA、DLOO；历史优化目标/信用比较。 | [PO 正式32步](../po_final32_20261031/REPORT.md)，原始 attempt 独立。 |
| L-DTPO | 中间轮/末轮 loss 权重 0.5:1。 | [DTPO 32步 E1](../dtpo_e1_20261103/RESULTS.zh.md)。 |
| L-SAPO | 单 rollout、turn-level GAE。 | [SAPO](../sapo_vlm_20261102/REPORT.md)。 |
| L-G1 / L-BSFTC | G1读值一致性奖励；BSFT 因果叙事 SFT 改初始化后做 GRPO。 | [G1](../g1_rread_20261103/RESULTS.zh.md)、[BSFTC](../bsftc_grpo_20261103/RESULTS.zh.md)（已停）。 |
| L-SG / L-SG-V2 / L-SG-V3 | A、AB、ABC 过程信号消融；max/max2 的 psi-v2 S reward；strat 同终奖层中心化 process advantage。 | [SG](../sg_20261104/RESULTS.zh.md)、[max2](../sgv2_max2_20261105/REPORT.zh.md)、[strat](../sgv3_20261105/REPORT.zh.md)。 |
| L-ENTRY | R 回放补满（1×）、P 混合题额外追加一组（1.56×），改变进入更新的数据而非同组优势。 | [R/P](../entry_ab_20261106/REPORT.zh.md)。 |
| L-HTAU / L-SB | Hτ DAPO+门控 bbox 覆盖奖励；DAPO-SB 停止相对 advantage。 | [Hτ](../htau_training_20261102/PROTOCOL.zh.md)、[SB](../sb_20261104/REPORT.zh.md)。 |
| L-EVID / R-TPT / R-DAPO | 其他历史证据信用 pilot 或正式 4B 吞吐/冒烟、DAPO 工程对照。 | 保留实际 run 代号与数值，不从名称推断新机制或完成状态。 |

完整的 [设计索引 CSV](design_index.csv) 以来源为键；设计说明不能视为所有变体已经取得收益或严格单变量证据。不同阶段的原始曲线仍见 [历史归档](REPORT.zh.md)。
