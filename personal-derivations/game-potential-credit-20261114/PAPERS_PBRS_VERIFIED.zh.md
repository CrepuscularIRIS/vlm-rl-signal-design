# PBRS 相关三篇论文：原文核对（2026-11-14）

原文 PDF 与 pdftotext 结果放在 `sources/{tips,poivre,vlmpbrs}/`。本文只记原文事实，行号对应各自的 `.txt` 文件。用户贴入的外部摘要（ChatGPT）中的数字逐项核对，结果见第 4 节。

## 1. TIPS（ICLR 2026，arXiv 2603.22293，UCSD + AWS）

读到的层：方法 §3、实验 §4、附录 E.5–E.6，没有读完整证明（附录 F）。

- **势函数**（L255）：Φ(S) = log Σ_m p_teach(A^(m) | S)，即 teacher 对任一正确答案的 teacher-forced 对数似然。teacher 是策略的冻结副本，每 N 步刷新一次（主实验 N=200）。
- **回合奖励**（L260）：Δ_k = α[Φ(S_k) − Φ(S_{k−1})]，在回合边界注入。
- **作者自己的推导**（L296、L306）：γ=1 且 Φ(S_K)=0 时，回合 k 内任一 token 的 shaped return 为 G_t^{(R+I)} = G_t^{(R)} − αΦ(S_{k−1})。作者称之为 "Advantage Baseline Calibration"：每回合整体平移一个只依赖回合前状态的常数。
- **优化器**（L351）：PPO 加 critic，GAE 取 λ=1、γ=1；KL 0.001，clip 0.2，batch 256，最多 4 轮检索，训练 500 步。**主结果没有在 GRPO 上加 TIPS。**
- **GRPO 对照**（L407）：组大小 5，lr 5e-7，梯度裁剪 1e-4。训练曲线显示 GRPO 在 320–350 步左右崩溃（L448）。
- **主表**（Table 1/2，Qwen2.5-7B，7 个数据集平均）：

  | 方法 | EM | F1 |
  |---|---|---|
  | PPO | 37.28 | 45.07 |
  | GRPO | 28.54 | 35.49 |
  | MT-GRPO\* | 30.42 | 38.16 |
  | MT-PPO | 29.49 | 36.57 |
  | TIPS | 41.71 | 51.24 |

  在 3B 模型上：PPO EM 30.15，GRPO 30.86，TIPS 33.60。
- **跨模型**（Table 3）：相对 PPO 的 EM 提升在 +7.3%（Qwen3-4B）到 +34.0%（Llama3.1-8B）之间；teacher 打分带来的额外 FLOPs 约 11.7%。
- **dense reward 消融**（Figure 5 旁的表，EM / F1）：

  | 设置 | EM | F1 |
  |---|---|---|
  | rubric（LLM judge） | 28.23 | 35.54 |
  | information gain | 40.93 | 49.49 |
  | history-max information gain | 35.20 | 43.09 |

- **teacher 选择**（Table 6）：Qwen2.5-7B 用自身冻结副本作 teacher 时 41.7；换成 Qwen3-4B-TIPS 作 teacher 降到 30.0，换成 Llama3.1-8B 降到 29.0。
- **α 的设置**：取 E[|αΔ_k|] ≈ 0.2，对应 α ∈ [0.05, 0.3]。动态 α 在目标区间偏大时，Qwen3-4B 的结果为 −3.4%（Table 5）。
- **history-max 变体**（E.6）：只奖励“抬高了历史最大 Φ”的回合，不惩罚任何回合。

## 2. Poivre（arXiv 2509.23746，视觉指点）

读到的层：§4 的奖励设计和 §5 的 RQ2。

- **任务**：VLM 先预测一个点，再自我修正一次（训练时 T=2）。
- **结果奖励**：R_O(d_T) = exp(−d_T²/σ)，d 是预测点到目标的距离。
- **“PBRS-inspired”过程奖励**（式 4）：R_P = R_O(d_1) + Σ_j γ^j [R_O(d_{j+1}) − R_O(d_j)]，其中 γ ∈ (0,1)，Φ = R_O(d_t) 是**几何量**。R_P **替换**结果奖励，作为整条轨迹的标量送入 GRPO。
- **命题 4.1**：R_P 等于各回合 pointing reward 的加权平均，首轮和末轮的权重最大。原文没有声称它保持最优策略。
- **结果**（Table 2，Point-Bench）：只用结果奖励 66.293，用 R_P 67.515（原文写“约 1.3%”）。

## 3. VLM-PBRS（arXiv 2606.27180，Müller & Kudenko，L3S）

读到的层：摘要与 §3 的预备知识。

- **用法**：让小型 VLM 对图像对给出偏好标签，从偏好学出势函数 Φ(s)，再用 F = γΦ(s') − Φ(s) 给 **SAC 控制策略**做 shaping。终止状态 Φ = 0，以保证策略不变。
- **环境与结论**：Meta-World 和 Franka Kitchen，结论是样本效率提高。VLM 只是提供 Φ 的打分器，**不是被训练的策略**。

## 4. 外部摘要的数字核对

| 摘要里的说法 | 核对结果 |
|---|---|
| TIPS 7B EM：PPO 37.28 → 41.71（+4.43） | 与 Table 1 一致 |
| F1：45.07 → 51.24 | 与 Table 2 一致 |
| 相对 GRPO：28.54 → 41.71 | 数字一致；但该 GRPO 组大小为 5，且训练中崩溃，TIPS 本身跑在 PPO 上 |
| “规则式 turn-level reward 降到 29.49%” | 29.49 是 Table 1 中 MT-PPO 的结果 |
| information gain 40.93 | 一致 |
| 换 teacher 后 30.0 / 29.0 | 一致（Table 6） |
| 动态 α 下 −3.4% | 一致（Table 5，Qwen3-4B） |
| Poivre 66.293 → 67.515 | 一致 |
| “Poivre 验证了多轮视觉交互中的 PBRS-inspired reward” | Poivre 的 Φ 是几何距离，γ<1，并且替换了结果奖励，按命题 4.1 是加权平均，**改变了目标**，训练时只有 T=2 |

## 5. 和本目录两份挑选的对照（只列事实）

| | TIPS | G03 WLU（Fable 5.2） | G07 门控 CV（Opus 5.5） | Poivre |
|---|---|---|---|---|
| 势 / 参照 | 冻结策略副本对正确答案的 teacher-forced 对数似然 | Q_S：强制作答后自然续写，按规则判 0/1 | 同 G03 | 几何距离的高斯值 |
| 等价形式 | 作者推导：每回合减去 αΦ(S_{k−1})，即 baseline 平移 | 每回合减去 Q_S(h_t)，即 baseline 平移 | 只在门 token 上做 baseline 并精确补偿 | 加权平均的过程奖励（改变了目标） |
| 作用的 token | 整个回合 | 整个回合 | 只有门 token | 整条轨迹（标量） |
| 优化器 | PPO + critic，GAE λ=1 | GRPO（无 critic） | GRPO（无 critic） | GRPO |
| 已有结果 | 相对 PPO +4.43 EM | 无 | 无 | +1.22 |

**事实层面的空缺**：TIPS 没有报告“无 critic 的 GRPO + TIPS”。作者自己的式 (2) 说明，在 λ=1 时这个 shaping 只是一个 baseline 平移，所以它在 PPO 里的收益和 critic 是怎么交互的，原文没有拆开分析。G03 和 TIPS 的结构相同（都是每回合减去一个只依赖回合前状态的量），区别只在两处：参照量（似然 vs 采样正确率）和优化器（PPO+critic vs GRPO）。G07 的区别在接口：只改门 token，并做精确补偿。
