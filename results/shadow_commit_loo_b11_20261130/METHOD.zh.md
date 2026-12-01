# Shadow Commit LOO-PBRS：正式运行机制

本页仅记录正式 run `shadow_commit_gate_loo_warmup1_20261130T050936Z` 实际执行版本，不将早期 Shadow-Commit、active-group mean 或拟议 Paired Continue 当成已训练方法。固定评测均为 Formal B11；训练仍使用 5 次裁图上限，两者不混称。

## 1. 从整轨胜负到“继续观察有没有帮助”

Caption v5.1 仍由同一模型自然决定 locate、re_examine、fallback、commit 等行为并生成实际裁图坐标；不改推理接口，不新增行为头，不强制自然轨迹的词。每题独立 G=8 完整采样，严格规则终答分数 Y∈{0,1}。标准 GRPO 在有效根组上计算：

```math
A_i^{\mathrm{GRPO}}=\frac{Y_i-\bar Y_g}{\sigma_g+\epsilon},\quad
\sigma_g=\mathrm{std}_{\mathrm{sample}}(\{Y_j:j\in g_{\mathrm{valid}}\}),\quad\epsilon=10^{-6}.
```

这会让一次真正有用的观察因后面答错而受到整轨负信号，也可能强化已经足够可答之后的冗余观察。Shadow Commit 的参照不是“框对不对”，而是**在自然下一轮动作之前，同一个已经获得的观察历史上，若此时要求提交答案，能否答对**。

## 2. Shadow Commit：动作前评分

对有效自然混合根组中实际到达的第 t 轮，在动作生成前的真实历史 h_{i,t} 上，用同一 rollout policy、同一已给图像和文本，补入协议前缀 `<think>\nStep t | commit\n`，进行一次 K=1、temperature=0、top-p=1 的 greedy 立即作答。探针有独立严格评分器：

```math
S_{i,t}=\begin{cases}
1 & \text{合法且答对},\\
0 & \text{合法但答错},\\
\bot & \text{非法、截断、解析失败或无可用上下文}.
\end{cases}
```

首轮 S_{i,1}=0 为实现约定，无首轮探针，不表示首轮真的一定不可答。深轮探针复用自然历史的已有图像，每次没有新裁图；输入仍交给 vLLM，多模态预填充、缓存和实际 ViT 重算量不能仅由逻辑 token 数推断。生成预算 cap=min(640−header tokens, 剩余上下文−header tokens)，无有效预算记缺测。GT 仅进入规则评分器，不送入生成。探针及环境 token 不贡献 actor loss。记录的 `shadow_probe.py` 是实际运行代码快照。

若令势 Φ(h_t)=S_{i,t}、终态 Φ=0、γ=1，则假想 PBRS 剩余回报的望远镜恒等式是 G'_t=Y_i−S_{i,t}，因为中间势差 telescopes。该恒等式不意味着 K=1 的 S 是正确的状态价值，不保证组归一或 PPO clipping 后的最优策略不变。实际上本 run **不替换环境 reward / returns**，只重新赋值 natural policy token 的 advantage。

定义净收益：

```math
\Delta_{i,t}=Y_i-S_{i,t}.
```

| S | Y | Δ | 观测含义（非因果标签） |
|---:|---:|---:|---|
| 0 | 1 | +1 | greedy 立即答错，实际后续答对（救回） |
| 1 | 0 | −1 | greedy 立即答对，实际后续答错（自毁） |
| 0 | 0 | 0 | 此次探针与自然终答均错 |
| 1 | 1 | 0 | 此次探针与自然终答均对 |

这并非多次 MC 的差值；S 是同策略一次强制 commit 的二值参照，Y 仍混合自然续看的贡献和随后推理随机性。它不直接测得某一框或某一行为相对其他行为的因果价值。

## 3. 本次实际训练：Full-delta Leave-One-Out

令 R_{g,t} 为同一根题组、同一自然轮内实际到达且有有效策略 token 的成员，m=|R|。所有该组轮 S 都合法且 m≥2 时，用完整 Δ 的其它成员均值替代原优势：

```math
\bar\Delta_{-i,t}=\frac{\sum_{j\in R,j\ne i}\Delta_{j,t}}{m-1},\qquad
\widetilde A_{i,t}=\frac{\Delta_{i,t}-\bar\Delta_{-i,t}}{\sigma_g+10^{-6}}
=\frac{m\Delta_{i,t}-\sum_{j\in R}\Delta_{j,t}}{(m-1)(\sigma_g+10^{-6})}.
```

- 分母沿用**根组严格 Y 的样本标准差**，而非活跃深轮 Δ 的 std。
- 不先按 S 分层中心化，也不使用全部八个根成员填补未到达的深轮。
- 同 S 或同 Δ 时仍按公式；整数分子为 0 则写精确零。纯根组零优势保留；缺测或 m=1 的组轮回落至原 GRPO。
- 实际实现遍历 t=0（代码零基轮号，即首轮）；首轮 S=0，故在有效根组中相对 stock 优势放大 m/(m−1)。**首轮不是不变**，首批独立复算亦记录 first_turn_unchanged=false。
- 自然回合的全部 policy token 共用该标量（包括自然行为声明、描述、坐标或终答）；不只给坐标或 commit 字样。保留原 mask、old log-prob、loss 归约、clip 等；环境与探针 token 不写优势。

工程实现见 [shadow_credit.py](shadow_credit.py)；[shadow_probe.py](shadow_probe.py) 为所用探针。运行代码文件与服务器记录 SHA-256 匹配。

## 4. 改进是什么、还没有证明什么

| 维度 | 标准整轨 GRPO | 正式 Shadow Commit LOO-PBRS |
|---|---|---|
| 初始探索 | G8 各自完成自然轨迹 | 初始八路不变 |
| 信用 | 同一终答优势广播整轨 | 对全轮自然行动，比较 Y−S 净收益及同轮其它成员 |
| 额外评分 | 严格最终答案 | 同一严格规则用于强制 commit 的立即答，不引入框/过程标注或外部 Judge |
| 追加计算 | 无 Shadow | 单次 greedy 文本完成，混合组筛选，已有视觉回执复用，block=24；额外输出和运行时间真实记账 |
| 方法定位 | 强整轨终答优化 | 以动作前的 stop 参照重写优势，非 full critic、非 VinePPO 的多端多轮 MC |

关键性能问题是 **在相同 B11 自然评测协议下是否保住精细搜索，同时提高最终任务正确率或改善真实裁图效率**。同轮成员历史不同，不能把组内差异称为严格的同历史反事实；单次训练 seed、实际额外计算、自然续写随机性和根优势尺度变化均限制因果解释。单次参照也可能因选择题碰巧答对而有测量噪声。本次未独立分解 full-delta LOO、根尺度变化和工程优化各自的贡献，也未论证新颖性或理论无偏性。

- 独立本地 CPU 合成回归：运行 `python test_shadow_credit.py`，验证 coefficient=0 恢复 stock、完整 Δ LOO、根尺度变化、缺测/单成员/纯组回落及非策略 mask 不变；这不是新增 GPU 实验。
