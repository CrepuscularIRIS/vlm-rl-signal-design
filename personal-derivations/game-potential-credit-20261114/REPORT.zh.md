# 势能方程 / 博弈论视角下的信用分配：方法论综合报告（2026-11-14）

供 Fable 从 31 个经典对象中挑选一个。范围只限**信用分配**，不含任何训练审计或裁图现象统计。

本报告整理已有推导和文献，不表达 Claude 的偏好。31 个对象都没有实现，也没有做过实验。书目核对的层级在每处单独标明。附录 A 原样抄录 31 条登记：[APPENDIX_A_31_objects.zh.md](APPENDIX_A_31_objects.zh.md)。

---

## 1. 问题与约束

### 1.1 问题

任务奖励只在终局给出（选项判对给 1，判错给 0）。中间每一步（推理、调用工具）对结果贡献多少，结果奖励里没有。GRPO 把同一个组相对优势广播给整条轨迹的所有 token，同一条轨迹里的步骤之间没有区分。

### 1.2 目标

让梯度更有效、学得更快、估计方差更小。

### 1.3 硬约束 C

- **C1 目标不变**：原任务回报的定义不改。
- **C2 最优策略不变**：原任务的最优策略集合保持不变。

辅助信号只能改变“怎样学到这个目标”，不能改变“目标是什么”。下面四个性质彼此不能互相替代（`groundedness-20261109/CORE.zh.md` §二）：

| 性质 | 含义 |
|---|---|
| (a) 最优策略保持 | PBRS 原定理保证的就是这一条 |
| (b) 期望梯度保持 | 策略梯度里，与 (a) 最贴近的对应物 |
| (c) 方差降低 | 对代理量的质量有要求 |
| (d) 有限训练下更好 | 只能靠实验确认 |

**训练实现层：** 按组 std 缩放、PPO clip、长度归一化、多步 off-policy 更新，会让 (b) 只近似成立。所以每个构造都要分开写清两件事：“未标准化 on-policy 下保持什么”，以及“真实 trainer 下保持什么”。

### 1.4 任务设定（用于迁移）

- **模型与任务**：VLM 多回合工具推理。每一回合是一段推理文本，后面接一次裁图调用，或者直接作答；视觉编码器不解冻。
- **奖励与优化**：终局奖励是规则判定的 0/1；优化器是 GRPO 或基于 GRPO 的变体，每题采样 G=8 条。
- **中间信号的要求**：必须可验证，不使用额外模型做 judge。
- **目标**：在同一优化器框架下超过 GRPO。

---

## 2. 原型：PBRS（Ng, Harada, Russell, ICML 1999）

书目已核对：*Policy Invariance Under Reward Transformations: Theory and Application to Reward Shaping*，ICML 1999，pp. 278–287（[ML Anthology](https://mlanthology.org/icml/1999/ng1999icml-policy/)）。

### 2.1 问题

给定 MDP M = (S, A, T, γ, R)，往奖励上加辅助项 F。F 满足什么条件时，**对任意 T、R**，M' = (S, A, T, γ, R+F) 的最优策略在 M 中仍然最优？

### 2.2 定理

- **充分性**：F(s, a, s') = γΦ(s') − Φ(s)。
- **必要性**：如果 F 不是这种形式，就存在某个 T、R 使最优策略改变。

所以这个形式是由要保持的性质推出来的，不是靠直觉选的。

### 2.3 证明核心

Q\*_{M'}(s, a) = Q\*_M(s, a) − Φ(s)。

望远镜求和后，每个状态的 Q 整体平移了 −Φ(s)。这个平移只依赖状态、不依赖动作，所以 argmax_a 不变。

### 2.4 条件

- 折扣 γ 和原任务一致；
- 终止状态 Φ = 0，或做相应的终止修正。

### 2.5 理想的势与附带结论

- Φ = V\* 时，Q' = Q\* − V\* = A\*，学习就变成直接学 advantage。Φ 越接近价值，收益越大。
- PBRS **本身不提供信息**，Φ 的质量决定它是否有用。

### 2.6 后续扩展

- **Wiewiora, Cottrell, Elkan（ICML 2003，pp. 792–799）**：把势从状态推广到状态-动作对，得到 look-ahead / look-back 两种 advice，同样保持最优策略。书目已核对（[AAAI 摘要](https://aaai.org/papers/icml03-103-principled-methods-for-advising-reinforcement-learning-agents/)），正文未读。
- **Wiewiora（JAIR 2003）**：PBRS 与 Q 值初始化等价。凭记忆，未核对。

---

## 3. 逆向模板：从 PBRS 抽出的构造方法论

| 步骤 | PBRS 中的样子 | 对任一候选对象要回答的问题 |
|---|---|---|
| 1. 要保持的性质 | 每个状态下 argmax 不变 | 它承诺 1.3 节 (a)–(d) 中的哪一条，在什么条件下 |
| 2. 必要且充分的形式 | 只能减去决策者控制不了的量 Φ(s) | 允许加或减什么；如果减的量依赖本次动作，靠什么补偿 |
| 3. 剩余自由度 | Φ 的选择 | 自由度在哪里 |
| 4. 自由度的信息来源 | 领域知识或价值估计 | 从哪个可验证、可计算的量来（不用 judge） |
| 5. 训练接口 | 奖励 / return | 进入奖励、return-to-go、advantage、baseline、补偿项、样本权重还是辅助损失 |
| 6. 成本 | — | 额外参数、额外续写、额外前向，以及上下文长度 |

**贯穿多个对象的共同原理**（第 4、5 节）：减去的量必须与决策者自己的选择无关。如果减去的量依赖本次动作，就必须做精确补偿，否则期望梯度会偏。

---

## 4. 博弈论里的同族构造

| 对象 | 书目核对 | 要保持的性质 | 构造 |
|---|---|---|---|
| **精确势博弈**（Monderer & Shapley 1996, *GEB*） | 本地 CORE 有链接；原文未在本轮复核 | 任一参与者单方偏离时，自身效用变化 = 全局势变化 | 存在势 Ψ 使 Δ_i u_i = Δ_i Ψ |
| **差分效用 / WLU / AU**（Wolpert & Tumer, *Advances in Complex Systems* 4(2–3), 2001） | 已核对（[PDF](https://jmvidal.cse.sc.edu/library/wolpert01a.pdf)） | factored：自身收益提高 ⇔ 全局效用 G 提高；同时降低 opacity，即别人造成的噪声 | U_i = G − Γ_i，Γ_i 与 i 的动作无关。WLU 取“把 i 钳到某个替代动作（常取 null）时的 G”；AU 取对自身动作分布的期望。后来称为差分回报 D_i = G(z) − G(z_{−i}) |
| **COMA**（Foerster et al., AAAI 2018） | 未核对 | 只给自身边际作用 | 优势 = Q(h, a) − Σ_{a'} π(a'\|h) Q(h, a')，即对自身动作做边缘化的反事实 baseline |
| **多智能体 PBRS**（Devlin & Kudenko, AAMAS 2011, pp. 225–232） | 已核对（[York](https://pure.york.ac.uk/portal/en/publications/theoretical-considerations-of-potential-based-reward-shaping-for-/)） | 随机博弈中 Nash 均衡集合不变 | 每个智能体使用势差 shaping。仍等价于 Q 初始化；可能改变探索，从而改变最终到达的联合策略 |
| **势差分回报 CaP / DRiP**（Devlin, Yliniemi, Kudenko, Tumer, AAMAS 2014, pp. 165–172） | 已核对（[ACM](https://dl.acm.org/doi/pdf/10.5555/2615731.2615761)） | 保持 Nash 一致性 | CaP 把差分回报中的反事实项当作势；DRiP 在差分回报上叠加 PBRS |
| **策略梯度 baseline**（Williams 1992）、**方差最优 baseline**（Greensmith, Bartlett, Baxter, JMLR 2004） | 凭记忆，未核对 | 期望梯度不变 | 减去只依赖动作前信息的 b |

**共同点：** PBRS 减去只依赖状态的 Φ(s)；差分效用减去与 i 的动作无关的 Γ_i；COMA 减去对自身动作的边缘化；baseline 减去只依赖动作前信息的 b。四者都是“减去自己控制不了的量”。

---

## 5. 在 GRPO 下已有的推导事实（条件性）

来源：`personal-derivations/MAINLINE_20261110.zh.md` §3、`groundedness-20261109/CORE.zh.md`、`classical-objects-20261109/SUMMARY.zh.md`。

1. **整条轨迹接入会被抵消。** 设 γ = 1、终端势为 0、起点相同。时间势差在整条轨迹上求和后只剩 −Φ(h_0)，是同一组内的共同平移，组中心化后消失（C11）。CORE 说明，这只排除了“整轨迹接入”这一种方式，不排除 PBRS 构造路线本身。
2. **逐 token 接入等于 history baseline。** 用“回报减势”时，PBRS 的剩余累计 Σ_{k≥t} F_k = R − Φ(h_t)，等价于 history baseline（Fable 11-09 重审）。
3. **GRPO 本身满足一个精确势恒等式。** u_i = R_i − R̄，Ψ = (G−1)/G · ΣR，固定其他轨迹时 Δ_i u_i = Δ_i Ψ（G01）。只在简化模型中成立；共享参数、随机 std、clip 下要另做分析。
4. **组均值含样本自身。** 它与 LOO 相差系数 (G−1)/G（G04，PASS 9/10）。
5. **负对照（G25，KILL）。** 把依赖本次动作的代理量做组内中心化后加到 A 上，零和**不足以**保证原梯度均值不变，已有有限动作的反例。
6. **Doob 反例（classical-objects SUMMARY）。** 任意预测差都可以做望远镜求和，但这不自动给出局部信用所需的条件零均值。错配的观察创新会泄漏梯度；冻结的错误价值会让局部梯度反向。
7. **门 token 的精确梯度（MAINLINE §3 第 3 条）。** 二元门且概率 p 可读时，门 logit 的精确梯度是 p(1−p)·Δ(h)。组内动作全部相同时，抽样形式恰好为 0。
8. **Claude 的读法（未经推导审查）。** GRPO 相当于“势冻结在根节点”的特例：所有回合共用组均值这一个参照。PBRS 型构造则把参照推广到每个回合边界。

---

## 6. 31 个对象的概览

逐条的构造和明示边界见附录 A。下表只列 `axes` 字段和隔离审查分（结构 / 计算对应分，不是效果分）。哪些对象满足约束 C、如何迁移，留给挑选者判断。

| 编号 | 对象 | axes | 评分（初 / 复核） |
|---|---|---|---|
| G01 | Group→Game：相对效用的势博弈建模 | credit, group | 7 / 7 |
| G02 | PBRS：沿历史势差的保持性构造 | credit, exploration | 8 / 8 |
| G03 | COMA / 差分回报：同决策条件的反事实参照 | credit | 8 / 8 |
| G04 | U-statistics / LOO：对称组比较的估计结构 | credit, group | **PASS 9 / 9** |
| G05 | Doob / GAE / 条件 baseline：动作与观察对齐 | credit | 7 / 7 |
| G06 | RUDDER 式回报重分配 | credit | 8 / 8 |
| G07 | 精确补偿的动作相关控制变量 | credit | 6 / 6 |
| G08 | Options / SMDP：工具决定的时间颗粒度 | credit, exploration | 7 / 7 |
| G09 | 合法程序偏序上的 Möbius / 合作博弈交互 | credit, exploration | 8 / 8 |
| G10 | VOC / 预算 Bellman：STOP 与条件短计划 | exploration | 7 / 6 |
| G11 | Chernoff / 主动实验 | exploration | 8 / 8 |
| G12 | POMDP / Bayesian filtering | consistency, exploration | 7 / 7 |
| G13 | 概率图 / 来源相关 | consistency | 7 / 7 |
| G14 | ATMS / AGM | consistency | 8 / 8 |
| G15 | SLAM / 几何约束 | consistency | 7 / 7 |
| G16 | SPRT / 选择性预测 | consistency, exploration | 8 / 8 |
| G17 | PSR / Value Equivalence | consistency, credit | 7 / 7 |
| G18 | 适当评分 / Brier | consistency, credit | 7 / 7 |
| G19 | 信息瓶颈 / 有限结果 surrogate | consistency, exploration | 7 / 7 |
| G20 | 可微 surrogate / BPTT | credit, exploration | 7 / 6 |
| G21 | Fisher / 噪声度量 | credit | 7 / 7 |
| G22 | 多任务契约 / 激励：辅助信号何时改变目标 | credit, group | 8 / 8 |
| G23 | 闭环辨识 | exploration, credit | 8 / 8 |
| G24 | Harness：访问、解码、利用 | consistency, exploration | 7 / 7 |
| G25 | peer proxy 再中心化（负对照） | credit, group | **KILL 5 / 5** |
| G26 | 电路 / 育种 / 排名等图景 | credit, group | 6 / 6 |
| G27 | Blackwell 实验比较 | exploration, consistency | 7 / 7 |
| G28 | 结构因果：时间、来源、触发、必要性 | credit, consistency | 8 / 8 |
| G29 | 合法短计划的直接 router 策略梯度 | exploration | 7 / 6 |
| G30 | 概率交换导数与成对真实回报梯度 | credit, group | 7 / 7 |
| G31 | 真实结局差分监督的表示辅助头 | credit, consistency | 7 / 8 |

---

## 7. 近邻实现（2026-11-14 代码核对）

详见 `obs/notes/mainline/24_QS构造近邻代码核对_20261114.zh.md`。只列构造类型，不写效果判断。

| 类型 | 方法 |
|---|---|
| 同前缀自然续写估计价值，用局部差 V_{k+1} − V_k | VinePPO、SPO（单回合数学） |
| 强制终止续写估计价值，用局部差 + 结果奖励，不做组归一化 | MRT-online（文本数学） |
| teacher-forced GT 概率差作为回合奖励 | IGPO（多回合文本搜索） |
| 学出来的 PRM / progress 模型 | PURE、SPA-RL |
| 第二项 advantage 加在 GRPO 优势上 | AdaptVision DTPO（VLM，turn 分数来自 judge）、GiGPO（相同状态锚点）、Tree-GRPO（树组） |
| judge 给观察 token 的局部优势（替换写法） | OPO（代码未发布） |
| 只知道名字、未读代码 | TIPS、PGPO、ToolGate、TRACE、C3、BPO、PPRS / Tev、VLM-PBRS |

---

## 8. 未覆盖

- 31 条只是已有登记，没有做新的全量文献召回；
- COMA、Monderer–Shapley、Williams、Greensmith 的原文本轮没有复核；
- 附录 A 的评分来自 11-09 的隔离审查，不代表经过本轮复核。

---

## 9. 挑选结果

| 文件 | 挑选者 | 选中的对象 |
|---|---|---|
| [FABLE_PICK.zh.md](FABLE_PICK.zh.md) | 本会话以 `model=fable` 启动的 agent；按 CLAUDE.md 槽位映射为 Opus 5.5（claude-opus-5-5[1m]），实际服务模型未从进程侧核对（只读本报告、附录与 personal-derivations，未读 audit） | G07 精确补偿的动作相关控制变量（作用于门 token） |
| [FABLE52_PICK.zh.md](FABLE52_PICK.zh.md) | Fable 5.2（用户贴入） | G03 COMA / 差分回报，WLU，null = STOP |

两份挑选的对照见 FABLE52_PICK 文末。两份都是模型判断，都没有实现、实验或查重。
