# 统一 Gold 基线 MC｜从一张回图到下一轮的训练优势

2026-12-15 · 独立方法说明 · Caption v5.1 · 冻结 4K SFT 评分 · 自然八轨 · 训练最多 16 步

**模型已经拿到一张裁图。它可以继续看，也可以交卷。这次做法先记录模型行动前对正确答案有多大把握，再看整条轨迹最终是否答对。** 同样答对，从低读数的历史中救回来，后续动作得到的信用更大。同样答错，在高读数的历史中丢掉答案，后续动作承担的惩罚更重。这里的把握由冻结模型读取，训练策略看不到标准答案。

**先看最终写入的公式。** 在同一题有对有错的有效组里，第 $i$ 条轨迹收到 $t$ 张裁图后，下一轮的优势为

$$
\widehat A_{i,t}=
\frac{Y_i-\bar Y_g}{s_g+10^{-6}}
+\frac{p_0-p_{i,t}}{s_g+10^{-6}}.
$$

左项是标准 GRPO 在这一组的终答优势。右项比较原图起点和当前历史对标准答案的支持度。首轮右项为零。观察之后，行为词、描述、计划、图源和坐标，或者提交时的推理与答案，都用本轮同一个优势。两项相加只是公式展开，代码只写一次。

**证据进度。** 旧 B-raw 批次的同轨迹回放中，交卷平均优势从 −0.3099 变为 −0.0498。该差异来自组中心变化。新 MC 从原始 SFT 独立起步，训练后能否更及时交卷、在裁偏后更好恢复，要看后续固定评测。

## 1　要解决的问题

以[同一栋楼的两条轨迹](../docs/caption_pairs_20261215/CAPTIONS.zh.md#q011)为例。一条 Caption 表示已看到楼体，下一刀在当前视图继续细看；另一条表示只拍到了天空，下一刀返回原图重新定位。两条都写了继续请求，但此时的可用证据不同。

标准 GRPO 在同一题中给所有成功轨迹相同的终答优势，给所有失败轨迹另一个相同的优势。一条轨迹的第一刀、第五刀和交卷也共享这一个数。我们希望保留首轮的终答对比，同时让后续信用反映每次选择发生前的观察历史。

| 需要回答的问题 | 本构造使用的信息 | 验证方式 |
| --- | --- | --- |
| 当前历史支持正确答案吗 | 冻结 SFT 在中性输入上的 Gold 分数 | 检查读数、打分引擎和历史边界 |
| 这条路径最终成功了吗 | 自然闭环的严格终答 Y | 保留原评测器、原奖励和失败类型 |
| 应该停还是继续，继续时该看哪里 | 对实际执行的每一轮分配相对信用 | 观察固定前缀下的行为、自然终答和裁图成本；仅凭系数不能确定最优动作 |

### 1.1　三个容易混淆的概率

令 $H_t$ 为问题、原图、已交付的 $t$ 张裁图、此前模型文字、工具请求、回执和剩余预算。此时尚未生成下一轮的任何 token。最早为 $H_0$ ，正常轨迹在收到第 $T$ 张裁图后从 $H_T$ 交卷。训练上限为 5 刀，允许零刀交卷。

| 量 | 含义 | 是否直接进入本次优势 |
| --- | --- | --- |
| 继续概率 | 当前策略在给定历史上倾向继续的程度 | 否，用于检查行为 |
| 中性 Gold | 冻结 SFT 在固定交卷模板下，对标准答案 token 的几何平均支持度 | 是，作为动作前基线 |
| 继续相对停止的价值差 | 固定历史，继续后的成功率减去立即交卷的成功率 | 没有直接测得。识别它需要两侧可比的结果 |

从 POMDP 角度，历史承载了模型已经收集到的证据。Gold 把一段历史压缩为一个标量。目标已定位但字太小、看错了区域，这两种历史可能读出同样的标量。任务后验、自然答对率和强制提交时的金标支持度应分开解释。

## 2　Gold 如何计算

### 2.1　训练轨迹和评分副本

先由当前策略对同一道题自然采样 8 条独立路径，按原有严格规则得到 $Y_i\in\{0,1\}$ 。再为原始混合组建立评分副本。用于算分的模型是训练开始前保存的 4K SFT 快照，训练更新后评分权重仍固定。当前策略使用完整历史；评分时才替换历史文字，分数不反传进评分器。部署时无需提供标准答案或运行这个探针。

| 历史内容 | 自然采样 | 评分副本 |
| --- | --- | --- |
| 问题、原图、既有裁图、回执、预算 | 原样保留 | 原样保留，严格按时间顺序 |
| 以往已交付的请求 | 实际行为、Caption、source、bbox | 行为统一为 locate，文字固定，保留真实 source 和 bbox |
| 本轮行为词和 Caption | 由策略自然生成 | 取本轮动作开始之前的状态，追加固定交卷引导 |
| 本轮将要请求的图、未来文字与终答 | 随轨迹逐步产生 | 均不可见。仅在固定模板后拼接金标供教师强制计分 |

例如此前第一刀从原图取景，假设坐标为下列示意值，评分副本中该轮请求会写成

~~~text
<think>
Step 1 | locate
I will inspect this region for the requested detail [original_image].
</think>
<grounding>{"bbox_2d":[0.1,0.2,0.5,0.6],"source":"original_image"}</grounding><|im_end|>
~~~

拼回实际环境回执和第一张裁图后，在下一轮生成前追加下面的固定模板。假设金标是 D。

~~~text
<think>
Step 2 | commit
I will answer.
</think>
<answer>D</answer>
~~~

`Step` 编号为 $t+1$ 。例如历史请求来自 `observation_1`，则中性文字和 JSON 都沿用该图源。中性化减少此前 Caption 直接抄出候选答案对评分的影响，也可能抹去真正有用的推理。保留下来的坐标、图源、问题和答案格式仍可能影响读数。

### 2.2　精确到 token 的定义

令 $N(H_t)$ 表示上面的中性历史， $c_t$ 表示固定提交引导， $W$ 表示包含开闭标签的完整金标序列。代码将引导和 `<answer>标准答案</answer>` 分别用同一 tokenizer 编码，均关闭自动添加特殊 token。金标内容取去掉首尾空白的标准答案。设后者共 $L$ 个 token， $z_{j,u}$ 为给定前缀时词表项 $u$ 的 logit。

$$
\ell_{t,j}=\log \pi_{\mathrm{SFT}}(W_j\mid N(H_t),c_t,W_{\lt j})
=z_{j,W_j}-\log\sum_{u}\exp(z_{j,u}).
$$

$$
p_t=\Phi(H_t)=\exp\left(\frac1L\sum_{j=1}^L\ell_{t,j}\right)
=\left(\prod_{j=1}^L\exp(\ell_{t,j})\right)^{1/L}.
$$

只累计金标段，**包含答案标签，不含前面的 commit 引导**。每一个位置都读取实际金标 token 的 logprob。这里不按候选字母重新归一化，也不只对短答正文计分。举一个纯算术例子，若三个计分位置的条件概率为 0.80、0.40、0.50，Gold 为 $0.16^{1/3}\approx0.543$ 。三个位置是假设值，实际长度由分词器决定。

### 2.3　一次批处理怎样得到所有状态

1. 原始八条有对有错才进入 Gold 打分。成功、失败路径都保留。根状态共享，之后每交付一张图追加一个状态，最后一个状态位于交卷之前。
2. 同题按中性历史的 token 序列和已执行框序列去重，复用完全相同的输入。每组最多 $1+\sum_i T_i\le 41$ 个不同输入。五刀走满时，一条轨迹共有六个逻辑读数。
3. vLLM 在冻结 SFT 权重上按前缀长度排序，每批最多 32 条。`prompt_logprobs=1` 读取提示位置实际 token 的对数概率。`temperature=0`、`max_tokens=1` 用于打分调用，额外生成的 token 不计入 Gold。代码逐条核对实际提示 token 与预期序列。
4. 若拼接后留不出一个生成位置，该输入标为缺失。该组有任意读数缺失即跳过整组 MC 替换，保留原优势。打分后恢复当前策略权重、清空前缀缓存并抽样核验各参数张量的指纹。

MC 复用每条自然轨迹本来就产生的终答，额外开销来自冻结模型的前向打分，不需要为每个状态另采多条未来轨迹。

## 3　优势如何推导

### 3.1　从势差到完整回报

对一个历史记当前 Gold 为 $p_t$ ，取无折扣 $\gamma=1$ 。每次裁图的原任务奖励为零，终止时给 $Y$ 。若把交卷后的吸收态势能设为零，则继续轮的差值和最后的交卷残差分别为

$$
\delta_t=p_{t+1}-p_t\quad(0\le t\lt T),\qquad \delta_T=Y-p_T .
$$

上一版 B-raw 以 $\lambda=0.8$ 倒推。把各项展开可看出未来 Gold 和终答分别占多少权重。

$$
a_t^{(\lambda)}
=\sum_{k=t}^{T}\lambda^{k-t}\delta_k
=-p_t+(1-\lambda)\sum_{j=t+1}^T\lambda^{j-t-1}p_j+\lambda^{T-t}Y.
$$

本版令 $\lambda=1$ 。所有中间 Gold 项逐项抵消，得到

$$
a_t=\sum_{k=t}^{T-1}(p_{k+1}-p_k)+(Y-p_T)=Y-p_t.
$$

因此直接使用这条轨迹的自然终答作蒙特卡洛回报，每轮都减去行动前的 Gold。**不额外生成后缀。** 最后一轮仍为 $Y-p_T$ ，零刀交卷时为 $Y-p_0$ 。固定终答后，改变未来 Gold 不会改变本轮系数。终答本身仍依赖整条后续路径。

### 3.2　首轮中心和终答尺度

同一题所有有效轨迹共享原图起点 $p_0$ 。记 $I_g$ 为去掉排除行后的有效集合， $m=|I_g|$ 。仅在有效行仍有对有错时，计算

$$
\bar Y_g=\frac1m\sum_{i\in I_g}Y_i,\qquad
s_g=\sqrt{\frac{\sum_{i\in I_g}(Y_i-\bar Y_g)^2}{m-1}},\qquad d_g=s_g+10^{-6}.
$$

所有轮共用首轮原始优势的均值。分母固定为终答的样本标准差加稳定项，保持与 B16 相同的缩放口径。

$$
c_g=\frac{1}{|I_g|}\sum_{i\in I_g}(Y_i-p_0)=\bar Y_g-p_0.
$$

$$
\widehat A_{i,t}^{\mathrm{MC}}
=\frac{Y_i-p_{i,t}-c_g}{d_g}
=\underbrace{\frac{Y_i-\bar Y_g}{d_g}}_{\mathrm{GRPO}}
+\underbrace{\frac{p_0-p_{i,t}}{d_g}}_{\mathrm{history}}.
$$

右侧是同一个优势的展开。运行代码直接计算左侧，不再叠加一次 GRPO。

| 对照问题 | 公式给出的答案 |
| --- | --- |
| 为什么保留首轮定位信用 | 首轮的当前读数等于起点，历史修正恰好为零。直接交卷和首裁都成立 |
| 哪一轮收到修正 | 收到第一张回图后，修正写入下一轮实际生成的动作。第一刀带来的读数变化不会回填到第一刀本身 |
| 何时能区分两条轨迹 | 同一有效组、同一历史、相同终答时系数相同。历史不同且 Gold 不同时，即使同样答对也能有不同系数 |
| 能否直接奖励一次好取景 | 本轮不读取执行后的 Gold。选路仍通过后续终答学习，不能把系数解读为该框带来的视觉增益 |

**手算一组。** 八条中四对四错，终答样本标准差为 $\sqrt{2/7}$ 。起点 Gold 为 0.40。下表按同组尺度四舍五入，正负均以实际写入的优势为准。

| 动作发生前 | 当前 Gold | 相对 GRPO 的修正 | 最终答对 | 最终答错 |
| --- | ---: | ---: | ---: | ---: |
| 首轮 | 0.40 | 0 | +0.935 | −0.935 |
| 走到读数较低的历史 | 0.20 | +0.374 | +1.310 | −0.561 |
| 走到读数较高的历史 | 0.80 | −0.748 | +0.187 | −1.684 |

同一历史上的停止和继续都减同一个数。举例说，若当前 Gold 是 0.80，立即答对和再看后答对在该决策位都拿 +0.187。这个公式本身没有给继续额外收费，也没有规定高 Gold 必须停止。

### 3.3　首裁、回退与提交依次拿到什么

沿用上表四对四错的例子，假设模型首裁偏航，第二刀回退后找到目标，第三轮答对。状态读数依次为 0.40、0.20、0.80。组中心为 0.50 − 0.40 = 0.10。

| 动作前状态 | 这一轮实际生成 | 原始回报减基线 | 中心化后 | 写入优势 |
| --- | --- | ---: | ---: | ---: |
| 只有原图 | 首裁请求 | 1 − 0.40 | 0.50 | +0.935 |
| 已见偏航首裁 | 返回原图重新选框 | 1 − 0.20 | 0.70 | +1.310 |
| 已见第二张图 | 提交推理与答案 | 1 − 0.80 | 0.10 | +0.187 |

本例中回退得到较大系数，因为行动前 Gold 低且最终答对。若在同一历史上局部细看也答对，局部细看的本轮系数完全相同。这个例子只说明如何分配一次已经发生的成功。

若状态变化幅度更大，优势还可能翻号。答对行在 $p_{i,t}-p_0\gt1-\bar Y_g$ 时变负。答错行在 $p_0-p_{i,t}\gt\bar Y_g$ 时变正。等号对应零。实现保留这些值，另记与原优势严格异号的 token 占比。

## 4　整组训练怎样执行

**第一步，按原始八条的终答分组。** 视觉编码器冻结。当前策略为 Qwen3-VL-4B，从 4K SFT 启动，自然八轨、温度 1、B5，训练与采样种子分别为 42 和 1。没有 Reset、动作强制分叉、外部 Judge、框奖励或额外的成功标注。

| 原始组别 | 有效行的优势 | 目的 |
| --- | --- | --- |
| 8/8 全对 | 至少两条有效行时沿用 B0，整行按裁图成本比较 | 已能稳定答对时鼓励节省裁图 |
| 0/8 全错 | 全零 | 现有样本没有成功对照，本规则无法从中创造成功 |
| 1–7 条答对 | 读数齐全、有效行仍有对有错时，使用逐轮 MC | 利用当前历史与终局结果分配信用 |
| 原始混合，缺分或有效行仅有一种结果 | 保留原 GRPO，不升级为 B0 | 避免因排除样本改变原始组别 |

全对组中， $n_i$ 是实际交付的裁图数， $\bar n_g$ 只对有效行求均值。全对时原 GRPO 优势为零，B0 写入

$$
A_i^{\mathrm{B0}}=0.0353553(\bar n_g-n_i).
$$

**第二步，按实际生成区间写回。** 先有原训练器给出的优势，再对符合条件的策略位置做替换。同一轮的生成位置共享一个优势，真实生成内容保持原样。

| 位置 | 写入规则 |
| --- | --- |
| 继续轮 | 行为词、Caption、推理和计划、source、bbox、标签等本轮生成 token 共用该轮 MC 值 |
| 正常交卷轮 | 交卷词、推理、答案及格式共用最后一个动作前的基线 |
| 非法末段 | 保留原始 Y。未排除的非法段保留原 GRPO，前面已交付的轮次继续用 MC。没有虚构的交卷 token |
| 排除行与环境输入 | 排除行不进组统计，系统提示、图像、回执、填充与评分副本不写入策略损失 |

运行设置 `CAPTION_MASK_OVERTURN=0`、`MASK_TRUNCATED=1`。用完第五刀后仍请求裁图的失败按原规则保留，工程截断继续屏蔽。停止时点由训练和评测脚本独立控制。

**第三步，送入原策略优化器。** 对轨迹 $i$ 的可训练位置 $w$ ，令 $A_{iw}$ 为上述写入值， $r_{iw}$ 为当前与采样策略的 token 概率比。启动配置中下、上裁剪幅度分别为 0.2 和 0.3。下式只展开常规 PPO 裁剪项，其他训练器处理与批次聚合沿用 B16。

$$
u_{iw}=\min\left(r_{iw} A_{iw},\ \mathrm{clip}(r_{iw},0.8,1.3)A_{iw}\right).
$$

$$
L_i=-\frac{1}{N_i}\sum_{w\in\mathcal P_i}u_{iw},\qquad N_i=|\mathcal P_i|.
$$

这里 $\mathcal P_i$ 为原掩码保留的策略位置。每条序列先按自己的有效 token 数求平均，即 `seq-mean`。一次交卷和一次继续的优势均值只能描述写入的系数，实际梯度还取决于长度、概率比及不同 token 的梯度。

### 4.1　按原始算法逐组复算

~~~text
对每个问题自然采样 8 条并计算严格终答 Y
保留原 GRPO 优势和排除掩码
如果原始 8 条全对，给有效行写 B0，然后处理下一组
如果原始 8 条全错，保留零优势，然后处理下一组
为原始混合组的每条路径收集起点和每张回图后的中性 Gold
如果有读数缺失或有效组不再混合，沿用原 GRPO
否则
    用有效行计算终答均值和样本标准差，中心 = 终答均值 − 共享起点 Gold
    对每条有效轨迹，按生成时已经交付的裁图数 t 索引状态
        若为继续或正常交卷，写入 (Y − Gold[t] − 中心) / (样本标准差 + 1e−6)
        非法末段保留原值
    检查首轮与原 GRPO 一致，记录翻号和分格统计
交给原训练器计算按轨迹长度归一的策略损失
~~~

## 5　为什么从 B-raw 切到 MC

B-raw 用 0.8 衰减后续残差，MC 用 1。B16 是已有的标准 GRPO 加全对组 B0 训练对照。下表用同一批旧轨迹对比三套公式，没有重新生成动作。

B-raw 与 MC 在交卷轮的原始残差都是 $Y-p_T$ 。对相同轨迹，两版的交卷优势之差只由各自的首轮中心决定。

$$
\widehat A_{i,T}^{\mathrm{MC}}-\widehat A_{i,T}^{0.8}
=\frac{c_{0.8}-c_1}{d_g}.
$$

在 B-raw 零学习率首批上固定题目、轨迹、Gold 和终答，分别套用三种计算。256 题共 2,048 条轨迹，其中 43 组全对、32 组全错、181 组有效混合。下表只统计混合组，非法末段不计入交卷。均值按轮计算，最后一行按实际写入范围的策略 token 计算。

| 统计范围 | 数量 | B16 公式回放 | B-raw 实际记录 | MC 同批回放 |
| --- | ---: | ---: | ---: | ---: |
| 全部继续 | 4,999 轮 | +0.0044 | −0.0522 | +0.0046 |
| **全部正常交卷** | **1,415 轮** | **+0.0213** | **−0.3099** | **−0.0498** |
| 预算未尽交卷 | 978 轮 | +0.0372 | −0.2856 | −0.0531 |
| 用完预算交卷 | 437 轮 | −0.0143 | −0.3644 | −0.0424 |
| 第四刀后继续 | 448 轮 | −0.0265 | −0.2551 | −0.0535 |
| 第四刀后交卷 | 508 轮 | +0.0616 | −0.2678 | +0.0007 |
| 相对原 GRPO 优势异号 | 641,616 个 token | 0 | 5.73% | 2.80% |

**事先登记的比较是交卷平均优势的绝对值。** MC 减 B-raw 为 −0.2602，按源图配对重抽 10,000 次的 95% 区间为 [−0.3039, −0.2170]，种子 20261215。固定 B-raw 的中心时，MC 的交卷均值仍为 −0.3099。若只把 B-raw 的中心换成 MC 的中心，交卷均值回到 −0.0498，继续均值却升到 +0.2311。这解释了为什么运行版同时改用完整回报及其匹配的中心。

**代价也可直接量到。** 同题同终答的首刀有 2,890 对。B-raw 平均绝对分差为 0.1560，MC 全部平局。第二刀有 1,918 对，分差分别为 0.1633 和 0.1670。第二刀前的历史已经可能不同，分差不能验证哪个请求更好。

181 个混合组中 ZwZ2 占 145 组，VisualProbe 占 21 组，MME 占 15 组。三者 MC 交卷均值分别为 −0.004、−0.335、−0.103。总体偏移缩小仍可能掩盖题源差异。第四刀后继续与交卷是自然选择的两批历史，不能用两行均值之差估计停止收益。

## 6　如何检验 Conditional Continue

- **仅供诊断**，首刀单列。后续继续轮按上一刀 Gold 变化分下降、持平和上升，绝对变化不超过 0.05 计持平。当前读数以 0.5 和 0.8 分三档。请求最新视图记为细看，请求原图或更早视图记为回退。这些分档不进入优势。图源描述了工具输入，无法单独证明放大或恢复成功。
- **数据限制**，B-raw 首批未保存图源，第二刀起 3,573 个继续轮均缺少该字段。另用 One16 的 47 组历史记录测试分格逻辑。实际 MC 作业已加入图源记录。

**为什么两支要减同一个基线？** 在一个简化决策位，设停止概率为 $q$ 。若按已经采到的行为分别减去 $b_S,b_C$ ，仅基线对停止 logit 的期望贡献就是 $q(1-q)(b_C-b_S)$ 。在行为词生成前固定同一个基线，可以消去这一项。实际训练还按轨迹长度平均。即使两支共用 $b$ ，当停止与继续的策略长度分别为 $N_S,N_C$ 时，简化模型的基线项仍可能是

$$
-bq(1-q)\left(\frac1{N_S}-\frac1{N_C}\right).
$$

此外，混合组筛选、含自身结果的组统计与 PPO 裁剪都会影响更新。这里不主张无偏，也不能从交卷系数的均值推断提交概率。旧审计只保存了 426 条历史在其他梯度方向上的投影，无法从中还原 MC 的实际梯度。

## 7　训练状态与验收

**上一版 B-raw。** B-raw 于纽约时间 04:51 手动停止。第 1 步为零学习率预热，耗时 1,521.4 秒，四卡参数变化均为零。第 2 步只完成一个分块的打分，没有更新，也没有可恢复的训练权重。训练驱动退出 134，流程退出 1。此次切换发生在连续三步的停止条件生效之前。

**本轮 MC。** MC 于纽约时间 04:55 独立从 4K SFT 启动。核对 12,992 题题池、前 16 批题集和两个种子。HF 与 vLLM 对 6 族、29 条历史的平均对数概率最大绝对差为 0.03681，排序一致 33/34。该检查仅覆盖评分实现。

**2026-12-15 05:09 纽约时间的服务器快照。** 第一步四个采样分块的 Gold 回执已齐，合计 256 题、181 个混合组、5,180 个去重输入，跳过 0 个。尚未收到完整训练步验收。下表是本次 MC 的评分耗时，第 5 节的优势表来自旧批次。

| 第一步的分块 | 混合组 | 去重后输入 | 省去重复输入 | 各卡评分耗时范围 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 45 | 1,357 | 315 | 93.2–106.1 秒 |
| 2 | 51 | 1,454 | 357 | 87.2–112.1 秒 |
| 3 | 41 | 1,168 | 287 | 64.6–105.0 秒 |
| 4 | 44 | 1,201 | 308 | 71.7–94.8 秒 |

复核了服务器与本地的优势计算、写入、打分及阶段控制四份代码，SHA-256 均一致。重新执行首批 CPU 回放，直接公式与独立未折扣势差求和的最大误差为 4.44 × 10⁻¹⁶。首轮与运行时 GRPO 的最大浮点差为 1.14 × 10⁻⁷。641,616 个可写 token 中 17,950 个异号。另用 24 条合成轨迹检查 1,536 个 token 的掩码。固定终答并改写未来 Gold，当前及此前的 MC 优势保持不变。

| 阶段 | 验收内容 |
| --- | --- |
| 第 1、2 步 | 首步零学习率预热。第 2 步起四卡均须有非零参数更新，视觉权重保持冻结 |
| 每个完整步 | 非有限值报错。单步超过 40 分钟或打分跳过超过 1% 就停。第 4 步起，连续三步的交卷平均优势绝对值均超过 0.1 就停，不要求同号 |
| 第 8 步 | B11 固定 1,000 题。因 B8 权重不可用，参照为 B16 的 2.596 刀和 8.0% 进入第六刀。均裁超过 2.746 或第六刀比例超过 13% 即停 |
| 第 16 步 | 152 族固定首裁，各续写 8 次。K8 取每族八次均值，Pass@8 取是否至少答对一次，再按题源等权。相对 B16 的两项 95% 配对区间下界均须至少 −3 pp |
| 停续与成本 | 固定同一批 B16 第四刀后的历史，继续倾向不得上升。B11 千题配对报告 Macro、Micro、均裁、第六刀比例及满 11 刀比例 |

验收脚本同时要求千题齐全、Macro K8 点估计不低于 B16。B11 千题没有额外设定的准确率门槛。本次最多 16 步，不自动续到 51 步。旧统一文字独立重答主终点尚未通过，当前仍是探索性实验。

**怎样解释后续结果？** 如果交卷系数回到零附近，实际第四刀后仍更倾向继续，只能说修正了账面偏移。若裁图减少但困难起点成功率也下降，要检查是否提前放弃。即使整体效率提高，要声称模型学会了按历史选路，还需要区分同一历史上不同请求的真实结果。

## 8　核心代码与复核

<details><summary>展开实际 Gold 前向计算的两个函数</summary>

下方保留 `joint_credit.py` 中的原函数。`neutral` 重写历史请求，`score_batch` 返回带标签金标序列的平均 logprob。调用方在冻结快照下传入空的 `cap`，对每个有效返回值取 `math.exp` 后才得到 $p_t$ 。该片段依赖项目的多模态处理器、`caption_contracts` 和 vLLM 环境。

~~~python
"""Score neutral observation histories on the immutable initial TP1 SFT snapshot."""
import json,os,time,math,hashlib
from pathlib import Path
from contextlib import contextmanager
import torch
def score_batch(engine,proc,requests):
    from caption_contracts import raw_image_prompt
    from vllm import SamplingParams
    inputs, checks = [], []
    def encode(s):
        return proc.tokenizer.encode(s,add_special_tokens=False)
    for ids,grid,images,k,gold,cap,limit in requests:
        wrapper = f'<think>\nStep {k+1} | commit\n'+(cap+'\n' if cap else '')+'I will answer.\n</think>\n'
        head,tail = encode(wrapper),encode('<answer>'+gold+'</answer>')
        assert gold and '<' not in gold and '>' not in gold
        expected = ids+head+tail
        if len(expected)+1>limit:
            inputs.append(None)
        else:
            inputs.append(dict(prompt_token_ids=list(raw_image_prompt(ids,grid,proc))+head+tail,
                               multi_modal_data={'image':images}))
        checks.append((expected,tail))
    valid = [x for x in inputs if x is not None]
    outputs = iter(engine.generate(valid,SamplingParams(temperature=0,max_tokens=1,prompt_logprobs=1,detokenize=False),use_tqdm=False) if valid else [])
    vals = []
    for inp,(expected,tail) in zip(inputs,checks):
        if inp is None:
            vals.append(None)
            continue
        o = next(outputs)
        assert list(o.prompt_token_ids)==expected
        vals.append(math.fsum(float(d[t].logprob) for d,t in zip(o.prompt_logprobs[-len(tail):],tail,strict=True))/len(tail))
        assert math.isfinite(vals[-1])
    return vals

def neutral(tok,parsed,k):
    src=parsed['source']
    payload=json.dumps(dict(bbox_2d=parsed['bbox'],source=src),separators=(',',':'))
    txt=f'<think>\nStep {k} | locate\nI will inspect this region for the requested detail [{src}].\n</think>\n<grounding>'+payload+'</grounding><|im_end|>'
    return tok.encode(txt,add_special_tokens=False)
~~~

</details>

**最小复算。** 把下方 `mc_core.py` 代码复制到 Python 后，运行这段例子即可核对第 3.3 节。仅独立展开式检查使用 NumPy。为便于手算，八条路径在这个示例中共享相同的三次读数。

~~~python
y = [1, 1, 1, 1, 0, 0, 0, 0]
vs = [[0.40, 0.20, 0.80] for _ in y]
excluded = [False] * 8
result = group(y, vs, excluded)
h, center, sigma = result
assert [round(v, 3) for v in h[0]] == [0.935, 1.310, 0.187]
assert independent(y, vs, excluded, result) < 1e-10
~~~

<details><summary>展开实际运行的 MC 统一基线、独立复算及图源分格代码</summary>

`mc_core.py` 的函数 `group` 输出每条有效轨迹的逐轮系数、组中心与终答样本标准差。`independent` 用另一种计算顺序核对，`cell` 只负责日志。

~~~python
"""Monte Carlo, one frozen pre-action baseline on both branches."""
from math import fsum, sqrt, isfinite

def group(y,vs,excluded):
    assert len(vs)==len(y)==len(excluded)==8
    valid=[i for i in range(8) if not excluded[i]]
    if len(valid)<2 or len({y[i] for i in valid})<2:return None
    assert all(y[i] in (0,1) and 1<=len(vs[i])<=6 and all(isfinite(p) and 0<=p<=1 for p in vs[i]) for i in valid)
    root=vs[valid[0]][0]
    assert all(vs[i][0]==root for i in valid)
    m=fsum(y[i] for i in valid)/len(valid)
    sigma=sqrt(fsum((y[i]-m)**2 for i in valid)/(len(valid)-1))
    c=m-root
    h={i:[(y[i]-p-c)/(sigma+1e-6) for p in vs[i]] for i in valid}
    assert abs(fsum(a[0] for a in h.values()))<1e-8
    return h,c,sigma

def independent(y,vs,excluded,result):
    """Check normalized coefficients against an independent undiscounted TD sum."""
    import numpy as np
    if result is None:return 0.
    h,c,sigma=result
    assert set(h)=={i for i in range(8) if not excluded[i]}
    rows={}
    for i in h:
        delta=np.diff(np.array([*vs[i],y[i]],dtype='float64'))
        rows[i]=np.cumsum(delta[::-1])[::-1]
    center=np.mean([r[0] for r in rows.values()])
    s=np.std([y[i] for i in rows],ddof=1)
    err=max(abs(center-c),abs(sigma-s),max(np.max(np.abs((r-center)/(s+1e-6)-h[i])) for i,r in rows.items()))
    assert err<1.e-10,err
    return float(err)

def cell(phi,t,src):
    """Logging only. First crop has neither a prior transition nor a choice of source."""
    if t==0:return 'root'
    if src is None:return 'source_unavailable'
    direction='down' if phi[t]-phi[t-1]<-.05 else 'up' if phi[t]-phi[t-1]>.05 else 'flat'
    level='high' if phi[t]>=.8 else 'mid' if phi[t]>=.5 else 'low'
    if src=='original_image':idx=0
    elif src.startswith('observation_') and src[12:].isdigit():idx=int(src[12:])
    else:return 'source_unknown'
    if not 0<=idx<=t:return 'source_unknown'
    return '/'.join([direction,level,'latest' if idx==t else 'earlier'])
~~~

</details>
