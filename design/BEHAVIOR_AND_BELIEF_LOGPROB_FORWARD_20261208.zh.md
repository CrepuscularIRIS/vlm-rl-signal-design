# Conditional Continue：行为概率与 Gold 信念代理的前向计算

2026-12-08 · 测量协议与已有审计

**核心问题：行为决策概率可以可靠地测量模型倾向，但其数值与该决策是否正确是两个问题。** 在主动视觉搜索中，区分 Policy、Belief Proxy 和 Action Value。

| 量 | 含义 | 计算方式 | 已有证据 |
| --- | --- | --- | --- |
| $\pi_C(h)$ | 模型想不想继续 | 真实行为分叉位置的 logprob 前向 | 首 token 测量已核验，策略倾向严重饱和 |
| $B(h)$ | 当前历史对正确答案的支持度 | 标准答案 teacher forcing | 状态排序部分可靠 |
| $Q_C(h)-Q_S(h)$ | 继续相对停止是否有收益 | 同一历史独立继续与作答 | 直接决策价值比较，有采样方差 |

本记录仅说明前向测量与已有诊断，不新增训练奖励、信念阈值或采样门控。

## 1. 共同输入：真实观察历史

$t$ 表示已实际交付的裁图数，$h_t$ 是下一次行为产生前的历史，包含问题、原图、全部已交付局部视图、工具回执、此前采样文本及剩余预算。两类前向固定同一 checkpoint、tokenizer、图像栈与视觉网格；复放时核对原始 token IDs、图像哈希、框、预算和前缀。没有真实前缀就不能称精确同历史计算。

有裁图预算的决策点具有停续竞争。根部及预算用尽的点需单列。所有概率均为给定明确前缀后的模型条件概率。

## 2. Behavior Policy：决策 logprob 的计算

### 2.1 读取共同头部之后的第一个行为 token

Caption v5.1 每轮行为词位于推理正文之前：

```text
<think>
Step 2 | WORD
```

给定 $h_t$，预填与该轮匹配的共同头部（think、Step 编号和竖线，$k=t+1$）。下一个位置是五种行为首 token 的分歧点。

| 类别 | 行为词 | Qwen3-VL 已核验首 token ID |
| --- | --- | ---: |
| Continue | locate | 24523 |
| Continue | re_examine | 312 |
| Continue | fallback | 32772 |
| Stop | commit | 5266 |
| Stop / abstain | abstain（协议允许时） | 62844 |

用真实 tokenizer 检验共同头和“共同头 + 空格 + 候选词”的 token 序列：共同前缀逐项一致，候选首分歧 ID 互不相同。re_examine 实际为多 token 词，首 token 概率测量进入该行为族的倾向，不是完整词生成成功率，更不是合法工具的实际执行概率。

### 2.2 全词表前向与 raw logprob

令 $c_t$ 为加上共同头部的真实多模态输入，$z_v(h_t)$ 为模型最后一个位置输出的词表 logits。对完整词表 $\mathcal{V}$ 作 log-softmax：

```math
\ell_v(h_t)=z_v(h_t)-\log\left(\sum_{u\in\mathcal{V}}\exp z_u(h_t)\right).
```

候选词 $w$ 的第一处分歧 token ID 为 $v_w$，原始概率为：

```math
p_w(h_t)=\exp(\ell_{v_w}(h_t)).
```

两种实现均读取完整词表条件概率：

- **HF 全词表前向：** 对真实图像和文字输入追加共同头部，取最后位置 hidden state，经 LM head 得 logits；FP32 log-softmax 后 gather 五个 token IDs。只需一次前向、无需续写。
- **vLLM prompt logprobs：** 共同头部后分别 teacher-force 五个首 token，从各请求的目标 prompt logprob 条目读取同一位置的条件概率；五条可以合批。不要把 top-k 中没有显示的 token 当成概率为零，也不要用受限五选一采样分布冒充原始概率。

概念代码（HF 的 logits 已取最后决策位置，实际多模态构造沿用原协议）：

```python
logp = logits.float().log_softmax(dim=-1)
word_ids = [24523, 312, 32772, 5266, 62844]
word_logp = logp[word_ids]
p = word_logp.exp()
p_C = p[:3].sum()
p_S = p[3:].sum()
mass = p_C + p_S
pi_C = p_C / mass
pi_S = p_S / mass
```

如果协议不允许 abstain，需要排除相应 ID。vLLM 使用 `prompt_logprobs=1`、`max_tokens=1` 时，读 teacher-forced 实际目标 token 自己的 logprob，而非返回的第一名；额外输出的一个 token 不参与分数或策略训练。

### 2.3 原始质量、条件概率与 log-odds

分别求两类原始质量：

```math
p_C=p_{\mathrm{locate}}+p_{\mathrm{re}}+p_{\mathrm{fallback}}.
```

```math
p_S=p_{\mathrm{commit}}+p_{\mathrm{abstain}},\qquad M=p_C+p_S.
```

在已知合法首 token 集中归一化：

```math
\pi_C(h_t)=\frac{p_C}{M},\qquad
\pi_S(h_t)=\frac{p_S}{M}.
```

原始质量 $M$ 必须同时报告：如果合法质量很低，归一化会掩盖其他词或非法 token 的概率。由于历史 Standard51 的 stop 质量可能接近零，推荐额外保留停止相对继续的对数几率：

```math
\lambda(h_t)=\log p_S-\log p_C
=\log\pi_S(h_t)-\log\pi_C(h_t).
```

实现可先对每类 logprob 做稳定 log-sum-exp 再相减，不在低精度下对极小概率强行取指数。$\lambda$ 越大，停止倾向越强；二元任一类别概率至少 99% 的条件等价于 $|\lambda|\ge\log 99$。它有利于区分饱和内部差异，但仍只是行为倾向。

### 2.4 测量可靠性的实际核验

A51/B51 的 49 个真实撤回历史均精确复放原 token、图像、grid、框和预算；每个 checkpoint 前两个点同请求批重复评分的最大差为零。

| 模型 | 历史点 | 合法行为首 token 概率质量的最小值 |
| --- | ---: | ---: |
| A51 | 24 | 0.998636（99.8636%） |
| B51 | 25 | 0.998868（99.8868%） |

该次未重测独立 cache-off 等价与 HF actor/vLLM 跨实现一致性。另一个 NDC 实际 sampled-ID 审计在 1,622 个交付裁图上均唯一定位首行为 token，529 个作答轮无误定位。后者核验定位，不是测量决策价值。

## 3. Gold Belief Proxy：正确答案 logprob 的前向

在同一 $h_t$ 上拼接固定中性 commit 文本及任务原有标准答案，不让模型生成解释或答案：

```text
<think>
Step k | commit
I will answer.
</think>
<answer>GOLD</answer>
```

设 $y^{\ast}$ 为标准答案，$p(h_t)$ 为固定中性 commit 文本（答案之前的部分），$a^{\ast}=(a_1^{\ast},\ldots,a_L^{\ast})$ 为完整包装答案序列（含 answer 开闭标签）的规范 token IDs。最新 SGR/S2-free 采用整个目标序列的 logprob 总和：

```math
B(h_t)=\sum_{\ell=1}^{L}
\log p_{\theta}(a_{\ell}^{\ast}\mid h_t,p(h_t),a_{1:\ell-1}^{\ast}).
```

对应指定字符串的条件概率及相邻观察后支持增量：

```math
P_{\mathrm{gold}}(h_t)=\exp B(h_t).
```

```math
\Delta B_t=B(h_{t+1})-B(h_t).
```

在计算中保留对数值，便于排序与差分并避免下溢。$B$ 不是所有等价正确答案的概率之和，也不等于 Stop 的实际正确率；绝对值受答案文本、token 长度、提示和读出策略影响，跨题与答案类型需要分层。

### 3.1 真实前向实现

最新 `gold_scores.py` 将中性头和完整 wrapped answer 拼进真实多模态 prompt，核对引擎展开的实际 token IDs，并逐 token 读取目标 logprob：

```python
target = "<answer>" + gold + "</answer>"
tail_ids = tokenizer.encode(target, add_special_tokens=False)
# Replay the exact history and delivered image stack.
# Query prompt_logprobs for the teacher-forced target.
ell = [float(dist[token_id].logprob)
       for dist, token_id in zip(
           output.prompt_logprobs[-len(tail_ids):],
           tail_ids, strict=True)]
B = sum(ell)
```

应核对规范 tokenizer 边界、实际 prompt IDs、有限 logprob 和上下文预算；不可评分点记录缺失原因。自然 rollout 不把 gold 写入 prompt；这里只使用现有正答，不提供框、过程标注或外部 Judge。

**历史评分口径：** 12 月 4 日的 V1–V4 信念充分点审计采用 gold 内容覆盖 token 的平均 logprob，不计 closing tag；当前 SGR/S2-free 采用完整包装序列总和。两者不是同一个绝对校准尺度。旧审计曾发现答案起始 `>A` 等存在 BPE 合并，已剔除不规范的独立编码结果并完整复算。

### 3.2 Gold 的已有证据：状态排序与局部差分

V1–V4 的规范评分审计有 924 个请求（包含多个可能重复的历史口径）。F4 全错与全对状态的二分类以及成功比例相关：

| 冻结状态面板 | 节点 | Gold AUC | 与 F4 成功比例 Spearman |
| --- | ---: | ---: | ---: |
| 自然 F4/K8 | 152 | 0.962 | 0.736 |
| CBMT v2 | 80 | 0.999 | 0.870 |
| Fork 训练源 | 27 | 0.987 | 0.807 |
| 独立自然裁图前后 | 180 | 0.952 | 0.769 |

严格内含裁图中，F4 实测上升的 18 个事件只有 10 个 Gold 分数也上升（55.56%）。因此支持当前历史的**状态级排序**，尚不支持单步 Gold 差分可靠指示裁图真实收益。旧 F4 是特定直接作答干预，有限采样、预算协议与正常同历史 Stop 有区别。最新 S2-free 的 MSE 增益也属于终答预测证据，而非行为因果价值证明。

## 4. 决策概率的实际现象

### 4.1 Stop/Continue 饱和

Standard51 首裁后 82 个历史中，71 个原始 Continue 首 token 概率和至少为 0.99。按来源：

| 来源 | p_C ≥ 0.99 | 原始 Stop 概率中位数 |
| --- | ---: | ---: |
| ZwZ2 | 29/32 | 4.27e-8 |
| VP | 28/30 | 1.61e-5 |
| MME | 14/20 | 3.51e-5 |

| 模型 / 历史 | 点数 | p_C 中位数 | p_C ≥ 0.99 | p_S 中位数 |
| --- | ---: | ---: | ---: | ---: |
| SFT 首裁后 | 82 | 0.978218 | 34/82 | 0.0204145 |
| Standard51 首裁后 | 82 | 0.999899 | 71/82 | 4.8713e-6 |
| SFT 首次 re_examine 后 | 48 | 0.984055 | 22/48 | 0.0144058 |
| Standard51 首次 re_examine 后 | 48 | 0.999806 | 40/48 | 1.2067e-5 |
| Paired8 首裁后 | 82 | 0.993563 | 45/82 | 0.0050097 |

这些是 NDC 历史原始首 token 质量，不是重新计算的条件概率。Standard51 是旧标准模型，不能用其代替 mask-off A51 的实际读数。模型已经表现出极强的继续倾向，但这并未说明每个历史都需要继续。

### 4.2 观察之后改变继续方式，却未明显改变停续倾向

令 $P,Q$ 为观察前后五词的归一化分布，$U=(P+Q)/2$。以 bit 计算 JS 散度：

```math
\mathrm{JS}(P,Q)=\frac{1}{2}\sum_w P_w\log_2\frac{P_w}{U_w}
+\frac{1}{2}\sum_w Q_w\log_2\frac{Q_w}{U_w}.
```

零概率项按连续极限处理。分别计算五词 JS 与折叠为 C/S 二类之后的 JS。复用旧 WORD 概率面板（该记录为完整 WORD 序列概率），每模型取 40 个首裁后至首次 re_examine 后、恰好多交付一裁的历史对：

| 模型 | 五词 JS 中位 | Stop/Continue JS 中位 | 最高概率词切换 |
| --- | ---: | ---: | ---: |
| SFT | 0.7526 | 0.005332 | 35/40 |
| Standard | 0.9864 | 0.000001498 | 34/40 |

结果说明“怎么继续”和“要不要继续”是两个不同层面；五词变化很大时二元门也可能几乎不变。该面板按 re_examine 选择，不代表所有自然观察；完整 WORD 序列概率和首 token 概率应分别报告，不能混作同一个量。

## 5. 联合诊断：信念支持与决策倾向是否对齐

| 状态示意 | Continue 概率 | Gold 支持度 | 待验证解释 |
| --- | --- | --- | --- |
| A | 99.9% | 高 | 已有证据却继续 |
| B | 99.9% | 低 | 可能仍需探索 |
| C | 1% | 高 | 可能合理停止 |
| D | 1% | 低 | 可能过早停止 |

这只是诊断假设。可在同一历史同时测 $\lambda(h_t)$ 和 $B(h_t)$，以及观测前后变化：

```math
\Delta\lambda_t=\lambda(h_{t+1})-\lambda(h_t).
```

按同题、同 checkpoint、预算及答案类型分析 $\Delta B_t$ 与 $\Delta\lambda_t$ 的关联。目标是检验模型的答案支持变化是否带来相应的停续策略调整。上述两类历史审计并未在同一批历史同时测齐 Gold、gate 与反事实价值，不能说已经完成信念—行为因果脱节验证。

## 6. 决策价值：同历史的真实反事实

在相同历史、相同剩余预算上，S 臂预填 commit 后生成作答；C 臂从继续观察开始，沿原协议生成到底。用严格二值终答 Y 判分，定义：

```math
Q_S(h)=\mathbb{E}[Y_S\mid h],\qquad
Q_C(h)=\mathbb{E}[Y_C\mid h].
```

对两臂各自独立的 $K_S,K_C$ 条样本，估计继续相对停止的净收益：

```math
\widehat{\Delta Q}(h)=
\frac{1}{K_C}\sum_{k=1}^{K_C}Y_{C,k}
-\frac{1}{K_S}\sum_{k=1}^{K_S}Y_{S,k}.
```

一次双合法配对的 $Y_C-Y_S$ 有采样噪声。例如两臂真实成功率都为 0.5 时，独立采样仍有 25% 概率 C 独赢。应报告按家族的区间、有效覆盖、合法率以及采样分母；效率另报告裁图和生成成本。决策价值反映指定分支协议的成功概率差，而非抽象的最优动作值。

**主线总结：行为 logprob 测模型的行动倾向，Gold logprob 测当前历史的答案支持，真实结局比较检验行为价值。** 行为概率的饱和是一项关于策略的重要实测发现，而不是前向测量不可靠。

## 7. 本地实现与证据

以下为本机 `ideaspark_run/condition-continue-credit/` 的文件，本次只发布汇总文档：

| 内容 | 文件 |
| --- | --- |
| 行为概率饱和、真实 token 定位 | `ndc_decision_audit_20261205/REPORT.zh.md`、`TOKEN_REPLAY.json` |
| 49 个撤回点五词概率 | `prior_shortlist_audit_20261206/REPORT.zh.md` §6、`archived_probe.py`、`ARCHIVE_SUMMARY.json` |
| HF 前向和 token 预检 | `observation_decision_coupling_audit_20261206/exact_prob_probe.py`、`MaskOff_preflight.jsonl` |
| 五词及二元 JS | `observation_decision_coupling_audit_20261206/REPORT.zh.md`、`HEADS.json` |
| 旧 Gold 充分性审计 | `belief_sufficiency_audit_20261204/REPORT.zh.md` |
| 最新完整答案前向 | `soft_anchor_free_step16_20261208/gold_scores.py` |
| 信念—行为对齐度量草案 | `BELIEF_DECISION_ALIGNMENT_20261208.zh.md` |
