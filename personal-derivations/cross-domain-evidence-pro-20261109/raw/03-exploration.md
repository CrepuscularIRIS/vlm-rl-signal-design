# 跨领域训练证据报告：探索、完整短计划与停止

**检索截止：2026-11-09。范围仅限主题 C。**  
本报告的实证依据来自本次实际打开核查的公开一手论文；没有使用其他聊天、项目记忆或私有仓库。不同版本以卡片注明的版本为准，数值不跨版本拼接。

## 一、问题结论

**已有证据支持：训练可以改善多轮工具行为、失败后的恢复，以及搜索次数与正确率之间的取舍；其中不少方法不需要 value head。** 但这些结果主要来自直接训练生成工具行为的策略，尚不能等同于“在包含失败、预算耗尽、条件早停的完整短计划候选集上，训练一个离散 router，并学得可靠的计划价值与 STOP”。FC-SWE、WebAgent-R1 和 Tree-GRPO 是前一结论的直接参照。[arxiv.org](https://arxiv.org/abs/2610.07898?utm_source=chatgpt.com)

本次核查得到五个对你们主线最有用的判断：

1. **探索的组织方式比“增加探索量”更有证据。** 完整交互步分叉、失败条件重试、响应粒度的优势调制都有训练正例；错误的分叉粒度、过早压低搜索、过强 confidence 门槛则有失败或退化。不能把这些工作归纳成“多调用”“高熵”或“高置信度”普遍有益。[openreview.net](https://openreview.net/pdf?id=ZpQwAFhU13\&utm_source=chatgpt.com)

2. **停止必须区分四件事：控制器结束、策略输出结束、训练减少调用、估计继续价值后停止。** 前三类已有相应证据；最后一类在所核材料中范围很窄。RLEF 的 value 网络是回报 baseline；CAM-DF 学的是执行前工具集合的扩充停止；两者都不是一般多轮 Agent 的 VOC 最优停止器。[openreview.net](https://openreview.net/pdf?id=PzSG5nKe1q\&utm_source=chatgpt.com)

3. **“减少工具调用”不自动表示无损或总成本合算。** SAAS 相对同框架 outcome-only GRPO 存在准确率下降；CAM-DF 的“减少工具”指暴露的工具种类，实际调用数没有随之下降。多数论文控制的是步数、样本数或交互上限，没有同时控制实际环境交互、token 与 FLOPs。[arxiv.org](https://arxiv.org/html/2605.29796v3?utm_source=chatgpt.com)

4. **候选覆盖、验证器质量和选择偏差确实重要，但其因果作用不能一概视为已识别。** 已有直接消融支持部分判断；也有仅凭训练曲线提出的机制解释。特别是成功轨迹定义的“最少必要调用”、全同奖组过滤、评测题参与 checkpoint 选择，都限制了外推。[arxiv.org](https://arxiv.org/html/2605.29796v3?utm_source=chatgpt.com)

5. **对“单步没有即时收益、却开启后续机会”的互补计划，本次没有找到 coding/web/search 训练中的直接受控识别。** 多跳任务得分提高、出现回溯案例、终奖稀疏，都不足以单独证明这种互补性。经典元推理为其可能性提供理论和简化任务证据，但不能替代真实工具 Agent 的训练证据，后文单独说明。

对 **Group→Game→势函数构造**，目前最值得保留的是：可验证终奖下的组比较、完整交互步的前缀分叉、失败条件恢复，以及低额外计算的探索调制。它们可以成为探索构件；**本报告没有把这些先例视为你们主线已经有效，也没有据此作新颖性判断。**

---

## 二、阅读层级与证据口径

| 层级 | 本报告含义 |
|---|---|
| **全文** | 通读正文，并核查相关附录、实验及限制；不表示复现代码或实验。 |
| **方法/附录** | 实际打开全文，定点核查方法、公式、主表、关键消融及配置；不声称逐页精读所有证明和案例。 |
| **摘要** | 仅核实摘要及元数据。只支持摘要明确陈述的范围，不承担细节或消融结论。 |

以下保留 **10 张主卡**。作者人数较多时采用“第一作者等”；精确完整题名和原论文直链均给出。“未报告”指在所核正文及相关附录中未找到，不能解释为作者一定没有做过。

### 1. FC-SWE: Failure-Conditioned RL for Long-Horizon Software Engineering Agents

**Jia Liufu 等，2026。** [原论文](https://arxiv.org/abs/2610.07898)  
**判定：混合训练证据。阅读：全文。**

- **领域、模型与机制：**仓库级修复，Qwen3.5-4B。初次 patch 验证失败后，恢复原始仓库，以失败 patch 和测试反馈生成下一次完整尝试；各尝试保留自己的终奖，优势只在实际执行的尝试上计算。无 value head、无语义 judge；但无效工具/格式另有局部惩罚，不能称严格纯终奖。
- **主对照：**SWE-bench Verified，同最多两次尝试，GRPO→FC-SWE 的 Resolved@2 为 **48.5%→52.8%**。反馈并非自动有用：Base 的反馈恢复率 **11.6%**，低于独立重采样 **13.7%**；FC-SWE 才反转为 **19.0%＞17.0%**。[arxiv.org](https://arxiv.org/abs/2610.07898?utm_source=chatgpt.com)
- **完整性与预算：**包含成功即停、失败再试和两次皆败；每次上限100次交互、64K上下文。停止由控制器规定。推理尝试上限相同，实际交互/token不同；训练额外产生恢复轨迹，非等训练计算。
- **重复与选择边界：**三 seed 是解码 seed；checkpoint 选择用到了 Verified 固定100题子集。§3.4 不保证 outcome-dependent active set 继承普通无偏 baseline 性质。
- **定位及不成立外推：**§3–4、表1–3、附B/E/G。两次完整仓库尝试不等于两步工具短计划，也不证明学习了 STOP 或势函数保持性质。[arxiv.org](https://arxiv.org/abs/2610.07898?utm_source=chatgpt.com)

### 2. RLEF: Grounding Code LLMs in Execution Feedback with Reinforcement Learning

**Jonas Gehring 等，ICML 2025。** [正式论文 PDF](https://openreview.net/pdf?id=PzSG5nKe1q)  
**判定：混合训练证据。阅读：方法/附录；数值采用正式版。**

- **领域、模型与信号：**CodeContests 程序生成/调试，Llama 3.1 8B/70B。公开测试结果指导下一轮；终局以私有测试给正负奖，另含无效代码惩罚与 KL。PPO **另训 turn-level value 网络**，没有语义 judge；该 value 是回报 baseline，不是 VOC。
- **主对照：**表2固定最多三次响应。8B 的多轮解题率 **10.5%→16.1%**；与此同时，三个独立样本的单轮设置 **11.8%→9.7%**。因此训练收益集中于反馈使用，不能声称所有解码方式都改善。[openreview.net](https://openreview.net/pdf?id=PzSG5nKe1q\&utm_source=chatgpt.com)
- **完整性与停止：**公开测试全过或三轮耗尽即终止，失败、异常及超时可成为反馈。停止条件是外部规则。
- **预算、seed与轻量性：**匹配响应次数上限，不匹配实际 token/FLOPs；评估 rollout 和 bootstrap 区间不是多训练 seed。独立 value 模型及训练资源使其不符合“轻量增量”的优先偏好。
- **定位及外推：**§2、表2、附A.1/B.5–B.6。去反馈消融同时取消测试早停，不能孤立归因；完整程序作为 action，也不是显式短计划 router。[openreview.net](https://openreview.net/pdf?id=PzSG5nKe1q\&utm_source=chatgpt.com)

### 3. Tree Search for LLM Agent Reinforcement Learning

**Yuxiang Ji 等，2025 首发／ICLR 2026。** [正式论文 PDF](https://openreview.net/pdf?id=ZpQwAFhU13)  
**判定：混合训练证据。阅读：方法/附录。**

- **领域与机制：**搜索问答，重点对照为 Qwen2.5-3B。节点是完整 thought–action–observation；共享前缀后采样后缀，用终局 EM/F1 加格式约束构造树内、树间优势。无 learned value head 或额外语义 judge。
- **主对照与失败：**名义预算≈4时，多跳平均 EM：chain GRPO **31.8**，完整 agent-step 分叉 **36.8**，token/sentence 分叉 **22.2**；相同小预算下只用 intra-tree advantage 出现 **collapse**。[openreview.net](https://openreview.net/pdf?id=ZpQwAFhU13\&utm_source=chatgpt.com)
- **预算：**“同 token/tool budget”依赖期望轨迹成本近似，并非实际 token、工具调用和 FLOPs 的严格匹配。共享更多前缀也会缩窄覆盖。
- **完整性、seed：**终局成败都参与比较；未核到耗尽、条件早停等完整分层统计。未见多训练 seed。
- **定位及外推：**§3、表3–4、附B.1/B.3/B.4。全部实验工具都是搜索引擎；不能外推为浏览器状态回滚或 coding sandbox 的验证。step-DPO 梯度关系也不是 PBRS 或 STOP 定理。[openreview.net](https://openreview.net/pdf?id=ZpQwAFhU13\&utm_source=chatgpt.com)

### 4. WebAgent-R1: Training Web Agents via End-to-End Multi-Turn Reinforcement Learning

**Zhepei Wei 等，2025。** [原论文 v2](https://arxiv.org/html/2505.16421v2)  
**判定：混合训练证据。阅读：方法/附录。**

- **领域、模型与信号：**HTML 浏览器 agent，Qwen2.5-3B、Llama3.1-8B。BC 初始化后，在线采样多轮轨迹，以 WebArena 规则二元终奖训练 M-GRPO；不需要 value head 或语义 ORM。
- **主对照：**Qwen 的 BC→RL 成功率 **20.0%→33.9%**。RL-Zero 从 **6.1%** 起步后略退化；long-CoT BC 的 **24.5%→30.3%**，最终也低于普通 BC+RL。作者关于探索受限的解释是机制假说。[arxiv.org](https://arxiv.org/html/2505.16421v2?utm_source=chatgpt.com)
- **覆盖与停止：**具有 exit、回退和最大步数终止；没有独立 STOP 价值识别。表5只展示成功轨迹前两步，不能作为完整候选覆盖证据。
- **预算与seed：**未建立等实际环境交互/token/FLOPs；未见独立训练多 seed。主表部分跨方法结果来自不同初始化或文献，最稳妥的是同模型 BC→RL 对照。
- **定位及外推：**§2.3、表2、§3.4–3.5、附B。增加推理交互次数的结果应单列为推理预算实验；终奖训练有效不等于从任何初始模型都能零启动。[arxiv.org](https://arxiv.org/html/2505.16421v2?utm_source=chatgpt.com)

### 5. AEM: Adaptive Entropy Modulation for Multi-Turn Agentic Reinforcement Learning

**Haotian Zhao 等，2026。** [原论文 v4 PDF](https://arxiv.org/pdf/2605.00425)  
**判定：总体训练正例，有消融边界。阅读：方法/附录。**

- **领域、模型与机制：**ALFWorld/WebShop 的 Qwen2.5 与 SWE 的 Qwen3-32B。复用响应内 token entropy，经组归一化后重标 outcome-based advantage；**不是直接奖励高熵**。没有新增 judge、rollout 或模型 forward。
- **主对照：**表2，DeepSWE resolved **42.3±0.3→43.7±0.4**；表4，WebShop success **65.0±0.6→70.6±2.4**，打乱权重后为 **64.8±2.4**。反向调制使 score **83.6±0.2→77.2±3.3**。[arxiv.org](https://arxiv.org/pdf/2605.00425?utm_source=chatgpt.com)
- **理论：**证明针对固定 rollout occupancy 下的自然梯度熵变化；不保证回报、覆盖、STOP 或策略不变。
- **预算、seed：**主要结果有三次独立 seed。ALFWorld-1.5B 测得增量计算占单轮 **1.1%**；不能外推为 SWE 的总成本收益。相同训练配置不等于等实际交互/token/FLOPs。
- **定位及外推：**§3、表2/4、§5.4、附B/F/G。没有完整失败/耗尽/早停计划分析；跨域分别训练成功，也不等于一个统一状态表示已经跨域迁移。[arxiv.org](https://arxiv.org/pdf/2605.00425?utm_source=chatgpt.com)

### 6. Search Wisely: Mitigating Sub-optimal Agentic Searches By Reducing Uncertainty

**Peilin Wu、Mian Zhang、Xinlu Zhang、Xinya Du、Zhiyu Zoey Chen，2025。** [正式论文 PDF](https://aclanthology.org/2025.emnlp-main.998.pdf)  
**判定：有条件成功，含冷启动失败。阅读：方法/附录。**

- **领域与机制：**Qwen2.5-3B 搜索问答，以 Search-R1 checkpoint 热启动。β-GRPO 只在最终 EM 正确且搜索 token 最小概率超过门槛时给1；复用策略概率，无额外训练 judge 或 value head。
- **主对照：**同 checkpoint 继续训练，普通 GRPO 平均 EM **0.309**，β-GRPO **0.344**。
- **反例：**§4明确报告从初始策略直接用 confidence reward 会阻碍有效搜索学习；没有量化表，不补数值。门槛0.2/0.4/0.6的 EM 为 **0.341/0.344/0.336**，并非越严格越好。[aclanthology.org](https://aclanthology.org/2025.emnlp-main.998.pdf?utm_source=chatgpt.com)
- **预算与seed：**同200 steps、batch512、group5及检索环境；未证明同实际调用/token/FLOPs，未见多训练 seed。过/欠搜索诊断使用 QwQ-32B，不能说整个评价链无 judge。
- **定位及外推：**§3–5、表2、附A.5。未核到完整耗尽/早停候选分析；confidence 门控改变奖励目标，不是已校准的 VOC 或保持性质的势函数。[aclanthology.org](https://aclanthology.org/2025.emnlp-main.998.pdf?utm_source=chatgpt.com)

### 7. SAAS: Self-Aware Reinforcement Learning for Over-Search Mitigation in Agentic Search

**Yunbo Tang 等，2026。** [原论文 v3](https://arxiv.org/html/2605.29796v3)  
**判定：准确率与调用数交换。阅读：方法/附录。**

- **模型与训练：**Qwen2.5-3B/7B 等，GRPO。当前策略每题4条禁搜、4条可搜轨迹；答案 F1 终奖加搜索惩罚，惩罚仅对完全正确轨迹激活。无需 value head 或训练语义 judge。
- **主对照：**应看附录表4的 outcome-only GRPO。7B 的准确率/调用数从 **50.2%／2.94** 变为 **48.7%／0.97**；不是完全无损。去掉分阶段训练，3B 准确率 **45.8%→40.9%**。[arxiv.org](https://arxiv.org/html/2605.29796v3?utm_source=chatgpt.com)
- **覆盖：**失败轨迹参与类别判定，无法判定时不施加搜索约束；但“必要搜索数”取成功轨迹最少调用数，未证明覆盖所有必要路线或状态。
- **预算、seed：**最多5次搜索；未提供等实际训练交互/token/FLOPs账单，未见多训练 seed。评测准确率使用 GPT-4，需与无 judge 的训练信号分开。
- **定位及外推：**§3、表3–4、附B/C。这是轨迹级成本塑形，不是状态级 VOC；最短成功样本不能直接成为普遍 STOP 标准。[arxiv.org](https://arxiv.org/html/2605.29796v3?utm_source=chatgpt.com)

### 8. Scores Are Not Decisions: Cost-Aware Stopping for Tool Acquisition in LLM Agents

**Yicheng Feng、Yan Zhang、Yan Cheng、Wei Qi，2026。** [原论文](https://arxiv.org/abs/2607.27083)  
**判定：训练＋离线/有限在线证据，范围受限。阅读：方法/附录。**

- **模型与信号：**冻结 LLM 工具排序，训练小型 CAM-DF logistic stopper。标签来自“当前前缀收益－离线最佳后续前缀收益”，权重为差值大小；收益由 required-tool 集合覆盖及工具成本计算。
- **主对照：**相对充分性预测后阈值停止及固定数量规则，部分成本区间有收益。Retail 在线核查中，暴露工具数 **7→4.39**，实际调用数却是 **6.8→7.0**；不能将“37%”写成调用或算力节省。[arxiv.org](https://arxiv.org/abs/2607.27083?utm_source=chatgpt.com)
- **负面边界：**标签噪声增大后，简单 score-per-cost 阈值可超过学习方法；成功率差异不显著不构成非劣性证明。
- **预算与重复：**相同缓存排序/成本下配对，Retail做30次划分重拟合；不是多次 LLM RL。没有等实际 token/FLOPs结论。
- **定位及外推：**§3–6、附A/E/G。覆盖的是**执行前的排名前缀**，不根据工具输出更新。clairvoyant 标签的 Bayes 对齐不等于动态多轮 VOC 或 STOP 最优性。[arxiv.org](https://arxiv.org/abs/2607.27083?utm_source=chatgpt.com)

### 9. OpenWebRL: Demystifying Online Multi-turn Reinforcement Learning for Visual Web Agents

**Rui Yang 等，2026。** [原论文 v2](https://arxiv.org/html/2606.02031v2)  
**判定：混合视觉训练证据。阅读：方法/附录。**

- **领域与机制：**真实网站，Qwen3-VL-4B/8B；SFT 后 MM-GRPO，终局规则检查加 GPT-4.1 或蒸馏 judge。无 critic，**仍依赖语义 judge**。
- **主对照：**同30步推理上限，4B SFT→RL：Online-Mind2Web **47.0→67.0**，DeepShop **48.7→64.0**。换成基础8B judge 后，训练奖更高、评测更低；作者称 reward hacking，但未定位具体利用策略。[arxiv.org](https://arxiv.org/html/2606.02031v2?utm_source=chatgpt.com)
- **成本反例：**保留截图从1张增至2张，三项成绩变化 **−1.9/+0.3/−4.0** 个百分点，训练约 **240→400 GPU小时**。这是更多视觉上下文的边界，不能泛化成探索无效。
- **完整性、预算、seed：**明确处理 done、耗尽、截断、格式错；基础设施异常可 mask。未证明等实际交互/token/FLOPs，未见多训练 seed。
- **定位及外推：**§4–5、表2/4、附A.4/C.3。短调用链是 harness 功能；没有独立短计划 router 或 STOP 价值证据。[arxiv.org](https://arxiv.org/html/2606.02031v2?utm_source=chatgpt.com)

### 10. Learning Where to Look: Observation Policy Optimization for Thinking with Images

**Junfeng Wang 等，2026-11-03。** [原论文 v1：arXiv:2611.04943](https://arxiv.org/html/2611.04943v1)  
**判定：观察分叉与局部信用的训练正例。阅读：方法/附录。**

- **模型与机制：**Qwen3-VL-2B/8B。UOB 按 bbox 不确定性在共享前缀处分叉并过滤冗余 crop；ELAA 将兄弟分支的证据充分性优势定位到观察动作 token。
- **主对照：**表3，2B 的 outcome-level GRPO→OPO，V* **82.7→85.9**；rollout预算8→16后为 **86.2**，增益已较小。[arxiv.org](https://arxiv.org/html/2611.04943v1?utm_source=chatgpt.com)
- **信号来源：**附F明确使用 **Qwen3-Plus 答案 judge** 和 **Qwen3-VL-Max 证据 judge**，还含格式/工具使用信号。因此不匹配“不额外增加语义 judge”的原样实现偏好。
- **预算、覆盖与seed：**主要消融固定8条 rollout、最多5个 assistant turns；没有严格等 token/FLOPs及 judge 总成本核算，未见多训练 seed。分叉经有效性、冗余过滤后保留并补齐，未给完整终止类型分层。
- **定位及外推：**§4–5、表3、附A/F/H。它支持观察动作探索与局部信用，**没有证明普遍 STOP 价值、短计划互补性或 PBRS 保持性质**。[arxiv.org](https://arxiv.org/html/2611.04943v1?utm_source=chatgpt.com)

---

## 三、理论成立、可计算、经验收益、成本合算分别到哪一步

### 3.1 四个层次不能相互替代

| 层次 | 本次证据支持什么 | 不能顺带推出什么 |
|---|---|---|
| **理论成立** | PBRS 在相应 MDP、折扣及边界条件下，以势差保持最优策略；部分新论文另有梯度关系或分类目标对齐证明 | 不能自动赋予 entropy、confidence、最短成功调用数以“真实计划价值”含义 |
| **可计算** | 终局验证、调用计数、共享前缀、策略概率及组内统计都能形成训练信号；不少实现无需 critic | 可计算不代表无偏、充分覆盖、低方差或不改变原目标 |
| **经验收益** | 所选任务、模型和协议中，有同模型训练对照及有效消融 | 不代表统一观察/状态表达已跨域成立，也不代表成功机制被唯一识别 |
| **成本合算** | 个别工作给出调用减少、前缀复用或增量开销测量 | 相同上限、相同 group、相同步数均不等于等实际交互、等 token 或等 FLOPs；也不等于训练总成本回本 |

Ng、Harada、Russell 的 [*Policy invariance under reward transformations: Theory and application to reward shaping*（1999）](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf)，本次核了定理及相关证明段落，阅读层级为**方法/附录**。其核心形式是：

```math
F(s,a,s')=\gamma\Phi(s')-\Phi(s).
```

保持性质针对该形式与定理条件。**confidence 门控、每次调用惩罚、按熵重标优势，均不能仅凭“辅助信号”这一名称继承该保证。** 对可变长度、会早停或耗尽预算的计划，终止边界也属于需要明确的形式条件。这里支持的是你们所借用的研究方法——先规定保持性质——而不是已经构造好了跨领域势函数。[people.eecs.berkeley.edu](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf?utm_source=chatgpt.com)

### 3.2 完整轨迹与完整候选覆盖，现有证据不同

本次覆盖较清楚的是 FC-SWE、RLEF 和 OpenWebRL：它们确实处理失败、上限终止或条件结束，而不是只展示成功日志。但仍存在三种不同的筛选：

- **未执行不等于失败：**FC-SWE 在成功后不再生成后续尝试，未执行槽位不进入优势统计。
- **环境故障不等于策略失败：**OpenWebRL 可将基础设施或 judge 超时样本屏蔽，另外还使用动态采样。
- **成功样本不等于所有必要计划：**SAAS 的必要搜索数量由成功轨迹定义；Tree-GRPO/OPO 的保留分支也受采样、有效性和预算限制。

这些做法各有工程理由；证据不足之处是，它们尚未共同构成一个闭合的、覆盖成功/失败/耗尽/早停的**显式短计划候选空间**。不能用成功案例中的两个动作代替这个对象。[arxiv.org](https://arxiv.org/abs/2610.07898?utm_source=chatgpt.com)

### 3.3 互补计划：经典依据存在，跨领域训练识别仍缺

Hay、Russell、Tolpin、Shimony 的 [*Selecting Computations: Theory and Applications*（2012）](https://arxiv.org/pdf/1207.5879)，本次核查了元决策定义、myopic/blinkered 策略及实验段落，层级为**方法/附录**。论文明确指出：只假设再计算一次的 myopic 策略可能过早停止，因为改变最终决策往往需要多次计算；考虑多次计算的策略在 Bernoulli 选择任务中有更好结果。其适用范围是形式化元推理和相应采样/搜索任务。[arxiv.org](https://arxiv.org/pdf/1207.5879?utm_source=chatgpt.com)

由此可以保留“单次计算无收益而多次计算有收益”的理论动机。**本次未找到的，是在真实 coding/web/search 训练中，直接把某一步的即时作用与其开启后续机会的作用分离，并识别完整短计划互补性的证据。** CAM-DF 的集合充分性标签也不能替代这种时间顺序上的识别。

### 3.4 另一个有用的负面核查：看似合理的中间奖励也会退化

Bowen Jin 等的 [*An Empirical Study on Reinforcement Learning for Reasoning-Search Interleaved LLM Agents*（2025）](https://arxiv.org/pdf/2505.15117)，阅读层级为**方法/附录**。表2给检索到 gold-answer 子串的轨迹增加中间奖励，$`\lambda_r=0.1`$：

- 3B/PPO 平均 EM：**0.389→0.340**。
- 7B/PPO 平均 EM：**0.434→0.419**。

这支持“检索命中答案子串不必是有益训练代理”的窄结论。作者关于限制检索路径的解释仍是机制假说；各运行还可能因训练崩溃提早结束，不能视为严格同计算比较。[arxiv.org](https://arxiv.org/pdf/2505.15117?utm_source=chatgpt.com)

---

## 四、哪些结果只是推理 harness 经验

这部分不计入训练正例，也不据此否定其工程价值。

| 一手来源与阅读层级 | 实际改变 | 对主题 C 的证据边界 |
|---|---|---|
| Antonis Antoniades 等，[**SWE-Search: Enhancing Software Agents with Monte Carlo Tree Search and Iterative Refinement**](https://arxiv.org/html/2410.20285v2)，2024/2025；**方法/附录** | MCTS、Value Agent、反馈重展开及候选判别 | 原文明确研究 inference-time compute。存在价值评估与回溯，不等于训练了价值网络或短计划策略 |
| Han Luo 等，[**Agentic Abstention: Do Agents Know When to Stop Instead of Act?**](https://arxiv.org/pdf/2606.28733)，2026；此处仅按**摘要**引用 | CONVOLVE 把交互经验整理为上下文停止规则，不更新模型参数 | 及时停止可以因上下文工程改善，但不能计为权重训练的 STOP 证据 |

SWE-Search 的 Value Agent 本身还生成自然语言解释，成本和 judge 依赖均需要计入；其“value”一词不能与 RLEF 的学习 baseline、CAM-DF 的停止分类目标混用。[arxiv.org](https://arxiv.org/html/2410.20285v2?utm_source=chatgpt.com)

同样，WebAgent-R1、OpenWebRL 中**仅增加推理交互上限**的扫描，也只回答“给定策略多花推理预算会怎样”；不能拿来证明训练方法改善了探索效率。[arxiv.org](https://arxiv.org/html/2505.16421v2?utm_source=chatgpt.com)

---

## 五、实际检索词、来源与覆盖缺口

### 5.1 实际执行的主要检索词

以下保留原始英文查询，便于复查；是主要查询清单，不冒充穷尽全部检索记录。

| 方向 | 实际查询 |
|---|---|
| Coding 训练与失败恢复 | `coding agents reinforcement learning debugging tree exploration failure entropy budget test feedback arxiv`；`RLEF reinforcement learning execution feedback multi turn code repair arxiv`；`"FC-SWE" "arxiv.org"` |
| Web 训练与负面结果 | `WebAgent-R1 reinforcement learning web agent entropy reward stop`；`browser web agent reinforcement learning early stopping reward hacking entropy budget negative results`；`OpenWebRL Demystifying Online Multi-turn Reinforcement Learning Visual Web Agents arxiv reward hacking rollout length 2026` |
| 树与共享前缀 | `search agent reinforcement learning tree shared prefix entropy reward over search stopping cost`；`"Tree Search for LLM Agent Reinforcement Learning"` |
| 熵与 confidence | `"AEM" "Adaptive Entropy Modulation" arxiv`；`"Search Wisely" "reinforcement" "uncertainty"`；`"search agent" "confidence reward" reinforcement learning arxiv` |
| VOC 与停止 | `"agent" "value of computation" training search stop LLM`；`"Scores Are Not Decisions" "Cost-Aware Stopping"`；`"Calibrate-Then-Act" arxiv` |
| OPO 与理论回溯 | `"Learning Where to Look" "Observation Policy Optimization"`；`"Selecting Computations" Hay Russell Tolpin Shimony`；`"Policy invariance under reward transformations" Ng Harada Russell pdf` |

另做了 `site:semanticscholar.org`、`site:openalex.org`、`site:search.crossref.org`、`site:dblp.org` 和 `site:openreview.net` 的题名定向查询。

### 5.2 来源账本

- **主卡来源：**上述10篇的 arXiv、OpenReview 或正式会议 PDF；原文链接已逐卡给出。
- **补充一手来源：**PBRS、Selecting Computations、Search-R1 实证研究、SWE-Search、Agentic Abstention。
- **仅摘要/引言层级的候选：**实际打开了 [Search-R1 原论文](https://arxiv.org/pdf/2503.09516) 和 [ReSearch](https://arxiv.org/pdf/2503.19470)，但没有把“打开 PDF”算成全文阅读，也未引用其未核查的消融数字。[arxiv.org](https://arxiv.org/pdf/2503.09516?utm_source=chatgpt.com)
- **额外范围核查：**[Calibrate-Then-Act](https://arxiv.org/html/2602.16699v3) 核到了方法及训练设置。它包含显式环境先验与 GRPO，在简化 FileReading 等设置中研究成本取舍；不能简单归为纯推理，也没有在本报告中承担真实仓库或普遍 VOC 结论。[arxiv.org](https://arxiv.org/html/2602.16699v3?utm_source=chatgpt.com)

Semantic Scholar、OpenAlex、Crossref、DBLP 用于发现和元数据核对，未作为训练数值的依据。部分 arXiv/OpenReview 直链获取失败后，通过官方搜索记录或其他正式版本打开；第三方摘要中的数字未纳入。

本次保留10张主卡；不报告无法审计的“总召回论文数”。已打开候选中，没有因摘要明确无关而剔除的条目；未入主卡主要因为机制不直接匹配、阅读层级不足，或与已选证据重复。**ASCT 等部分候选未能取得可核的一手正文；TRACE、Branching Policy Optimization 等线索未完成深读，所以不能据它们补出训练收益结论。** 检索覆盖包含2026年近期工作，但不等于对截至该日的全部论文穷尽。

---

## 六、迁移矩阵：对 Group→Game 主线可借用到哪一步

这里的“能直接借用”指研究对象、记录规范或实现接口；不表示收益已经迁移成立。

| 跨领域机制 | 迁移级别 | 对你们主线的具体用途与边界 |
|---|---|---|
| 可验证终奖下的组相对策略更新，无 value head | **能直接借用** | WebAgent-R1、Tree-GRPO 提供实现参照；支持“无需 critic 也能训练工具行为”，尚不支持显式计划 router 的全部性质 |
| 区分实际执行尝试、未执行槽位、失败及不同终止原因 | **能直接借用** | FC-SWE/OpenWebRL 的账目区分有直接价值；原始终奖与终止原因可保留为 Group→Game 的明确输入 |
| 在完整交互步边界共享前缀、采样后缀 | **需改造，值得保留** | Tree-GRPO 最贴近探索构件；视觉/浏览器的状态恢复、根覆盖与分叉配额仍需具有明确语义。OPO提供观察事件参照 |
| 失败条件恢复：失败结果进入下一次尝试上下文 | **需改造，值得保留** | FC-SWE/RLEF支持训练反馈使用能力；完整重试与局部分叉应分清，不能默认失败日志本身有益 |
| 响应粒度 entropy 调制 | **需改造，轻量增量证据较好** | AEM不增加语义 judge 或额外 rollout；但优势重标的保持性质不能由其熵定理代替 |
| confidence 门控、成功条件下的调用惩罚 | **需改造，边界较强** | Search Wisely/SAAS提示阶段、阈值和覆盖的重要性；它们改变奖励偏好，不能原样称为保持原目标的势差 |
| 估计停止/继续收益差并训练小型 stopper | **需改造，当前范围窄** | CAM-DF支持执行前工具集合选择；尚不能直接表达观察后的动态短计划 VOC |
| MCTS、LLM Value Agent、上下文停止规则 | **作为训练构件目前无证据；属于推理 harness 经验** | SWE-Search/CONVOLVE可解释推理系统行为，不能用来声称训练改善了探索或学得 STOP |
| 通用完整短计划价值、互补性与 STOP 的统一势函数 | **目前无直接证据** | 本报告没有核到同时覆盖该对象、保持性质、经验收益和成本收益的跨领域结果 |

### 最多三项具体缺口

1. **完整候选对象缺口。** 尚未核到显式离散短计划/router 的训练证据，同时完整处理失败、预算耗尽、条件早停及未执行候选；现有最接近工作主要训练生成策略或完整重试。

2. **计划互补性与动态停止价值缺口。** 尚未在真实 coding/web/search 训练中直接识别“某步无即时收益，却开启后续机会”的贡献；经典元推理、集合充分性和观察分叉各自只覆盖其中一部分。

3. **成本与证据稳健性缺口。** 多数结果缺少实际交互、token、FLOPs及验证成本的一致核算；多训练 seed、验证器质量和 checkpoint 选择也并非同时受控。因此，经验改善已经有依据，跨域收益与总成本合算仍须分别保留为未决问题。