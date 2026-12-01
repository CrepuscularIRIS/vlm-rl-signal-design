# 跨领域训练证据报告：主题 D——观察与状态更新一致性

**检索截止：2026-11-09。** 本报告只使用本轮实际打开核查的公开一手论文及作者公开代码材料；未使用其他聊天、项目记忆或私有仓库。下文讨论的是训练证据及其适用边界，不作新颖性判断。

## 一、问题结论

**已有真实训练先例，但目前最有根据的结论是“若干更新能力可以分别训练”，还不是“无额外语义 judge 的跨领域可靠状态更新已经得到整体验证”。** 直接证据包括：利用执行反馈修改代码；把旧内部状态与新工具信息压缩为新状态；学习记忆的增、改、删操作；根据可观察谓词监督 belief；以及在来源关系已知的受控任务中，学习不对重复转述重复更新。这些结果覆盖了主题 D 的不同部分。[arxiv.org](https://arxiv.org/html/2410.02089v2?utm_source=chatgpt.com)

最重要的反面结论是：**终局奖励上升、状态更简短、输出更守格式、回答更稳定，都不能单独证明 actor 更可靠地采用了新证据。** Self-Locking 给出了训练后更少依赖交互反馈的干预证据；MEM1 的格式约束消融出现质量下降；搜索训练的受控比较也发现，额外过程信号可能增加搜索次数，却没有提高最终成绩或局部检索质量。[arxiv.org](https://arxiv.org/html/2603.12109v2?utm_source=chatgpt.com)

对你们的预算约束，可以作如下区分：

- **无需额外训练期 LLM 语义 judge 的信号，已有跨领域先例：** 执行测试结果、页面终局规则、最终答案 EM、已知结果的预测分数，以及结构化环境中可核的观察谓词。
- **来源去重与新增证据更新一致性，也已有直接训练正例，**但最贴切的 LQET 仍是提供正确来源关系和生成模型的二元受控任务。
- **可撤回支持账本已经有可执行接口先例，**但接口存在、训练过使用该接口、正确撤回支持、最终决策采用更新，是不同证据要求。Forecast-Dojo 尤其清楚：它实现了支持账本，却用不带账本的轨迹训练；账本自身只有推理对照，质量收益混合。[arxiv.org](https://arxiv.org/abs/2610.13008?utm_source=chatgpt.com)

因此，**Group→Game→势函数构造可以保留为研究主线。** 已有先例既不否定这条主线，也不替它完成保持性质、可计算性、经验收益和成本的论证。PBRS 支持的是“先规定保持性质，再约束辅助信号”的方法；它不自动保证某个 learned state、belief grouping 或一致性奖励具有同样性质。[people.eecs.berkeley.edu](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf?utm_source=chatgpt.com)

### 阅读与证据口径

| 层级 | 本报告中的含义 |
|---|---|
| **F：全文** | 连续阅读正文及完整相关附录，不能仅因链接可打开就标为全文阅读。 |
| **M：方法／附录** | 已核方法、实验设置、具体结果表及相关消融／附录；不声称逐页通读全部案例和证明。 |
| **A：摘要** | 仅核官方摘要；不据此填写未核的方法细节、数值或消融结论。 |

**以下十张主卡均保守标为 M，没有摘要级主卡。** 数值均为作者报告，未自行复现实验。“未见多训练 seed”指所核材料未明确报告，不能据此认定作者没做；多次评估 rollout、bootstrap 和独立训练 seed 分开处理。

---

## 二、十篇最相关证据卡

### C1．RLEF: Grounding Code LLMs in Execution Feedback with Reinforcement Learning

**作者／年份：** Jonas Gehring 等；2024 预印本，2025 ICML。  
**原论文：** [arXiv v2](https://arxiv.org/html/2410.02089v2)

- **领域与模型：** Python 竞赛代码生成；Llama 3.1-8B、70B。
- **训练机制与信号：** 多轮 PPO，公开测试把错误输出、异常等返回给 actor；私有测试决定结果奖励，另有 KL 与 value 网络。反馈和奖励来自执行系统，不需要 LLM 语义 judge。
- **主对照与数值：** Table 1，CodeContests test、最多三次响应的 `1@3`：8B **10.5→16.0**，70B **27.5→40.1**。训练后，将反馈替换为无关问题的执行反馈会损害修复，且仍保留真实测试的停止条件；这是反馈内容确实影响行为的较直接证据。[arxiv.org](https://arxiv.org/html/2410.02089v2?utm_source=chatgpt.com)
- **反例／边界：** 成功轨迹 SFT 未提高 test 成绩；固定响应预算下，增加到十轮没有额外收益。附录 B.4 的“去反馈”同时取消早停，不能把其差距全部归因于语义理解。
- **定位／阅读／判定：** §2–3，Tables 1–3，Figures 3–4，Appendix B.4；**M，训练成功伴边界**。随机反馈测试是对训练后模型的**推理期探针**。
- **预算与 seed：** 无额外语义 judge，但不是无额外模型；匹配的是响应次数，非 token、墙钟或总训练成本；未见多训练 seed。
- **不成立的外推：** 没有证明来源去重、对象身份绑定或支持链撤回，更没有证明同样机制可直接处理像素状态。[arxiv.org](https://arxiv.org/html/2410.02089v2?utm_source=chatgpt.com)

### C2．WebAgent-R1: Training Web Agents via End-to-End Multi-Turn Reinforcement Learning

**作者／年份：** Zhepei Wei 等，2025。  
**原论文：** [arXiv v2](https://arxiv.org/html/2505.16421v2)

- **领域与模型：** WebArena-Lite；Qwen2.5-3B、Llama3.1-8B，**仅 HTML 输入**。
- **训练机制与信号：** BC 后在线 M-GRPO；终局字符串、URL、程序提取的页面状态提供二元奖励。损失只作用于模型动作 token。新页面到达后，旧 HTML 被简短占位文本替换，动作历史保留。
- **主对照与数值：** 较干净的 Qwen3B 对照是 **BC 20.0%→RL 33.9% SR**，而不是把 prompting 的 6.1% 直接当 RL 起点。[arxiv.org](https://arxiv.org/html/2505.16421v2?utm_source=chatgpt.com)
- **反例／边界：** §3.4 中，不经 BC 的 Zero 训练略退；long-CoT BC 为 **24.5→30.3%**，增益小于标准 BC 路线。探索受限是作者解释，不能直接视为已识别原因。
- **定位／阅读／判定：** §2、Table 2、§3.4、Appendix A–C；**M，任务训练成功，状态更新机制证据间接**。
- **预算与 seed：** RL 无额外语义 judge；BC 仍依赖已有示范。未完全匹配总训练成本，未见多训练 seed。Llama 路线使用 WebRL checkpoint，不能把整段提升全归给本文 RL。
- **不成立的外推：** 终局页面检查不等于逐步语义解析、对象绑定或旧判断撤回正确；HTML 成功也不证明视觉输入上的同等能力。[arxiv.org](https://arxiv.org/html/2505.16421v2?utm_source=chatgpt.com)

### C3．On Information Self-Locking in Reinforcement Learning for Active Reasoning of LLM agents

**作者／年份：** Deyu Zou、Yongqiang Chen、Fan Feng、Mufei Li、Pan Li、Yu Gong、James Cheng，2026。  
**原论文：** [arXiv v2](https://arxiv.org/html/2603.12109v2)

- **领域与模型：** 主动问答、偏好识别及 τ²-bench Telecom 工具任务；Qwen2.5-7B／14B、Llama3.1-8B。
- **训练机制与信号：** AReW 对 actor 优势加权；critique 来自无效／重复动作、是否产生新信息、已知答案下的 belief 更新，以及 evaluator 的 expected-action 匹配。
- **关键训练反例：** MediQ 把所有反馈替换为 `Unknown`：未 RL 时 **41.25→30.50**，RL 后 **61.00→55.50**；同时维持初始判断的比例 **78.7→92.8**。终局成绩提高，却伴随反馈干预影响缩小，不能把“更少改答案”当成更好的更新一致性。[arxiv.org](https://arxiv.org/html/2603.12109v2?utm_source=chatgpt.com)
- **训练正例：** τ²-bench Telecom，匹配七十个训练 step，Qwen14B 的平均 reward **PPO 0.20、AReW 0.50**。但过强重权可导致不稳定，belief critique 也并非所有任务都优于仅动作 critique。
- **定位／阅读／判定：** §2.3、§4、§5.3、Appendix D/E；**M，混合，包含直接训练边界**。
- **预算与 seed：** 不需额外 learned semantic reward model；仍有 LLM 用户模拟和环境特权标签。匹配 step 不等于总算力匹配；未见多训练 seed。
- **不成立的外推：** expected-action 标签不是像素环境里的免费 oracle；保留 terminal reward 或做零和重权，也不能直接推出 PBRS 的策略保持性质。[arxiv.org](https://arxiv.org/html/2603.12109v2?utm_source=chatgpt.com)

### C4．Rewarding Beliefs, Not Actions: Consistency-Guided Credit Assignment for Long-Horizon Agents

**作者／年份：** Wenjie Tang、Minne Li、Sijie Huang、Liquan Xiao、Yuan Zhou，2026。方法名 **ReBel**。  
**原论文：** [arXiv v1](https://arxiv.org/html/2605.20061v1)  
**作者材料：** [公开仓库](https://github.com/Fateyetian/Rebel)

- **领域与模型：** 文本 ALFWorld、WebShop；Qwen2.5-1.5B-Instruct。
- **训练机制与信号：** 输出 belief→think→action；用可观察谓词与后续观察核验一致性，暂不可核的项目进入 pending buffer；按规范化 belief 分组，结合轨迹与步级优势训练。符号 belief 明确不是 Bayesian posterior。
- **主对照：** Table 1，三 seed 均值±标准差：ALFWorld **GRPO 72.8±3.6%，ReBel 93.2±4.1%**。Table 2 的独立增量消融中，加入一致性奖励 **93.0→96.9**；不能与主表均值混算。[arxiv.org](https://arxiv.org/html/2605.20061v1?utm_source=chatgpt.com)
- **定位／阅读／判定：** §3–4，Tables 1–3，Appendix A/C–F；**M，受结构化环境限制的训练正例**。
- **预算与 seed：** RL 一致性监督不需额外语义 judge；但作者 README 的冷启动用 LLM API 补结构标签。主表报告三训练 seed；等训练轮数不等于全部标注和计算成本相等。具体 parser／reward 源码未成功读取，不能声称已代码复核。[GitHub](https://github.com/Fateyetian/Rebel?utm_source=chatgpt.com)
- **不成立的外推：** 同 belief anchor 不等于 value-equivalent；本文直接添加一致性奖励，没有给出 PBRS 势差构造。未独立验证开放文本／像素中的身份绑定、来源依赖和过时支持撤回。[arxiv.org](https://arxiv.org/html/2605.20061v1?utm_source=chatgpt.com)

### C5．MEM1: Learning to Synergize Memory and Reasoning for Efficient Long-Horizon Agents

**作者／年份：** Zijian Zhou、Ao Qu 等，2025；本卡按所读预印本版本。  
**原论文：** [arXiv v2，2025-07-17](https://arxiv.org/html/2506.15841v2)

- **领域与模型：** 检索 QA、WebShop；Qwen2.5-7B Base，两域分别训练。
- **训练机制与信号：** 每轮把旧 `<IS>` 与新工具 `<info>` 更新成新 `<IS>`，清除更早原文；PPO 使用最终答案 EM／环境 reward，配合还原实际可见上下文的 attention mask。
- **主对照与数值：** WebShop 平均最终 **reward**：MEM1 **70.87**、AgentLM-7B **63.60**；峰值 token **0.81k／2.24k**，每轨迹时间 **2.61s／3.91s**。这些不是 success rate，也不是相同训练数据下的纯模块消融。[arxiv.org](https://arxiv.org/html/2506.15841v2?utm_source=chatgpt.com)
- **直接反例：** 加格式约束与违规终止惩罚后，两目标 QA 的 EM 分数 **0.709→0.466**，虽然输出更短。作者关于探索受限的解释仍是机制假说。
- **定位／阅读／判定：** §3–4、Table 2、Appendix A/D.2；**M，混合**。
- **预算与 seed：** 奖励无额外语义 judge；有实测推理节省，但未完整配平训练成本；未见多训练 seed。
- **不成立的外推：** 这是“状态更新策略可以训练”的证据；没有分离来源去重、支持撤回或新证据实际采用的独立贡献。[arxiv.org](https://arxiv.org/html/2506.15841v2?utm_source=chatgpt.com)

### C6．Memory-R1: Enhancing Large Language Model Agents to Manage and Utilize Memories via Reinforcement Learning

**作者／年份：** Sikuan Yan、Xiufeng Yang 等；ACL 2026。  
**原论文：** [ACL 正式 PDF](https://aclanthology.org/2026.acl-long.583.pdf)

- **领域与模型：** 多会话记忆 QA；Llama3.1-8B、Qwen2.5 系列。它不是交互式工具执行 benchmark。
- **训练机制与信号：** Memory Manager 学 `ADD/UPDATE/DELETE/NOOP`；Answer Agent 学记忆筛选与回答。分开进行 PPO／GRPO，固定另一模块，以最终答案 EM 奖励记忆操作，无需逐操作真值标签。[aclanthology.org](https://aclanthology.org/2026.acl-long.583.pdf?utm_source=chatgpt.com)
- **最贴 D 的结果：** LoCoMo 训练后迁移 LongMemEval 的 **Knowledge Update**，Qwen7B 的 BASE／PPO／GRPO F1 为 **40.5／52.3／54.4**；Llama8B 为 **36.0／46.4／38.5**。更新能力有收益，但算法排序依模型而变。
- **定位／阅读／判定：** §3、主表、Appendix B/F，特别是 Table 4；**M，训练成功伴模型依赖边界**。
- **预算与 seed：** RL reward 不需语义 judge；数据构造仍用其他 LLM，评估另含 judge 指标。本卡采用 F1 数值。两个模块的总成本未完全配平；未见多训练 seed。
- **不成立的外推：** `DELETE`／`UPDATE` 的训练成功不等于可撤回支持链已正确实现；知识更新题成绩也没有独立识别实体绑定或同源证据计数。[aclanthology.org](https://aclanthology.org/2026.acl-long.583.pdf?utm_source=chatgpt.com)

### C7．Retrieval, Reward, and Training Protocols: What Matters in Training Search Agents?

**作者／年份：** Yibo Zhao、Zichen Ding、Jiayi Wu、Zun Wang、Xiang Li，2026。  
**原论文：** [arXiv v2](https://arxiv.org/html/2605.27881v2)

- **领域与模型：** 多跳检索 agent；Qwen3-8B、Qwen2.5-7B。
- **训练机制与主对照：** 同一框架重实现 Search-R1 的终局 EM、GiGPO 的相似状态分组、IGPO 的正确答案 log-prob 增量、Tree-GRPO 的共享前缀采样；统一训练集和默认工具上限，不依赖额外强模型 judge。
- **数值：** Table 2，Qwen3/Hermes 平均 EM 依次 **49.49／47.23／49.12／44.63**；IGPO 搜索 **2.99** 次，对照 Search-R1 **1.72** 次。Table 3 在相同累计历史下比较下一查询，Search-R1 的 trained recall **37.23**，untrained **41.73**。这是局部过程评估，不是完整 agent 的反事实比较。[arxiv.org](https://arxiv.org/html/2605.27881v2?utm_source=chatgpt.com)
- **覆盖反例：** 九千训练题中，3,321 题的金标支持文档无法从 Wiki-18 取得；仍有不少答对轨迹。因此答案奖励不能直接认证检索证据被利用。
- **定位／阅读／判定：** §3–4、Tables 2–3、Appendix A/B/D；**M，混合／受控边界**。
- **预算与 seed：** 共享设置较可靠，但树采样和 likelihood 计算未按完整 FLOPs 配平；`mean@4` 不是四训练 seed。
- **不成立的外推：** 检索冗余不等于过度自信；某些过程奖励失利不否定全部信息增益或势函数构造。[arxiv.org](https://arxiv.org/html/2605.27881v2?utm_source=chatgpt.com)

### C8．Harness-1: Reinforcement Learning for Search Agents with State-Externalizing Harnesses

**作者／年份：** Pengcheng Jiang、Zhiyi Shi 等，2026。  
**原论文：** [arXiv v1](https://arxiv.org/html/2606.02373v1)

- **领域与模型：** Web、金融、专利和多跳检索；gpt-oss-20b。
- **训练机制与信号：** SFT 后 CISPO；策略检索、增删 curated documents、重读、验证。环境维护候选池、证据链接与验证记录。终局奖励来自相关文档标签、覆盖与保留情况、工具多样性及轮数代价。
- **训练对照：** 同 SFT 起点、其他超参相同，加入工具多样性奖励使 curated recall 平台约 **0.53→0.60**。支持的是整套奖励改变了保留证据的行为，不能单独识别某种一致性机制。[arxiv.org](https://arxiv.org/html/2606.02373v1?utm_source=chatgpt.com)
- **单列推理反例：** 同 checkpoint、不重训，去掉内容指纹去重、保留 chunk-ID 去重，recall **0.584→0.611**。这不能写成“训练去重有害”，也没有测重复证据导致的置信度变化。
- **定位／阅读／判定：** §2–3，Table 3、Figure 5，Appendix D/I.2/M；**M，训练与推理证据混合**。
- **预算与 seed：** `verify` 明确逐文档调用 LLM，完整系统不匹配无语义 judge 约束；横向对照非完整等预算。三次运行不等于已核实三次独立训练 seed。
- **不成立的外推：** 证据图、去重和 curation 可执行，不代表实体同一性、来源独立性及 claim 真值已解决。[arxiv.org](https://arxiv.org/html/2606.02373v1?utm_source=chatgpt.com)

### C9．Provenance-Aware Belief Updating in Human-AI Feedback Loops

**作者／年份：** Tianyi Huang、Eric Liu、Jay Chong、Emily Yin、Wanqi Zhao，2026。方法名 **LQET**。  
**原论文：** [arXiv 原文入口](https://arxiv.org/abs/2610.13008)

> 本次该入口实际返回含方法、表格与附录的正文；独立 PDF 未取得，返回页未明确版本号，因此不补写版本。

- **领域与模型：** 受控二元 belief 更新；Qwen3-4B、Phi-4-mini。**属于实际训练的 toy／受控证据。**
- **训练机制与信号：** 输入提供来源校准记录和 parent-report links；已知 Beta–Bernoulli 模型产生软标签。QLoRA 优化点预测 CE，加来源重复不变、新证据更新及顺序一致性的关系损失，无 LLM judge。
- **主对照：** Qwen 的新证据 update RMSE **0.6816→0.4005**；八层转述后的绝对 log-odds drift **1.0122→0.0875**。但 OOD 点预测 KL **0.0215→0.0237**，说明关系一致性改善不等于每项预测质量都改善。[arxiv.org](https://arxiv.org/abs/2610.13008?utm_source=chatgpt.com)
- **定位／阅读／判定：** §2–5、§7、Table 1、Appendix A–G；**M，受控训练成功伴数值泛化边界**。
- **预算与 seed：** 每 backbone 三个配对训练 seed；同 families、同五百更新，但 baseline 看七个 views，LQET 看十三个，曝光和前向成本不匹配。作者明确只识别完整 protocol 效果。
- **不成立的外推：** 没有训练发现隐藏来源依赖、处理不可靠 provenance、执行撤回动作或改善实际工具决策；绝对漂移下降也不能全部改写成“过度自信下降”。[arxiv.org](https://arxiv.org/abs/2610.13008?utm_source=chatgpt.com)

### C10．Forecast-Dojo: Replayable Environments for Benchmarking and Training LLM Forecasting Agents

**作者／年份：** Liqin Ye、Haorui Wang 等，2026。  
**原论文：** [arXiv v2，2026-10-26](https://arxiv.org/html/2609.28876v2)

- **领域与模型：** search／article-read／Python 预测 agent；Qwen3-235B-A22B teacher、Qwen3-30B-A3B student。
- **真正的训练部分：** 用已结算 outcome 的 Brier、accuracy 和工具调用数选择教师轨迹，SFT assistant token；轨迹和评估明确采用 **memory-free/no-belief** 协议。Table 3：Brier **0.924→0.749**，accuracy **34.8%→42.8%**，实际工具调用 **1.4→3.7**。[arxiv.org](https://arxiv.org/html/2609.28876v2?utm_source=chatgpt.com)
- **单独的 infer-only 账本部分：** notebook 记录支持、排除、来源、观察时间及 `active/superseded` 状态。冻结模型对照中，十二模型各有六个 Brier 改善／恶化；六项改善均不显著，两项恶化显著。账本不能计入上述 SFT 成功的机制。[arxiv.org](https://arxiv.org/html/2609.28876v2?utm_source=chatgpt.com)
- **定位／阅读／判定：** §5.2–5.5，Table 3，Appendix C.5、E Figure 11；**M，研究代理训练正例＋仅推理记忆混合结果**。
- **预算与 seed：** 同 harness 上限，但实际调用成本不匹配；数据筛选另用语义 judge，大 teacher 也有成本。未见多训练 seed。
- **不成立的外推：** 没有训练证明账本正确撤回；新闻增多与预测改善的关联也不能直接识别“正确新证据被采用”的因果机制。

---

## 三、四个可靠性层次必须分别判断

### 1．代码测试和页面状态提供了什么独立真值？

**它们经常提供较便宜的独立检查，但这种优势来自环境接口与评估隔离，不来自“文本领域天然可靠”。**

| 层次 | Coding／web 中可得到的检查 | 尚未因此解决的问题 |
|---|---|---|
| **工具输出真实、可信** | 测试确实执行、返回码确实产生；页面／数据库确实处于某状态 | 测试是否覆盖规格；返回是否被干扰；网页内容本身是否真实 |
| **语义解析正确** | expected/actual、异常类型、规则字段可降低解释难度 | actor 是否理解了失败原因、条件与时间范围 |
| **字段／对象身份绑定正确** | 函数名、文档 ID、页面元素标识可提供显式锚点 | 同名对象、跨页面身份、ID 更新及截图对象对应 |
| **actor 采用或撤回判断** | RLEF 的反馈替换、Self-Locking 的反馈遮蔽可探测部分行为依赖 | 状态写对了是否真的影响动作；旧支持是否撤回；答案是否来自参数记忆 |

RLEF 和 WebAgent-R1 分别展示执行与页面规则的用途，但没有把四层逐一验证；Self-Locking 则直接说明第四层不能由最终成绩代替。[arxiv.org](https://arxiv.org/html/2410.02089v2?utm_source=chatgpt.com)

验证器利用也有公开代码边界。[CATCH 作者仓库](https://github.com/THUAIS-Lab/CATCH)报告 Qwen3-4B 的 GRPO 中 proxy reward 上升、独立 audit 成绩下降；已开的[训练入口](https://github.com/THUAIS-Lab/CATCH/blob/main/examples/deepcoder/train_deepcoder.py)明确使用 `SingleTurnEnvironment`。其阅读层级是 **M：作者 README／代码，论文全文未核**；它支持“测试奖励可能被利用”，不能冒充多轮状态更新反例，也不能估计自然 SWE 场景的发生率。[THUAIS-Lab/CATCH · GitHub](https://github.com/THUAIS-Lab/CATCH?utm_source=chatgpt.com)

**对 VLM 的含义是条件性的：** 若视觉 agent 也能取得隔离的执行结果、模拟器状态或可查询页面字段，它同样可能拥有便宜检查；若只有像素，文本领域的 typed 字段并不会自动成为视觉真值。本轮没有系统普查 VLM，不能得出“VLM 先例稀少”的结论。

### 2．自纠错、反思与证据采用不能互相替代

另核查的 **SCoRe**——Kumar 等的 [*Training Language Models to Self-Correct via Reinforcement Learning*](https://arxiv.org/html/2409.12917v2)——发现离线纠错训练可产生分布错配或保守不改；但它研究的测试期自纠错没有新工具反馈。因此，这类结果可说明“纠错行为需要训练”，不能直接证明可靠外部证据会被采用，也不能把提示反思的退化泛化成工具反馈训练无效。阅读为 **M，方法／实验／附录**。[arxiv.org](https://arxiv.org/html/2409.12917v2?utm_source=chatgpt.com)

同理，检索次数增加不是证据采用；引用 ID 有效不是语义蕴含；账本有 `superseded` 字段不是正确撤回已经发生。对此，主卡里的干预和消融比作者对机制的命名更有判别力。

---

## 四、理论成立、可计算、经验收益、成本合算：四项分账

| 判断 | 本次证据允许说什么 | 不能随之推出什么 |
|---|---|---|
| **理论成立** | PBRS、AGM、PSR、value equivalence 等在明确形式化及假设下有性质结果 | 你们的具体 Group、Game、状态抽象和势函数已经满足假设 |
| **可计算／可执行** | 记忆 CRUD、来源链接、状态标记、谓词核验和预测分数都有实现先例 | 字段含义正确、来源关系真实、像素对象绑定正确 |
| **经验收益** | 特定训练、模型、环境和指标上存在正例，也存在消融反例 | 模块解释已形成完整因果链，或能不经改造迁移到新领域 |
| **成本合算** | MEM1 有推理时间结果；Forecast-Dojo 的 notebook 有推理成本结果 | 教师生成、标注、额外 forward、验证、训练和部署合计仍划算 |

### PBRS 与 Game 层的准确边界

Ng、Harada、Russell 的 [*Policy invariance under reward transformations: Theory and application to reward shaping*（1999）](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf)给出势差形式：

```math
F(s_t,s_{t+1})=\gamma\Phi(s_{t+1})-\Phi(s_t).
```

折扣求和后，中间势值消去；在相应有界性、折扣和终止边界条件下，得到策略保持结果。**任意“进展奖励”、belief 一致率、优势重权或保留终局 reward，都不自动具有这个性质。** 阅读为 **M：定理、证明及实验部分**。[people.eecs.berkeley.edu](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf?utm_source=chatgpt.com)

Devlin、Kudenko 的 [*Theoretical Considerations of Potential-Based Reward Shaping for Multi-Agent Systems*（2011）](https://www.ifaamas.org/Proceedings/aamas2011/papers/D1_G45.pdf)进一步提供了特别相关的边界：**Nash 均衡集合可以保持，学习结果仍变差。** 其 toy 条件重复一百次，最优行为收敛率从无 shaping 的 **72%**，在好势函数下到 **100%**，坏势函数下到 **0%**；坏条件收敛到原有的保守均衡。它是理论加小环境训练证据，不是现代工具 agent 的效果证明。[ifaamas.org](https://www.ifaamas.org/Proceedings/aamas2011/papers/D1_G45.pdf?utm_source=chatgpt.com)

动态势函数也有[同作者 2012 年原论文](https://www.ifaamas.org/Proceedings/aamas2012/papers/2C_3.pdf)，但必须按其动态形式维持消去关系。不能将“在线不断重估一个辅助分数”直接等同于已满足动态 PBRS。[ifaamas.org](https://www.ifaamas.org/Proceedings/aamas2012/papers/2C_3.pdf?utm_source=chatgpt.com)

### 其他经典对象能提供哪一部分？

以下均为实际打开的原论文，阅读层级为 **M**；其作用是结构和性质依据。

| 对象与一手来源 | 可借用内容 | 不能替代的工作 |
|---|---|---|
| **ATMS**：de Kleer，[*An assumption-based TMS*，1986](https://www.dekleer.org/Publications/An%20Assumption-Based%20TMS.pdf)；**AGM**：Alchourrón、Gärdenfors、Makinson，[*On the logic of theory change: Partial meet contraction and revision functions*，1985](https://fitelson.org/piksi/piksi_22/agm.pdf) | 记录支持假设、处理失效支持；一致性允许收缩和修正 | 决定新事实是否可信、两个文本是否指同一对象。ATMS 明确把“同 datum 映到同 node”交给外部索引。[dekleer.org](https://www.dekleer.org/Publications/An%20Assumption-Based%20TMS.pdf?utm_source=chatgpt.com) |
| **Provenance**：Green、Karvounarakis、Tannen，[*Provenance Semirings*，2007](https://www.cs.ucdavis.edu/~green/papers/pods07.pdf) | 组合并追踪输入对输出的依赖 | 来源记录不自动等于概率独立性；不同代数语义还可能保留多重性。[cs.ucdavis.edu](https://www.cs.ucdavis.edu/~green/papers/pods07.pdf?utm_source=chatgpt.com) |
| **PSR**：Littman、Sutton、Singh，[*Predictive Representations of State*，2001/2002](https://web.eecs.umich.edu/~baveja/Papers/psr.pdf) | 用未来动作条件下的观察预测表达状态 | 有限测试集合必须具有足够预测能力；存在性定理不保证任取几个继续测试就充分，也不保证易学。[web.eecs.umich.edu](https://web.eecs.umich.edu/~baveja/Papers/psr.pdf?utm_source=chatgpt.com) |
| **Value equivalence**：Grimm、Barreto、Singh、Silver，[*The Value Equivalence Principle for Model-Based Reinforcement Learning*，2020](https://arxiv.org/pdf/2011.03506) | 相对指定策略与函数集合，要求模型给出相同 Bellman 更新；有经典小环境学习实验 | 同一文本 belief、同一 observation hash 或有限探针相同，不自动满足此定义。[arxiv.org](https://arxiv.org/pdf/2011.03506?utm_source=chatgpt.com) |
| **Proper scoring**：Gneiting、Raftery，[*Strictly Proper Scoring Rules, Prediction, and Estimation*，2007](https://sites.stat.washington.edu/people/raftery/Research/PDF/Gneiting2007jasa.pdf) | 为有可观测结局的概率预测提供期望意义的正确激励 | 不产生真值，不修复错误语义标签，也不保证有限样本下优化或校准成功。[sites.stat.washington.edu](https://sites.stat.washington.edu/people/raftery/Research/PDF/Gneiting2007jasa.pdf?utm_source=chatgpt.com) |

Bayesian 更新同样需要可信的观测与依赖模型。LQET 的价值在于把这些条件显式给定后确实训练了更新关系；这不等于已经解决开放工具环境里的模型识别问题。ReBel 的符号 belief 则明确不是完整 Bayesian posterior。

---

## 五、实际检索词、来源与覆盖说明

### 实际提交的代表性检索词

| 路线 | 检索词 |
|---|---|
| Coding 反馈训练 | `"RLEF" reinforcement learning execution feedback coding`；`"SWE-RL" "feedback" "test" training` |
| 自纠错与验证器利用 | `"SCoRe" "self-correction" reinforcement learning paper`；`coding agents reinforcement learning test reward hacking feedback SWE RL` |
| Browser 训练 | `WebRL training web agents reinforcement learning self evolving curriculum paper`；`site:openreview.net browser agent training "state" "feedback" consistency` |
| Search 训练反例 | `search agent reinforcement learning correct evidence not used reward hacking retrieval 2026`；`"Retrieval, Reward, and Training Protocols" search agents` |
| 状态与错误记忆 | `agent reinforcement learning belief revision tool feedback memory update contradictory evidence training`；`LLM agent "wrong memory" "reinforcement learning"` |
| 重复证据与来源 | `LLM agent "duplicate evidence" reinforcement learning`；`"Provenance-Aware Belief Updating" github` |
| 显式状态接口 | `"Harness-1" "State-Externalizing"`；`"Supersede" "Memory-Update Gap"` |
| 截止日前近期补检 | `site:arxiv.org agent training "belief" "feedback" after:2026-07-01 before:2026-11-10` |
| 经典理论 | `"Policy invariance under reward transformations" Ng Harada Russell 1999 pdf`；`"Provenance semirings" Green Karvounarakis Tannen pdf 2007` |

### 来源清单与使用范围

- **主训练证据：** 上述十卡的 arXiv 原文和 ACL Anthology 正式 PDF，均已链接；理论使用作者 PDF、AAMAS 原论文及 AGM 原文扫描。
- **作者公开代码材料：** ReBel README 用于核冷启动与 seed 声明；CATCH README 和训练入口用于核公开训练反例及单轮范围。**没有把 README 当成已运行复现，也没有把目录可见当成实现已核。**
- **发现与元数据路线：** 同时检索了 Semantic Scholar、OpenAlex、arXiv、OpenReview、Crossref、DBLP。Semantic Scholar／OpenAlex／Crossref 在本轮没有提供新增的一手正文；部分 OpenReview PDF 遇到验证页，未计作全文阅读。搜索摘要、聚合站说明和第三方评论均未用来补实验数据。
- **相关但未纳主卡：** μCode 已核方法，包含额外 learned verifier；SCoRe 的测试期没有新外部反馈；Proof-of-Use 已核方法和附录，包含语义 judge。它们没有被判为失败，只是不作为这里的无 judge 直接正证。[arxiv.org](https://arxiv.org/html/2502.20380v2?utm_source=chatgpt.com)
- **未充分核查不作反例：** Supersede 的论文入口未取得可核正文；部分相关工作只完成发现或摘要阅读。语义筛选中排除了一个不直接研究 D 的 MARL reward-engineering 候选；没有把获取失败计入负证据，也不虚报全库检索命中数。

覆盖上，coding 深证据仍偏竞赛修复；browser 证据偏 HTML；多工具的较直接结果包括 Telecom 与检索／研究环境。**真实多文件 SWE、开放网页和像素输入上的联合来源管理、身份绑定及撤回训练，不能由这些结果自动补齐。**

---

## 六、迁移矩阵

“能直接借用”指接口、信号来源或训练处理方式有先例，**不表示整体算法收益可以直接搬用**。

| 判断 | 可迁移对象 | 已核证据 | 无额外语义 judge 条件与边界 |
|---|---|---|---|
| **能直接借用** | 执行结果／页面规则／最终答案奖励；工具输出与 actor token 分开处理 | C1、C2、C5–C7 | 多领域已有实际训练；仍需环境提供正确、隔离且覆盖足够的检查 |
| **能直接借用** | `ADD/UPDATE/DELETE/NOOP`、文档 ID、状态标记等接口 | C6、C8、C10 | 接口可用；内容解析、对象绑定和操作正确性不是接口自带真值 |
| **需改造** | 可观察谓词的一致性监督、暂缓核验与延迟信用 | C4 | 结构化环境有训练正例；开放文本／视觉的谓词核验和时间语义尚需领域适配 |
| **需改造** | 无效／重复动作、无新增信息和 expected-action critique | C3 | 部分可程序化；expected-action 及候选真值是额外环境知识 |
| **需改造** | 来源重复不变、新证据更新一致、顺序不变的关系损失 | C9 | 无 judge 的受控训练成立；正确 lineage 已给定，未验证隐藏依赖发现或真实工具决策 |
| **需改造** | 最终预测分数用于轨迹筛选 | C10 | 有 outcome-based SFT 先例；不能当成逐步 belief 辅助预测损失已经有效 |
| **目前无直接训练证据** | 小型支持账本同时保证同源不重计、正确撤回、身份绑定及 actor 采用 | C6/C8/C10 只覆盖部分；C9 为受控性质训练 | harness 可执行与整条语义链可靠之间仍有缺口 |
| **目前无直接训练证据** | 用有限继续测试或 value-equivalent 状态统一 coding／web／视觉更新 | PSR、value equivalence 提供理论及经典环境先例 | 未核到满足这些充分性／等价条件的跨领域现代工具 agent 实现 |
| **目前无组合证据** | Group→Game→势函数同时获得保持性质、跨域收益和总成本优势 | PBRS／MARL 理论与十卡局部实证 | 现有 grouping、consistency reward 和优势重权不能自动组成该保证 |

### 最多三项具体缺口

1. **状态语义与来源关系的可信落地。** 尚未核到一个无需额外语义 judge 的真实跨工具训练系统，同时可靠获得对象身份、事实时间范围、来源依赖和支持关系；typed 账本能够保存这些字段，并不意味着它能从像素或开放文本中正确产生这些字段。

2. **状态更新到最终行为的完整证据链。** 已有反馈替换、记忆更新和终局收益证据，但尚未联合证明：正确新证据被解析、绑定到正确对象、旧支持被撤回，并确实改变 actor 的后续判断。缺少专项标签或消融只是尚未识别，不能当成方法失败。

3. **保持性质、收益与成本的共同成立。** 尚无本轮可核的一手结果，同时覆盖你们具体 Group→Game→势函数构造的保持性质、多个真实工具领域的收益，以及计入教师、标注、额外模型、前向计算和工具调用后的完整成本；已有多 seed 结果也主要集中在部分结构化或受控任务。