# 逐项 Groundedness 矩阵

机械规则：S1–S5各0/1/2。具体0→KILL；无0但S1/S2/S5未全2→CHECK；全2→PASS。分数不是成功概率。
“保留角色”是本次作者侧对象组织，和验证器判决分列，不能互相覆盖。G25为原文已否定命题的负对照。

首轮：{'CHECK': 29, 'PASS': 1, 'KILL': 1}；一次材料补充后：{'CHECK': 29, 'PASS': 1, 'KILL': 1}；独立审查调用60次。

|ID|原有对象|首轮|补材料后/最终|保留角色|
|---|---|---|---|---|
|G01|Group→Game：相对效用的势博弈建模|[CHECK 7/10](soundness/G01.json)|[CHECK 7/10](rechecks/G01.json)|固定建模核心|
|G02|PBRS：沿历史势差的保持性构造|[CHECK 8/10](soundness/G02.json)|[CHECK 8/10](rechecks/G02.json)|固定建模核心|
|G03|COMA/差分回报：同决策条件的反事实参照|[CHECK 8/10](soundness/G03.json)|[CHECK 8/10](rechecks/G03.json)|信用参照/反事实定义|
|G04|U-statistics/LOO：对称组比较的估计结构|[PASS 9/10](soundness/G04.json)|[PASS 9/10](soundness/G04.json)|组比较统计支撑|
|G05|Doob/GAE/条件baseline：动作与观察对齐|[CHECK 7/10](soundness/G05.json)|[CHECK 7/10](rechecks/G05.json)|信用：条件参照与残差|
|G06|RUDDER式回报重分配|[CHECK 8/10](soundness/G06.json)|[CHECK 8/10](rechecks/G06.json)|重分配的条件支线|
|G07|精确补偿的动作相关控制变量|[CHECK 6/10](soundness/G07.json)|[CHECK 6/10](rechecks/G07.json)|信用：精确补偿CV|
|G08|Options/SMDP：工具决定的时间颗粒度|[CHECK 7/10](soundness/G08.json)|[CHECK 7/10](rechecks/G08.json)|完整工具动作/短计划时间抽象|
|G09|合法程序偏序上的Möbius/合作博弈交互|[CHECK 8/10](soundness/G09.json)|[CHECK 8/10](rechecks/G09.json)|合法程序结构；数值信用暂缓|
|G10|VOC/预算Bellman：STOP与条件短计划|[CHECK 7/10](soundness/G10.json)|[CHECK 6/10](rechecks/G10.json)|探索：条件短计划与STOP|
|G11|Chernoff/主动实验：暂定假设用于选判别观察|[CHECK 8/10](soundness/G11.json)|[CHECK 8/10](rechecks/G11.json)|判别候选生成约束|
|G12|POMDP/Bayesian filtering：可修订的信息状态|[CHECK 7/10](soundness/G12.json)|[CHECK 7/10](rechecks/G12.json)|完整历史/可修订状态定义|
|G13|概率图/来源相关：避免重复证据计数|[CHECK 7/10](soundness/G13.json)|[CHECK 7/10](rechecks/G13.json)|一致性：来源依赖与计数|
|G14|ATMS/AGM：支持、撤回与局部纠错|[CHECK 8/10](soundness/G14.json)|[CHECK 8/10](rechecks/G14.json)|一致性：支持与撤回|
|G15|SLAM/几何约束：跨视图对应一致性|[CHECK 7/10](soundness/G15.json)|[CHECK 7/10](rechecks/G15.json)|可验证几何对应约束|
|G16|SPRT/选择性预测：不确定时再观察或拒答|[CHECK 8/10](soundness/G16.json)|[CHECK 8/10](rechecks/G16.json)|校准/顺序检验条件|
|G17|PSR/Value Equivalence：有限继续测试的可比状态|[CHECK 7/10](soundness/G17.json)|[CHECK 7/10](rechecks/G17.json)|有限继续测试状态接口|
|G18|适当评分/Brier：可纠错的预测评价|[CHECK 7/10](soundness/G18.json)|[CHECK 7/10](rechecks/G18.json)|可结算预测头/合法baseline|
|G19|信息瓶颈/有限结果surrogate：只建模决策所需|[CHECK 7/10](soundness/G19.json)|[CHECK 7/10](rechecks/G19.json)|结果相关surrogate接口|
|G20|可微surrogate/BPTT替代工具RL梯度|[CHECK 7/10](soundness/G20.json)|[CHECK 6/10](rechecks/G20.json)|直接BPTT缺可微桥，暂缓入口|
|G21|Fisher/噪声度量：辅助量改变更新几何|[CHECK 7/10](soundness/G21.json)|[CHECK 7/10](rechecks/G21.json)|更新几何，暂列支线|
|G22|多任务契约/激励：辅助信号何时改变目标|[CHECK 8/10](soundness/G22.json)|[CHECK 8/10](rechecks/G22.json)|信号激励约束|
|G23|闭环辨识：区分策略选择与观测真实作用|[CHECK 8/10](soundness/G23.json)|[CHECK 8/10](rechecks/G23.json)|闭环辨识/支持要求|
|G24|Harness：访问、解码、利用的能力分解|[CHECK 7/10](soundness/G24.json)|[CHECK 7/10](rechecks/G24.json)|访问/读取/使用归因|
|G25|peer proxy再中心化可保持原梯度的强主张|[KILL 5/10](soundness/G25.json)|[KILL 5/10](soundness/G25.json)|原Pro已否定的负对照|
|G26|电路/育种/排名等图景是否独立产生信用机制|[CHECK 6/10](soundness/G26.json)|[CHECK 6/10](rechecks/G26.json)|图景留教学，具体公式已另拆|
|G27|Blackwell实验比较：可达到的决策风险|[CHECK 7/10](soundness/G27.json)|[CHECK 7/10](rechecks/G27.json)|信息价值的风险比较边界|
|G28|结构因果：时间、来源、触发、必要性四关系|[CHECK 8/10](soundness/G28.json)|[CHECK 8/10](rechecks/G28.json)|来源/触发/必要性区分|
|G29|合法短计划的直接router策略梯度|[CHECK 7/10](soundness/G29.json)|[CHECK 6/10](rechecks/G29.json)|探索：无价值头的直接计划PG|
|G30|概率交换导数与成对真实回报梯度|[CHECK 7/10](soundness/G30.json)|[CHECK 7/10](rechecks/G30.json)|概率交换/成对估计支撑|
|G31|真实结局差分监督的表示辅助头|[CHECK 7/10](soundness/G31.json)|[CHECK 8/10](rechecks/G31.json)|结局差分表示辅助，备用|

## G01 · Group→Game：相对效用的势博弈建模

**保留角色：** 固定建模核心；**机械结论：** CHECK 7/10。

**原有构造：** 同题G>1，轨迹选择作为分析博弈的坐标，Ri只依赖自身轨迹；ui=Ri−mean(R)，Ψ=(G−1)/G ΣRi，固定他人时Δui=ΔΨ。把该势结构作为构造相对学习信号的基准。

**明确排除的强保证：** 这是简化博弈的恒等式，不宣称共享参数、随机std和clip的真实GRPO已经是同一精确势博弈；后者是后续适配义务，不把独立玩家当物理事实。

**决定性未知：** S2/S5: exact-potential identity and group-estimator correspondence are established, but the same claim and added materials do not specify which missing local-credit information/path the potential supplies or quantify the affected task-relevant share. No implementation or performance result is demanded, and lack of either is not a contradiction.

**主要疑点（验证器原文）：** The mathematically correct coordinate-game identity may provide no additional task-relevant local credit beyond the already computed centered terminal reward.

**原文来源：**
- 2026-11-08_group-game-state-transitions.txt:96–148 [supporting file retained locally]：u_i=R_i-meanR；Ψ=(1-1/G)ΣR；单坐标差相等
- 2026-11-08_temporal-credit-evidence-graphs.txt:251–341 [supporting file retained locally]：COMA固定他人动作反事实baseline及顺序后缀限制
- 2026-11-08_theory-to-estimator-identifiability.txt:31–105 [supporting file retained locally]：势博弈恒等式与U-statistic采样统计路线

**独立分项证据：**
- S1=2：Per-trajectory environment and reward premise confirmed. Group mean matches numerator. Algebra verifies exact identity under explicit coordinate abstraction, without asserting real GRPO equivalence. 来源：easyr1_caption.py:195-214; caption_contracts.py:155-165; core_algos.py:199-215; Potential Games Section2
- S2=1：Stock outcome estimator broadcasts one group scalar; this establishes a temporal-credit limitation but G01 specifies no local signal or missing information path that the potential identity supplies. Existing centering is a correspondence, not a contradiction: G01 explicitly uses it as baseline. Material provides definitions, not the missing mapping. 来源：core_algos.py:199-216; arXiv:2402.03300v3 Section4.1.2–4.1.3
- S3=2：Direct classical precedent supports the claimed modeling mechanism: opponent-only payoff terms preserve unilateral differences and an exact potential captures them. This score does not extend to training efficacy. 来源：Potential Games equation2.2 and AppendixB equationB.4; arXiv:1602.06648v3 abstract
- S4=1：No empirical causal assertion is supplied and none is falsified. Real estimator std, shared parameters and clipping distinguish system learning from unilateral coordinate improvement, and G01 supplies no test separating their contributions. They remain declared adaptation obligations rather than concrete counterexamples. 来源：core_algos.py:209-215,476-507; dp_actor.py:257-288
- S5=1：The coefficient (G-1)/G is exactly computable and positive for G>1, and the existing outcome scalar reaches every masked generated token. This is not the quantitative share of task-relevant early credit changed by a specified mechanism; G01 defines no such adaptation. Code cannot identify a nonzero improvement share or a structural impossibility from the identity alone. 来源：core_algos.py:208-216; caption_contracts.py:155-165; G01 construction

[完整首轮](soundness/G01.json) · [最终判决](rechecks/G01.json)


## G02 · PBRS：沿历史势差的保持性构造

**保留角色：** 固定建模核心；**机械结论：** CHECK 8/10。

**原有构造：** 完整历史h作状态；F_t=γΦ(h_{t+1})−Φ(h_t)，匹配折扣、时间与终端边界，作为将局部辅助量接到原任务的构造约束。考察RTG/history baseline或局部估计入口。

**明确排除的强保证：** 不主张同起点终端势0时完整shaped return经组中心化会新增差异；不把状态势Φ与跨轨迹势Ψ直接等同。经典构造可保留，即使某一实现被抵消。

**决定性未知：** S5 remains unresolved after materials: within the retained local-estimator scope, which assistant-token/turn entries have noncancelled coefficients, under which discount/time convention, and what task-relevant affected share follows? Existing masks and alternative estimator definitions alone do not fix these quantities. This is missing static specification, not failure of classical PBRS.

**主要疑点（验证器原文）：** Most likely error would be treating policy invariance of a historical MDP as evidence of a useful noncancelled local update in the actual masked group estimator.

**原文来源：**
- Q01.md:203–244 [supporting file retained locally]：势差边界、LOO 系数、二值归一化特例、额外辅助梯度
- R1-A.md:1193–1325 [supporting file retained locally]：归一化随机权重偏差；完整分解组中心抵消；势差边界
- R1-A.report.md:533–623 [supporting file retained locally]：随机尺度、抵消与势差保证
- R1-B.md:300–343 [supporting file retained locally]：总评分改善中心化=(1-2q0)(R_i-meanR)
- R1-D.md:105–143 [supporting file retained locally]：零均值proxy仍有score梯度；组中心8/3反例；势差抵消
- 02-potential-shaping.md:18–85 [supporting file retained locally]：折扣望远镜、终点边界、循环与动态时长
- 02-potential-shaping.md:87–125 [supporting file retained locally]：VLM偏好→Bradley-Terry评分→有界终点零势→SAC重算奖励
- 02-potential-shaping.md:127–213 [supporting file retained locally]：完整组优势逐样本相同；RTG历史baseline；两同题算例
- 02-potential-shaping.md:215–264 [supporting file retained locally]：时间一致动态势、截断bootstrap、逐步clip破坏抵消；策略集可靠性边界
- 02-potential-shaping.md:266–302 [supporting file retained locally]：w_it=R_i-LOO-[Φ(h_it)-Φ(h0)]
- 2026-11-08_decision-relevant-surrogates-value-equivalence.txt:213–294 [supporting file retained locally]：历史势差；等价/重复/决定性新证据三诊断
- 2026-11-08_evidence-to-decision-capability-audit.txt:188–261 [supporting file retained locally]：完整历史/可访问证据/决策表示；PBRS优势相同
- 2026-11-08_group-game-state-transitions.txt:150–224 [supporting file retained locally]：PBRS保留最优集合不能增加一致性独立偏好
- 2026-11-08_reliable-belief-updates-evidence-dependence.txt:257–387 [supporting file retained locally]：M=(E,B,C)、势差边界、四种诊断
- 2026-11-08_temporal-credit-evidence-graphs.txt:76–126 [supporting file retained locally]：option三元组、SMDP δ with γ^Δ、宏势差
- 2026-11-08_theory-to-estimator-identifiability.txt:107–177 [supporting file retained locally]：E[Δ|h,a]=Q-V；终端可测望远镜；group/time/PBRS三参照

**独立分项证据：**
- S1=2：History ledger and assistant-only masks support premises; conditional PBRS preservation and cancellation match primary theorem and exact group computation. 来源：[project]/obs/src/_archive_probe_20261108/grpo_credit/easyr1_caption.py:253-299; [project]/obs/src/_archive_probe_20261108/grpo_credit/caption_contracts.py:118-126; [project]/external/repos/EasyR1/verl/trainer/core_algos.py:199-216; Ng 1999 Theorem 1
- S2=2：Stock outcome path collapses all reward positions to a scalar then broadcasts one standardized value; it contains no selected PBRS history/RTG local estimator. This is the credit path the scoped construction considers. Optional credit modes are not PBRS and not default. 来源：[project]/external/repos/EasyR1/verl/trainer/core_algos.py:199-216; credit_patches.py:64-86
- S3=2：Direct classical precedent establishes this exact preservation construction; effectiveness in this VLM setting is not scored as established. 来源：Ng 1999 Theorem 1 and Corollary 2; arXiv:2208.09570v2 Proposition 2
- S4=1：Claim explicitly handles complete-return cancellation, but no specified local estimator/protocol distinguishes useful local credit from baseline variance or optimizer/discount/mask effects. Missing discrimination, not a concrete contradiction. 来源：[project]/external/repos/EasyR1/verl/trainer/core_algos.py:311-341; [project]/external/repos/EasyR1/verl/workers/actor/dp_actor.py:259-287; arXiv:2502.01307 abstract
- S5=1：Mask eligibility is computable as sum(m), but no local coefficient c_it, turn-to-token time convention, potential, or estimator selection is supplied. Affected share sum(m_it*1[c_it!=0])/sum(m_it), and weighted contribution after loss reduction, therefore cannot be bounded away from zero. Hard tool budgets do not establish task-relevant coverage. Materials supply generic entrances, not the missing selected entrance. 来源：[project]/obs/src/_archive_probe_20261108/grpo_credit/caption_contracts.py:118-126; [project]/external/repos/EasyR1/verl/trainer/core_algos.py:199-216,332-340; [project]/external/repos/EasyR1/verl/workers/actor/dp_actor.py:259-287

[完整首轮](soundness/G02.json) · [最终判决](rechecks/G02.json)


## G03 · COMA/差分回报：同决策条件的反事实参照

**保留角色：** 信用参照/反事实定义；**机械结论：** CHECK 8/10。

**原有构造：** 固定动作前完整历史，比较候选动作或终止与自然继续的期望终奖；可用动作前条件baseline或有明确定义的反事实差分减少无关变化。

**明确排除的强保证：** 顺序工具动作不能随意固定受其影响的后续文本；不把不同历史的兄弟回报差称为该crop因果贡献；未知反事实值需要支持或额外采样。

**决定性未知：** S5: no source-level eligible set and effective weighted fraction for supported same-history action/stop-versus-continue comparisons. Hard crop/round limits and the global masked advantage path do not establish a positive supported share or show that this share limits GOAL. A concrete eligibility/weighting definition and auditable quantitative support bound would decide this; unimplemented status alone is not the issue.

**主要疑点（验证器原文）：** The proposed same-history comparison may cover too little supported task-relevant decision mass to illuminate this task's credit bottleneck.

**原文来源：**
- Q01.md:91–100 [supporting file retained locally]：(R_i-b_-i(h)) score；匹配完整动作前历史
- Q02.md:158–195 [supporting file retained locally]：μ_a-μ_b 与概率质量转移 ΔJ_h=η(μ_a-μ_b)
- Q02.md:225–249 [supporting file retained locally]：1/2(R_i-R_j)(s_i-s_j) 的无偏配对梯度
- R1-A.md:223–285 [supporting file retained locally]：结构方程 V_j=f_j(Pa_j,U_j), do 替换；来源/触发/必要性/先后四关系
- R1-A.md:615–687 [supporting file retained locally]：b_it=f(H_it,D_-i)；score加权最优baseline与二阶矩误差
- R1-A.report.md:65–124 [supporting file retained locally]：Blackwell随机核与SCM干预四关系
- R1-A.report.md:264–310 [supporting file retained locally]：条件peer baseline和score加权最优参照
- R2-A.md:209–291 [supporting file retained locally]：动作价值/输入必要性/观察揭示/修复四对象；XOR四种不同分配
- 01-control-variates.md:344–397 [supporting file retained locally]：动作噪声+后续随机性方差；R=LD vs LDV识别反例
- 2026-11-08_temporal-credit-evidence-graphs.txt:251–341 [supporting file retained locally]：COMA固定他人动作反事实baseline及顺序后缀限制
- 2026-11-08_theory-to-estimator-identifiability.txt:215–291 [supporting file retained locally]：相似历史奖励差vs同状态受控动作价值；可识别性条件

**独立分项证据：**
- S1=2：Root group expansion creates fresh mutable histories/environment states from shared read-only initial images; later sampling consumes the accumulated ids and image ledger. Crop changes receipt/image and later context. Legal answer reward is terminal. This confirms exactly the bounded sequential premise; no implementation fidelity or performance promise was inferred. 来源：easyr1_caption.py:173-178,188-214,228-245,276-300; caption_env.py:111-130; caption_contracts.py:147-165
- S2=2：In the mapped stock outcome-GRPO path, scores are sums of terminal reward, normalized across root group, then broadcast across response-mask tokens. There is no action-before-history Q/counterfactual continuation comparison in this estimator or rollout's single sampled completion branch. Thus the missing local reference is real at the credit path. This does not assert it is the dominant empirical bottleneck. 来源：core_algos.py:199-216; easyr1_caption.py:249-255; credit_patches.py:64-73
- S3=2：COMA explicitly computes a conditional action-value minus counterfactual marginal baseline for shared terminal credit; Greensmith establishes baseline control-variate foundations. These directly ground a classical conditional reference object. COMA's simultaneous MARL results do not demonstrate sequential VLM efficacy; Tucker warns against automatic action-dependent baseline gains, which G03 does not claim. 来源：arXiv:1705.08926 Sections 3–4; Greensmith et al. 2004 abstract; arXiv:1802.10031 abstract
- S4=1：The claim correctly excludes fixing downstream text and conflating root-sibling differences with local effects. However no frozen test or estimator is specified to separate credit variance from unsupported counterfactual estimation, context censoring, invalid termination or baseline estimation effects. This gap-stage unknown is not a contradiction. 来源：easyr1_caption.py:224-227,262-284,292-295; arXiv:1802.10031 abstract
- S5=1：MAX_CROPS=8 and at most nine generation rounds give a hard opportunity bound, not supported useful counterfactual coverage. Baseline advantages touch all masked generated tokens in principle; actual share would depend on eligible decision tokens/rows and effective loss weighting. Static source contains neither that eligible set nor its weighted count, supported alternatives/continuation coverage, or evidence that it is the limiting portion of GOAL. The only defensible fraction bound is 0 to 1, with no positive lower bound. No negligible upper bound or unreachable goal contradiction is established. 来源：caption_env.py:22,111-113; easyr1_caption.py:216,224-235; core_algos.py:215,383-405; dp_actor.py:237-288

[完整首轮](soundness/G03.json) · [最终判决](rechecks/G03.json)


## G04 · U-statistics/LOO：对称组比较的估计结构

**保留角色：** 组比较统计支撑；**机械结论：** PASS 9/10。

**原有构造：** 同题独立采样，用对称pair kernel或LOO参照表达线性group-centered梯度；核对自含组均值与LOO的(G−1)/G系数、重叠pair方差与组size。

**明确排除的强保证：** 不把G(G−1)/2个pair当独立样本；不宣称随机std/clip天然保持同一无偏性；本项可以是主线统计构件，不要求单独新算法。

**决定性未知：** 无；详见原始判决的具体理由。

**主要疑点（验证器原文）：** Most likely failure would be applying the linear conditional-iid identity to filtered, normalized, clipped or length-weighted updates as though their unbiasedness were unchanged.

**原文来源：**
- Q01.md:20–83 [supporting file retained locally]：悬浮节点 b=mean(R), I_i=R_i-b；平移/尺度/离群/同分算例
- Q01.md:122–181 [supporting file retained locally]：指数选择导数=经验 Cov(R,f)；共享历史动作 score 抵消与子集 (m/G)(meanR_B-meanR)
- Q01.md:203–244 [supporting file retained locally]：势差边界、LOO 系数、二值归一化特例、额外辅助梯度
- Q02.md:20–118 [supporting file retained locally]：C_i-C_j=R_i-R_j；Var(R|h)=动作差异+结果噪声
- Q02.md:225–249 [supporting file retained locally]：1/2(R_i-R_j)(s_i-s_j) 的无偏配对梯度
- Q02.md:255–281 [supporting file retained locally]：成对差仅G-1自由度；环和0不认证可靠；停止梯度不消除统计路径
- R1-A.md:63–113 [supporting file retained locally]：对称核 U_G 的组合平均
- R1-A.md:379–611 [supporting file retained locally]：对称pair核=LOO；(G-1)/G；Hoeffding方差、真实相关c项；G=3手算
- R1-A.md:1193–1325 [supporting file retained locally]：归一化随机权重偏差；完整分解组中心抵消；势差边界
- R1-A.report.md:27–63 [supporting file retained locally]：U-statistics与条件投影
- R1-A.report.md:168–262 [supporting file retained locally]：LOO等价、方差、c项、G=3
- R1-A.report.md:533–623 [supporting file retained locally]：随机尺度、抵消与势差保证
- R2-A.md:9–205 [supporting file retained locally]：LOO等价、合法信息集、泄漏η偏差、整组控制项协方差、再次中心1/8反例
- 01-control-variates.md:232–342 [supporting file retained locally]：LOO系数、q与b组合、整轨迹排除、std/clip/长度非线性
- 04-mobius-credit.md:273–362 [supporting file retained locally]：相同完整日志三价值模型；组优势不补信息；平分未来奖RTG偏一半
- 06-doob-step-credit.md:245–308 [supporting file retained locally]：LOO不是鞅创新；G=4二值std c4(p)；长度/clip
- 2026-11-08_theory-to-estimator-identifiability.txt:31–105 [supporting file retained locally]：势博弈恒等式与U-statistic采样统计路线

**独立分项证据：**
- S1=2：Same-question root expansion, separate state and distinct seeds match the conditional sampling model; source GRPO explicitly uses the group mean and std, while claim confines its identity to linear centering. 来源：easyr1_caption.py:188-214,230-234; core_algos.py:199-216
- S2=2：For the actual modeling claim, the group-to-pair/LOO correspondence lies exactly on the existing scalar outcome-credit path. It supplies statistical interpretation, not a missing baseline implementation; existing RLOO confirms this correspondence rather than refuting it. 来源：core_algos.py:199-216,290-308; arXiv:2603.01162v1 Lemma 1
- S3=2：Direct sequence-level RLOO and direct U-statistic treatments support the classical mechanism. Prior art is positive grounding. 来源：arXiv:2402.14740v1 §2.3; arXiv:2603.01162v1 §4.1
- S4=1：Excluded normalization/clipping guarantees correctly avoid a false claim, but no frozen discriminating protocol establishes whether group-size effects, filtering, token weighting or normalization dominate the task's credit limitation. 来源：ray_trainer.py:517-540; core_algos.py:402-405,478-507
- S5=2：Quantitatively the representation covers all G root advantage scalars in the outcome branch and every response-mask token receiving them; coefficient (G-1)/G and pair count G(G-1)/2 are exact. It addresses the existing group-relative credit component, without asserting improvement of all GOAL bottlenecks or remote activation. 来源：core_algos.py:199-216,302-308; dp_actor.py:259-288

[完整首轮](soundness/G04.json) · [最终判决](soundness/G04.json)


## G05 · Doob/GAE/条件baseline：动作与观察对齐

**保留角色：** 信用：条件参照与残差；**机械结论：** CHECK 7/10。

**原有构造：** 冻结策略，真实条件价值V(h)=E[R|h]；以动作前后合适过滤定义Q−V和创新；近似时保留实际MC终奖和残差，作为合法history baseline。

**明确排除的强保证：** 不把任意预测差分冒充真实鞅差，不把观察后的W−Q错配到动作score；没有免费Q或语义步骤真值。

**决定性未知：** S2: source defines outcome-to-action path but does not establish conditional-history variance/credit as task limiting. S5: supplement supplies no bounded conditional-value computation, usable-support fraction or cost share. A source-grounded estimator/support specification or directly comparable literature conclusion would settle structural coverage; task effects remain untested. No experiment requested or run.

**主要疑点（验证器原文）：** Most likely the mathematically valid history baseline has insufficient usable conditioning support or variance benefit for this task; no concrete contradiction currently establishes that.

**原文来源：**
- Q01.md:91–100 [supporting file retained locally]：(R_i-b_-i(h)) score；匹配完整动作前历史
- R1-A.md:117–171 [supporting file retained locally]：递增过滤 M_k=E[R|F_k], D_k=M_k-M_{k-1}
- R1-A.md:615–687 [supporting file retained locally]：b_it=f(H_it,D_-i)；score加权最优baseline与二阶矩误差
- R1-A.md:691–932 [supporting file retained locally]：F^-⊂F^a⊂F^+；D^a=Q-V，D^o=V^+-Q；确定crop D^o=0
- R1-A.md:934–1005 [supporting file retained locally]：守恒但偏差0.05算例；XOR揭示顺序改变增量归属
- R1-A.md:1009–1127 [supporting file retained locally]：局部误差ΣE[s e^+]；λ插值/Rao-Blackwell单步方差；尾残差 R-Mhat
- R1-A.md:1131–1189 [supporting file retained locally]：块score求和样本恒等式；停止边界投影仅保期望
- R1-A.report.md:27–63 [supporting file retained locally]：U-statistics与条件投影
- R1-A.report.md:264–310 [supporting file retained locally]：条件peer baseline和score加权最优参照
- R1-A.report.md:312–448 [supporting file retained locally]：动作观察投影、确定crop与XOR/偏差算例
- R1-A.report.md:450–531 [supporting file retained locally]：误差插值、终端残差、预测损失与块合成
- R1-B.md:167–201 [supporting file retained locally]：评分改善=条件预测增量平方+旧误差平方-新误差平方
- R1-B.md:205–296 [supporting file retained locally]：有限继续向量；ε+2η；信息/当前policy/预算三种可比性
- R2-A.md:9–205 [supporting file retained locally]：LOO等价、合法信息集、泄漏η偏差、整组控制项协方差、再次中心1/8反例
- R2-A.md:209–291 [supporting file retained locally]：动作价值/输入必要性/观察揭示/修复四对象；XOR四种不同分配
- R2-A.md:295–428 [supporting file retained locally]：串到语义命令边缘化、完整score、停止时刻、长度目标；即时互补增量漏梯度
- R2-A.md:432–462 [supporting file retained locally]：整组控制系数α*=E[g0ᵀC]/E||C||²及估计代价
- R2-B.md:219–371 [supporting file retained locally]：Brier误差拆分、工具/计算/头更新三界面、policy漂移公式、奖励失败反例
- R2-C.md:7–254 [supporting file retained locally]：中断初稿：合法三节点偏序与随机门控梯度、守恒RTG反例
- R2-C.md:386–552 [supporting file retained locally]：同policy门控梯度、五权重、未来分账RTG偏差、真实M增量
- R2-D.md:35–152 [supporting file retained locally]：答案/报告双参数零均值反例；score正交三充分入口
- 02-potential-shaping.md:127–213 [supporting file retained locally]：完整组优势逐样本相同；RTG历史baseline；两同题算例
- 02-potential-shaping.md:266–302 [supporting file retained locally]：w_it=R_i-LOO-[Φ(h_it)-Φ(h0)]
- 03-metareasoning.md:299–323 [supporting file retained locally]：qSTOP动作前合法baseline
- 06-doob-step-credit.md:7–97 [supporting file retained locally]：真实条件期望过滤、八分支三阶段鞅算例
- 06-doob-step-credit.md:99–243 [supporting file retained locally]：动作/返回/交付/推理/评测时序；score与创新配对；观察项零
- 06-doob-step-credit.md:245–308 [supporting file retained locally]：LOO不是鞅创新；G=4二值std c4(p)；长度/clip
- 06-doob-step-credit.md:310–367 [supporting file retained locally]：近似M反向梯度；终端残差恢复R-Mhat前项
- 06-doob-step-credit.md:369–409 [supporting file retained locally]：αLOO+(1-α)旧头合法baseline及成本
- 2026-11-08_temporal-credit-evidence-graphs.txt:18–74 [supporting file retained locally]：δ=r+γV′-V；GAE尾和Σ(γλ)^lδ
- 2026-11-08_theory-to-estimator-identifiability.txt:107–177 [supporting file retained locally]：E[Δ|h,a]=Q-V；终端可测望远镜；group/time/PBRS三参照

**独立分项证据：**
- S1=2：Full histories, ordered sampled actions/observations and terminal score are explicit. Prospective frozen-policy object is consistent; no free-Q or arbitrary-difference premise added. 来源：history/mask/terminal code spans; Hajek Example10.6; SCG Eq30
- S2=1：GRPO broadcasts one standardized outcome to all sampled tokens and has no conditional history baseline. But this is not absence of terminal gradient: all sampled actions already receive outcome signal. Supplement establishes mathematical legality, not whether conditional variance/history credit limits GOAL relative to exploration, representation or illegal termination. 来源：core_algos.py:199-216; easyr1_caption.py:262-295; SCG Eq30
- S3=2：Direct policy-gradient/POMDP baseline identities and GAE value-based credit precedent support this bounded classical mechanism. Doob and innovations identities support exact construction. No novelty penalty; continuous-control results not imported as visual-agent performance. 来源：arXiv:1506.05254 Theorem2 and Eq30; arXiv:1506.02438 Section2; Hajek p331
- S4=1：Explicit MC residual and action/observation boundaries exclude two concrete bias explanations. No bounded test/estimator separates conditional-credit difficulty from exploration/representation, clipping, group scaling or terminal legality effects. This absence is uncertainty, not contradiction. 来源：core_algos.py:207-216,410-470; dp_actor.py:259-288; easyr1_caption.py:262-295; PMLR80:tucker18a abstract
- S5=1：Let M=sum response_mask. The existing scalar advantage reaches M/M=100% of sampled-token positions when M>0, and 0 observation-token positions. This is addressability only. No specified conditional estimator, usable prefix/branch fraction, estimation cost or task-relevant variance share permits a quantitative GOAL-limiting coverage claim. Eight crop cap is not such coverage. 来源：caption_contracts.py:118-126; core_algos.py:215-216; caption_env.py:108-135; dp_actor.py:287-288

[完整首轮](soundness/G05.json) · [最终判决](rechecks/G05.json)


## G06 · RUDDER式回报重分配

**保留角色：** 重分配的条件支线；**机械结论：** CHECK 8/10。

**原有构造：** 在有明确定义的序列预测器与纠正项时，用回报预测变化识别可能的早期事件，将原延迟终奖重分配；完整记录return等价条件和策略梯度所用RTG。

**明确排除的强保证：** 重分配总和守恒不是局部梯度无偏的充分条件；不自动把来源引用视为因果真值；需核对近似预测器与actor耦合。

**决定性未知：** S5 remains unresolved after the supplied source material: which exact predictor input, correction/boundary placement and actor RTG/advantage map belong to this unchanged candidate, and what measurable eligible token/event fraction survives that map? Existing code proves zero sensitivity only for stock GRPO with conserved row sums; it does not establish impossibility for every explicitly defined RUDDER actor mapping.

**主要疑点（验证器原文）：** Prediction increments may fail to identify useful early events, or the actor mapping may erase or bias their contribution; neither has been established for the task.

**原文来源：**
- R1-A.md:934–1005 [supporting file retained locally]：守恒但偏差0.05算例；XOR揭示顺序改变增量归属
- R1-A.report.md:312–448 [supporting file retained locally]：动作观察投影、确定crop与XOR/偏差算例
- R2-A.md:295–428 [supporting file retained locally]：串到语义命令边缘化、完整score、停止时刻、长度目标；即时互补增量漏梯度
- R2-C.md:386–552 [supporting file retained locally]：同policy门控梯度、五权重、未来分账RTG偏差、真实M增量
- 04-mobius-credit.md:273–362 [supporting file retained locally]：相同完整日志三价值模型；组优势不补信息；平分未来奖RTG偏一半
- 06-doob-step-credit.md:310–367 [supporting file retained locally]：近似M反向梯度；终端残差恢复R-Mhat前项
- 2026-11-08_temporal-credit-evidence-graphs.txt:128–208 [supporting file retained locally]：回报预测差+边界校正；时间/来源/因果边三分；TVT记忆关联
- 2026-11-08_theory-to-estimator-identifiability.txt:107–177 [supporting file retained locally]：E[Δ|h,a]=Q-V；终端可测望远镜；group/time/PBRS三参照

**独立分项证据：**
- S1=2：Sparse final task score, earlier assistant actions and preserved history are directly present. No claim of candidate implementation is assessed. 来源：[project]/obs/src/_archive_probe_20261108/grpo_credit/caption_contracts.py:147-167; [project]/obs/src/_archive_probe_20261108/grpo_credit/easyr1_caption.py:255-299
- S2=2：The stock outcome estimator contains no temporal reward-prediction decomposition: all live tokens receive the same within-row group score. This confirms the structural credit-information gap, without establishing its empirical severity. Optional tilt is distinct and default-disabled. 来源：[project]/external/repos/EasyR1/verl/trainer/core_algos.py:199-216; [project]/obs/src/_archive_probe_20261108/grpo_credit/credit_patches.py:64-86
- S3=2：The original RUDDER paper gives direct finite-horizon delayed-reward precedents for consecutive prediction differences, residual correction, and policy-gradient use. This supports conditional plausibility only. 来源：https://arxiv.org/html/1806.07857v3 sections 3 and A2.7.2
- S4=1：Full history and source observations permit explaining-away, prediction errors and reward-correlated observations. The candidate acknowledges causal and actor-coupling boundaries but provides no discriminator; no proven stronger alternative warrants 0. 来源：[project]/obs/src/_archive_probe_20261108/grpo_credit/easyr1_caption.py:260-299; https://arxiv.org/html/1806.07857v3 sections 3 and A5
- S5=1：For any rowwise conserved redistribution, stock GRPO gives exactly identical advantages: sum(r_prime)=sum(r) implies identical group mean/std and every token advantage. This conditional zero sensitivity does not refute the broader modeling claim, which explicitly leaves actor RTG open. Supplied material gives neither a candidate-specific surviving map nor its eligible fraction. MAX_CROPS bounds events, not task-relevant gradient coverage. 来源：[project]/external/repos/EasyR1/verl/trainer/core_algos.py:199-216; [project]/external/repos/EasyR1/verl/workers/actor/dp_actor.py:250-287; [project]/obs/src/_archive_probe_20261108/grpo_credit/caption_contracts.py:118-126

[完整首轮](soundness/G06.json) · [最终判决](rechecks/G06.json)


## G07 · 精确补偿的动作相关控制变量

**保留角色：** 信用：精确补偿CV；**机械结论：** CHECK 6/10。

**原有构造：** g=s(A)(R−b−q(A))+Σ_a π(a)s(a)q(a)。q冻结并合法构造，补偿覆盖有限动作支持；先在原有小动作菜单或类别上考虑。

**明确排除的强保证：** 只主张线性on-policy、精确补偿条件下均值保持；不保证任意q降方差，不直接声称全std/clip/Adam更新无偏。

**决定性未知：** S1: finite sampled action/category and corresponding exact pi and score remain undefined. S2/S5: source material does not identify affected decision mass or establish that its conditional action variance limits the task goal; exact classical identity does not supply those facts.

**主要疑点（验证器原文）：** The task-relevant variance may lie mostly in continuation or history rather than the chosen finite action component.

**原文来源：**
- R2-A.md:464–514 [supporting file retained locally]：动作相关q精确补偿、误差方差、二元退化/三元非共线、完整支持
- R2-D.md:35–152 [supporting file retained locally]：答案/报告双参数零均值反例；score正交三充分入口
- 01-control-variates.md:9–64 [supporting file retained locally]：X-q+E q的均值及Cov方差条件
- 01-control-variates.md:66–230 [supporting file retained locally]：s(R-q)+E[sq]；三动作算例；二元退化；参数梯度最优系数
- 01-control-variates.md:232–342 [supporting file retained locally]：LOO系数、q与b组合、整轨迹排除、std/clip/长度非线性
- 01-control-variates.md:344–397 [supporting file retained locally]：动作噪声+后续随机性方差；R=LD vs LDV识别反例
- 01-control-variates.md:399–492 [supporting file retained locally]：词表穷尽类别q=u_class；∇ΣP_k u_k精确补偿surrogate
- 01-control-variates.md:494–558 [supporting file retained locally]：完整支持、匹配采样分布、top-k一致截断qK；Q-Prop线性可积分代理

**独立分项证据：**
- S1=1：Conditional classical identity holds, but exact proposed existing menu/category distribution and score correspondence are not defined by provided code. This is unknown, not contradiction or implementation-fidelity failure. 来源：[project]/obs/src/_archive_probe_20261108/grpo_credit/easyr1_caption.py:228-282; Tucker 2018 Eq.2
- S2=1：Outcome GRPO assigns one normalized scalar across sampled tokens, but that does not establish that this task bottleneck is precisely removable action-conditional noise. No specific affected component is identified. 来源：[project]/external/repos/EasyR1/verl/trainer/core_algos.py:199-216; Tucker 2018 Eq.3
- S3=2：Direct precedent for the actually asserted mean identity: Tucker section 3 states Eq.2 is unbiased for any baseline with analytic action expectation. Their lack of gains does not contradict a claim explicitly excluding guaranteed variance reduction. No novelty penalty. 来源：https://proceedings.mlr.press/v80/tucker18a/tucker18a.pdf, sections 2.2-3 Eq.2
- S4=1：Continuation/environment conditional variance and between-history variance can dominate action variance (Tucker Eq.3). No task-specific discriminating test is specified; neither explanation is established as superior here. GRPO std, token reduction and nonlinear optimizer further limit extrapolation, which claim already excludes. 来源：Tucker 2018 Eq.3; [project]/external/repos/EasyR1/verl/trainer/core_algos.py:209-215; [project]/external/repos/EasyR1/verl/workers/actor/dp_actor.py:259-294
- S5=1：No selected decision subset, probability mass, gradient weight or task-relevant action variance fraction is supplied. MAX_CROPS=8 only bounds horizon; it cannot quantify reachable credit bottleneck share. Literature identifies the relevant variance component but does not measure it for this task. 来源：[project]/obs/src/_archive_probe_20261108/grpo_credit/caption_env.py:22; [project]/external/repos/EasyR1/verl/workers/actor/dp_actor.py:237-287; Tucker 2018 Eq.3

[完整首轮](soundness/G07.json) · [最终判决](rechecks/G07.json)


## G08 · Options/SMDP：工具决定的时间颗粒度

**保留角色：** 完整工具动作/短计划时间抽象；**机械结论：** CHECK 7/10。

**原有构造：** 完整工具命令含多个采样token，按联合概率score求和；完整历史加执行状态作边界。启动、内部策略、终止、持续时长明确时，用option/SMDP处理多步短计划。

**明确排除的强保证：** 不按事后语义段落自动定义option；不只给调用头一个token记动作；无时间偏好的任务不为套理论新增长度折扣。

**决定性未知：** S2: code/literature do not establish explicit temporal abstraction as the limiting exploration/credit path under the same full history and terminal objective. S5: option membership/duration/occupancy and the share of terminal-correctness-limiting behavior covered remain unspecified. A concrete source-defined mapping and its structural support would settle quantifiability; relevant comparable causal evidence would settle the bottleneck link. No such fact is supplied by this second material pass.

**主要疑点（验证器原文）：** The likely failure is that the options representation is correct yet does not alter the task-limiting exploration or credit path under complete history and the same terminal objective.

**原文来源：**
- R1-A.md:289–342 [supporting file retained locally]：option=(I,π,β) 与持续时长 K 的累计奖/γ^K bootstrap
- R1-A.md:1131–1189 [supporting file retained locally]：块score求和样本恒等式；停止边界投影仅保期望
- R1-A.report.md:126–166 [supporting file retained locally]：options/SMDP及完整轨迹score
- R1-A.report.md:450–531 [supporting file retained locally]：误差插值、终端残差、预测损失与块合成
- R2-A.md:295–428 [supporting file retained locally]：串到语义命令边缘化、完整score、停止时刻、长度目标；即时互补增量漏梯度
- R2-C.md:7–254 [supporting file retained locally]：中断初稿：合法三节点偏序与随机门控梯度、守恒RTG反例
- R2-C.md:386–552 [supporting file retained locally]：同policy门控梯度、五权重、未来分账RTG偏差、真实M增量
- 2026-11-08_temporal-credit-evidence-graphs.txt:76–126 [supporting file retained locally]：option三元组、SMDP δ with γ^Δ、宏势差

**独立分项证据：**
- S1=2：Actual generation retains sampled token lists and appends complete receipts and execution state. Command parsing/execution occurs after the full completion, consistent with full-command action and full-history boundaries. The claim is conditional modeling, not implemented option-learning. 来源：[project]/obs/src/_archive_probe_20261108/grpo_credit/easyr1_caption.py:208-214,228-229,255-300; [project]/obs/src/_archive_probe_20261108/grpo_credit/caption_contracts.py:118-126
- S2=1：No explicit option-selection/termination learner appears in the audited rollout and GRPO paths, but absence alone does not identify a missing causal bottleneck: all sampled command tokens already receive terminal outcome advantage. The supplied materials do not establish that temporal abstraction, rather than equivalent representation or existing estimator/data constraints, limits correctness. 来源：[project]/external/repos/EasyR1/verl/trainer/core_algos.py:199-216; [project]/obs/src/_archive_probe_20261108/grpo_credit/easyr1_caption.py:255-300; Sutton et al. 1999 Theorem 1
- S3=2：Direct classical precedent establishes exactly the conditional modeling object: specified options induce an SMDP. Stochastic computation graphs justify summed command-token scores; Option-Critic supports learning internal policies/termination without extra rewards. No novelty or project-effect credit assigned. 来源：Sutton et al. 1999 sections 2-3 / Theorem 1; arXiv:1506.05254 Theorem 1; arXiv:1609.05140
- S4=1：No discriminating project test is part of this modeling claim. Existing full-token support, normalization/clipping, context caps and image presentation are plausible competing contributors. None is proven to explain the supplied task better, so none warrants 0. 来源：[project]/external/repos/EasyR1/verl/trainer/core_algos.py:199-216,402-405,464-508; [project]/obs/src/_archive_probe_20261108/grpo_credit/easyr1_caption.py:224-235,292-300; [project]/obs/src/_archive_probe_20261108/grpo_credit/caption_env.py:34-41
- S5=1：Budget gives at most eight crop transitions and nine sampled rounds. For a declared option interval [b,e], its sampled-token membership and duration could be counted from segments; token support fraction would be sum of assistant tokens in declared option intervals / all sampled assistant tokens. But no concrete option membership/initiation/termination mapping or occupancy distribution is provided, and neither the resulting fraction nor its task-limiting relevance is known. Hard budgets do not supply that missing mass. 来源：[project]/obs/src/_archive_probe_20261108/grpo_credit/caption_env.py:22; [project]/obs/src/_archive_probe_20261108/grpo_credit/easyr1_caption.py:212-216,255-260,296-315; [project]/obs/src/_archive_probe_20261108/grpo_credit/caption_contracts.py:147-165

[完整首轮](soundness/G08.json) · [最终判决](rechecks/G08.json)


## G09 · 合法程序偏序上的Möbius/合作博弈交互

**保留角色：** 合法程序结构；数值信用暂缓；**机械结论：** CHECK 8/10。

**原有构造：** 依赖图限定合法子程序/ideal；在真实定义且有值的局部区间上，用Möbius差分表达互补、重复与顺序依赖，为短计划和信用解释提供结构。

**明确排除的强保证：** 不把不可执行coalition值补0，不从一次终奖恢复整张反事实值表；Möbius系数唯一不等于公平逐步分配唯一。

**决定性未知：** S5: which local intervals under the actual full-history, legal-source and context/crop constraints have genuinely supplied values, and what count or weight of final-correctness-relevant credit/short-plan decisions do they cover? The supplemental static material gives no such coverage fact. Neither a free oracle nor demonstrated training improvement is required, but a quantitative structural share is still unavailable.

**主要疑点（验证器原文）：** The legal valued intervals may be too sparse or history-specific to cover the decisions relevant to terminal correctness, despite correct classical inversion.

**原文来源：**
- R1-C.md:16–76 [supporting file retained locally]：Möbius累计反演、预算Bellman、Chernoff max-min KL、同更新估值器VOC
- R1-C.md:80–189 [supporting file retained locally]：合法F_h(S)、四格交互、XOR互补、4η误差与均分约定
- R2-C.md:7–254 [supporting file retained locally]：中断初稿：合法三节点偏序与随机门控梯度、守恒RTG反例
- R2-C.md:256–382 [supporting file retained locally]：重启完整版：合法五节点域、Boolean局部方格与链、未知F(v)
- 04-mobius-credit.md:3–79 [supporting file retained locally]：五元素整除偏序ζ逆μ；显式可逆矩阵
- 04-mobius-credit.md:81–195 [supporting file retained locally]：order ideals五节点、交换语义、完整F表、条件重复d=-.6
- 04-mobius-credit.md:197–271 [supporting file retained locally]：束系数唯一/动作分配不唯一；Max(I)局部方块公式
- 04-mobius-credit.md:273–362 [supporting file retained locally]：相同完整日志三价值模型；组优势不补信息；平分未来奖RTG偏一半
- 04-mobius-credit.md:364–439 [supporting file retained locally]：O(K2^w)候选角点查询与2^kε误差
- 2026-11-08_theory-to-estimator-identifiability.txt:178–214 [supporting file retained locally]：Shapley加权联盟边际公式；合法coalition干预要求

**独立分项证据：**
- S1=2：Source IDs impose an acyclic temporal dependency; full history is preserved and illegal/budget-exceeding steps rejected. This agrees with restricting analysis to truly executable valued intervals, not all subsets. 来源：obs/src/_archive_probe_20261108/grpo_credit/caption_env.py:87-130; obs/src/_archive_probe_20261108/grpo_credit/easyr1_caption.py:224-300
- S2=2：Actual reward/GRPO path contains only a terminal scalar and its group-normalized broadcast, not marginal or higher-order interaction information; source graph and history make this a real missing credit/short-plan object. This does not prove such values are cheaply obtainable. 来源：obs/src/_archive_probe_20261108/grpo_credit/caption_contracts.py:147-167; external/repos/EasyR1/verl/trainer/core_algos.py:199-216
- S3=2：Direct classical support for the bounded mathematical object: poset difference calculus and precedence-constrained game dividends. Prior art is support, not a novelty penalty; no VLM training effect inferred. 来源：Rota (1964), sections 1-3; Algaba et al. (2017), abstract
- S4=1：Full-history changes, context exhaustion, crop presentation and terminal validity can explain utility differences independently of interaction. Restricting to genuine intervals prevents invalid zero-filling but does not by itself identify which of these effects generated a measured difference. No concrete stronger causal explanation is proven here. 来源：obs/src/_archive_probe_20261108/grpo_credit/easyr1_caption.py:224-300; obs/src/_archive_probe_20261108/grpo_credit/caption_env.py:114-130
- S5=1：Eight-crop bound and nine-round generation loop bound path depth only. Source has no enumerated task-relevant interval family, its valued nodes, same-history value support or count/weight covering final-correctness-relevant decisions. A path to the goal exists, but its supported share remains unknown; this is not an implementation-fidelity objection. 来源：obs/src/_archive_probe_20261108/grpo_credit/caption_env.py:22,108-135; obs/src/_archive_probe_20261108/grpo_credit/easyr1_caption.py:216-300; obs/src/_archive_probe_20261108/grpo_credit/caption_contracts.py:147-167

[完整首轮](soundness/G09.json) · [最终判决](rechecks/G09.json)


## G10 · VOC/预算Bellman：STOP与条件短计划

**保留角色：** 探索：条件短计划与STOP；**机械结论：** CHECK 6/10。

**原有构造：** 冻结基础VLM，在明确节点比较STOP、直接读取、定位成功后读取/失败停止等少量可执行计划，价值由实际终端正确性结算；在既定预算下比较。

**明确排除的强保证：** tiny router不是完整actor信用算法；R−cost改变效用需明说；不把一步置信度差等同完整计划价值，日志选择偏差与计划覆盖待核。

**决定性未知：** S2/S5: Task-relevant support of the chosen nodes and bounded conditional plans, and their fraction of complete-root failures, are not established by this source-only supplement. Eight crops bounds length rather than correctness coverage. The decisive missing facts are the selected-node/plan enumeration with branch meanings and reachable-correct-terminal support relative to all roots.

**主要疑点（验证器原文）：** The bounded candidate set may omit the useful continuation or cover too few relevant nodes for terminal correctness to change.

**原文来源：**
- R1-A.md:175–219 [supporting file retained locally]：状态无关随机退化核 P_W=P_Z K；最优风险不增
- R1-A.report.md:65–124 [supporting file retained locally]：Blackwell随机核与SCM干预四关系
- R1-C.md:16–76 [supporting file retained locally]：Möbius累计反演、预算Bellman、Chernoff max-min KL、同更新估值器VOC
- R1-C.md:193–294 [supporting file retained locally]：状态(E,m,H,b)预算递推；.9→.5→.9、条件计划.972/1.18
- R1-C.md:296–360 [supporting file retained locally]：有限计划Q/C头；优势误差2ε+cδ；标签和末奖成本
- R2-A.md:209–291 [supporting file retained locally]：动作价值/输入必要性/观察揭示/修复四对象；XOR四种不同分配
- R2-C.md:556–688 [supporting file retained locally]：完整/部分计算VOC；.972条件计划；硬预算与成本目标
- R2-C.md:690–744 [supporting file retained locally]：优势误差ε+ε0+λδ；候选遗漏Ω+2E；max乐观偏差
- R2-C.md:748–787 [supporting file retained locally]：J_route=Σρψ(k|h)E[R-λC|κk]；scoreρ乘真实末奖
- R2-C.md:789–842 [supporting file retained locally]：STOP实际结算、替代后缀差、假设提案、fallback与覆盖
- 03-metareasoning.md:19–50 [supporting file retained locally]：实际基础回答器v0与完整条件计划VOC
- 03-metareasoning.md:54–198 [supporting file retained locally]：固定G/W、失败fallback；定位单步净负而完整计划VOC=.11；增熵纠错
- 03-metareasoning.md:200–233 [supporting file retained locally]：冻结VLM三计划router；只对所选真实末奖训练小头
- 03-metareasoning.md:235–297 [supporting file retained locally]：δcover+δfeature+2ε与STOP误差边界、forward账目
- 03-metareasoning.md:299–323 [supporting file retained locally]：qSTOP动作前合法baseline
- 2026-11-08_cost-aware-exploration-voi.txt:27–81 [supporting file retained locally]：NetVOI=E Vanswer(h+obs)-Vanswer(h)-λC；myopic停止
- 2026-11-08_cost-aware-exploration-voi.txt:226–293 [supporting file retained locally]：硬/期望预算目标区别；猜对vs证据利用诊断

**独立分项证据：**
- S1=2：Executable crops, full accumulated token/image histories, terminal-answer branch and exact final correctness agree with the stated system premises. Candidate is prospective, so freeze/router implementation is not required. STOP corresponds to answering legally; silent stopping is not correctness. 来源：[project]/obs/src/_archive_probe_20261108/grpo_credit/caption_env.py:99-135; [project]/obs/src/_archive_probe_20261108/grpo_credit/easyr1_caption.py:188-233,253-300; [project]/obs/src/_archive_probe_20261108/grpo_credit/caption_contracts.py:147-167
- S2=1：The callable generation branch samples a single continuation and does not explicitly compare a bounded list of full-plan terminal values. That establishes an absent explicit comparator, but not that its missing information is the cause of failures: task-relevant candidate coverage and selected nodes remain unspecified. 来源：[project]/obs/src/_archive_probe_20261108/grpo_credit/easyr1_caption.py:222-300; arXiv:2006.09438
- S3=1：Metalevel computation selection is a classical supported object, but retrieved evidence concerns simulations/decision selection rather than this frozen visual model and actual crop-conditioned answer outcomes. Transfer is indirect; novelty is not penalized. 来源：https://proceedings.mlr.press/r10/hay12a.html
- S4=1：Claim explicitly recognizes utility changes, partial plan value and log selection bias. It does not supply a discriminating test for plan omission, perception failure or context exhaustion; none is established as a superior explanation, so no zero. 来源：[project]/obs/src/_archive_probe_20261108/grpo_credit/easyr1_caption.py:224-233,262-300; Wang et al. 2017 section 2; arXiv:2006.09438
- S5=1：Source gives at most 8 crops and 9 generation rounds with additional context/token limits. This is not a quantitative share of root failures reachable by selected nodes and covered correct plans. Supplied materials expressly do not contain that missing node/plan support; no contradiction or impossibility bound follows. 来源：[project]/obs/src/_archive_probe_20261108/grpo_credit/caption_env.py:22,108-135; [project]/obs/src/_archive_probe_20261108/grpo_credit/easyr1_caption.py:197-233,292-300

[完整首轮](soundness/G10.json) · [最终判决](rechecks/G10.json)


## G11 · Chernoff/主动实验：暂定假设用于选判别观察

**保留角色：** 判别候选生成约束；**机械结论：** CHECK 8/10。

**原有构造：** 保留少量互相竞争的答案/视觉假设，提出能区分它们的候选crop或短计划；假设只指导候选生成，最终用真实任务结局结算。

**明确排除的强保证：** 不假设VLM置信度是校准后验；没有已知似然时只保留候选生成结构，不继承Chernoff渐近最优或把entropy下降当目标。

**决定性未知：** S5: material supplies callable capacity and admission gates but no mapping of declared hypothesis-guided candidate generation to a defined share of executed/admitted observations or roots. No quantitative GOAL-limiting share can be inferred from the hard cap alone.

**主要疑点（验证器原文）：** Hypothesis-directed candidates may fail to change admitted, task-discriminating evidence relative to existing sampled reasoning.

**原文来源：**
- R1-C.md:16–76 [supporting file retained locally]：Möbius累计反演、预算Bellman、Chernoff max-min KL、同更新估值器VOC
- R1-C.md:193–294 [supporting file retained locally]：状态(E,m,H,b)预算递推；.9→.5→.9、条件计划.972/1.18
- R2-C.md:789–842 [supporting file retained locally]：STOP实际结算、替代后缀差、假设提案、fallback与覆盖
- 03-metareasoning.md:54–198 [supporting file retained locally]：固定G/W、失败fallback；定位单步净负而完整计划VOC=.11；增熵纠错
- 2026-11-08_cost-aware-exploration-voi.txt:118–224 [supporting file retained locally]：暂定假设→缺口→判别观察→末奖；Hints/Skills/轨迹蒸馏分层

**独立分项证据：**
- S1=2：Repeated fresh roots and admitted full history support the declared environment, with executable crop geometry and terminal correctness. No likelihood premise is claimed. 来源：[project]/obs/src/_archive_probe_20261108/grpo_credit/easyr1_caption.py:173-229,260-300; [project]/obs/src/_archive_probe_20261108/grpo_credit/caption_env.py:99-131; [project]/obs/src/_archive_probe_20261108/grpo_credit/caption_contracts.py:147-165
- S2=2：The callable loop samples a single continuation, parses it and executes a legal grounding crop. It has no explicit small competing-hypothesis pool or candidate discrimination/admission object; the gap is at observation selection before step, not a reward deficiency. Implicit VLM reasoning is not ruled out. This establishes the declared structural absence, not an empirical failure cause. 来源：[project]/obs/src/_archive_probe_20261108/grpo_credit/easyr1_caption.py:219-300
- S3=2：Hypothesis-guided targeted raw-image tests with a bounded hypothesis list are directly exemplified in active visual perception; controlled sensing independently supplies the classical discrimination structure. No transfer of its asymptotic guarantee is asserted. 来源：Shanahan and Randell 2004 sections 3-4; arXiv:1205.0858 abstract and sequential setting
- S4=1：No frozen discriminating test exists in this gap claim. Crop presentation quality, token/context exhaustion and sampling stochasticity can also affect observation usefulness; their relative contribution is unknown, without evidence establishing a dominating contradiction. 来源：[project]/obs/src/_archive_probe_20261108/grpo_credit/caption_env.py:34-48; [project]/obs/src/_archive_probe_20261108/grpo_credit/easyr1_caption.py:224-234,262-295
- S5=1：For N roots there are at most 8N executed crops and 9N generation calls. However the number selected under competing hypotheses and admitted before termination/context cutoff is not specified by the unchanged claim or supplement. Thus affected admitted-observation fraction and affected-root fraction are only bounded in [0,1], not identified. Eight crops is capacity, not coverage of the limiting task bottleneck. 来源：[project]/obs/src/_archive_probe_20261108/grpo_credit/caption_env.py:22,108-120; [project]/obs/src/_archive_probe_20261108/grpo_credit/easyr1_caption.py:215-300

[完整首轮](soundness/G11.json) · [最终判决](rechecks/G11.json)


## G12 · POMDP/Bayesian filtering：可修订的信息状态

**保留角色：** 完整历史/可修订状态定义；**机械结论：** CHECK 7/10。

**原有构造：** 将完整交互历史或任务相关belief区分于单次observation；观察动作影响可访证据，belief更新应允许新证据纠正旧解释。

**明确排除的强保证：** 没有已知likelihood就不宣称精确Bayes更新；完整原像素已知时确定性crop仍可改善有限计算读取，不按世界信息零增量判无用。

**决定性未知：** S2: operational information-revision failure versus already-available history poorly read is not determined. S5: no source-grounded task/model assumptions quantify revision-relevant exposure or its share of the GOAL limitation. Supplemented classical literature establishes the object, not these local correspondences.

**主要疑点（验证器原文）：** The local failure may already be representable and revisable from history, with finite computation or terminal constraints accounting for the observed difficulty.

**原文来源：**
- R1-A.md:175–219 [supporting file retained locally]：状态无关随机退化核 P_W=P_Z K；最优风险不增
- R1-A.md:691–932 [supporting file retained locally]：F^-⊂F^a⊂F^+；D^a=Q-V，D^o=V^+-Q；确定crop D^o=0
- R1-A.report.md:65–124 [supporting file retained locally]：Blackwell随机核与SCM干预四关系
- R1-A.report.md:312–448 [supporting file retained locally]：动作观察投影、确定crop与XOR/偏差算例
- R1-B.md:95–165 [supporting file retained locally]：条件似然比、精确alias幂等；4与4³赔率例；同源新细节可反证
- R2-B.md:7–106 [supporting file retained locally]：载荷/访问/解释/决策四层；alias、同源细节、重算；Γ幂等
- 06-doob-step-credit.md:99–243 [supporting file retained locally]：动作/返回/交付/推理/评测时序；score与创新配对；观察项零
- 2026-11-08_decision-relevant-surrogates-value-equivalence.txt:61–109 [supporting file retained locally]：b′=Uθ(b,a,o)；重复稳定与反证修订规范
- 2026-11-08_group-game-state-transitions.txt:5–94 [supporting file retained locally]：时间t×轨迹i与实际信息状态
- 2026-11-08_reliable-belief-updates-evidence-dependence.txt:43–71 [supporting file retained locally]：保留历史的条件Bayes更新
- 2026-11-08_reliable-belief-updates-evidence-dependence.txt:257–387 [supporting file retained locally]：M=(E,B,C)、势差边界、四种诊断
- 2026-11-08_temporal-credit-evidence-graphs.txt:210–249 [supporting file retained locally]：belief与历史压缩状态的充分性

**独立分项证据：**
- S1=2：Accumulated ids/images condition subsequent calls; action-selected crops alter model input; crop cap and presentation are explicit. Boundaries avoid a false exact Bayes assertion. 来源：[project]/obs/src/_archive_probe_20261108/grpo_credit/easyr1_caption.py:228-229,260-261,282-299; [project]/obs/src/_archive_probe_20261108/grpo_credit/caption_env.py:22,34-48,99-130
- S2=1：A named Bayesian updater is not present in the inspected rollout path, but full-history conditional generation already permits revision. Source does not establish that missing revision rather than poor finite-computation reading is the operative bottleneck. 来源：[project]/obs/src/_archive_probe_20261108/grpo_credit/easyr1_caption.py:228-229,260-261,296-299; Kaelbling et al. 1998 section 3.4
- S3=2：Classical POMDP belief filtering supplies a direct modeling precedent; recurrent visual attention directly supports sequential action-selected glimpses under finite computation. Neither supplies a VLM effect estimate. 来源：Kaelbling et al. 1998 sections 3.2–3.4; arXiv:1406.6247 abstract
- S4=1：No supplied discriminating definition separates unavailable evidence, failure to read existing history, likelihood misspecification, and context/legality termination. No concrete dominant alternative is established, so not zero. 来源：[project]/obs/src/_archive_probe_20261108/grpo_credit/easyr1_caption.py:224-226,262-284,292-295; arXiv:1406.6247
- S5=1：At most eight additional crop observations and nine generation rounds are reachable; this counts opportunities, not revision-relevant task mass or the share limiting legal-terminal answer accuracy. That share cannot be calculated from supplied code/material. 来源：[project]/obs/src/_archive_probe_20261108/grpo_credit/caption_env.py:22,112-120; [project]/obs/src/_archive_probe_20261108/grpo_credit/easyr1_caption.py:216,224-226; [project]/obs/src/_archive_probe_20261108/grpo_credit/caption_contracts.py:158-165

[完整首轮](soundness/G12.json) · [最终判决](rechecks/G12.json)


## G13 · 概率图/来源相关：避免重复证据计数

**保留角色：** 一致性：来源依赖与计数；**机械结论：** CHECK 7/10。

**原有构造：** 将原图来源、实际像素载荷、显示尺度与解释分开；精确alias在证据聚合层只计一次，重叠来源用依赖关系而非无条件独立融合。

**明确排除的强保证：** 同一source不代表同一显示载荷或没有新可读细节；幂等只约束精确证据计数，不强制actor重看后的输出不变。

**决定性未知：** S2: whether a specified aggregation operation actually counts exact aliases or treats dependent observations independently on the task-relevant path. S5: the code-defined GOAL-relevant affected share remains unidentified; budget capacity and common source identity cannot supply it. Additional primary literature supports the classical mechanism but does not settle either project-specific correspondence.

**主要疑点（验证器原文）：** Most likely the proposed evidence-counting object does not correspond to the actor's actual source of error, despite being a valid classical probabilistic construction.

**原文来源：**
- R1-B.md:17–44 [supporting file retained locally]：团树分隔集除重；ATMS最小一致支持集
- R1-B.md:95–165 [supporting file retained locally]：条件似然比、精确alias幂等；4与4³赔率例；同源新细节可反证
- R2-B.md:7–106 [supporting file retained locally]：载荷/访问/解释/决策四层；alias、同源细节、重算；Γ幂等
- 05-atms-consistency.md:107–148 [supporting file retained locally]：typed scope与来源门/读法门；同字节不同语境；同源重算
- 2026-11-08_decision-relevant-surrogates-value-equivalence.txt:61–109 [supporting file retained locally]：b′=Uθ(b,a,o)；重复稳定与反证修订规范
- 2026-11-08_decision-relevant-surrogates-value-equivalence.txt:213–294 [supporting file retained locally]：历史势差；等价/重复/决定性新证据三诊断
- 2026-11-08_reliable-belief-updates-evidence-dependence.txt:117–171 [supporting file retained locally]：同一LR=3重复误乘27；条件互信息与同源细节
- 2026-11-08_reliable-belief-updates-evidence-dependence.txt:257–387 [supporting file retained locally]：M=(E,B,C)、势差边界、四种诊断

**独立分项证据：**
- S1=2：The actual stated premises are supported: full-source provenance, separately transformed displayed views and persistent history. Same-source is not equated with identical pixel payload; no claim of actor invariance is imported. 来源：caption_env.py:34-48,87-131; easyr1_caption.py:222-245,286-299
- S2=1：No exact-pixel alias check appears in the inspected crop admission path. However the actual epistemic fusion is the actor over full history, not a demonstrated unconditional product of evidence likelihoods. The optional closure graph routes credit and does not establish the missing causal aggregation path. Classical correctness alone cannot identify that this is the path causing the bottleneck. 来源：caption_env.py:108-131; easyr1_caption.py:228-245,286-299; closure_credit.py:1-7,35-81; Renooij2016 section 4
- S3=2：Dependency-aware treatment and prevention of double counting have direct precedent in probabilistic evidence evaluation and decentralized estimation. This supports the classical object at the claim's modeling scope, without claiming a demonstrated VLM accuracy benefit. 来源：Renooij2016 sections 1,2,4; arXiv:2307.10594 abstract; Uney2025 abstract
- S4=1：The claim properly permits new detail from same-source crops and changed actor interpretation. Nevertheless it gives no concrete discriminator between repeated-evidence confidence error, newly readable detail, and additional stochastic/attentional computation over history. Renooij also explicitly distinguishes likelihood error from classification accuracy; neither correspondence is fixed by provenance alone. 来源：caption_env.py:34-48,115-129; easyr1_caption.py:228-245; Renooij2016 introduction
- S5=1：Code bounds crop admissions to eight and allows repetitions: redundant admitted crops can range from zero to eight, with total displayed views at most nine. This is capacity, not a task-relevant population share. No code-defined fraction of exact aliases, actor evidence counts, or terminal errors attributable to them is supplied. Terminal scoring and group normalization do not provide this missing mapping. No impossibility or concrete zero is inferred. 来源：caption_env.py:22,99-130; caption_contracts.py:147-167; core_algos.py:199-216

[完整首轮](soundness/G13.json) · [最终判决](rechecks/G13.json)


## G14 · ATMS/AGM：支持、撤回与局部纠错

**保留角色：** 一致性：支持与撤回；**机械结论：** CHECK 8/10。

**原有构造：** tiny typed ledger记录命题依赖的观察/假设和版本，允许多支持与未决冲突；撤回一条支持不删除仍被独立路径支持的结论。

**明确排除的强保证：** 规则/支持边未知保留unknown；结构一致不等于像素真值；账本变化若未进入有效context/KV就不宣称actor已纠错。

**决定性未知：** S5: quantitative proposition/support-environment size, context footprint and final-answer correction coverage are not fixed by the supplied static materials. A specified existing object-to-code mapping with those quantities could resolve the share; no new method or experiment is prescribed. S4 discrimination is also not supplied.

**主要疑点（验证器原文）：** The supplied support graph could fail to capture the task-relevant mistaken propositions, making formally correct retraction irrelevant to final correctness.

**原文来源：**
- R1-B.md:17–44 [supporting file retained locally]：团树分隔集除重；ATMS最小一致支持集
- R2-B.md:110–215 [supporting file retained locally]：小型ATMS多支持、nogood、撤回vs否定、截断不完整、KV影响
- R2-B.md:503–517 [supporting file retained locally]：两轻量构造的成本/保证和Harness归属
- 05-atms-consistency.md:7–105 [supporting file retained locally]：assumption/label/environment/nogood；全局标签与当前context；8分支更新表
- 05-atms-consistency.md:107–148 [supporting file retained locally]：typed scope与来源门/读法门；同字节不同语境；同源重算
- 05-atms-consistency.md:150–218 [supporting file retained locally]：增量环境传播、指数爆炸、完整环境截断、当前context前向闭包
- 05-atms-consistency.md:220–234 [supporting file retained locally]：重建实际输入/KV；PS+S(S+1)/2与KV字节式
- 05-atms-consistency.md:236–280 [supporting file retained locally]：结构信号、A′=A+λ(s-means)、R=(0,0)反例
- 2026-11-08_reliable-belief-updates-evidence-dependence.txt:73–115 [supporting file retained locally]：AGM收缩修订与最小改变原则
- 2026-11-08_reliable-belief-updates-evidence-dependence.txt:257–387 [supporting file retained locally]：M=(E,B,C)、势差边界、四种诊断

**独立分项证据：**
- S1=2：Task offers identifiable versionable observations, independent root state, and growing context. Candidate is prospective and explicitly conditions actor correction on input changes. No stronger implementation assertion exists. 来源：caption_env.py:87-131; easyr1_caption.py:173-178,208-233,286-299
- S2=2：Executable environment stores crop identities/geometry; generation appends strings/images. Optional closure is a view citation DAG, lacking proposition-level alternative supports, conflicts or support withdrawal. Thus the stated structural bookkeeping gap is real at observation-to-fact correspondence; no claim that it is proven dominant is added. 来源：caption_env.py:99-131; easyr1_caption.py:255-299; closure_credit.py:40-81
- S3=2：ATMS labels explicitly enumerate minimal consistent support environments and preserve derivability under another surviving environment. Database provenance independently encodes alternative contributing derivations. This directly supports the formal mechanism, within the limited modeling claim. 来源：de Kleer 1988 sections 2.2–3; Green et al. 2007 sections 2–3
- S4=1：Full history retains observations already. Perceptual errors, missing/incorrect dependency extraction and failure to use updated context remain distinguishable possible causes in principle, but no discriminating protocol is supplied. No concrete better explanation established from permitted sources, hence not zero. 来源：easyr1_caption.py:228-229,255-299; de Kleer 1988 section 2.2
- S5=1：Budget yields at most 8 crop receipts / 9 generation rounds, not a bound on propositions, justification edges or minimal environments. ATMS may have exponentially many nogoods; claim supplies no instantiated graph size, serialization token cost or fraction of final errors reachable through known supports. Quantitative task-relevant share remains unavailable; generic worst-case cost is not proof this bounded candidate cannot work. 来源：caption_env.py:22,112; easyr1_caption.py:213-233,293-299; de Kleer 1988 sections 6–7

[完整首轮](soundness/G14.json) · [最终判决](rechecks/G14.json)


## G15 · SLAM/几何约束：跨视图对应一致性

**保留角色：** 可验证几何对应约束；**机械结论：** CHECK 7/10。

**原有构造：** 利用工具已知坐标和source映射，把同一对象/区域在不同crop中的几何约束还原到原图坐标；用于发现不可能的引用、定位关系或尺度归属。

**明确排除的强保证：** 几何可验证不等于语义识别正确；不要求训练完整SLAM；二维确定裁图只迁移可实际观测的对应约束。

**决定性未知：** S2 and S5 remain unresolved: supplied source does not define eligible localized cross-view assertions, their affected fraction, or which terminal-answer decisions depend on them. Box transforms and <=8 crops quantify available views, not task-relevant coverage. No empirical frequency or semantic guarantee is assumed.

**主要疑点（验证器原文）：** The geometric constraints may be valid but cover little of the answer-relevant observation inconsistency.

**原文来源：**
- 2026-11-08_decision-relevant-surrogates-value-equivalence.txt:162–212 [supporting file retained locally]：SPR潜在自预测方向；已知T(x,c)无需学像素；结构/语义分账
- 2026-11-08_reliable-belief-updates-evidence-dependence.txt:173–213 [supporting file retained locally]：crop坐标/变换/source与引用链的确定性几何检查

**独立分项证据：**
- S1=2：All views have executed original-image boxes; normalized source-view bbox is mapped to original coordinates, expanded, rounded and recropped from full source. Receipt exposes fov and source/shown sizes. Thus scoped 2D coordinate recovery is real; semantic correctness was explicitly excluded. 来源：[project]/obs/src/_archive_probe_20261108/grpo_credit/caption_env.py:99-130
- S2=1：Source validity and box legality already exist; actual missing geometric cross-assertion checking is distinct from these. Reward compares final option only. However there is no source-defined inventory of localized natural-language assertions or static dependency showing that geometric inconsistency is the limiting answer path. Cannot award causal-gap confirmation or assert contradiction. 来源：[project]/obs/src/_archive_probe_20261108/grpo_credit/caption_env.py:78-131; [project]/obs/src/_archive_probe_20261108/grpo_credit/reward_caption.py:14-34
- S3=2：Warp Consistency derives flow constraints from a known synthetic warp; Consistent Image Registration reports improved correspondence under inverse consistency. These directly support geometric correspondence constraints at the explicitly limited geometric level, not VLM answer gains. 来源：arXiv:2104.03308 abstract; Christensen and Johnson 2001 abstract/introduction
- S4=1：A2B identifies repeated-pattern appearance ambiguity; semantic identification remains separate. Executed crop expansion, rounding, presentation resizing and pre-existing source validation matter. The claim has no specified discriminator between geometric attribution mistakes and correct geometry with incorrect semantics or unsupported citations. Absence is uncertainty, not a concrete counterexample to scoped construction. 来源：[project]/obs/src/_archive_probe_20261108/grpo_credit/caption_env.py:34-48,51-75,111-130; arXiv:2306.02760 abstract
- S5=1：At most 8 crops plus original gives <=9 views and <=36 unordered view pairs, but this is only a geometric-container bound. Neither assertion eligibility fraction nor final-answer dependency fraction follows. Terminal score accepts a matching letter without localized assertion evaluation. Optional closure parses citation ids, not localized object correspondence, and defaults lambda to 1.0. Therefore relevant structural share remains unquantified. 来源：[project]/obs/src/_archive_probe_20261108/grpo_credit/caption_env.py:22,99-130; [project]/obs/src/_archive_probe_20261108/grpo_credit/reward_caption.py:14-34; [project]/obs/src/_archive_probe_20261108/grpo_credit_a/closure_credit.py:24-60,63-81

[完整首轮](soundness/G15.json) · [最终判决](rechecks/G15.json)


## G16 · SPRT/选择性预测：不确定时再观察或拒答

**保留角色：** 校准/顺序检验条件；**机械结论：** CHECK 8/10。

**原有构造：** 以可校准的风险/可结算假设比较作为停止或再观察准则，区分稳定支持、有效反证和暂不能判断；保留unknown，允许有证据的修订。

**明确排除的强保证：** 固定样本或顺序检验的误差保证须满足采样与likelihood条件；不直接给VLM自报置信度套SPR T阈值；拒答若原奖励不认可需明确。

**决定性未知：** S5: task-specific eligible-state/risk-likelihood definition and its quantitatively traceable share of reachable correctness-relevant decisions are absent. Finite crop/round bounds do not settle that share; literature guarantees do not instantiate it for deterministic image transformations.

**主要疑点（验证器原文）：** The available evidence could fail to admit a calibrated comparison at correctness-relevant reachable states, leaving a classical stopping analogy without operational task support.

**原文来源：**
- 2026-11-08_reliable-belief-updates-evidence-dependence.txt:217–255 [supporting file retained locally]：序贯log LR停止、拒答选项与观测条件

**独立分项证据：**
- S1=2：Task has full-history crop/answer decisions and reward does not grant abstention; no implementation or unconditional calibration guarantee is claimed. 来源：[project]/obs/src/_archive_probe_20261108/grpo_credit/easyr1_caption.py:253-300; [project]/obs/src/_archive_probe_20261108/grpo_credit/reward_caption.py:14-25
- S2=2：Audited continuation/termination branch uses syntax, answer type, crop budget and context limits; no explicit risk comparison or retained statistical undecided state governs this decision. This is the exact decision path named in the claim, not proof of empirical error frequency. 来源：[project]/obs/src/_archive_probe_20261108/grpo_credit/easyr1_caption.py:212-300
- S3=2：Active sequential hypothesis testing and controlled Markov sensing directly support evidence-guided acquisition/stopping under modeled observations; selective classification supports reject decisions under its risk-coverage objective. Applicability is conditional as claim states. 来源：arXiv:1203.4626 abstract; arXiv:1310.1844 abstract; El-Yaniv and Wiener 2010 abstract
- S4=1：Deterministic related crops, context truncation, parser failures and unsupported abstention reward remain distinguishable code causes but no fixed claim-level test discriminates them from uncertainty-driven stopping failures. No concrete evidence establishes a dominant alternative. 来源：[project]/obs/src/_archive_probe_20261108/grpo_credit/caption_env.py:111-130; [project]/obs/src/_archive_probe_20261108/grpo_credit/easyr1_caption.py:262-295; [project]/obs/src/_archive_probe_20261108/grpo_credit/reward_caption.py:14-25
- S5=1：MAX_CROPS=8 and range(MAX_CROPS+1) yield at most eight acquisitions and nine generation opportunities. Neither gives the fraction with a valid calibrated risk/likelihood comparison capable of altering legal terminal correctness. Material adds references and bounds but no eligible-state definition or calibrated interface; cannot infer nonzero task-relevant share. 来源：[project]/obs/src/_archive_probe_20261108/grpo_credit/caption_env.py:22; [project]/obs/src/_archive_probe_20261108/grpo_credit/easyr1_caption.py:216-235,276-300

[完整首轮](soundness/G16.json) · [最终判决](rechecks/G16.json)


## G17 · PSR/Value Equivalence：有限继续测试的可比状态

**保留角色：** 有限继续测试状态接口；**机械结论：** CHECK 7/10。

**原有构造：** 用少量明确的继续策略/短程序的末端预测向量f(h)表示任务相对状态；只在相同合法动作和预算支持内比较候选价值，区分有限测试相近与全MDP等价。

**明确排除的强保证：** 不把embedding接近或一个value相等当安全硬合并；不假设有限日志证明所有测试充分性；缺动作闭合时不共享因果信用。

**决定性未知：** S2: which specified finite continuation outcomes discriminate information relevant to this task consistency/credit bottleneck, beyond defining a restricted descriptor? S5: what is the selected test family, its common legal/budget support or closure, and its computable share of eligible histories or credit mass? Supplemental code and literature confirm structural possibility but do not resolve either quantity.

**主要疑点（验证器原文）：** Most likely the small finite continuation set misses decision-relevant distinctions despite common legal support.

**原文来源：**
- R1-B.md:46–91 [supporting file retained locally]：Brier适当性；PSR受控测试；MDP动作闭合同质分区
- R1-B.md:205–296 [supporting file retained locally]：有限继续向量；ε+2η；信息/当前policy/预算三种可比性
- R2-B.md:375–499 [supporting file retained locally]：受控reward测试、ε+2η值差、2η+2ε迁移遗憾、m=1反例、选择偏差
- R2-B.md:503–517 [supporting file retained locally]：两轻量构造的成本/保证和Harness归属
- R2-D.md:333–504 [supporting file retained locally]：B=N+Dcomp+Dfit；IPW覆盖；漂移L2三角；actor利用Uq选择界
- 2026-11-08_decision-relevant-surrogates-value-equivalence.txt:110–161 [supporting file retained locally]：指定策略/价值函数Bellman等价；相关Q(h,a)近似
- 2026-11-08_decision-relevant-surrogates-value-equivalence.txt:213–294 [supporting file retained locally]：历史势差；等价/重复/决定性新证据三诊断
- 2026-11-08_theory-to-estimator-identifiability.txt:215–291 [supporting file retained locally]：相似历史奖励差vs同状态受控动作价值；可识别性条件

**独立分项证据：**
- S1=2：Root-state copying, append-only ids/images and source/budget legality confirm the actual premises; no finite-test sufficiency assumption is smuggled in. 来源：[project]/obs/src/_archive_probe_20261108/grpo_credit/easyr1_caption.py:174-234,260-299; [project]/obs/src/_archive_probe_20261108/grpo_credit/caption_env.py:87-135
- S2=1：Stock outcome GRPO lacks a finite-continuation comparison object, but absence is not proof that the unspecified finite tests identify the information causing consistency or credit failure. Full history is already supplied; the missing link is task-relevant compression/discrimination, not raw memory. Supplemental static material does not choose tests or establish this link. 来源：[project]/external/repos/EasyR1/verl/trainer/core_algos.py:199-216; [project]/obs/src/_archive_probe_20261108/grpo_credit/easyr1_caption.py:224-234,260-299; arXiv:2011.03506 Definition 1
- S3=2：Restricted policy/function equivalence and deliberately value-relevant models are direct classical precedents for the bounded task-relative object claimed here; this does not establish its VLM effect or novelty. 来源：arXiv:2011.03506 sections 3–3.2; arXiv:2106.10316 abstract
- S4=1：Equal support excludes straightforward illegal-action/budget mismatch, but test selection and sampling error can still produce matching finite descriptors without matching untested behavior. Context termination, tool receipt expansion and group standardization also affect comparisons. No selected finite tests or estimator specification distinguish these explanations. None is a concrete contradiction of the explicitly bounded claim. 来源：[project]/obs/src/_archive_probe_20261108/grpo_credit/easyr1_caption.py:224-234,262-299; [project]/external/repos/EasyR1/verl/trainer/core_algos.py:199-216; arXiv:2011.03506 Property 3
- S5=1：MAX_CROPS=8 and at most nine rounds bound continuation depth; they do not quantify eligible histories, shared action support or affected credit mass. With no specified finite test set or support mapping, the bottleneck-limiting fraction remains unknown. It is not proven too small or unreachable. 来源：[project]/obs/src/_archive_probe_20261108/grpo_credit/caption_env.py:22,111-135; [project]/obs/src/_archive_probe_20261108/grpo_credit/easyr1_caption.py:216-234; [project]/external/repos/EasyR1/verl/trainer/core_algos.py:215

[完整首轮](soundness/G17.json) · [最终判决](rechecks/G17.json)


## G18 · 适当评分/Brier：可纠错的预测评价

**保留角色：** 可结算预测头/合法baseline；**机械结论：** CHECK 7/10。

**原有构造：** 对可结算的终端R训练冻结/交叉拟合的前缀成功率小头，采用Brier等适当评分评价预测；改善可分为条件信息和拟合误差变化。

**明确排除的强保证：** 预测损失首先训练小头或作诊断/合法baseline，不自动把正的评分改善加给actor；不主张预测R识别每个中间视觉事实。

**决定性未知：** S2/S5: held-out task-outcome conditional information attributable to prefix history beyond question/root difficulty, its distribution/weight and predictor cost are not provided by source or classical literature. No concrete impossibility is established. S4 distribution/split also unspecified.

**主要疑点（验证器原文）：** Useful conditional success variation could be negligible or fitted score changes could predominantly reflect difficulty/composition and estimation error.

**原文来源：**
- R1-A.md:1009–1127 [supporting file retained locally]：局部误差ΣE[s e^+]；λ插值/Rao-Blackwell单步方差；尾残差 R-Mhat
- R1-A.report.md:450–531 [supporting file retained locally]：误差插值、终端残差、预测损失与块合成
- R1-B.md:46–91 [supporting file retained locally]：Brier适当性；PSR受控测试；MDP动作闭合同质分区
- R1-B.md:167–201 [supporting file retained locally]：评分改善=条件预测增量平方+旧误差平方-新误差平方
- R1-B.md:300–343 [supporting file retained locally]：总评分改善中心化=(1-2q0)(R_i-meanR)
- R1-D.md:239–329 [supporting file retained locally]：程序条件IB、Brier噪声+D2；sqrt(2mD2)选择界；可预测失败反例
- R2-A.md:516–548 [supporting file retained locally]：共享主干额外预测损失与独立头区别
- R2-B.md:219–371 [supporting file retained locally]：Brier误差拆分、工具/计算/头更新三界面、policy漂移公式、奖励失败反例
- R2-D.md:333–504 [supporting file retained locally]：B=N+Dcomp+Dfit；IPW覆盖；漂移L2三角；actor利用Uq选择界

**独立分项证据：**
- S1=2：Binary settled R and retained history permit the stated prospective predictor. No requirement for already implemented head. 来源：reward_caption.py:14-35; caption_contracts.py:147-167; easyr1_caption.py:188-245,286-330
- S2=1：Stock group advantage has no prefix predictor, but absence of a predictor does not establish useful prefix information beyond question difficulty and fit error. Supplement supplies definitions, not that missing fact. 来源：core_algos.py:199-216; easyr1_caption.py:325; arXiv:0806.0813 sections 2-3
- S3=2：Direct classical probability-forecast precedent: Brier is strictly proper and proper-score decomposition separates reliability and resolution. This supports prediction evaluation, not actor improvements. 来源：arXiv:0806.0813 section 2 table 1, sections 2-3; arXiv:1608.00060 abstract for cross-fitting only
- S4=1：Question/root dependence, differing terminal mixtures and estimation error can change score without proving observation credit. Claim contains no split/evaluation distribution settling these; cross-fitting alone is not identification of local visual facts. No concrete contradiction to bounded claim. 来源：easyr1_caption.py:188-214,324-326; arXiv:1608.00060 abstract; arXiv:0806.0813 section 2
- S5=1：All trajectories with generated tokens admit a terminal label and at most MAX_CROPS+1 generation rounds per root. These are eligibility/compute bounds, not a quantitative fraction of GOAL-limiting information. No predictor architecture, prefix weighting or held-out information share specifies the relevant fraction. 来源：caption_contracts.py:155-165; easyr1_caption.py:216-245; G18.materials.json question_to_resolve

[完整首轮](soundness/G18.json) · [最终判决](rechecks/G18.json)


## G19 · 信息瓶颈/有限结果surrogate：只建模决策所需

**保留角色：** 结果相关surrogate接口；**机械结论：** CHECK 7/10。

**原有构造：** 只预测有限继续计划的终端结果与可观测成本，以结果相关失真压缩历史，不重建像素或完整世界；区分随机性、压缩、拟合、覆盖和policy漂移。

**明确排除的强保证：** 小参数量不等于已校准或足够覆盖；辅助头反传主干会增加目标；只在给定计划族内谈决策误差，不声称通用world model。

**决定性未知：** S2: whether explicit finite-plan predictions remove a limiting estimation/computation path beyond information already available in full history. S5: finite-plan eligibility/count, bounded evaluation footprint, outcome/cost mapping and covered decision proportion remain unspecified by the supplemented source. These are structural unknowns, not requests for a trained-effect guarantee.

**主要疑点（验证器原文）：** Most likely the finite-plan surrogate duplicates information already usable by the policy or excludes the decisions limiting the task metric.

**原文来源：**
- R1-C.md:296–360 [supporting file retained locally]：有限计划Q/C头；优势误差2ε+cδ；标签和末奖成本
- R1-D.md:68–101 [supporting file retained locally]：指定度量自然梯度；IB任务条件KL失真
- R1-D.md:239–329 [supporting file retained locally]：程序条件IB、Brier噪声+D2；sqrt(2mD2)选择界；可预测失败反例
- R2-A.md:516–548 [supporting file retained locally]：共享主干额外预测损失与独立头区别
- R2-C.md:690–744 [supporting file retained locally]：优势误差ε+ε0+λδ；候选遗漏Ω+2E；max乐观偏差
- R2-D.md:333–504 [supporting file retained locally]：B=N+Dcomp+Dfit；IPW覆盖；漂移L2三角；actor利用Uq选择界
- 03-metareasoning.md:235–297 [supporting file retained locally]：δcover+δfeature+2ε与STOP误差边界、forward账目
- 2026-11-08_decision-relevant-surrogates-value-equivalence.txt:110–161 [supporting file retained locally]：指定策略/价值函数Bellman等价；相关Q(h,a)近似
- 2026-11-08_decision-relevant-surrogates-value-equivalence.txt:162–212 [supporting file retained locally]：SPR潜在自预测方向；已知T(x,c)无需学像素；结构/语义分账

**独立分项证据：**
- S1=2：Source confirms multi-turn full-history crop/resize task, legal terminal correctness, and measurable executed cost. No claim that compression already exists or is calibrated. 来源：[project]/obs/src/_archive_probe_20261108/grpo_credit/easyr1_caption.py:187-245,259-326; [project]/obs/src/_archive_probe_20261108/grpo_credit/caption_env.py:108-135; [project]/obs/src/_archive_probe_20261108/grpo_credit/caption_contracts.py:147-167
- S2=1：Audited rollout has no explicit finite-plan surrogate, but sends all accumulated history/images to the policy. Absence of an explicit head does not establish absence of decision information or identify the limiting cause. Supplied literature supports representation choice rather than task-specific missing information. 来源：[project]/obs/src/_archive_probe_20261108/grpo_credit/easyr1_caption.py:228-245,260-299; arXiv:2011.03506
- S3=2：Value-equivalent models directly support predicting only quantities needed for selected policy/function planning; IB and PSR supply relevant-variable compression and observable-test precedents. Existing prior art earns support rather than a novelty penalty. 来源：arXiv:2011.03506 abstract; arXiv:physics/0004057 abstract; Singh et al. UAI 2004 sections 1-2
- S4=1：Claim distinguishes stochasticity, compression, fit, coverage and drift conceptually; no specified comparison separates a representational benefit from existing full-history policy estimation, token/context failure or finite-family exclusion. These are unresolved alternatives, not established contradictions. 来源：[project]/obs/src/_archive_probe_20261108/grpo_credit/easyr1_caption.py:224-227,257-295; arXiv:2011.03506
- S5=1：At most 8 crops and 9 generation rounds, with sum of input-plus-output tokens observable, establish a bounded actual rollout. No candidate family cardinality/eligibility, candidate evaluation budget or covered decision proportion is supplied. Cost of one trajectory does not quantify surrogate footprint or task-relevant reach; no proof reach is zero or too small. 来源：[project]/obs/src/_archive_probe_20261108/grpo_credit/caption_env.py:22,108-135; [project]/obs/src/_archive_probe_20261108/grpo_credit/easyr1_caption.py:197-245,259,324-326

[完整首轮](soundness/G19.json) · [最终判决](rechecks/G19.json)


## G20 · 可微surrogate/BPTT替代工具RL梯度

**保留角色：** 直接BPTT缺可微桥，暂缓入口；**机械结论：** CHECK 6/10。

**原有构造：** 考虑通过可微状态/价值surrogate把终端信号反传到观察决策；若工具或token离散，需要明确pathwise可微路径或正确梯度估计器。

**明确排除的强保证：** 当前默认crop执行/PIL和离散token不自动可微；原始经典联想本身不证明现有生成链可直接BPTT；应审核这个直接替代是否有真实路径。

**决定性未知：** S2: task-valid surrogate/estimator spanning discrete decisions and evidence that its missing route limits terminal credit remain unidentified. S5: affected decision subset/horizon/gradient weight and correspondence to original legal-correctness remain unspecified; supplied material does not settle either.

**主要疑点（验证器原文）：** A surrogate gradient may optimize its imagined/relaxed objective without tracking original legal-correctness, despite providing a computable gradient.

**原文来源：**
- 2026-11-08_decision-relevant-surrogates-value-equivalence.txt:13–60 [supporting file retained locally]：模型内BPTT联想、离散工具需要可微路径/估计器

**独立分项证据：**
- S1=2：Actual token-list decode/parse/PIL crop boundary agrees with explicitly conditional claim. Scalar terminal reward and actor log-probability gradients are distinct from environment backpropagation. 来源：easyr1_caption.py:250-300; caption_env.py:108-131; caption_contracts.py:147-167; dp_actor.py:250-288
- S2=1：Read code lacks a pathwise derivative through real execution, but already routes terminal signal to every generated token through outcome GRPO and likelihood ratios. No specified task surrogate/estimator proves the absent path is the causal limiting credit route. Conditional premise prevents treating discrete execution as a contradiction. 来源：core_algos.py:199-216,474-509; arXiv:1506.05254; arXiv:1703.07370
- S3=1：Dreamer/SVG support analytic surrogate value gradients in continuous visual control; REBAR supports corrected discrete estimators. These are indirect for long discrete token programs and hard legal-correctness; no directly comparable task effectiveness established. Existing precedent is not a novelty penalty. 来源：arXiv:1912.01603 abstract; arXiv:1510.09142 abstract; arXiv:1703.07370 abstract
- S4=1：No discrimination specified between gradient-credit limitations and inaccurate learned dynamics/value, relaxation bias, absent exploratory support, hard invalid/context terminations, or zero within-group reward spread. These alternatives are not demonstrated to explain this task better, so no concrete zero. 来源：easyr1_caption.py:262-295; core_algos.py:199-216; arXiv:1703.07370 abstract; arXiv:1510.09142 abstract
- S5=1：Execution is capped at eight crops, and current reward broadcast covers all generated response tokens, but no surrogate subset, horizon, coefficient, estimator correction or real-goal fidelity is specified. Eight allowed calls cannot quantify task-relevant affected gradient/decision share. No nonzero bound to original legal-correctness follows, and no tiny-share impossibility is proven. 来源：caption_env.py:22,108-131; caption_contracts.py:147-167; core_algos.py:199-216; dp_actor.py:250-288

[完整首轮](soundness/G20.json) · [最终判决](rechecks/G20.json)


## G21 · Fisher/噪声度量：辅助量改变更新几何

**保留角色：** 更新几何，暂列支线；**机械结论：** CHECK 7/10。

**原有构造：** 原任务g保持，使用共同冻结的有界正定P更新Pg；优先有明确Fisher/KL或原任务噪声依据的小块度量，区分信号损失和噪声减少。

**明确排除的强保证：** 不把任意辅助梯度外积当必有效；同批/逐题相关P会改期望；正定不保证有限步更好；逐轨迹导数开销需计费。

**决定性未知：** S2: no concrete Fisher/noise block ties the absent metric to the task-relevant credit limitation beyond existing AdamW geometry. S5: no block coverage, spectral bounds, affected task-gradient share or estimator-cost accounting is specified. Such source-level object definitions/accounting would settle structural correspondence; runtime benefit remains outside this check.

**主要疑点（验证器原文）：** The proposed metric could mostly rescale geometry already handled by AdamW or suppress task signal together with noise, leaving the task credit bottleneck unchanged.

**原文来源：**
- R1-D.md:68–101 [supporting file retained locally]：指定度量自然梯度；IB任务条件KL失真
- R1-D.md:147–235 [supporting file retained locally]：P=(I+λuuᵀ)^-1、平滑性改善下界、低秩公式
- R2-D.md:1–33 [supporting file retained locally]：修正 R1 辅助损失负号 g-2u；任意uuᵀ降为诊断
- R2-D.md:156–293 [supporting file retained locally]：谱界mI≤P≤I、共同冻结改善界、同批相关b项、按题重标反例
- R2-D.md:295–329 [supporting file retained locally]：同题独立梯度差外积估Σ；score Fisher的KL二阶式
- R2-D.md:508–574 [supporting file retained locally]：访问/编码/解码类别/利用损失四项；J(θ,η)归属分解

**独立分项证据：**
- S1=2：Legal-terminal task reward, masked GRPO gradient, and backward/update boundary all exist. Frozen P is explicitly prospective; unchanged reward is structurally compatible without claiming AdamW already implements Pg. 来源：caption_contracts.py:147-167; core_algos.py:199-216; dp_actor.py:259-294
- S2=1：The supplied actor path does not construct a task Fisher/noise block, but adaptive optimizer geometry already exists. Absence of a Fisher estimator does not establish that its missing information is the task-credit limitation. No specified block resolves that distinction. 来源：fsdp_workers.py:325-343; dp_actor.py:259-295; core_algos.py:199-216
- S3=2：K-FAC supports Fisher preconditioning, ACKTR extends it to on-policy pixel-based RL, and SDProp supports covariance-noise handling. These support the bounded classical mechanism, not a guarantee for the current task. 来源：arXiv:1503.05671; arXiv:1708.05144; doi:10.24963/ijcai.2017/267
- S4=1：Claim acknowledges noise reduction versus signal loss and finite-step limitations, but does not specify a test distinguishing reward group standardization, token reduction, optional KL, clipping and existing AdamW geometry from block-specific credit improvement. This is uncertainty, not a concrete contradiction. 来源：core_algos.py:199-216,383-405; dp_actor.py:157-168,272-288; fsdp_workers.py:325-343
- S5=1：All masked actor gradients pass the update boundary, but the selected block and its dimensions, spectrum, projection of task signal/noise, and per-trajectory derivative cost remain unquantified. Tool-budget constants cannot provide parameter-gradient coverage. No demonstrated impossibility warrants zero. 来源：dp_actor.py:250-295; G21.materials.json question_to_resolve and boundaries

[完整首轮](soundness/G21.json) · [最终判决](rechecks/G21.json)


## G22 · 多任务契约/激励：辅助信号何时改变目标

**保留角色：** 信号激励约束；**机械结论：** CHECK 8/10。

**原有构造：** 把actor可操纵的代理报告与外部可结算任务收益分开，以经典多任务激励分析为何中心化proxy仍可诱导错误方向；约束辅助信号进入预测、估计或目标的不同位置。

**明确排除的强保证：** 这是构造约束而非直接移植风险厌恶合同福利定理；没有score正交/补偿时不声称保持原梯度；不要求单独产出新算法。

**决定性未知：** S5 remains unresolved: the materials provide source-level conditional token/weight accounting, but no specified proxy branch, activation/configuration, coefficient, or task-relevant affected share instantiating this construction as the limiting credit path. No concrete contradiction warrants zero.

**主要疑点（验证器原文）：** The most likely overreach would be treating a general incentive-conflict analogy as evidence that a particular report-dependent credit branch limits this task's correctness.

**原文来源：**
- Q01.md:203–244 [supporting file retained locally]：势差边界、LOO 系数、二值归一化特例、额外辅助梯度
- Q02.md:255–281 [supporting file retained locally]：成对差仅G-1自由度；环和0不认证可靠；停止梯度不消除统计路径
- R1-A.md:1193–1325 [supporting file retained locally]：归一化随机权重偏差；完整分解组中心抵消；势差边界
- R1-A.report.md:533–623 [supporting file retained locally]：随机尺度、抵消与势差保证
- R1-B.md:300–343 [supporting file retained locally]：总评分改善中心化=(1-2q0)(R_i-meanR)
- R1-D.md:16–66 [supporting file retained locally]：监测充分性、向量努力激励；闭环创新正交/可辨识矩
- R1-D.md:105–143 [supporting file retained locally]：零均值proxy仍有score梯度；组中心8/3反例；势差抵消
- R2-A.md:516–548 [supporting file retained locally]：共享主干额外预测损失与独立头区别
- R2-B.md:219–371 [supporting file retained locally]：Brier误差拆分、工具/计算/头更新三界面、policy漂移公式、奖励失败反例
- R2-D.md:35–152 [supporting file retained locally]：答案/报告双参数零均值反例；score正交三充分入口
- 02-potential-shaping.md:215–264 [supporting file retained locally]：时间一致动态势、截断bootstrap、逐步clip破坏抵消；策略集可靠性边界
- 05-atms-consistency.md:236–280 [supporting file retained locally]：结构信号、A′=A+λ(s-means)、R=(0,0)反例
- 2026-11-08_cost-aware-exploration-voi.txt:226–293 [supporting file retained locally]：硬/期望预算目标区别；猜对vs证据利用诊断
- 2026-11-08_group-game-state-transitions.txt:150–224 [supporting file retained locally]：PBRS保留最优集合不能增加一致性独立偏好

**独立分项证据：**
- S1=2：External binary task settlement and actor-authored citation proxy are separate code objects; normalized trajectory score reaches sampled tokens. These are the premises actually asserted, not a claim that a proxy is currently active. 来源：caption_contracts.py:147-165; reward_caption.py:14-34; closure_credit.py:31-81; core_algos.py:199-215
- S2=2：The relevant construction constraint is real: optional report-dependent credit changes advantages consumed by policy loss, while neither grouped centering nor scalar row renormalization checks score orthogonality/compensation. Existing separation of terminal reward does not make a proxy-dependent gradient invariant. No observed harm or full new algorithm is asserted. 来源：closure_credit.py:92-115; grpo_credit_a/credit_patches.py:92-103; core_algos.py:199-215; dp_actor.py:259-288
- S3=2：Multitask attention distortion and RL proxy-objective divergence directly support the possibility of incentive misalignment; policy invariance and bias-free baseline literature support distinguishing constrained signal placements. No economic welfare theorem is transferred. 来源：Holmstrom and Milgrom 1991 PDF page 2; arXiv:2310.09144 abstract; Ng et al. 1999 abstract; arXiv:1803.07246 abstract
- S4=1：The construction distinguishes report incentives from task settlement, but supplies no instantiated comparison separating proxy distortion from sparse task reward, length weighting, PPO clipping/KL, or inactive auxiliary modes. These are unresolved alternatives, not a concrete contradictory explanation. 来源：core_algos.py:383-405,410-470; dp_actor.py:259-287; grpo_credit_a/credit_patches.py:107-121
- S5=1：Supplemented code permits conditional counting, not a claim-specific quantitative limiting share. In closure mode without renormalization, changed-token share is N_off/N_mask and coefficient decrement is (1-lambda) on answer-row off-closure tokens; default lambda=1 or unset mode gives zero change. Renormalization replaces row weights by L*w/sum(mask*w). Non-answer and run-mismatch rows retain baseline. The unchanged claim specifies none of mode, lambda, renorm, or eligible task-relevant token subset, so no one branch/share can be identified as the limiting GOAL credit path. This does not demand a standalone algorithm or runtime result. 来源：closure_credit.py:24-28,63-81,92-115; grpo_credit_a/credit_patches.py:64-83,107-121; dp_actor.py:237-287

[完整首轮](soundness/G22.json) · [最终判决](rechecks/G22.json)


## G23 · 闭环辨识：区分策略选择与观测真实作用

**保留角色：** 闭环辨识/支持要求；**机械结论：** CHECK 8/10。

**原有构造：** 动作由策略选择，日志中crop与成功的相关性可能混合难度和后续策略；以相同前缀的受控候选/自然续写或独立结算来约束可识别性。

**明确排除的强保证：** 不把预测拟合好当干预模型正确；不宣称工具日志能直接认证语义因果；控制链与实际语义利用分别定义。

**决定性未知：** S5 remains undefined: eligible-prefix distribution/coverage, legal alternatives and candidate/continuation settlement accounting are absent from the supplied static protocol. S4 also lacks a specified comparison that separates observation effect from continuation, legality and truncation. Bounded rollout counts do not answer either question.

**主要疑点（验证器原文）：** The claimed diagnostic could be interpreted as identifying semantic use when its defined comparison only identifies total action-plus-continuation effects; claim explicitly excludes that stronger guarantee.

**原文来源：**
- R1-A.md:223–285 [supporting file retained locally]：结构方程 V_j=f_j(Pa_j,U_j), do 替换；来源/触发/必要性/先后四关系
- R1-A.report.md:65–124 [supporting file retained locally]：Blackwell随机核与SCM干预四关系
- R1-D.md:16–66 [supporting file retained locally]：监测充分性、向量努力激励；闭环创新正交/可辨识矩
- R1-D.md:333–390 [supporting file retained locally]：闭环零拟合错误斜率；L→开放→编码→决策；J(θ,H)分解
- R2-B.md:110–215 [supporting file retained locally]：小型ATMS多支持、nogood、撤回vs否定、截断不完整、KV影响
- 01-control-variates.md:344–397 [supporting file retained locally]：动作噪声+后续随机性方差；R=LD vs LDV识别反例
- 2026-11-08_evidence-to-decision-capability-audit.txt:263–346 [supporting file retained locally]：潜在工具结果平均效果=救援-损害
- 2026-11-08_temporal-credit-evidence-graphs.txt:128–208 [supporting file retained locally]：回报预测差+边界校正；时间/来源/因果边三分；TVT记忆关联
- 2026-11-08_theory-to-estimator-identifiability.txt:215–291 [supporting file retained locally]：相似历史奖励差vs同状态受控动作价值；可识别性条件

**独立分项证据：**
- S1=2：Policy samples full current history, parses its own action, executes crop, appends observation; root siblings are separately initialized. Actual callable branch matches the premise. 来源：[project]/obs/src/_archive_probe_20261108/grpo_credit/easyr1_caption.py:173-178,188-214,228-300
- S2=2：Observed callable rollout independently samples root trajectories and subsequent decisions; it does not assign alternatives at identical non-root prefixes or independently settle candidate utility. Terminal outcome scoring supplies no such separation. This is a diagnostic identification gap, not an assertion that every association is confounded. 来源：['[project]/obs/src/_archive_probe_20261108/grpo_credit/easyr1_caption.py:188-300', '[project]/obs/src/_archive_probe_20261108/grpo_credit/caption_contracts.py:147-167']
- S3=2：Contextual/sequential policy evaluation directly documents selection mismatch and assumptions needed to interpret action-outcome logs. Supports the diagnostic causal concern; no VLM transfer guarantee or novelty penalty. 来源：['arXiv:1103.4601 abstract', 'arXiv:2003.05623 abstract', 'arXiv:2002.04518 abstract']
- S4=1：Holding the complete prefix addresses between-prefix differences in principle, but claim supplies no defined legal candidate set, continuation conditioning or settlement object. Token/context truncation, invalid actions and observation presentation can affect legal termination independently of information use; cannot verify that this diagnostic distinguishes them. No demonstrated superior alternative warrants zero. 来源：['[project]/obs/src/_archive_probe_20261108/grpo_credit/easyr1_caption.py:224-235,262-295', '[project]/obs/src/_archive_probe_20261108/grpo_credit/caption_env.py:111-130']
- S5=1：Eight crops imply at most nine sampled turns per root and cost ledger sums full input plus output per call. These bounds do not specify eligible-prefix mass, alternative count, continuation multiplicity or independent-settlement token cost. No computable fraction of complete-sample correct legal termination is supplied; no evidence it is negligibly small either. 来源：['[project]/obs/src/_archive_probe_20261108/grpo_credit/caption_env.py:22', '[project]/obs/src/_archive_probe_20261108/grpo_credit/easyr1_caption.py:213-216,224-259', '[project]/obs/src/_archive_probe_20261108/grpo_credit/caption_contracts.py:158-165']

[完整首轮](soundness/G23.json) · [最终判决](rechecks/G23.json)


## G24 · Harness：访问、解码、利用的能力分解

**保留角色：** 访问/读取/使用归因；**机械结论：** CHECK 7/10。

**原有构造：** 区分像素是否被工具实际呈现、模型是否读取、字段事实是否绑定、最终是否使用；协议来源和显示尺度可认证，语义与行为能力需要独立证据。

**明确排除的强保证：** 结构接口改善可能先是系统能力，不直接归因权重学习；这是可测试诊断对象，不把诊断包装为已经存在的新actor训练方法。

**决定性未知：** S2: diagnostic-stage errors are not shown to be the actual goal-limiting path in this source snapshot. S5: no task distribution or independent stage attribution establishes their complete-sample share; opportunity counts are not outcome coverage. Supplementary literature validates diagnostic meaning but does not resolve those task-specific quantities.

**主要疑点（验证器原文）：** The decomposition could be non-identifiable in this task because reading, binding and use failures yield indistinguishable observed answers.

**原文来源：**
- R1-D.md:333–390 [supporting file retained locally]：闭环零拟合错误斜率；L→开放→编码→决策；J(θ,H)分解
- R2-B.md:7–106 [supporting file retained locally]：载荷/访问/解释/决策四层；alias、同源细节、重算；Γ幂等
- R2-B.md:503–517 [supporting file retained locally]：两轻量构造的成本/保证和Harness归属
- R2-D.md:508–574 [supporting file retained locally]：访问/编码/解码类别/利用损失四项；J(θ,η)归属分解
- 05-atms-consistency.md:220–234 [supporting file retained locally]：重建实际输入/KV；PS+S(S+1)/2与KV字节式
- 2026-11-08_cost-aware-exploration-voi.txt:118–224 [supporting file retained locally]：暂定假设→缺口→判别观察→末奖；Hints/Skills/轨迹蒸馏分层
- 2026-11-08_cost-aware-exploration-voi.txt:226–293 [supporting file retained locally]：硬/期望预算目标区别；猜对vs证据利用诊断
- 2026-11-08_evidence-to-decision-capability-audit.txt:1–58 [supporting file retained locally]：获取/保留/利用/修订与奖励优化的分解
- 2026-11-08_evidence-to-decision-capability-audit.txt:60–186 [supporting file retained locally]：可寻址视觉记忆、inspect问题驱动、精确像素
- 2026-11-08_evidence-to-decision-capability-audit.txt:188–261 [supporting file retained locally]：完整历史/可访问证据/决策表示；PBRS优势相同
- 2026-11-08_evidence-to-decision-capability-audit.txt:263–346 [supporting file retained locally]：潜在工具结果平均效果=救援-损害
- 2026-11-08_evidence-to-decision-capability-audit.txt:348–399 [supporting file retained locally]：固定权重×可寻址记忆2×2；accuracy/救援/损害/成本
- 2026-11-08_group-game-state-transitions.txt:5–94 [supporting file retained locally]：时间t×轨迹i与实际信息状态

**独立分项证据：**
- S1=2：Actual source crop, geometry/resize receipt, accumulated processor images and terminal reward confirm structural versus semantic separation. 来源：caption_env.py:34-48,99-131; easyr1_caption.py:282-299; caption_contracts.py:147-167
- S2=1：Inspected terminal reward and structural metadata do not independently identify reading/binding/use. The missing measurement is real, but being the actual goal-limiting path is not established by source or these papers. 来源：caption_contracts.py:147-167; easyr1_caption.py:321-326; arXiv:2611.01467
- S3=2：See, Think, Use directly decomposes perception, reasoning and use; Reference Gap separately tests reference binding with fixed scene/question/answer. Comparable diagnostic precedents support separability, not an actor training guarantee. 来源：arXiv:2611.01467 abstract; arXiv:2610.39419 abstract
- S4=1：Stage decomposition recognizes alternatives but does not specify an identifying test here. Context position, processor scaling, invalid terminals and reference mismatch can produce different failures. No concrete contradiction establishes a zero. 来源：easyr1_caption.py:224-299; caption_env.py:34-48; arXiv:2307.03172; arXiv:2610.39419
- S5=1：At most 8 crops, at most 9 generation rounds, and full accumulated views only within context cap are calculable. These bounds do not yield the fraction of all legal/correct outcomes limited by access, decoding, binding or use. No nonzero attributable share is derivable. 来源：caption_env.py:22; easyr1_caption.py:213-216,224-234,292-299; caption_contracts.py:155-167

[完整首轮](soundness/G24.json) · [最终判决](rechecks/G24.json)


## G25 · peer proxy再中心化可保持原梯度的强主张

**保留角色：** 原Pro已否定的负对照；**机械结论：** KILL 5/10。

**原有构造：** 审查强主张：将依赖本次样本动作的辅助proxy做组内中心化后加到A，因组内零和即可保证原终奖梯度均值不变。

**明确排除的强保证：** 本项确实要求零和足以推出梯度保持，允许用有限动作score反例击败；不得把合法LOO baseline等价性当作一般proxy结论。

**决定性未知：** 无；详见原始判决的具体理由。

**主要疑点（验证器原文）：** The rejection would be wrong only if the actual assertion required an additional score-orthogonality or correction condition absent from G25; the supplied explicit boundary expressly permits refuting zero-sum sufficiency alone.

**原文来源：**
- R1-A.md:1193–1325 [supporting file retained locally]：归一化随机权重偏差；完整分解组中心抵消；势差边界
- R1-A.report.md:533–623 [supporting file retained locally]：随机尺度、抵消与势差保证
- R1-D.md:105–143 [supporting file retained locally]：零均值proxy仍有score梯度；组中心8/3反例；势差抵消
- R2-A.md:9–205 [supporting file retained locally]：LOO等价、合法信息集、泄漏η偏差、整组控制项协方差、再次中心1/8反例
- R2-D.md:35–152 [supporting file retained locally]：答案/报告双参数零均值反例；score正交三充分入口

**独立分项证据：**
- S1=2：Group outcome scalar advantage and direct actor consumption match the limited insertion premise; this is prospective, so absence of G25 implementation is not penalized. 来源：core_algos.py:199-216; dp_actor.py:250-270
- S2=0：The claimed gradient-preserving path does not follow from the proposed zero-sum constraint. CE1 changes expected ascent gradient from zero to 1/8 at p=1/2 while maintaining exact group zero sum. 来源：CE1; core_algos.py:474-480,497-507
- S3=1：Retrieved primary papers support carefully constructed gradient control variates, not the arbitrary centered sample-action proxy theorem. No novelty penalty or blanket empirical ineffectiveness judgment is applied. 来源：arXiv:1710.11198 introduction; arXiv:1802.10031 introduction
- S4=1：No specific discriminating protocol is provided. Action-score correlation is a deterministic missing distinction; CE1 rules out length/clipping explanations for the failure, but prospective task-level alternatives are not measured. 来源：CE1; core_algos.py:402-405,497-507
- S5=1：The actor advantage path is reachable, and in CE1 both trajectories are eligible and the exact extra gradient is 1/8. Actual task proxy coverage, coefficient and affected fraction are unspecified, so a quantitative task bottleneck share cannot be asserted. 来源：dp_actor.py:254-288; CE1

[完整首轮](soundness/G25.json) · [最终判决](soundness/G25.json)


## G26 · 电路/育种/排名等图景是否独立产生信用机制

**保留角色：** 图景留教学，具体公式已另拆；**机械结论：** CHECK 6/10。

**原有构造：** 早期Pro用悬浮电路、人工育种、测绘和排名比较解释group相对参照；考察它们是否独立给出了与动作前后信息和梯度入口对应的可检验构造。

**明确排除的强保证：** 作为教学图景可保留，不把生物性状或真实多玩家竞争当VLM实际机制；若只重述中心化/排序，就归解释而非可推进方法。

**决定性未知：** S2/S5: no independent map from available pre/post-action information to credit coefficients and affected task-relevant token/trajectory mass. Supplied material confirms existing comparison and possible entry points, but does not contain this missing specification. This is unresolved after material round, not a concrete contradiction.

**主要疑点（验证器原文）：** Most likely the pictures only rename existing normalization/ranking and supply no additional local information-to-gradient correspondence.

**原文来源：**
- Q01.md:20–83 [supporting file retained locally]：悬浮节点 b=mean(R), I_i=R_i-b；平移/尺度/离群/同分算例
- Q01.md:122–181 [supporting file retained locally]：指数选择导数=经验 Cov(R,f)；共享历史动作 score 抵消与子集 (m/G)(meanR_B-meanR)
- Q02.md:20–118 [supporting file retained locally]：C_i-C_j=R_i-R_j；Var(R|h)=动作差异+结果噪声
- Q02.md:197–223 [supporting file retained locally]：等均值非传递骰子胜率5/9；二值胜率=1/2+(p_a-p_b)/2

**独立分项证据：**
- S1=2：The narrow premise of relative group reference is explicit: terminal score is normalized within index group and broadcast to generated tokens; actor consumes it. No biological or multiplayer implementation premise is imposed. 来源：[project]/external/repos/EasyR1/verl/trainer/core_algos.py:199-216; [project]/obs/src/_archive_probe_20261108/grpo_credit/caption_contracts.py:147-167; [project]/external/repos/EasyR1/verl/workers/actor/dp_actor.py:250-270
- S2=1：Temporal specificity is absent in stock scalar broadcast, but G26 supplies no independently specified additional map, so its exact gap/path cannot be established. Optional weighting exists and must not be mistaken for stock or attributed to metaphors. Missing specification is not contradiction. 来源：[project]/external/repos/EasyR1/verl/trainer/core_algos.py:213-216; [project]/obs/src/_archive_probe_20261108/grpo_credit/credit_patches.py:37-44,64-86
- S3=1：GRPO and rank utility have direct precedent for comparison. RUDDER and factorized baselines support explicit additional mechanisms only indirectly for these teaching objects. No novelty penalty and no direct negative precedent. 来源：arXiv:2402.03300 section 4.1.2; Wierstra et al. 2014 section 3.1; arXiv:1806.07857; arXiv:1803.07246
- S4=1：Explicit boundary distinguishes restatement conceptually; no operational test in G26 separates mere normalization/variance reduction from newly localized temporal credit. Unknown rather than known superior cause. 来源：claims/G26.json explicit_boundaries; arXiv:1803.07246 abstract; [project]/external/repos/EasyR1/verl/trainer/core_algos.py:199-216
- S5=1：Baseline broadcasts to 100% of mask=1 positions in each row, but this is not the changed share of G26. No coefficient or affected-token subset lets one calculate delta credit mass or its relation to terminal correctness. Optional f is not G26, and hard budget is not task-relevant coverage. 来源：[project]/external/repos/EasyR1/verl/trainer/core_algos.py:215-216,383-405; [project]/obs/src/_archive_probe_20261108/grpo_credit/credit_patches.py:37-44; [project]/external/repos/EasyR1/verl/workers/actor/dp_actor.py:259-288

[完整首轮](soundness/G26.json) · [最终判决](rechecks/G26.json)


## G27 · Blackwell实验比较：可达到的决策风险

**保留角色：** 信息价值的风险比较边界；**机械结论：** CHECK 7/10。

**原有构造：** 若W可由Z经不依赖真实状态的随机核退化得到，则最优决策风险inf E loss(Y,δ(Z))≤inf E loss(Y,η(W))，作为观察价值的比较约束。

**明确排除的强保证：** 只对可优化/可忽略信号的决策族成立；不把固定有限VLM当Bayes最优，不把每次crop赋正奖励。

**决定性未知：** S2/S5 remain unresolved after the bounded material supplement: no designated history/question-conditioned Z,W and state-independent kernel, nor countable coverage of such valid comparisons tied to the task bottleneck. Source identities and hard caps alone do not settle these quantities.

**主要疑点（验证器原文）：** The intended task application may implicitly compare signals without their retained correlated history, or mistake a full-source recrop for output garbling of its displayed parent.

**原文来源：**
- R1-A.md:175–219 [supporting file retained locally]：状态无关随机退化核 P_W=P_Z K；最优风险不增
- R1-A.report.md:65–124 [supporting file retained locally]：Blackwell随机核与SCM干预四关系

**独立分项证据：**
- S1=2：For the actual conditional claim, code provides source-based observation transformations, retained histories and terminal answer decisions; the literature proves the stated direction. No assertion that arbitrary crops or the fixed actor satisfy it is being added. 来源：caption_env.py:99-130; easyr1_caption.py:250-299; reward_caption.py:14-34; arXiv:1701.07602v3 Theorem 1
- S2=1：The supplied source/materials do not identify task-specific Z,W including history/question or establish a state-independent kernel between their conditional laws. Crop source identities are insufficient: source crops use full pixels rather than necessarily recoverable displayed-parent pixels. Missing grounding is not a contradiction. 来源：caption_env.py:34-48,99-130; easyr1_caption.py:286-299; Comparisons of Signals Introduction
- S3=2：Direct mathematical precedent proves the exact decision-risk mechanism by composition of the garbling and downstream decision rule. Existing classical overlap is not penalized. 来源：arXiv:1701.07602v3 Introduction and Theorem 1
- S4=1：Claim boundaries exclude fixed-actor optimality and positive crop reward, but no designated joint experiment settles retained-history complementarity, action/budget effects or preprocessing. No concrete alternative contradicts this bounded conditional theorem. 来源：Comparisons of Signals pp.1-3; caption_env.py:34-48; easyr1_caption.py:213-234,292-299
- S5=1：MAX_CROPS=8 and MAX_CROPS+1 rounds bound opportunities only. Neither the valid-comparison coverage nor a task-limiting share is defined by the added static materials. Cannot infer zero reach or nonzero effect size. 来源：caption_env.py:22,108-135; easyr1_caption.py:213-234; caption_contracts.py:147-167

[完整首轮](soundness/G27.json) · [最终判决](rechecks/G27.json)


## G28 · 结构因果：时间、来源、触发、必要性四关系

**保留角色：** 来源/触发/必要性区分；**机械结论：** CHECK 8/10。

**原有构造：** 用显式结构方程定义动作、观察、历史和结果；区分时间顺序、数据来源、控制触发、指定干预下因果必要性。完整干预需明确删除后冻结或重新生成后文。

**明确排除的强保证：** 图结构若正确且无有向路径可给dummy判据，但原终奖日志不免费识别图与counterfactual；这是可审计问题定义，不是免费因果标签器。

**决定性未知：** S5 remains unknown: the supplied code establishes computational entry points and finite resource bounds, but not a quantitative causal support fraction relevant to legal-terminal correctness under a specified structural model and intervention domain. S4 also lacks an instantiated discriminating test. Supplementary classical references settle definitional soundness, not task-specific coverage.

**主要疑点（验证器原文）：** The most likely failure is treating a correctly defined relation as sufficiently instantiated to cover task-relevant evidence despite unspecified policy counterfactuals.

**原文来源：**
- R1-A.md:223–285 [supporting file retained locally]：结构方程 V_j=f_j(Pa_j,U_j), do 替换；来源/触发/必要性/先后四关系
- R1-A.report.md:65–124 [supporting file retained locally]：Blackwell随机核与SCM干预四关系

**独立分项证据：**
- S1=2：Computational counterparts exist for every claimed kind of variable: source transform/pixels, full accumulated history, action gates, terminal correctness. No missing oracle was assumed. 来源：[project]/obs/src/_archive_probe_20261108/grpo_credit/caption_env.py:99-131; [project]/obs/src/_archive_probe_20261108/grpo_credit/easyr1_caption.py:208-300; [project]/obs/src/_archive_probe_20261108/grpo_credit/caption_contracts.py:147-167
- S2=2：The concrete distinction is real: source index selects coordinate frame while pixels come from full original; all prior observations remain in policy input; optional citation closure merely traverses declarations. Thus neither source nor chronological/citation closure is the structural necessity relation. This establishes a definitional gap, not measured failure prevalence. 来源：[project]/obs/src/_archive_probe_20261108/grpo_credit/caption_env.py:111-125; [project]/obs/src/_archive_probe_20261108/grpo_credit/easyr1_caption.py:228-229,296-299; [project]/obs/src/_archive_probe_20261108/grpo_credit_a/closure_credit.py:40-81
- S3=2：Direct classical precedent for model-relative interventions and non-descendant null effect; certified dependence slicing supports separating computational relations. No novelty penalty. 来源：Halpern and Pearl (2005), pp.4-7; Wasserrab (2008), abstract
- S4=1：Model-relative formalism can express distinctions but no instantiated discriminating test in the claim/materials separates evidence necessity, policy continuation changes, coordinate mediation, and budget/context failures. No established competing explanation contradicts the scoped definition. 来源：[project]/obs/src/_archive_probe_20261108/grpo_credit/easyr1_caption.py:224-233,262-295; Halpern and Pearl (2005), pp.2,7
- S5=1：Finite crop/round/context bounds and scalar-broadcast support are computable, but not the fraction of terminal correctness limited by these relations. No task-specific structural equations, intervention domain or causal coverage denominator are supplied. All-history policy inputs make declared source closure insufficient for that fraction. No concrete impossibility follows. 来源：[project]/obs/src/_archive_probe_20261108/grpo_credit/easyr1_caption.py:213-233,296-299; [project]/obs/src/_archive_probe_20261108/grpo_credit/caption_contracts.py:158-165; [project]/external/repos/EasyR1/verl/trainer/core_algos.py:199-216

[完整首轮](soundness/G28.json) · [最终判决](rechecks/G28.json)


## G29 · 合法短计划的直接router策略梯度

**保留角色：** 探索：无价值头的直接计划PG；**机械结论：** CHECK 6/10。

**原有构造：** 冻结基础程序κk，只训练ρψ(k|h)选择少量完整条件计划；按实际R−b(h)更新∇logρψ(K|h)，无需计划价值头。原有小菜单含失败与预算耗尽分支。

**明确排除的强保证：** 每条只执行所选计划但不保证总工具成本不增；所有待学计划需正支持，缺计划不能靠baseline补；只学router不宣称完整原actor梯度。

**决定性未知：** S1: actual finite frozen complete plan definitions and supported routing domain remain absent. S2/S5: audited source does not quantify whether plans expose distinct task-relevant returns or their coverage/mass. Source-level menu definitions plus its supported routing allocation and justified return/coverage bounds would decide structural reach; no absent measurement is treated as contradiction.

**主要疑点（验证器原文）：** Most likely the finite supported menu has too little task-relevant return variation or coverage despite a mathematically valid router gradient.

**原文来源：**
- R2-C.md:748–787 [supporting file retained locally]：J_route=Σρψ(k|h)E[R-λC|κk]；scoreρ乘真实末奖
- R2-C.md:789–842 [supporting file retained locally]：STOP实际结算、替代后缀差、假设提案、fallback与覆盖

**独立分项证据：**
- S1=1：History, finite horizon and terminal return align, but supplied code does not specify actual small frozen complete conditional-plan menu. This is an unconfirmed premise, not implementation-fidelity failure. 来源：[project]/obs/src/_archive_probe_20261108/grpo_credit/easyr1_caption.py:188-216,224-295; [project]/obs/src/_archive_probe_20261108/grpo_credit/caption_env.py:108-135
- S2=1：Audited rollout uses generated text and stock token GRPO, so explicit finite-plan router is absent there. Whether missing plan selection is the task-relevant limiting path remains unknown without menu definitions/coverage. 来源：[project]/obs/src/_archive_probe_20261108/grpo_credit/easyr1_caption.py:245-282; [project]/external/repos/EasyR1/verl/trainer/core_algos.py:199-216
- S3=2：Direct likelihood-ratio and gradient-bandit precedents support return-weighted discrete selection without a plan-value head. Prior art is supporting evidence, not a novelty penalty. 来源：Williams 1992 pp.5,8 Theorems 1-2; arXiv:2402.17235 abstract
- S4=1：Unknown menu quality, same-return plans, insufficient support and estimator variance remain separable possible causes, not demonstrated counterexamples. No specified discriminating test establishes their separation. Stock group-standardized token updates also differ from claimed raw-return router gradient. 来源：Williams 1992 p.16 baseline discussion; [project]/external/repos/EasyR1/verl/trainer/core_algos.py:199-216; [project]/obs/src/_archive_probe_20261108/grpo_credit/easyr1_caption.py:259-295
- S5=1：With fixed plans J(h)=sum rho_k q_k; reachable conditional return lies between min q_k and max q_k. No q_k, supported-menu mass, routing frequency or task-family coverage is supplied, so numeric reachable objective share cannot be computed. Eight crops limits horizon, not useful coverage. 来源：[project]/obs/src/_archive_probe_20261108/grpo_credit/caption_env.py:22,108-135; [project]/obs/src/_archive_probe_20261108/grpo_credit/reward_caption.py:23-35; rechecks/G29.materials.json

[完整首轮](soundness/G29.json) · [最终判决](rechecks/G29.json)


## G30 · 概率交换导数与成对真实回报梯度

**保留角色：** 概率交换/成对估计支撑；**机械结论：** CHECK 7/10。

**原有构造：** 同一完整h与固定后续策略下，μa=E[R|h,a]；从b向a转移概率η，ΔJh=η(μa−μb)。独立同状态两分支的.5(Ri−Rj)(si−sj)可估计相应决策梯度。

**明确排除的强保证：** 不按结果挑配对，保留历史访问权重；共享网络一次更新不保证只移动一个状态的概率；本项是估计/构造基准而非新优化器。

**决定性未知：** S2: whether same-history conditional return information is the limiting task credit path is unestablished by the allowed code/literature. S5: the quantitative visitation-weighted fraction of affected decisions/gradient and its relation to GOAL is unspecified. The supplemental material establishes classical identities, not either task-specific fact.

**主要疑点（验证器原文）：** The identity may be sound while the relevant histories carry too little usable conditional-return contrast for this object to address the task bottleneck.

**原文来源：**
- Q02.md:158–195 [supporting file retained locally]：μ_a-μ_b 与概率质量转移 ΔJ_h=η(μ_a-μ_b)
- Q02.md:225–249 [supporting file retained locally]：1/2(R_i-R_j)(s_i-s_j) 的无偏配对梯度

**独立分项证据：**
- S1=2：Full-history rollouts, per-branch mutable state and terminal task reward match the premises. The two classical identities are valid under fixed continuation and iid conditional sampling. Existing code need not implement this prospective construction. 来源：[project]/obs/src/_archive_probe_20261108/grpo_credit/easyr1_caption.py:188-213,231-254,282-299; [project]/obs/src/_archive_probe_20261108/grpo_credit/caption_contracts.py:147-165; arXiv:2310.00212v2 section 4.1
- S2=1：Source lacks an interior-history conditional-return branching comparison in this rollout branch, but already provides outcome-based relative credit. No supplied source or primary paper establishes that the missing conditional comparison, rather than exploration, conditional-success rarity or current normalization, is the limiting path in this task. No contradiction to the identities. 来源：[project]/obs/src/_archive_probe_20261108/grpo_credit/easyr1_caption.py:208-300; [project]/external/repos/EasyR1/verl/trainer/core_algos.py:199-216; arXiv:2402.14740v2 sections 2.3,3.1
- S3=2：P3O directly derives the symmetric pairwise score gradient, and k=2 RLOO yields the same estimator. These are comparable conditional language-generation settings; precedent supports mechanism validity without claiming visual-task training efficacy. 来源：https://arxiv.org/html/2310.00212v2 section 4.1 equations 3-6; https://arxiv.org/html/2402.14740v2 section 2.3
- S4=1：Independence/no outcome selection and fixed continuation rule out elementary pairing and control confounds. The claim contains no task-specific discriminating observation to separate exploration/conditioning/normalization explanations. Lack of separation is uncertainty, not an established superior alternative or 0. 来源：[project]/external/repos/EasyR1/verl/trainer/core_algos.py:199-216; [project]/external/repos/EasyR1/verl/workers/actor/dp_actor.py:272-288; arXiv:2402.14740v2 section 3.1
- S5=1：A conditional derivative and terminal-reward path are computable, but history visitation coverage, pairing rate and gradient share are unspecified. The crop cap cannot quantify task-relevant support. No quantitative negligible-share contradiction follows either. 来源：[project]/obs/src/_archive_probe_20261108/grpo_credit/easyr1_caption.py:188-213,216-254; [project]/external/repos/EasyR1/verl/workers/actor/dp_actor.py:237-288; [project]/obs/src/_archive_probe_20261108/grpo_credit/caption_contracts.py:147-165

[完整首轮](soundness/G30.json) · [最终判决](rechecks/G30.json)


## G31 · 真实结局差分监督的表示辅助头

**保留角色：** 结局差分表示辅助，备用；**机械结论：** CHECK 8/10。

**原有构造：** 可比自然分叉上，让小头u读取当前及此前视觉内容和历史，用[(ui−uj)−(Ri−Rj)]²训练结果相关表示；保留末端任务奖励。

**明确排除的强保证：** 若反传共享视觉编码器则增加表示学习目标；不把u当真步骤因果，不加为actor奖励；可学捷径，效果和覆盖未知。

**决定性未知：** S5 remains unresolved: a frozen source-level comparable-pair support definition and effective weighted gradient path into trainable shared visual parameters are absent. The supplemental excerpts establish a possible insertion path, not its quantitative share of task-relevant training.

**主要疑点（验证器原文）：** The supervised differences may mostly encode continuation noise or nonvisual shortcuts rather than task-relevant visual distinctions.

**原文来源：**
- Q01.md:183–197 [supporting file retained locally]：[(u_i-u_j)-(R_i-R_j)]²
- Q02.md:120–132 [supporting file retained locally]：(共同历史,实际行为差异,R_i-R_j) 的差分回归

**独立分项证据：**
- S1=2：Root states, complete-history multimodal prefixes and terminal outcomes exist; the proposal does not assert a current implementation. 来源：easyr1_caption.py:200-214,228-299; caption_contracts.py:147-167
- S2=2：The inspected update path exposes only outcome-GRPO policy/KL objectives, not a pairwise outcome-prediction head; a conditional shared-encoder loss therefore addresses a genuinely absent explicit outcome-representation supervision path. Existing policy gradients already indirectly supervise representations; claim is not credited as discovering their absence. 来源：core_algos.py:199-216; dp_actor.py:219-295
- S3=2：Return-based contrastive representation learning uses returns to train a representation auxiliary objective in visual RL. This directly supports the mechanism family, not exact squared-difference equivalence or VLM benefit. 来源：arXiv:2102.10960 abstract; arXiv:1611.05397 abstract
- S4=1：The prospective object specifies no discriminating test for shared-history irreducible continuation noise, shortcut learning or behavior-distribution confounding. These are unresolved alternatives, not concrete contradictions of its bounded representation-loss claim. 来源：G31 explicit_boundaries; arXiv:2204.00565 abstract; easyr1_caption.py:228-261
- S5=1：No source-level eligible-pair predicate/count, comparable-prefix occupancy, auxiliary loss coefficient or trainable shared-encoder specification is supplied. Existing response-token weighting quantifies policy updates only; crop cap cannot establish task-relevant pair coverage. 来源：G31 construction/explicit_boundaries; dp_actor.py:223-288; caption_env.py:108-131

[完整首轮](soundness/G31.json) · [最终判决](rechecks/G31.json)

