# 完整原始推导来源地图

用途：供确有本地文件访问的审阅环境回查。没有本地访问时，以[PROMPT](PROMPT.zh.md)中的自包含材料为输入，不声称已读取本表文件。

本表覆盖G01–G31；只列源文、跨度与提取对象，不给旧分数。跨度沿用既有覆盖提取，能定位原文，但不认证数学、实现或新颖性。旧标签属于历史，独立重审可重新排序。

## 先读关键完整推导

- [Group→Game和PBRS当前核心](../groundedness-20261109/CORE.zh.md)
- [精确补偿CV完整教学推导](../classical-objects-20261109/CONTROL_VARIATES_TUTORIAL.zh.md)
- [步骤信用手算与守恒反例](../classical-objects-20261109/STEP_CREDIT_EXAMPLE.zh.md)
- [原始CV Pro推导](../classical-objects-20261109/raw/01-control-variates.md)
- [原始PBRS Pro推导](../classical-objects-20261109/raw/02-potential-shaping.md)
- [原始VOC/计划/STOP推导](../classical-objects-20261109/raw/03-metareasoning.md)
- [原始Möbius/合法程序推导](../classical-objects-20261109/raw/04-mobius-credit.md)
- [原始ATMS推导](../classical-objects-20261109/raw/05-atms-consistency.md)
- [原始Doob推导](../classical-objects-20261109/raw/06-doob-step-credit.md)
- [后续Recall方法与质量要求](../methodology/2026-11-09_classical-theory-recall-playbook.zh.md)

## 现代证据与纠错

- [势函数/博弈现代近邻原报告](../cross-domain-evidence-pro-20261109/raw/01-potential.md)
- [信用分配跨领域原报告](../cross-domain-evidence-pro-20261109/raw/02-credit.md)
- [探索与停止跨领域原报告](../cross-domain-evidence-pro-20261109/raw/03-exploration.md)
- [观察更新跨领域原报告](../cross-domain-evidence-pro-20261109/raw/04-consistency.md)
- [原报告数值/版本校正](../cross-domain-evidence-pro-20261109/reviews/ERRATA.zh.md)
- Codex实际独立来源核读范围 [supporting file retained locally]

## G01–G31逐项原文定位

### G01｜Group→Game：相对效用的势博弈建模

- [2026-11-08_group-game-state-transitions.txt](../raw/2026-11-08_group-game-state-transitions.txt)，L96–L148：u_i=R_i-meanR；Ψ=(1-1/G)ΣR；单坐标差相等
- [2026-11-08_temporal-credit-evidence-graphs.txt](../raw/2026-11-08_temporal-credit-evidence-graphs.txt)，L251–L341：COMA固定他人动作反事实baseline及顺序后缀限制
- [2026-11-08_theory-to-estimator-identifiability.txt](../raw/2026-11-08_theory-to-estimator-identifiability.txt)，L31–L105：势博弈恒等式与U-statistic采样统计路线

### G02｜PBRS：沿历史势差的保持性构造

- [Q01.md](../analogy-pro-20261108/raw/Q01.md)，L203–L244：势差边界、LOO 系数、二值归一化特例、额外辅助梯度
- [R1-A.md](../analogy-pro-20261108/raw/R1-A.md)，L1193–L1325：归一化随机权重偏差；完整分解组中心抵消；势差边界
- [R1-A.report.md](../analogy-pro-20261108/raw/R1-A.report.md)，L533–L623：随机尺度、抵消与势差保证
- [R1-B.md](../analogy-pro-20261108/raw/R1-B.md)，L300–L343：总评分改善中心化=(1-2q0)(R_i-meanR)
- [R1-D.md](../analogy-pro-20261108/raw/R1-D.md)，L105–L143：零均值proxy仍有score梯度；组中心8/3反例；势差抵消
- [02-potential-shaping.md](../classical-objects-20261109/raw/02-potential-shaping.md)，L18–L85：折扣望远镜、终点边界、循环与动态时长
- [02-potential-shaping.md](../classical-objects-20261109/raw/02-potential-shaping.md)，L87–L125：VLM偏好→Bradley-Terry评分→有界终点零势→SAC重算奖励
- [02-potential-shaping.md](../classical-objects-20261109/raw/02-potential-shaping.md)，L127–L213：完整组优势逐样本相同；RTG历史baseline；两同题算例
- [02-potential-shaping.md](../classical-objects-20261109/raw/02-potential-shaping.md)，L215–L264：时间一致动态势、截断bootstrap、逐步clip破坏抵消；策略集可靠性边界
- [02-potential-shaping.md](../classical-objects-20261109/raw/02-potential-shaping.md)，L266–L302：w_it=R_i-LOO-[Φ(h_it)-Φ(h0)]
- [2026-11-08_decision-relevant-surrogates-value-equivalence.txt](../raw/2026-11-08_decision-relevant-surrogates-value-equivalence.txt)，L213–L294：历史势差；等价/重复/决定性新证据三诊断
- [2026-11-08_evidence-to-decision-capability-audit.txt](../raw/2026-11-08_evidence-to-decision-capability-audit.txt)，L188–L261：完整历史/可访问证据/决策表示；PBRS优势相同
- [2026-11-08_group-game-state-transitions.txt](../raw/2026-11-08_group-game-state-transitions.txt)，L150–L224：PBRS保留最优集合不能增加一致性独立偏好
- [2026-11-08_reliable-belief-updates-evidence-dependence.txt](../raw/2026-11-08_reliable-belief-updates-evidence-dependence.txt)，L257–L387：M=(E,B,C)、势差边界、四种诊断
- [2026-11-08_temporal-credit-evidence-graphs.txt](../raw/2026-11-08_temporal-credit-evidence-graphs.txt)，L76–L126：option三元组、SMDP δ with γ^Δ、宏势差
- [2026-11-08_theory-to-estimator-identifiability.txt](../raw/2026-11-08_theory-to-estimator-identifiability.txt)，L107–L177：E[Δ|h,a]=Q-V；终端可测望远镜；group/time/PBRS三参照

### G03｜COMA/差分回报：同决策条件的反事实参照

- [Q01.md](../analogy-pro-20261108/raw/Q01.md)，L91–L100：(R_i-b_-i(h)) score；匹配完整动作前历史
- [Q02.md](../analogy-pro-20261108/raw/Q02.md)，L158–L195：μ_a-μ_b 与概率质量转移 ΔJ_h=η(μ_a-μ_b)
- [Q02.md](../analogy-pro-20261108/raw/Q02.md)，L225–L249：1/2(R_i-R_j)(s_i-s_j) 的无偏配对梯度
- [R1-A.md](../analogy-pro-20261108/raw/R1-A.md)，L223–L285：结构方程 V_j=f_j(Pa_j,U_j), do 替换；来源/触发/必要性/先后四关系
- [R1-A.md](../analogy-pro-20261108/raw/R1-A.md)，L615–L687：b_it=f(H_it,D_-i)；score加权最优baseline与二阶矩误差
- [R1-A.report.md](../analogy-pro-20261108/raw/R1-A.report.md)，L65–L124：Blackwell随机核与SCM干预四关系
- [R1-A.report.md](../analogy-pro-20261108/raw/R1-A.report.md)，L264–L310：条件peer baseline和score加权最优参照
- [R2-A.md](../analogy-pro-20261108/raw/R2-A.md)，L209–L291：动作价值/输入必要性/观察揭示/修复四对象；XOR四种不同分配
- [01-control-variates.md](../classical-objects-20261109/raw/01-control-variates.md)，L344–L397：动作噪声+后续随机性方差；R=LD vs LDV识别反例
- [2026-11-08_temporal-credit-evidence-graphs.txt](../raw/2026-11-08_temporal-credit-evidence-graphs.txt)，L251–L341：COMA固定他人动作反事实baseline及顺序后缀限制
- [2026-11-08_theory-to-estimator-identifiability.txt](../raw/2026-11-08_theory-to-estimator-identifiability.txt)，L215–L291：相似历史奖励差vs同状态受控动作价值；可识别性条件

### G04｜U-statistics/LOO：对称组比较的估计结构

- [Q01.md](../analogy-pro-20261108/raw/Q01.md)，L20–L83：悬浮节点 b=mean(R), I_i=R_i-b；平移/尺度/离群/同分算例
- [Q01.md](../analogy-pro-20261108/raw/Q01.md)，L122–L181：指数选择导数=经验 Cov(R,f)；共享历史动作 score 抵消与子集 (m/G)(meanR_B-meanR)
- [Q01.md](../analogy-pro-20261108/raw/Q01.md)，L203–L244：势差边界、LOO 系数、二值归一化特例、额外辅助梯度
- [Q02.md](../analogy-pro-20261108/raw/Q02.md)，L20–L118：C_i-C_j=R_i-R_j；Var(R|h)=动作差异+结果噪声
- [Q02.md](../analogy-pro-20261108/raw/Q02.md)，L225–L249：1/2(R_i-R_j)(s_i-s_j) 的无偏配对梯度
- [Q02.md](../analogy-pro-20261108/raw/Q02.md)，L255–L281：成对差仅G-1自由度；环和0不认证可靠；停止梯度不消除统计路径
- [R1-A.md](../analogy-pro-20261108/raw/R1-A.md)，L63–L113：对称核 U_G 的组合平均
- [R1-A.md](../analogy-pro-20261108/raw/R1-A.md)，L379–L611：对称pair核=LOO；(G-1)/G；Hoeffding方差、真实相关c项；G=3手算
- [R1-A.md](../analogy-pro-20261108/raw/R1-A.md)，L1193–L1325：归一化随机权重偏差；完整分解组中心抵消；势差边界
- [R1-A.report.md](../analogy-pro-20261108/raw/R1-A.report.md)，L27–L63：U-statistics与条件投影
- [R1-A.report.md](../analogy-pro-20261108/raw/R1-A.report.md)，L168–L262：LOO等价、方差、c项、G=3
- [R1-A.report.md](../analogy-pro-20261108/raw/R1-A.report.md)，L533–L623：随机尺度、抵消与势差保证
- [R2-A.md](../analogy-pro-20261108/raw/R2-A.md)，L9–L205：LOO等价、合法信息集、泄漏η偏差、整组控制项协方差、再次中心1/8反例
- [01-control-variates.md](../classical-objects-20261109/raw/01-control-variates.md)，L232–L342：LOO系数、q与b组合、整轨迹排除、std/clip/长度非线性
- [04-mobius-credit.md](../classical-objects-20261109/raw/04-mobius-credit.md)，L273–L362：相同完整日志三价值模型；组优势不补信息；平分未来奖RTG偏一半
- [06-doob-step-credit.md](../classical-objects-20261109/raw/06-doob-step-credit.md)，L245–L308：LOO不是鞅创新；G=4二值std c4(p)；长度/clip
- [2026-11-08_theory-to-estimator-identifiability.txt](../raw/2026-11-08_theory-to-estimator-identifiability.txt)，L31–L105：势博弈恒等式与U-statistic采样统计路线

### G05｜Doob/GAE/条件baseline：动作与观察对齐

- [Q01.md](../analogy-pro-20261108/raw/Q01.md)，L91–L100：(R_i-b_-i(h)) score；匹配完整动作前历史
- [R1-A.md](../analogy-pro-20261108/raw/R1-A.md)，L117–L171：递增过滤 M_k=E[R|F_k], D_k=M_k-M_{k-1}
- [R1-A.md](../analogy-pro-20261108/raw/R1-A.md)，L615–L687：b_it=f(H_it,D_-i)；score加权最优baseline与二阶矩误差
- [R1-A.md](../analogy-pro-20261108/raw/R1-A.md)，L691–L932：F^-⊂F^a⊂F^+；D^a=Q-V，D^o=V^+-Q；确定crop D^o=0
- [R1-A.md](../analogy-pro-20261108/raw/R1-A.md)，L934–L1005：守恒但偏差0.05算例；XOR揭示顺序改变增量归属
- [R1-A.md](../analogy-pro-20261108/raw/R1-A.md)，L1009–L1127：局部误差ΣE[s e^+]；λ插值/Rao-Blackwell单步方差；尾残差 R-Mhat
- [R1-A.md](../analogy-pro-20261108/raw/R1-A.md)，L1131–L1189：块score求和样本恒等式；停止边界投影仅保期望
- [R1-A.report.md](../analogy-pro-20261108/raw/R1-A.report.md)，L27–L63：U-statistics与条件投影
- [R1-A.report.md](../analogy-pro-20261108/raw/R1-A.report.md)，L264–L310：条件peer baseline和score加权最优参照
- [R1-A.report.md](../analogy-pro-20261108/raw/R1-A.report.md)，L312–L448：动作观察投影、确定crop与XOR/偏差算例
- [R1-A.report.md](../analogy-pro-20261108/raw/R1-A.report.md)，L450–L531：误差插值、终端残差、预测损失与块合成
- [R1-B.md](../analogy-pro-20261108/raw/R1-B.md)，L167–L201：评分改善=条件预测增量平方+旧误差平方-新误差平方
- [R1-B.md](../analogy-pro-20261108/raw/R1-B.md)，L205–L296：有限继续向量；ε+2η；信息/当前policy/预算三种可比性
- [R2-A.md](../analogy-pro-20261108/raw/R2-A.md)，L9–L205：LOO等价、合法信息集、泄漏η偏差、整组控制项协方差、再次中心1/8反例
- [R2-A.md](../analogy-pro-20261108/raw/R2-A.md)，L209–L291：动作价值/输入必要性/观察揭示/修复四对象；XOR四种不同分配
- [R2-A.md](../analogy-pro-20261108/raw/R2-A.md)，L295–L428：串到语义命令边缘化、完整score、停止时刻、长度目标；即时互补增量漏梯度
- [R2-A.md](../analogy-pro-20261108/raw/R2-A.md)，L432–L462：整组控制系数α*=E[g0ᵀC]/E||C||²及估计代价
- [R2-B.md](../analogy-pro-20261108/raw/R2-B.md)，L219–L371：Brier误差拆分、工具/计算/头更新三界面、policy漂移公式、奖励失败反例
- [R2-C.md](../analogy-pro-20261108/raw/R2-C.md)，L7–L254：中断初稿：合法三节点偏序与随机门控梯度、守恒RTG反例
- [R2-C.md](../analogy-pro-20261108/raw/R2-C.md)，L386–L552：同policy门控梯度、五权重、未来分账RTG偏差、真实M增量
- [R2-D.md](../analogy-pro-20261108/raw/R2-D.md)，L35–L152：答案/报告双参数零均值反例；score正交三充分入口
- [02-potential-shaping.md](../classical-objects-20261109/raw/02-potential-shaping.md)，L127–L213：完整组优势逐样本相同；RTG历史baseline；两同题算例
- [02-potential-shaping.md](../classical-objects-20261109/raw/02-potential-shaping.md)，L266–L302：w_it=R_i-LOO-[Φ(h_it)-Φ(h0)]
- [03-metareasoning.md](../classical-objects-20261109/raw/03-metareasoning.md)，L299–L323：qSTOP动作前合法baseline
- [06-doob-step-credit.md](../classical-objects-20261109/raw/06-doob-step-credit.md)，L7–L97：真实条件期望过滤、八分支三阶段鞅算例
- [06-doob-step-credit.md](../classical-objects-20261109/raw/06-doob-step-credit.md)，L99–L243：动作/返回/交付/推理/评测时序；score与创新配对；观察项零
- [06-doob-step-credit.md](../classical-objects-20261109/raw/06-doob-step-credit.md)，L245–L308：LOO不是鞅创新；G=4二值std c4(p)；长度/clip
- [06-doob-step-credit.md](../classical-objects-20261109/raw/06-doob-step-credit.md)，L310–L367：近似M反向梯度；终端残差恢复R-Mhat前项
- [06-doob-step-credit.md](../classical-objects-20261109/raw/06-doob-step-credit.md)，L369–L409：αLOO+(1-α)旧头合法baseline及成本
- [2026-11-08_temporal-credit-evidence-graphs.txt](../raw/2026-11-08_temporal-credit-evidence-graphs.txt)，L18–L74：δ=r+γV′-V；GAE尾和Σ(γλ)^lδ
- [2026-11-08_theory-to-estimator-identifiability.txt](../raw/2026-11-08_theory-to-estimator-identifiability.txt)，L107–L177：E[Δ|h,a]=Q-V；终端可测望远镜；group/time/PBRS三参照

### G06｜RUDDER式回报重分配

- [R1-A.md](../analogy-pro-20261108/raw/R1-A.md)，L934–L1005：守恒但偏差0.05算例；XOR揭示顺序改变增量归属
- [R1-A.report.md](../analogy-pro-20261108/raw/R1-A.report.md)，L312–L448：动作观察投影、确定crop与XOR/偏差算例
- [R2-A.md](../analogy-pro-20261108/raw/R2-A.md)，L295–L428：串到语义命令边缘化、完整score、停止时刻、长度目标；即时互补增量漏梯度
- [R2-C.md](../analogy-pro-20261108/raw/R2-C.md)，L386–L552：同policy门控梯度、五权重、未来分账RTG偏差、真实M增量
- [04-mobius-credit.md](../classical-objects-20261109/raw/04-mobius-credit.md)，L273–L362：相同完整日志三价值模型；组优势不补信息；平分未来奖RTG偏一半
- [06-doob-step-credit.md](../classical-objects-20261109/raw/06-doob-step-credit.md)，L310–L367：近似M反向梯度；终端残差恢复R-Mhat前项
- [2026-11-08_temporal-credit-evidence-graphs.txt](../raw/2026-11-08_temporal-credit-evidence-graphs.txt)，L128–L208：回报预测差+边界校正；时间/来源/因果边三分；TVT记忆关联
- [2026-11-08_theory-to-estimator-identifiability.txt](../raw/2026-11-08_theory-to-estimator-identifiability.txt)，L107–L177：E[Δ|h,a]=Q-V；终端可测望远镜；group/time/PBRS三参照

### G07｜精确补偿的动作相关控制变量

- [R2-A.md](../analogy-pro-20261108/raw/R2-A.md)，L464–L514：动作相关q精确补偿、误差方差、二元退化/三元非共线、完整支持
- [R2-D.md](../analogy-pro-20261108/raw/R2-D.md)，L35–L152：答案/报告双参数零均值反例；score正交三充分入口
- [01-control-variates.md](../classical-objects-20261109/raw/01-control-variates.md)，L9–L64：X-q+E q的均值及Cov方差条件
- [01-control-variates.md](../classical-objects-20261109/raw/01-control-variates.md)，L66–L230：s(R-q)+E[sq]；三动作算例；二元退化；参数梯度最优系数
- [01-control-variates.md](../classical-objects-20261109/raw/01-control-variates.md)，L232–L342：LOO系数、q与b组合、整轨迹排除、std/clip/长度非线性
- [01-control-variates.md](../classical-objects-20261109/raw/01-control-variates.md)，L344–L397：动作噪声+后续随机性方差；R=LD vs LDV识别反例
- [01-control-variates.md](../classical-objects-20261109/raw/01-control-variates.md)，L399–L492：词表穷尽类别q=u_class；∇ΣP_k u_k精确补偿surrogate
- [01-control-variates.md](../classical-objects-20261109/raw/01-control-variates.md)，L494–L558：完整支持、匹配采样分布、top-k一致截断qK；Q-Prop线性可积分代理

### G08｜Options/SMDP：工具决定的时间颗粒度

- [R1-A.md](../analogy-pro-20261108/raw/R1-A.md)，L289–L342：option=(I,π,β) 与持续时长 K 的累计奖/γ^K bootstrap
- [R1-A.md](../analogy-pro-20261108/raw/R1-A.md)，L1131–L1189：块score求和样本恒等式；停止边界投影仅保期望
- [R1-A.report.md](../analogy-pro-20261108/raw/R1-A.report.md)，L126–L166：options/SMDP及完整轨迹score
- [R1-A.report.md](../analogy-pro-20261108/raw/R1-A.report.md)，L450–L531：误差插值、终端残差、预测损失与块合成
- [R2-A.md](../analogy-pro-20261108/raw/R2-A.md)，L295–L428：串到语义命令边缘化、完整score、停止时刻、长度目标；即时互补增量漏梯度
- [R2-C.md](../analogy-pro-20261108/raw/R2-C.md)，L7–L254：中断初稿：合法三节点偏序与随机门控梯度、守恒RTG反例
- [R2-C.md](../analogy-pro-20261108/raw/R2-C.md)，L386–L552：同policy门控梯度、五权重、未来分账RTG偏差、真实M增量
- [2026-11-08_temporal-credit-evidence-graphs.txt](../raw/2026-11-08_temporal-credit-evidence-graphs.txt)，L76–L126：option三元组、SMDP δ with γ^Δ、宏势差

### G09｜合法程序偏序上的Möbius/合作博弈交互

- [R1-C.md](../analogy-pro-20261108/raw/R1-C.md)，L16–L76：Möbius累计反演、预算Bellman、Chernoff max-min KL、同更新估值器VOC
- [R1-C.md](../analogy-pro-20261108/raw/R1-C.md)，L80–L189：合法F_h(S)、四格交互、XOR互补、4η误差与均分约定
- [R2-C.md](../analogy-pro-20261108/raw/R2-C.md)，L7–L254：中断初稿：合法三节点偏序与随机门控梯度、守恒RTG反例
- [R2-C.md](../analogy-pro-20261108/raw/R2-C.md)，L256–L382：重启完整版：合法五节点域、Boolean局部方格与链、未知F(v)
- [04-mobius-credit.md](../classical-objects-20261109/raw/04-mobius-credit.md)，L3–L79：五元素整除偏序ζ逆μ；显式可逆矩阵
- [04-mobius-credit.md](../classical-objects-20261109/raw/04-mobius-credit.md)，L81–L195：order ideals五节点、交换语义、完整F表、条件重复d=-.6
- [04-mobius-credit.md](../classical-objects-20261109/raw/04-mobius-credit.md)，L197–L271：束系数唯一/动作分配不唯一；Max(I)局部方块公式
- [04-mobius-credit.md](../classical-objects-20261109/raw/04-mobius-credit.md)，L273–L362：相同完整日志三价值模型；组优势不补信息；平分未来奖RTG偏一半
- [04-mobius-credit.md](../classical-objects-20261109/raw/04-mobius-credit.md)，L364–L439：O(K2^w)候选角点查询与2^kε误差
- [2026-11-08_theory-to-estimator-identifiability.txt](../raw/2026-11-08_theory-to-estimator-identifiability.txt)，L178–L214：Shapley加权联盟边际公式；合法coalition干预要求

### G10｜VOC/预算Bellman：STOP与条件短计划

- [R1-A.md](../analogy-pro-20261108/raw/R1-A.md)，L175–L219：状态无关随机退化核 P_W=P_Z K；最优风险不增
- [R1-A.report.md](../analogy-pro-20261108/raw/R1-A.report.md)，L65–L124：Blackwell随机核与SCM干预四关系
- [R1-C.md](../analogy-pro-20261108/raw/R1-C.md)，L16–L76：Möbius累计反演、预算Bellman、Chernoff max-min KL、同更新估值器VOC
- [R1-C.md](../analogy-pro-20261108/raw/R1-C.md)，L193–L294：状态(E,m,H,b)预算递推；.9→.5→.9、条件计划.972/1.18
- [R1-C.md](../analogy-pro-20261108/raw/R1-C.md)，L296–L360：有限计划Q/C头；优势误差2ε+cδ；标签和末奖成本
- [R2-A.md](../analogy-pro-20261108/raw/R2-A.md)，L209–L291：动作价值/输入必要性/观察揭示/修复四对象；XOR四种不同分配
- [R2-C.md](../analogy-pro-20261108/raw/R2-C.md)，L556–L688：完整/部分计算VOC；.972条件计划；硬预算与成本目标
- [R2-C.md](../analogy-pro-20261108/raw/R2-C.md)，L690–L744：优势误差ε+ε0+λδ；候选遗漏Ω+2E；max乐观偏差
- [R2-C.md](../analogy-pro-20261108/raw/R2-C.md)，L748–L787：J_route=Σρψ(k|h)E[R-λC|κk]；scoreρ乘真实末奖
- [R2-C.md](../analogy-pro-20261108/raw/R2-C.md)，L789–L842：STOP实际结算、替代后缀差、假设提案、fallback与覆盖
- [03-metareasoning.md](../classical-objects-20261109/raw/03-metareasoning.md)，L19–L50：实际基础回答器v0与完整条件计划VOC
- [03-metareasoning.md](../classical-objects-20261109/raw/03-metareasoning.md)，L54–L198：固定G/W、失败fallback；定位单步净负而完整计划VOC=.11；增熵纠错
- [03-metareasoning.md](../classical-objects-20261109/raw/03-metareasoning.md)，L200–L233：冻结VLM三计划router；只对所选真实末奖训练小头
- [03-metareasoning.md](../classical-objects-20261109/raw/03-metareasoning.md)，L235–L297：δcover+δfeature+2ε与STOP误差边界、forward账目
- [03-metareasoning.md](../classical-objects-20261109/raw/03-metareasoning.md)，L299–L323：qSTOP动作前合法baseline
- [2026-11-08_cost-aware-exploration-voi.txt](../raw/2026-11-08_cost-aware-exploration-voi.txt)，L27–L81：NetVOI=E Vanswer(h+obs)-Vanswer(h)-λC；myopic停止
- [2026-11-08_cost-aware-exploration-voi.txt](../raw/2026-11-08_cost-aware-exploration-voi.txt)，L226–L293：硬/期望预算目标区别；猜对vs证据利用诊断

### G11｜Chernoff/主动实验：暂定假设用于选判别观察

- [R1-C.md](../analogy-pro-20261108/raw/R1-C.md)，L16–L76：Möbius累计反演、预算Bellman、Chernoff max-min KL、同更新估值器VOC
- [R1-C.md](../analogy-pro-20261108/raw/R1-C.md)，L193–L294：状态(E,m,H,b)预算递推；.9→.5→.9、条件计划.972/1.18
- [R2-C.md](../analogy-pro-20261108/raw/R2-C.md)，L789–L842：STOP实际结算、替代后缀差、假设提案、fallback与覆盖
- [03-metareasoning.md](../classical-objects-20261109/raw/03-metareasoning.md)，L54–L198：固定G/W、失败fallback；定位单步净负而完整计划VOC=.11；增熵纠错
- [2026-11-08_cost-aware-exploration-voi.txt](../raw/2026-11-08_cost-aware-exploration-voi.txt)，L118–L224：暂定假设→缺口→判别观察→末奖；Hints/Skills/轨迹蒸馏分层

### G12｜POMDP/Bayesian filtering：可修订的信息状态

- [R1-A.md](../analogy-pro-20261108/raw/R1-A.md)，L175–L219：状态无关随机退化核 P_W=P_Z K；最优风险不增
- [R1-A.md](../analogy-pro-20261108/raw/R1-A.md)，L691–L932：F^-⊂F^a⊂F^+；D^a=Q-V，D^o=V^+-Q；确定crop D^o=0
- [R1-A.report.md](../analogy-pro-20261108/raw/R1-A.report.md)，L65–L124：Blackwell随机核与SCM干预四关系
- [R1-A.report.md](../analogy-pro-20261108/raw/R1-A.report.md)，L312–L448：动作观察投影、确定crop与XOR/偏差算例
- [R1-B.md](../analogy-pro-20261108/raw/R1-B.md)，L95–L165：条件似然比、精确alias幂等；4与4³赔率例；同源新细节可反证
- [R2-B.md](../analogy-pro-20261108/raw/R2-B.md)，L7–L106：载荷/访问/解释/决策四层；alias、同源细节、重算；Γ幂等
- [06-doob-step-credit.md](../classical-objects-20261109/raw/06-doob-step-credit.md)，L99–L243：动作/返回/交付/推理/评测时序；score与创新配对；观察项零
- [2026-11-08_decision-relevant-surrogates-value-equivalence.txt](../raw/2026-11-08_decision-relevant-surrogates-value-equivalence.txt)，L61–L109：b′=Uθ(b,a,o)；重复稳定与反证修订规范
- [2026-11-08_group-game-state-transitions.txt](../raw/2026-11-08_group-game-state-transitions.txt)，L5–L94：时间t×轨迹i与实际信息状态
- [2026-11-08_reliable-belief-updates-evidence-dependence.txt](../raw/2026-11-08_reliable-belief-updates-evidence-dependence.txt)，L43–L71：保留历史的条件Bayes更新
- [2026-11-08_reliable-belief-updates-evidence-dependence.txt](../raw/2026-11-08_reliable-belief-updates-evidence-dependence.txt)，L257–L387：M=(E,B,C)、势差边界、四种诊断
- [2026-11-08_temporal-credit-evidence-graphs.txt](../raw/2026-11-08_temporal-credit-evidence-graphs.txt)，L210–L249：belief与历史压缩状态的充分性

### G13｜概率图/来源相关：避免重复证据计数

- [R1-B.md](../analogy-pro-20261108/raw/R1-B.md)，L17–L44：团树分隔集除重；ATMS最小一致支持集
- [R1-B.md](../analogy-pro-20261108/raw/R1-B.md)，L95–L165：条件似然比、精确alias幂等；4与4³赔率例；同源新细节可反证
- [R2-B.md](../analogy-pro-20261108/raw/R2-B.md)，L7–L106：载荷/访问/解释/决策四层；alias、同源细节、重算；Γ幂等
- [05-atms-consistency.md](../classical-objects-20261109/raw/05-atms-consistency.md)，L107–L148：typed scope与来源门/读法门；同字节不同语境；同源重算
- [2026-11-08_decision-relevant-surrogates-value-equivalence.txt](../raw/2026-11-08_decision-relevant-surrogates-value-equivalence.txt)，L61–L109：b′=Uθ(b,a,o)；重复稳定与反证修订规范
- [2026-11-08_decision-relevant-surrogates-value-equivalence.txt](../raw/2026-11-08_decision-relevant-surrogates-value-equivalence.txt)，L213–L294：历史势差；等价/重复/决定性新证据三诊断
- [2026-11-08_reliable-belief-updates-evidence-dependence.txt](../raw/2026-11-08_reliable-belief-updates-evidence-dependence.txt)，L117–L171：同一LR=3重复误乘27；条件互信息与同源细节
- [2026-11-08_reliable-belief-updates-evidence-dependence.txt](../raw/2026-11-08_reliable-belief-updates-evidence-dependence.txt)，L257–L387：M=(E,B,C)、势差边界、四种诊断

### G14｜ATMS/AGM：支持、撤回与局部纠错

- [R1-B.md](../analogy-pro-20261108/raw/R1-B.md)，L17–L44：团树分隔集除重；ATMS最小一致支持集
- [R2-B.md](../analogy-pro-20261108/raw/R2-B.md)，L110–L215：小型ATMS多支持、nogood、撤回vs否定、截断不完整、KV影响
- [R2-B.md](../analogy-pro-20261108/raw/R2-B.md)，L503–L517：两轻量构造的成本/保证和Harness归属
- [05-atms-consistency.md](../classical-objects-20261109/raw/05-atms-consistency.md)，L7–L105：assumption/label/environment/nogood；全局标签与当前context；8分支更新表
- [05-atms-consistency.md](../classical-objects-20261109/raw/05-atms-consistency.md)，L107–L148：typed scope与来源门/读法门；同字节不同语境；同源重算
- [05-atms-consistency.md](../classical-objects-20261109/raw/05-atms-consistency.md)，L150–L218：增量环境传播、指数爆炸、完整环境截断、当前context前向闭包
- [05-atms-consistency.md](../classical-objects-20261109/raw/05-atms-consistency.md)，L220–L234：重建实际输入/KV；PS+S(S+1)/2与KV字节式
- [05-atms-consistency.md](../classical-objects-20261109/raw/05-atms-consistency.md)，L236–L280：结构信号、A′=A+λ(s-means)、R=(0,0)反例
- [2026-11-08_reliable-belief-updates-evidence-dependence.txt](../raw/2026-11-08_reliable-belief-updates-evidence-dependence.txt)，L73–L115：AGM收缩修订与最小改变原则
- [2026-11-08_reliable-belief-updates-evidence-dependence.txt](../raw/2026-11-08_reliable-belief-updates-evidence-dependence.txt)，L257–L387：M=(E,B,C)、势差边界、四种诊断

### G15｜SLAM/几何约束：跨视图对应一致性

- [2026-11-08_decision-relevant-surrogates-value-equivalence.txt](../raw/2026-11-08_decision-relevant-surrogates-value-equivalence.txt)，L162–L212：SPR潜在自预测方向；已知T(x,c)无需学像素；结构/语义分账
- [2026-11-08_reliable-belief-updates-evidence-dependence.txt](../raw/2026-11-08_reliable-belief-updates-evidence-dependence.txt)，L173–L213：crop坐标/变换/source与引用链的确定性几何检查

### G16｜SPRT/选择性预测：不确定时再观察或拒答

- [2026-11-08_reliable-belief-updates-evidence-dependence.txt](../raw/2026-11-08_reliable-belief-updates-evidence-dependence.txt)，L217–L255：序贯log LR停止、拒答选项与观测条件

### G17｜PSR/Value Equivalence：有限继续测试的可比状态

- [R1-B.md](../analogy-pro-20261108/raw/R1-B.md)，L46–L91：Brier适当性；PSR受控测试；MDP动作闭合同质分区
- [R1-B.md](../analogy-pro-20261108/raw/R1-B.md)，L205–L296：有限继续向量；ε+2η；信息/当前policy/预算三种可比性
- [R2-B.md](../analogy-pro-20261108/raw/R2-B.md)，L375–L499：受控reward测试、ε+2η值差、2η+2ε迁移遗憾、m=1反例、选择偏差
- [R2-B.md](../analogy-pro-20261108/raw/R2-B.md)，L503–L517：两轻量构造的成本/保证和Harness归属
- [R2-D.md](../analogy-pro-20261108/raw/R2-D.md)，L333–L504：B=N+Dcomp+Dfit；IPW覆盖；漂移L2三角；actor利用Uq选择界
- [2026-11-08_decision-relevant-surrogates-value-equivalence.txt](../raw/2026-11-08_decision-relevant-surrogates-value-equivalence.txt)，L110–L161：指定策略/价值函数Bellman等价；相关Q(h,a)近似
- [2026-11-08_decision-relevant-surrogates-value-equivalence.txt](../raw/2026-11-08_decision-relevant-surrogates-value-equivalence.txt)，L213–L294：历史势差；等价/重复/决定性新证据三诊断
- [2026-11-08_theory-to-estimator-identifiability.txt](../raw/2026-11-08_theory-to-estimator-identifiability.txt)，L215–L291：相似历史奖励差vs同状态受控动作价值；可识别性条件

### G18｜适当评分/Brier：可纠错的预测评价

- [R1-A.md](../analogy-pro-20261108/raw/R1-A.md)，L1009–L1127：局部误差ΣE[s e^+]；λ插值/Rao-Blackwell单步方差；尾残差 R-Mhat
- [R1-A.report.md](../analogy-pro-20261108/raw/R1-A.report.md)，L450–L531：误差插值、终端残差、预测损失与块合成
- [R1-B.md](../analogy-pro-20261108/raw/R1-B.md)，L46–L91：Brier适当性；PSR受控测试；MDP动作闭合同质分区
- [R1-B.md](../analogy-pro-20261108/raw/R1-B.md)，L167–L201：评分改善=条件预测增量平方+旧误差平方-新误差平方
- [R1-B.md](../analogy-pro-20261108/raw/R1-B.md)，L300–L343：总评分改善中心化=(1-2q0)(R_i-meanR)
- [R1-D.md](../analogy-pro-20261108/raw/R1-D.md)，L239–L329：程序条件IB、Brier噪声+D2；sqrt(2mD2)选择界；可预测失败反例
- [R2-A.md](../analogy-pro-20261108/raw/R2-A.md)，L516–L548：共享主干额外预测损失与独立头区别
- [R2-B.md](../analogy-pro-20261108/raw/R2-B.md)，L219–L371：Brier误差拆分、工具/计算/头更新三界面、policy漂移公式、奖励失败反例
- [R2-D.md](../analogy-pro-20261108/raw/R2-D.md)，L333–L504：B=N+Dcomp+Dfit；IPW覆盖；漂移L2三角；actor利用Uq选择界

### G19｜信息瓶颈/有限结果surrogate：只建模决策所需

- [R1-C.md](../analogy-pro-20261108/raw/R1-C.md)，L296–L360：有限计划Q/C头；优势误差2ε+cδ；标签和末奖成本
- [R1-D.md](../analogy-pro-20261108/raw/R1-D.md)，L68–L101：指定度量自然梯度；IB任务条件KL失真
- [R1-D.md](../analogy-pro-20261108/raw/R1-D.md)，L239–L329：程序条件IB、Brier噪声+D2；sqrt(2mD2)选择界；可预测失败反例
- [R2-A.md](../analogy-pro-20261108/raw/R2-A.md)，L516–L548：共享主干额外预测损失与独立头区别
- [R2-C.md](../analogy-pro-20261108/raw/R2-C.md)，L690–L744：优势误差ε+ε0+λδ；候选遗漏Ω+2E；max乐观偏差
- [R2-D.md](../analogy-pro-20261108/raw/R2-D.md)，L333–L504：B=N+Dcomp+Dfit；IPW覆盖；漂移L2三角；actor利用Uq选择界
- [03-metareasoning.md](../classical-objects-20261109/raw/03-metareasoning.md)，L235–L297：δcover+δfeature+2ε与STOP误差边界、forward账目
- [2026-11-08_decision-relevant-surrogates-value-equivalence.txt](../raw/2026-11-08_decision-relevant-surrogates-value-equivalence.txt)，L110–L161：指定策略/价值函数Bellman等价；相关Q(h,a)近似
- [2026-11-08_decision-relevant-surrogates-value-equivalence.txt](../raw/2026-11-08_decision-relevant-surrogates-value-equivalence.txt)，L162–L212：SPR潜在自预测方向；已知T(x,c)无需学像素；结构/语义分账

### G20｜可微surrogate/BPTT替代工具RL梯度

- [2026-11-08_decision-relevant-surrogates-value-equivalence.txt](../raw/2026-11-08_decision-relevant-surrogates-value-equivalence.txt)，L13–L60：模型内BPTT联想、离散工具需要可微路径/估计器

### G21｜Fisher/噪声度量：辅助量改变更新几何

- [R1-D.md](../analogy-pro-20261108/raw/R1-D.md)，L68–L101：指定度量自然梯度；IB任务条件KL失真
- [R1-D.md](../analogy-pro-20261108/raw/R1-D.md)，L147–L235：P=(I+λuuᵀ)^-1、平滑性改善下界、低秩公式
- [R2-D.md](../analogy-pro-20261108/raw/R2-D.md)，L1–L33：修正 R1 辅助损失负号 g-2u；任意uuᵀ降为诊断
- [R2-D.md](../analogy-pro-20261108/raw/R2-D.md)，L156–L293：谱界mI≤P≤I、共同冻结改善界、同批相关b项、按题重标反例
- [R2-D.md](../analogy-pro-20261108/raw/R2-D.md)，L295–L329：同题独立梯度差外积估Σ；score Fisher的KL二阶式
- [R2-D.md](../analogy-pro-20261108/raw/R2-D.md)，L508–L574：访问/编码/解码类别/利用损失四项；J(θ,η)归属分解

### G22｜多任务契约/激励：辅助信号何时改变目标

- [Q01.md](../analogy-pro-20261108/raw/Q01.md)，L203–L244：势差边界、LOO 系数、二值归一化特例、额外辅助梯度
- [Q02.md](../analogy-pro-20261108/raw/Q02.md)，L255–L281：成对差仅G-1自由度；环和0不认证可靠；停止梯度不消除统计路径
- [R1-A.md](../analogy-pro-20261108/raw/R1-A.md)，L1193–L1325：归一化随机权重偏差；完整分解组中心抵消；势差边界
- [R1-A.report.md](../analogy-pro-20261108/raw/R1-A.report.md)，L533–L623：随机尺度、抵消与势差保证
- [R1-B.md](../analogy-pro-20261108/raw/R1-B.md)，L300–L343：总评分改善中心化=(1-2q0)(R_i-meanR)
- [R1-D.md](../analogy-pro-20261108/raw/R1-D.md)，L16–L66：监测充分性、向量努力激励；闭环创新正交/可辨识矩
- [R1-D.md](../analogy-pro-20261108/raw/R1-D.md)，L105–L143：零均值proxy仍有score梯度；组中心8/3反例；势差抵消
- [R2-A.md](../analogy-pro-20261108/raw/R2-A.md)，L516–L548：共享主干额外预测损失与独立头区别
- [R2-B.md](../analogy-pro-20261108/raw/R2-B.md)，L219–L371：Brier误差拆分、工具/计算/头更新三界面、policy漂移公式、奖励失败反例
- [R2-D.md](../analogy-pro-20261108/raw/R2-D.md)，L35–L152：答案/报告双参数零均值反例；score正交三充分入口
- [02-potential-shaping.md](../classical-objects-20261109/raw/02-potential-shaping.md)，L215–L264：时间一致动态势、截断bootstrap、逐步clip破坏抵消；策略集可靠性边界
- [05-atms-consistency.md](../classical-objects-20261109/raw/05-atms-consistency.md)，L236–L280：结构信号、A′=A+λ(s-means)、R=(0,0)反例
- [2026-11-08_cost-aware-exploration-voi.txt](../raw/2026-11-08_cost-aware-exploration-voi.txt)，L226–L293：硬/期望预算目标区别；猜对vs证据利用诊断
- [2026-11-08_group-game-state-transitions.txt](../raw/2026-11-08_group-game-state-transitions.txt)，L150–L224：PBRS保留最优集合不能增加一致性独立偏好

### G23｜闭环辨识：区分策略选择与观测真实作用

- [R1-A.md](../analogy-pro-20261108/raw/R1-A.md)，L223–L285：结构方程 V_j=f_j(Pa_j,U_j), do 替换；来源/触发/必要性/先后四关系
- [R1-A.report.md](../analogy-pro-20261108/raw/R1-A.report.md)，L65–L124：Blackwell随机核与SCM干预四关系
- [R1-D.md](../analogy-pro-20261108/raw/R1-D.md)，L16–L66：监测充分性、向量努力激励；闭环创新正交/可辨识矩
- [R1-D.md](../analogy-pro-20261108/raw/R1-D.md)，L333–L390：闭环零拟合错误斜率；L→开放→编码→决策；J(θ,H)分解
- [R2-B.md](../analogy-pro-20261108/raw/R2-B.md)，L110–L215：小型ATMS多支持、nogood、撤回vs否定、截断不完整、KV影响
- [01-control-variates.md](../classical-objects-20261109/raw/01-control-variates.md)，L344–L397：动作噪声+后续随机性方差；R=LD vs LDV识别反例
- [2026-11-08_evidence-to-decision-capability-audit.txt](../raw/2026-11-08_evidence-to-decision-capability-audit.txt)，L263–L346：潜在工具结果平均效果=救援-损害
- [2026-11-08_temporal-credit-evidence-graphs.txt](../raw/2026-11-08_temporal-credit-evidence-graphs.txt)，L128–L208：回报预测差+边界校正；时间/来源/因果边三分；TVT记忆关联
- [2026-11-08_theory-to-estimator-identifiability.txt](../raw/2026-11-08_theory-to-estimator-identifiability.txt)，L215–L291：相似历史奖励差vs同状态受控动作价值；可识别性条件

### G24｜Harness：访问、解码、利用的能力分解

- [R1-D.md](../analogy-pro-20261108/raw/R1-D.md)，L333–L390：闭环零拟合错误斜率；L→开放→编码→决策；J(θ,H)分解
- [R2-B.md](../analogy-pro-20261108/raw/R2-B.md)，L7–L106：载荷/访问/解释/决策四层；alias、同源细节、重算；Γ幂等
- [R2-B.md](../analogy-pro-20261108/raw/R2-B.md)，L503–L517：两轻量构造的成本/保证和Harness归属
- [R2-D.md](../analogy-pro-20261108/raw/R2-D.md)，L508–L574：访问/编码/解码类别/利用损失四项；J(θ,η)归属分解
- [05-atms-consistency.md](../classical-objects-20261109/raw/05-atms-consistency.md)，L220–L234：重建实际输入/KV；PS+S(S+1)/2与KV字节式
- [2026-11-08_cost-aware-exploration-voi.txt](../raw/2026-11-08_cost-aware-exploration-voi.txt)，L118–L224：暂定假设→缺口→判别观察→末奖；Hints/Skills/轨迹蒸馏分层
- [2026-11-08_cost-aware-exploration-voi.txt](../raw/2026-11-08_cost-aware-exploration-voi.txt)，L226–L293：硬/期望预算目标区别；猜对vs证据利用诊断
- [2026-11-08_evidence-to-decision-capability-audit.txt](../raw/2026-11-08_evidence-to-decision-capability-audit.txt)，L1–L58：获取/保留/利用/修订与奖励优化的分解
- [2026-11-08_evidence-to-decision-capability-audit.txt](../raw/2026-11-08_evidence-to-decision-capability-audit.txt)，L60–L186：可寻址视觉记忆、inspect问题驱动、精确像素
- [2026-11-08_evidence-to-decision-capability-audit.txt](../raw/2026-11-08_evidence-to-decision-capability-audit.txt)，L188–L261：完整历史/可访问证据/决策表示；PBRS优势相同
- [2026-11-08_evidence-to-decision-capability-audit.txt](../raw/2026-11-08_evidence-to-decision-capability-audit.txt)，L263–L346：潜在工具结果平均效果=救援-损害
- [2026-11-08_evidence-to-decision-capability-audit.txt](../raw/2026-11-08_evidence-to-decision-capability-audit.txt)，L348–L399：固定权重×可寻址记忆2×2；accuracy/救援/损害/成本
- [2026-11-08_group-game-state-transitions.txt](../raw/2026-11-08_group-game-state-transitions.txt)，L5–L94：时间t×轨迹i与实际信息状态

### G25｜peer proxy再中心化可保持原梯度的强主张

身份：原文已否定的强命题，作为负对照；不是被新淘汰的正面候选。

- [R1-A.md](../analogy-pro-20261108/raw/R1-A.md)，L1193–L1325：归一化随机权重偏差；完整分解组中心抵消；势差边界
- [R1-A.report.md](../analogy-pro-20261108/raw/R1-A.report.md)，L533–L623：随机尺度、抵消与势差保证
- [R1-D.md](../analogy-pro-20261108/raw/R1-D.md)，L105–L143：零均值proxy仍有score梯度；组中心8/3反例；势差抵消
- [R2-A.md](../analogy-pro-20261108/raw/R2-A.md)，L9–L205：LOO等价、合法信息集、泄漏η偏差、整组控制项协方差、再次中心1/8反例
- [R2-D.md](../analogy-pro-20261108/raw/R2-D.md)，L35–L152：答案/报告双参数零均值反例；score正交三充分入口

### G26｜电路/育种/排名等图景是否独立产生信用机制

身份：教学图景，不能因存在类比就当独立算法。

- [Q01.md](../analogy-pro-20261108/raw/Q01.md)，L20–L83：悬浮节点 b=mean(R), I_i=R_i-b；平移/尺度/离群/同分算例
- [Q01.md](../analogy-pro-20261108/raw/Q01.md)，L122–L181：指数选择导数=经验 Cov(R,f)；共享历史动作 score 抵消与子集 (m/G)(meanR_B-meanR)
- [Q02.md](../analogy-pro-20261108/raw/Q02.md)，L20–L118：C_i-C_j=R_i-R_j；Var(R|h)=动作差异+结果噪声
- [Q02.md](../analogy-pro-20261108/raw/Q02.md)，L197–L223：等均值非传递骰子胜率5/9；二值胜率=1/2+(p_a-p_b)/2

### G27｜Blackwell实验比较：可达到的决策风险

- [R1-A.md](../analogy-pro-20261108/raw/R1-A.md)，L175–L219：状态无关随机退化核 P_W=P_Z K；最优风险不增
- [R1-A.report.md](../analogy-pro-20261108/raw/R1-A.report.md)，L65–L124：Blackwell随机核与SCM干预四关系

### G28｜结构因果：时间、来源、触发、必要性四关系

- [R1-A.md](../analogy-pro-20261108/raw/R1-A.md)，L223–L285：结构方程 V_j=f_j(Pa_j,U_j), do 替换；来源/触发/必要性/先后四关系
- [R1-A.report.md](../analogy-pro-20261108/raw/R1-A.report.md)，L65–L124：Blackwell随机核与SCM干预四关系

### G29｜合法短计划的直接router策略梯度

- [R2-C.md](../analogy-pro-20261108/raw/R2-C.md)，L748–L787：J_route=Σρψ(k|h)E[R-λC|κk]；scoreρ乘真实末奖
- [R2-C.md](../analogy-pro-20261108/raw/R2-C.md)，L789–L842：STOP实际结算、替代后缀差、假设提案、fallback与覆盖

### G30｜概率交换导数与成对真实回报梯度

- [Q02.md](../analogy-pro-20261108/raw/Q02.md)，L158–L195：μ_a-μ_b 与概率质量转移 ΔJ_h=η(μ_a-μ_b)
- [Q02.md](../analogy-pro-20261108/raw/Q02.md)，L225–L249：1/2(R_i-R_j)(s_i-s_j) 的无偏配对梯度

### G31｜真实结局差分监督的表示辅助头

- [Q01.md](../analogy-pro-20261108/raw/Q01.md)，L183–L197：[(u_i-u_j)-(R_i-R_j)]²
- [Q02.md](../analogy-pro-20261108/raw/Q02.md)，L120–L132：(共同历史,实际行为差异,R_i-R_j) 的差分回归

## 使用边界

原始覆盖表并不包含后来跨域检索全部补充，故本地图另列四份现代报告。若要作隔离审核，按任务协议重新构造输入；本次仅提供独立研究重审的提示词和来源导航，没有运行任何新审核席。
