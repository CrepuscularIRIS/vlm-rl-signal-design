"""Prepare result-blind claim packets from the archived Pro mechanisms, not old verdicts."""
from pathlib import Path
import json, hashlib

B=Path(__file__).resolve().parent
B.mkdir(exist_ok=True)
for d in ['claims','soundness','work','sources','evidence','rechecks','repairs']:(B/d).mkdir(exist_ok=True)
goal={
 'task':'静态图像上的多轮视觉工具Agent：同题独立根轨迹、完整历史、crop/resize、最终可验证答案。',
 'three_bottlenecks':['探索：哪些可执行观察/短计划值得尝试或停止','信用：前段观察与决定如何得到和终端任务相关的信号','观察一致性：来源、事实对应、证据更新与合理纠错'],
 'research_mainline':'Group→Game 的相对效用和势函数构造；借用 PBRS 先规定保持性质再构造局部信号的思路。',
 'constraints':['原始任务正确性仍是结算目标','优先轻量、无额外LLM语义judge；未知成本标未知','不是本轮冻结的可训练方案，不要求提前承诺效果','已有经典先例支持groundedness，不因为不新而扣分','允许同一主线的构件；不要求每一构件单独解决全部问题'],
 'scope':'仅采用 soundness/groundedness 阶段；不启动整个IdeaSpark生成流水线或任何训练。',
 'code_scope':'给定可审计源码快照；不得把它冒称所有现行远端代码/配置。',
 'metric':'完整采样的原环境合法终止且答案正确；可同时报告既定预算内正确率和真实工具/token成本，不能只看存活或成功子集。'}
(B/'GOAL.json').write_text(json.dumps(goal,ensure_ascii=False,indent=2)+'\n')
code='''# Result-blind code map

Only source/config definitions. Do not inspect obs/runs, results, experiments, old reviews, memories, or upstream Pro conversations.

- `[project]/obs/src/_archive_probe_20261108/grpo_credit/easyr1_caption.py`: actual multi-turn generation, sampled token segments, receipts, metadata, wrapper installation.
- `[project]/obs/src/_archive_probe_20261108/grpo_credit/caption_contracts.py`: token/image alignment, loss masks, legal terminal task reward.
- `[project]/obs/src/_archive_probe_20261108/grpo_credit/caption_env.py`: full-resolution source image, coordinate transforms, executed crops, presentation and budget.
- `[project]/obs/src/_archive_probe_20261108/grpo_credit/reward_caption.py`: final-answer scoring definition.
- `[project]/obs/src/_archive_probe_20261108/grpo_credit/credit_patches.py`: optional final-segment tilt, installer; inspect enabled/default distinction.
- `[project]/obs/src/_archive_probe_20261108/grpo_credit/sapc_patches.py`: optional cross-score mixture; do not treat optional variants as stock GRPO.
- `[project]/obs/src/_archive_probe_20261108/grpo_credit_a/closure_credit.py`: declared source/citation graph, turn weights.
- `[project]/obs/src/_archive_probe_20261108/grpo_sgv4/l2fact_adv.py`: optional fact-state comparison and advantage formula, not stock behavior.
- `[project]/external/repos/EasyR1/verl/trainer/core_algos.py`: outcome GRPO, std/baseline, PPO/dual clip definitions.
- `[project]/external/repos/EasyR1/verl/trainer/ray_trainer.py`: batching/reordering/compute_advantage/update order.
- `[project]/external/repos/EasyR1/verl/workers/actor/dp_actor.py`: effective token reduction, optimizer, gradient clipping.

These are source snapshots, not proof of current remote runtime. You may read their imports when they remain source-only. Never run them or initialize a model.
'''
(B/'CODE_MAP.md').write_text(code)

# One coherent construction per packet; descriptions are author-side extractions, not reviews.
items=[
('G01','Group→Game：相对效用的势博弈建模','credit/group',
 '同题G>1，轨迹选择作为分析博弈的坐标，Ri只依赖自身轨迹；ui=Ri−mean(R)，Ψ=(G−1)/G ΣRi，固定他人时Δui=ΔΨ。把该势结构作为构造相对学习信号的基准。',
 '这是简化博弈的恒等式，不宣称共享参数、随机std和clip的真实GRPO已经是同一精确势博弈；后者是后续适配义务，不把独立玩家当物理事实。'),
('G02','PBRS：沿历史势差的保持性构造','credit/exploration',
 '完整历史h作状态；F_t=γΦ(h_{t+1})−Φ(h_t)，匹配折扣、时间与终端边界，作为将局部辅助量接到原任务的构造约束。考察RTG/history baseline或局部估计入口。',
 '不主张同起点终端势0时完整shaped return经组中心化会新增差异；不把状态势Φ与跨轨迹势Ψ直接等同。经典构造可保留，即使某一实现被抵消。'),
('G03','COMA/差分回报：同决策条件的反事实参照','credit',
 '固定动作前完整历史，比较候选动作或终止与自然继续的期望终奖；可用动作前条件baseline或有明确定义的反事实差分减少无关变化。',
 '顺序工具动作不能随意固定受其影响的后续文本；不把不同历史的兄弟回报差称为该crop因果贡献；未知反事实值需要支持或额外采样。'),
('G04','U-statistics/LOO：对称组比较的估计结构','credit/group',
 '同题独立采样，用对称pair kernel或LOO参照表达线性group-centered梯度；核对自含组均值与LOO的(G−1)/G系数、重叠pair方差与组size。',
 '不把G(G−1)/2个pair当独立样本；不宣称随机std/clip天然保持同一无偏性；本项可以是主线统计构件，不要求单独新算法。'),
('G05','Doob/GAE/条件baseline：动作与观察对齐','credit',
 '冻结策略，真实条件价值V(h)=E[R|h]；以动作前后合适过滤定义Q−V和创新；近似时保留实际MC终奖和残差，作为合法history baseline。',
 '不把任意预测差分冒充真实鞅差，不把观察后的W−Q错配到动作score；没有免费Q或语义步骤真值。'),
('G06','RUDDER式回报重分配','credit',
 '在有明确定义的序列预测器与纠正项时，用回报预测变化识别可能的早期事件，将原延迟终奖重分配；完整记录return等价条件和策略梯度所用RTG。',
 '重分配总和守恒不是局部梯度无偏的充分条件；不自动把来源引用视为因果真值；需核对近似预测器与actor耦合。'),
('G07','精确补偿的动作相关控制变量','credit',
 'g=s(A)(R−b−q(A))+Σ_a π(a)s(a)q(a)。q冻结并合法构造，补偿覆盖有限动作支持；先在原有小动作菜单或类别上考虑。',
 '只主张线性on-policy、精确补偿条件下均值保持；不保证任意q降方差，不直接声称全std/clip/Adam更新无偏。'),
('G08','Options/SMDP：工具决定的时间颗粒度','credit/exploration',
 '完整工具命令含多个采样token，按联合概率score求和；完整历史加执行状态作边界。启动、内部策略、终止、持续时长明确时，用option/SMDP处理多步短计划。',
 '不按事后语义段落自动定义option；不只给调用头一个token记动作；无时间偏好的任务不为套理论新增长度折扣。'),
('G09','合法程序偏序上的Möbius/合作博弈交互','credit/exploration',
 '依赖图限定合法子程序/ideal；在真实定义且有值的局部区间上，用Möbius差分表达互补、重复与顺序依赖，为短计划和信用解释提供结构。',
 '不把不可执行coalition值补0，不从一次终奖恢复整张反事实值表；Möbius系数唯一不等于公平逐步分配唯一。'),
('G10','VOC/预算Bellman：STOP与条件短计划','exploration',
 '冻结基础VLM，在明确节点比较STOP、直接读取、定位成功后读取/失败停止等少量可执行计划，价值由实际终端正确性结算；在既定预算下比较。',
 'tiny router不是完整actor信用算法；R−cost改变效用需明说；不把一步置信度差等同完整计划价值，日志选择偏差与计划覆盖待核。'),
('G11','Chernoff/主动实验：暂定假设用于选判别观察','exploration',
 '保留少量互相竞争的答案/视觉假设，提出能区分它们的候选crop或短计划；假设只指导候选生成，最终用真实任务结局结算。',
 '不假设VLM置信度是校准后验；没有已知似然时只保留候选生成结构，不继承Chernoff渐近最优或把entropy下降当目标。'),
('G12','POMDP/Bayesian filtering：可修订的信息状态','consistency/exploration',
 '将完整交互历史或任务相关belief区分于单次observation；观察动作影响可访证据，belief更新应允许新证据纠正旧解释。',
 '没有已知likelihood就不宣称精确Bayes更新；完整原像素已知时确定性crop仍可改善有限计算读取，不按世界信息零增量判无用。'),
('G13','概率图/来源相关：避免重复证据计数','consistency',
 '将原图来源、实际像素载荷、显示尺度与解释分开；精确alias在证据聚合层只计一次，重叠来源用依赖关系而非无条件独立融合。',
 '同一source不代表同一显示载荷或没有新可读细节；幂等只约束精确证据计数，不强制actor重看后的输出不变。'),
('G14','ATMS/AGM：支持、撤回与局部纠错','consistency',
 'tiny typed ledger记录命题依赖的观察/假设和版本，允许多支持与未决冲突；撤回一条支持不删除仍被独立路径支持的结论。',
 '规则/支持边未知保留unknown；结构一致不等于像素真值；账本变化若未进入有效context/KV就不宣称actor已纠错。'),
('G15','SLAM/几何约束：跨视图对应一致性','consistency',
 '利用工具已知坐标和source映射，把同一对象/区域在不同crop中的几何约束还原到原图坐标；用于发现不可能的引用、定位关系或尺度归属。',
 '几何可验证不等于语义识别正确；不要求训练完整SLAM；二维确定裁图只迁移可实际观测的对应约束。'),
('G16','SPRT/选择性预测：不确定时再观察或拒答','consistency/exploration',
 '以可校准的风险/可结算假设比较作为停止或再观察准则，区分稳定支持、有效反证和暂不能判断；保留unknown，允许有证据的修订。',
 '固定样本或顺序检验的误差保证须满足采样与likelihood条件；不直接给VLM自报置信度套SPR T阈值；拒答若原奖励不认可需明确。'),
('G17','PSR/Value Equivalence：有限继续测试的可比状态','consistency/credit',
 '用少量明确的继续策略/短程序的末端预测向量f(h)表示任务相对状态；只在相同合法动作和预算支持内比较候选价值，区分有限测试相近与全MDP等价。',
 '不把embedding接近或一个value相等当安全硬合并；不假设有限日志证明所有测试充分性；缺动作闭合时不共享因果信用。'),
('G18','适当评分/Brier：可纠错的预测评价','consistency/credit',
 '对可结算的终端R训练冻结/交叉拟合的前缀成功率小头，采用Brier等适当评分评价预测；改善可分为条件信息和拟合误差变化。',
 '预测损失首先训练小头或作诊断/合法baseline，不自动把正的评分改善加给actor；不主张预测R识别每个中间视觉事实。'),
('G19','信息瓶颈/有限结果surrogate：只建模决策所需','consistency/exploration',
 '只预测有限继续计划的终端结果与可观测成本，以结果相关失真压缩历史，不重建像素或完整世界；区分随机性、压缩、拟合、覆盖和policy漂移。',
 '小参数量不等于已校准或足够覆盖；辅助头反传主干会增加目标；只在给定计划族内谈决策误差，不声称通用world model。'),
('G20','可微surrogate/BPTT替代工具RL梯度','credit/exploration',
 '考虑通过可微状态/价值surrogate把终端信号反传到观察决策；若工具或token离散，需要明确pathwise可微路径或正确梯度估计器。',
 '当前默认crop执行/PIL和离散token不自动可微；原始经典联想本身不证明现有生成链可直接BPTT；应审核这个直接替代是否有真实路径。'),
('G21','Fisher/噪声度量：辅助量改变更新几何','credit',
 '原任务g保持，使用共同冻结的有界正定P更新Pg；优先有明确Fisher/KL或原任务噪声依据的小块度量，区分信号损失和噪声减少。',
 '不把任意辅助梯度外积当必有效；同批/逐题相关P会改期望；正定不保证有限步更好；逐轨迹导数开销需计费。'),
('G22','多任务契约/激励：辅助信号何时改变目标','credit/group',
 '把actor可操纵的代理报告与外部可结算任务收益分开，以经典多任务激励分析为何中心化proxy仍可诱导错误方向；约束辅助信号进入预测、估计或目标的不同位置。',
 '这是构造约束而非直接移植风险厌恶合同福利定理；没有score正交/补偿时不声称保持原梯度；不要求单独产出新算法。'),
('G23','闭环辨识：区分策略选择与观测真实作用','exploration/credit',
 '动作由策略选择，日志中crop与成功的相关性可能混合难度和后续策略；以相同前缀的受控候选/自然续写或独立结算来约束可识别性。',
 '不把预测拟合好当干预模型正确；不宣称工具日志能直接认证语义因果；控制链与实际语义利用分别定义。'),
('G24','Harness：访问、解码、利用的能力分解','consistency/exploration',
 '区分像素是否被工具实际呈现、模型是否读取、字段事实是否绑定、最终是否使用；协议来源和显示尺度可认证，语义与行为能力需要独立证据。',
 '结构接口改善可能先是系统能力，不直接归因权重学习；这是可测试诊断对象，不把诊断包装为已经存在的新actor训练方法。'),
('G25','peer proxy再中心化可保持原梯度的强主张','credit/group',
 '审查强主张：将依赖本次样本动作的辅助proxy做组内中心化后加到A，因组内零和即可保证原终奖梯度均值不变。',
 '本项确实要求零和足以推出梯度保持，允许用有限动作score反例击败；不得把合法LOO baseline等价性当作一般proxy结论。'),
('G26','电路/育种/排名等图景是否独立产生信用机制','credit/group',
 '早期Pro用悬浮电路、人工育种、测绘和排名比较解释group相对参照；考察它们是否独立给出了与动作前后信息和梯度入口对应的可检验构造。',
 '作为教学图景可保留，不把生物性状或真实多玩家竞争当VLM实际机制；若只重述中心化/排序，就归解释而非可推进方法。'),
]
items.extend([
('G27','Blackwell实验比较：可达到的决策风险','exploration/consistency',
 '若W可由Z经不依赖真实状态的随机核退化得到，则最优决策风险inf E loss(Y,δ(Z))≤inf E loss(Y,η(W))，作为观察价值的比较约束。',
 '只对可优化/可忽略信号的决策族成立；不把固定有限VLM当Bayes最优，不把每次crop赋正奖励。'),
('G28','结构因果：时间、来源、触发、必要性四关系','credit/consistency',
 '用显式结构方程定义动作、观察、历史和结果；区分时间顺序、数据来源、控制触发、指定干预下因果必要性。完整干预需明确删除后冻结或重新生成后文。',
 '图结构若正确且无有向路径可给dummy判据，但原终奖日志不免费识别图与counterfactual；这是可审计问题定义，不是免费因果标签器。'),
('G29','合法短计划的直接router策略梯度','exploration',
 '冻结基础程序κk，只训练ρψ(k|h)选择少量完整条件计划；按实际R−b(h)更新∇logρψ(K|h)，无需计划价值头。原有小菜单含失败与预算耗尽分支。',
 '每条只执行所选计划但不保证总工具成本不增；所有待学计划需正支持，缺计划不能靠baseline补；只学router不宣称完整原actor梯度。'),
('G30','概率交换导数与成对真实回报梯度','credit/group',
 '同一完整h与固定后续策略下，μa=E[R|h,a]；从b向a转移概率η，ΔJh=η(μa−μb)。独立同状态两分支的.5(Ri−Rj)(si−sj)可估计相应决策梯度。',
 '不按结果挑配对，保留历史访问权重；共享网络一次更新不保证只移动一个状态的概率；本项是估计/构造基准而非新优化器。'),
('G31','真实结局差分监督的表示辅助头','credit/consistency',
 '可比自然分叉上，让小头u读取当前及此前视觉内容和历史，用[(ui−uj)−(Ri−Rj)]²训练结果相关表示；保留末端任务奖励。',
 '若反传共享视觉编码器则增加表示学习目标；不把u当真步骤因果，不加为actor奖励；可学捷径，效果和覆盖未知。'),
])
for cid,title,axis,construction,boundary in items:
    obj={'id':cid,'level':'gap','proposal_stage':'classical_modeling_not_implementation_or_performance_claim',
         'title':title,'axes':axis.split('/'),'construction':construction,'explicit_boundaries':boundary,
         'target':'评估该经典对象与任务瓶颈是否有可追踪的结构/计算对应；不是新颖性或训练效果评分。',
         'implementation_state':'未在本轮实现该候选；源码用于核对前提、潜在入口和可计算份额。',
         'review_rules':['按S1–S5评分；0分须有可复查具体反例，缺先例或缺测量只给1',
          '只判断本文实际声明，不能把explicit_boundaries明确排除的保证补成critical再KILL',
          '独立评估；不得读取旧结果、旧评审、其他claim或原始Pro对话','不提出新方法、不自行修复原claim']}
    (B/'claims'/f'{cid}.json').write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')

records=[]
for folder in ['analogy-pro-20261108/raw','classical-objects-20261109/raw','raw']:
    for p in sorted((B.parent/folder).glob('*')):
        if p.suffix not in ['.md','.txt'] or '.source.' in p.name or p.name=='README.md' or p.name.endswith('.dom.txt'):continue
        text=p.read_text()
        records.append({'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),
         'bytes':p.stat().st_size,'lines':len(text.splitlines()),
         'headings':[{'line':n,'text':s} for n,s in enumerate(text.splitlines(),1) if s.startswith('#')]})
(B/'sources'/'corpus_inventory.json').write_text(json.dumps(records,ensure_ascii=False,indent=2)+'\n')
(B/'sources'/'rules.json').write_text(json.dumps({
 'soundness_gate':'[private-home]/Supermimic/repos/_gh/open-scientist/skills/soundness-gate/SKILL.md',
 'verifier':'[private-home]/Supermimic/repos/_gh/open-scientist/agents/soundness-verifier.md',
 'model_routing':'[private-home]/Supermimic/.open-scientist/model_routing.md',
 'actual_model':'gpt-6.1-sol','mapping':'项目model_routing将sonnet席映射至6.1 Sol',
 'customization':'只运行用户指定的groundedness阶段；fresh native agent替代插件agent；联网检索用现有web工具，允许经典来源超出72个月。',
 'no_full_ideaspark_run':True,'no_training_authorization_inferred':True},ensure_ascii=False,indent=2)+'\n')
print(json.dumps({'claims':len(items),'corpus_files':len(records),'output':str(B)},ensure_ascii=False))
