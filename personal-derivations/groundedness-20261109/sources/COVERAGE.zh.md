# 作者侧原始语料覆盖（EXTRACTION）

24/24 源文全文读取：7 段原聊天、16 份 Pro 响应、1 份 R1-A 报告页伴随稿；31/31 claim JSON 仅用于对象映射。共 133 条精确行跨度映射，覆盖 G01–G31；另登记 8 个提取描述（其中新增 G27–G31 接收独立对象，其余映射既有子对象）、8 处转述/版本提示。未读取旧 verdict、旧 Codex 评审、RESULTS 或 memory；未联网、委派、调用模型或实验。

每条映射在 JSON 中含原文件绝对路径对应索引、行跨度、逐字短引文及引文行号、数学对象、拟议训练/接口入口。此处只提取，不给分、不作通过/否决判断。

## 全源映射

|源|全文行数|已有 claim 映射|身份|
|---|---:|---|---|
|00 `Q01.md`|1–250|G02, G03, G04, G05, G22, G26, G31|source_document|
|01 `Q02.md`|1–287|G03, G04, G22, G26, G30, G31|source_document|
|02 `R1-A.md`|1–1355|G02, G03, G04, G05, G06, G08, G10, G12, G18, G22, G23, G25, G27, G28|source_document|
|03 `R1-A.report.md`|1–623|G02, G03, G04, G05, G06, G08, G10, G12, G18, G22, G23, G25, G27, G28|report_page_companion_relayout_not_independent|
|04 `R1-B.md`|1–353|G02, G05, G12, G13, G14, G17, G18, G22|source_document|
|05 `R1-C.md`|1–370|G09, G10, G11, G19|source_document|
|06 `R1-D.md`|1–400|G02, G18, G19, G21, G22, G23, G24, G25|source_document|
|07 `R2-A.md`|1–548|G03, G04, G05, G06, G07, G08, G10, G18, G19, G22, G25|source_document|
|08 `R2-B.md`|1–517|G05, G12, G13, G14, G17, G18, G22, G23, G24|source_document|
|09 `R2-C.md`|1–842|G05, G06, G08, G09, G10, G11, G19, G29|interrupted_draft_1_254_then_restart_256_842|
|10 `R2-D.md`|1–574|G05, G07, G17, G18, G19, G21, G22, G24, G25|source_document|
|11 `01-control-variates.md`|1–558|G03, G04, G07, G23|source_document|
|12 `02-potential-shaping.md`|1–314|G02, G05, G22|source_document|
|13 `03-metareasoning.md`|1–323|G05, G10, G11, G19|source_document|
|14 `04-mobius-credit.md`|1–439|G04, G06, G09|source_document|
|15 `05-atms-consistency.md`|1–280|G13, G14, G22, G24|source_document|
|16 `06-doob-step-credit.md`|1–409|G04, G05, G06, G12|source_document|
|17 `2026-11-08_cost-aware-exploration-voi.txt`|1–349|G10, G11, G22, G24|source_document|
|18 `2026-11-08_decision-relevant-surrogates-value-equivalence.txt`|1–294|G02, G12, G13, G15, G17, G19, G20|source_document|
|19 `2026-11-08_evidence-to-decision-capability-audit.txt`|1–399|G02, G23, G24|source_document|
|20 `2026-11-08_group-game-state-transitions.txt`|1–224|G01, G02, G12, G22, G24|source_document|
|21 `2026-11-08_reliable-belief-updates-evidence-dependence.txt`|1–387|G02, G12, G13, G14, G15, G16|source_document|
|22 `2026-11-08_temporal-credit-evidence-graphs.txt`|1–341|G01, G02, G03, G05, G06, G08, G12, G23|source_document|
|23 `2026-11-08_theory-to-estimator-identifiability.txt`|1–291|G01, G02, G03, G04, G05, G06, G09, G17, G23|source_document|

## 不能被现有概括吞掉的原有构造（仅 EXTRACTION）

- **E01**：差分结果监督的对比表示损失（G31）。定位及逐字引文见 JSON mappings 的 extraction_only 字段。
- **E02**：同历史概率交换导数（G30）。定位及逐字引文见 JSON mappings 的 extraction_only 字段。
- **E03**：Blackwell随机退化核与可达风险（G27）。定位及逐字引文见 JSON mappings 的 extraction_only 字段。
- **E04**：SCM干预与四关系及dummy定义（G28）。定位及逐字引文见 JSON mappings 的 extraction_only 字段。
- **E05**：有限受控测试的迁移选择界与覆盖（G17）。定位及逐字引文见 JSON mappings 的 extraction_only 字段。
- **E06**：直接完整计划路由策略梯度（无价值头）（G29）。定位及逐字引文见 JSON mappings 的 extraction_only 字段。
- **E07**：GAE/TD(λ)的残差尾和构造（G05）。定位及逐字引文见 JSON mappings 的 extraction_only 字段。
- **E08**：Shapley联盟边际的明确分配公式（G09）。定位及逐字引文见 JSON mappings 的 extraction_only 字段。

## 转述与版本边界

- **G25**：源 06:119–135。host把“中心化proxy零和足以保持梯度”写成待审强主张；原文在此主动给反例否定它。应标作者反例/被否定命题，不能归作作者正面候选。纯LOO不受再次中心反例击败。
- **G21**：源 10:1–33。R1-D使用辅助损失梯度却写g+2u，R2-D明确改成g-2u，并将任意uuᵀ降为诊断、保留任务噪声/Fisher小块。G21已写后者，不能用R1失败符号当作R2实际主张。
- **G13/G14/G23**：源 08:171–197。R1-B“日志通常只能直接认证第一种来源关系”过窄，R2-B明确修正：可信日志可认证执行控制链，仍不认证自由文本语义影响。
- **G26**：源 00:183–195。G26将电路/育种/测绘/排名并列为图景，但原文还给出差分结果辅助损失、概率交换导数及无偏pair actor式。后者应映射G03/G04及E01/E02，不能因图景教学身份遗漏。
- **G10**：源 09:748–787。G10主要描述冻结VLM下的STOP/完整计划价值比较；R2-C还明确给无价值头的直接路由policy gradient，这是另一训练入口E06，不应从失败myopic解释推成整个R2构造失效。
- **G05**：源 22:44–74。G05标题包含GAE，construction主要是Doob/合法baseline；原聊天明确给GAE尾和、γλ与偏差方差意义。E07补记录其原有对象，不新增方法。
- **G09**：源 23:178–208。G09以合法Möbius为主；原聊天显式给Shapley排列权重分配。E08保留其独立分配定义，不能把反演唯一与公平分配唯一混同。
- **G12/G13**：源 18:76–105。早期“无新证据状态应稳定”在R2被缩限为专门证据计数幂等；同证据重算可改善决策。G12/G13的边界已采用修订版。

## 重复、重启与仅命名项

R1-A.report.md 是同一报告的报告页重排/伴随稿，独立全文核读，但不是独立理论证据。R2-C.md 第 1–254 行是中断初稿，第 256 行重新起标题，第 256–842 行为较完整重启；两段分开定位，共同部分不重复计算为两个响应。

每份源的 named_or_overview_only 单独保存仅召回、教学图景、阅读清单或机制概要：例如 TVT、HCA、SPR、Active Inference、AGM 原算子与 Chow 阈值没有在这里被补生成新算法；GAE、Shapley、Bayes 条件式、顺序 log LR、几何核验等实际写出的对象仍按其真实展开层次登记。

覆盖文件不等于正确性证明。完整日志不能自动补未执行计划/合法方格缺角的数值；source重复不等于像素载荷重复；结构支持不等于语义真值；R2 修订不得被 R1 已撤回措辞覆盖。
