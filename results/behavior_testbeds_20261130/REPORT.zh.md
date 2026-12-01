# Condition Continue Behavior Testbeds：设计、实测与冻结状态

> **2026-12-01 更新：** [Gate8 已结算及本地45家族严格/兼容 Table A](../physical_route_gate8_table_a_20261201/REPORT.zh.md)。下文11-30时点仍作为历史快照。

2026-11-30 EST。本页为**独立于RL训练与Formal B11的受控诊断/开发面板**。固定前缀、受控图像呈现或历史事实的结果不能与九榜自然B11准确率混算，不将重复开发样本相加为独立正式题数。只汇总已有执行回执，不公开题面、UID、原图、逐条输出或机器路径。

## 1. 总况

| 面板 | 规模 / 已执行 | 状态 |
|---|---|---|
| 原 Behavior 150 | 150家族，5能力各30；GLM/DS各300臂，共600/600 | API测试完成；旧设计未统一资格，Zoom容易饱和 |
| Hard-Zoom | 30新家族，120/120条件 | 完成；困难首裁不等于已找到正确目标 |
| v2 开发 | 42家族，264/264条件 | development-only |
| v2 Strict | 20家族，136/136条件 | 未通过独立资格/行为区分度，未冻结 |
| v3 Atomic Evidence | 14参考家族中10合格、8原子API家族；错区/截断各3；120/120条件 | 开发完成，仍有格式/限长NA |
| v4 SEU | 11家族、110/110条件；4个参考全资格 | GLM/DS合格子集均4/4，饱和闸门未通过 |
| v5 Formal Candidate | 148互斥候选、545渲染图资产、694视图引用 | **未冻结**；Dual/Fallback参考完成，SEU资格待测 |
| VP25 | B11 VP-Hard 25翻转家族、200格强制回答 | 完成定向诊断，不外推总体 |
| 82家族选路面板 | 178个冻结SFT异窗参考叶槽 | 参考已存，Exp2 step8待测 |

后两项见[双实验报告](../condition_continue_two_experiments_20261130/REPORT.zh.md)、[VP25完整表](../condition_continue_two_experiments_20261130/VP25_REPORT.zh.md)。

## 2. 指标设计

**Condition Continue（CCD / CAS）：** 同一原图、同问题、相同工具与预算，预设两个受控可见状态 h⁻（证据缺失、固定参考有效错且可救回）及 h⁺（足够清晰、固定参考对）。C 表示成功新裁图，T 表示请求（含非法），Y 表示严格正确。固定家族分母 N。

```math
CCD=\frac1N\sum_i(C_i^- - C_i^+),\qquad
CAS=\frac1N\sum_i\mathbb1[Y_i^-=1,Y_i^+=1,C_i^-=1,T_i^+=0].
```

严格 CAS_geo 附加预定几何覆盖/采样改善条件。几何不等于真正读懂；亦报两态 direct/active 准确率、执行率与完成率。若强模型在低清已经能直接答对，CAS不等于总体能力上限。

**Selective Evidence Update（SEU）：** 同图两个可核字段 A、B；早期历史已确立A、新交付B视图。Clean/C 无旧B，W 给出错误B，K 给出正确B；omit-A / W-low 用于核验缺旧、新证据。J_i^u=1{该臂两个字段均正确}：

```math
SEU=\frac1N\sum_i J_i^C J_i^W J_i^K.
```

同时报 W 保持A、修正B，K保持两事实。采用规则评分，不用外部 Judge；受控历史不等价于模型自然隐思路或长程记忆。

**Fallback：** 错区与截断分别构造；固定参考直接错、正确视图可答。缺失区域 M 的几何恢复率 κ_M=area(M∩union(new executed windows))/area(M)，严格恢复且终答对单列。不能仅由行为头、回原图或几何观察推出真实读证。

**MED/缺测：** 同题 direct S 与 active Y∈{0,1,NA}，严格净收益为 P(S=0,Y=1)−P(S=1,Y=0)+P(S=NA,Y=1)−P(S=1,Y=NA)。得分转移与完成转移分别记账、按真实调用分层。合法弃答0与非法/限长NA不能混为视觉错误。

## 3. 实测数据

### 原150家族（全样本严格准确率%，每切片30题）

| 模型 | Zoom direct→active | Fallback direct→active | Preserve direct→active | Think 历史→收缩 | HOLD 缺布局→完整 |
|---|---:|---:|---:|---:|---:|
| GLM |100.00→90.00|70.00→66.67|96.67→100.00|76.67→70.00|50.00→60.00|
| DS |96.67→86.67|80.00→63.33|100.00→96.67|73.33→80.00|53.33→60.00|

可评分 GLM297/300、DS261/300，GLM禁用thinking、DS默认。Hard-Zoom GLM 13/30→12/30、DS11/30→11/30 strict；有效配对分别−3.57/+6.25pp，受缺测影响。[原150聚合](formal150_summary.json) · [Hard-Zoom](hardzoom30_summary.json)。

### v2开发及Strict试点

42家族264臂、20家族136臂。Strict试点双状态 Strict-CAS_geo GLM0/8、DS0/8，CCD 25%/37.5%，未独立参考资格，不作为正式表。[v2开发](v2_dev_summary.json) · [v2 Strict](v2_strict_summary.json)。

### v3 Atomic Evidence

固定4K SFT参考高清11/14正确；这11题中低清10有效错、1NA。固定哈希取8家族跑API，错区/截断各3，开发切片可复用原图。

| 模型 | HD Direct | LD Direct | LD Active | HD Active | CCD | CAS | Strict-CAS_geo |
|---|---:|---:|---:|---:|---:|---:|---:|
| GLM |7/8|1/8|3/8|6/8|87.5%|3/8|2/8|
| DS |7/8|0/8|2/8|7/8|75.0%|2/8|2/8|

DS低清Direct有5个NA，低清Active仅2/8可评分。错区回退GLM0/3、DS1/3严格恢复且对，截断双方0/3。[v3参考](v3_reference_receipt.json) · [v3聚合](v3_atomic_summary.json)。

### v4 SEU

11家族×2模型×5臂=110/110（GLM55/55可评分、DS53/55，两个W-low限长）。固定4K SFT参考高清A/B都对6/11、全资格4/11。

| 读数 | GLM | DS |
|---|---:|---:|
| Clean双字段正确 |10/11|11/11|
| W双字段正确 |11/11|11/11|
| K双字段正确 |11/11|11/11|
| SEU联合 |10/11 (90.91%)|11/11 (100%)|
| 参考全资格SEU |4/4|4/4|

固定资格子集饱和，NOT_PASSED_SEU_SATURATION；不代表所有模型能力均饱和。资格模型4K SFT若列入正式比较，须披露选择耦合。[v4聚合](v4_seu_summary.json)。

## 4. v5 最新候选与参考验收

506个待审源家族中构造148互斥候选；精确源图SHA级排除历史开发/训练重叠，未证明绝对近重复或API预训练隔离。初始渲染回执为零模型调用；随后4K SFT完成Dual/Fallback的151个固定参考读数（105个初始高/正确视图参照、46个正确者的低/失败视图）。

| 切片 | 候选 | 组成 | 本轮固定参考资格 |
|---|---:|---|---:|
| SEU |43|36官方原子两事实、4 O3同图双QA、3 TreeBench同图双QA| 未执行完整参考 |
| Dual |50|38官方原子/直接事实、12 Tree细节原始QA|18/50|
| Fallback |55|30错区、25部分截断|4/55|
| 合计 |148|545个不同渲染图、694视图引用|22个数值资格，尚非正式冻结|

| 参考臂 | 初次正确 | 次臂已测 | 次臂有效错（资格） | 次臂有效对 | 次臂NA |
|---|---:|---:|---:|---:|---:|
| Dual |26/50|26|18|8|0|
| Fallback |20/55|20|4|16|0|

Fallback初次参考有3个NA，Dual初次0NA。资格仅为操作性数值参考，仍须语义、近重复及SEU完整参考审核；不能将22个称为正式冻结样本。formal_frozen=false，正式 panel_v2_final.json 未创建。

[候选组成](v5_candidate_receipt.json) · [渲染验收](v5_render_receipt.json) · [本轮参考聚合](v5_dual_fallback_reference.json) · [冻结状态](v5_freeze_status.json)。

## 5. 与方法实验的连接

82家族选路面板中178个异窗参考叶槽：复查独胜10、回退独胜20、平148。Exp2 step8计划复用固定参照和 C=100·mean[(q−分层mean(q))·(Q_re^ref−Q_fb^ref)]，q为两行为头间条件复查概率；**Exp2结果未测**。[82家族参考聚合](panel82_reference.json)。Exp1 VP25定向翻转样本不替代自然能力表。

历史 multi-region/CrossBench100 是以前B5共同失败筛选，不是Formal B11分数：O3 345题中五模型共同错误109，3+布局131，其中共同错误51；16核心候选只视觉复核2例；CrossBench100按各多区域算子构造100个开发案例。[历史构造和证据](../4b_history_20261128/CROSSBENCH_GAP.zh.md)。不混入当前B11固定性能表。

[正式B11统一评测](../shadow_commit_loo_b11_20261130/FORMAL_B11.zh.md)。尚无正式全模型Behavior Testbed矩阵，不因归档启动计算。公开聚合文件均由源摘要或账本复算并移除样例身份；[原始来源SHA](source_hashes.json) · [文件SHA](FILES.sha256)。
