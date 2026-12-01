# 后续文献深读与补检索引导：Reward Shaping 的中间监督与标注选择

> 制定日期：2026-11-19 · 用途：交给 Codex 执行本地论文通读、ICLR 2027 / CVPR 2027 增量检索与结构化对比。  
> 纪律：**只做文献核查与结构化梳理，不启动训练、不新增标注、不提前替用户下选题结论。**

---

## 1. 核心研究主线与硬约束

之前我们在测试经典理论的构造借鉴——用 **POMDP** 描述「首裁改了对目标位置的判断，但还没改答案」，用 **PBRS** 规定中间信号如何进入回报（两者都需要另行验证信号依据）。

结合近期顶会进展，当前更本质的缺口落在了 **Reward Shaping 的额外中间监督 / 标注信号怎么选**，即 Mainline 核心问题：

> **终奖相同时，哪些中间的取证或用证行为被现有信号分不开？能否在「任务奖为主、不用 judge、过程监督可验证」的约束下补上？**

所有论文的拆解都围绕两条轴展开：
1. **信号内容与标注选择**：区分同终奖轨迹靠什么额外信息？（零标注探针 / 控制视觉干预 / 轻量几何或结构化真值 / 外部 PRM 或 VLM judge）
2. **归属我们的 5 个候选切入点**：
   - **① 视图 / 对象绑定**（读对了值，但归属给正确对象）
   - **② 证据更新**（拿到新视图后基于真实证据修正判断，区分“有效纠错”与“见图乱改口”）
   - **③ 时间信用**（同前缀分支比较、步骤级信用分配与 PBRS 边界）
   - **④ 探索**（针对真正缺失的证据选择区域/尺度/上下文）
   - **⑤ Token Efficiency / STOP**（作为最后的准确率-开销平衡）

---

## 2. 执行任务清单

### Task A：通读并结构化拆解本地已有语料

1. **ICLR 2027 在审/撤稿近邻（全部 11 篇 + 103 帖 OpenReview 评审/讨论）**
   - 目录：`obs/benchmarks/iclr2027_neighbors/`（台账：`LEDGER.zh.md`，PDF：`pdfs/`，评审：`reviews/*_forum.json`，摘要：`meta/abstracts_full.json`）
   - 重点要求：
     - 11 篇全部通读方法、实验与消融（尤其 `CA-RVT`、`RVCO`、`VERA`、`TRIP-Adv`、`VISER`、`ReMAP`、`CausalMem`、`GazeVLM`、`RLVR-RoutedDistill`、`SelfGroundedAttn`、`STaR-VL`）。
     - **务必提取评审与 rebuttal 核心信息**：为什么 `RVCO` (`2/2/2`)、`TRIP-Adv` (`2/2/1` 撤稿)、`VISER` (`2/2/2` 撤稿)、`VERA` (`2/2/3/2`) 拿低分，而 `CA-RVT` (`3/3/2`)、`ReMAP` (`3/3/3`)、`CausalMem` (`3/3/3`)、`GazeVLM` (`3/4/3`) 得分更高？审稿人最认可什么机制、最常打枪什么缺陷？

2. **CVPR 2026 + NeurIPS 2026 本地近邻（79 篇核心台账）**
   - 目录：`obs/benchmarks/cvpr_neurips_neighbors/`（台账：`LEDGER.zh.md`，PDF：`pdfs/`，元数据：`meta/nb_with_flags.json`）
   - 分级通读：
     - **Tier 1（全文精读 Reward Shaping / 过程监督 / 信用分配）**：
       - NeurIPS 2026：`OPO (dutSx0FFvu)`、`CAVE (NT1gZRQtc5)`、`Hider–Seeker (smof5snaBr)`、`AEM (AOIuq1ld4R)`、`Step-Level Self-Distilled (B1ywhnzK7h)`、`Evidence-Ablated Negatives (DBleeCZ9TP)`、`Context Credits Reassignment (VjXxG2aN7k)`、`Structured Process Supervision (519KXHiEy2)`、`When Credit Turns Against Tools (B3PxtA5k1K)`、`Counterfactual Rollout Replay (b0yS7nonHU)`、`TRACER (I2bqIi1pI6)`、`VC-OPD (UIRHh7xJPJ)`、`RECAP (UKko2Zrtpd)`、`SIEVES (j7Y9kxJJPM)`。
       - CVPR 2026：`Perceval (G8wTIFngC5)`、`LFPC (tXkQc5iSNc)`、`CodeV / TAPO (5l67vV82lJ)`、`VES-RFT (9JdMPg1RdN)`、`SketchVL / FinePO (gOpaAmSk6p)`、`ToolsRL (YWxQ8I6qkH)`、`AdaptVision (zSi56OU06h)`、`Conan (BiuxLUHoxJ)`、`Thinking with Programming Vision (nNTzwKYbWe)`、`VISTA-R1 (h1NGh4atqy)`、`Hierarchical PRM (ptfq8xpEfO)`、`ADPO (2TXORqWhWD)`。
     - **Tier 2（快速扫读其余论文）**：核验剩余条目中是否有遗漏的独特中间监督/标注构造，有则提升至 Tier 1。

### Task B：增量检索补充 ICLR 2027 与 CVPR 2027（及 CVPR 2026 补漏）

1. **ICLR 2027（OpenReview）补搜**：
   - 在现有 11 篇之外，按以下组合词补查遗漏投稿：`("reward shaping" OR "process reward" OR "credit assignment" OR "PBRS" OR "potential-based") AND ("visual" OR "multimodal" OR "VLM" OR "thinking with images" OR "crop" OR "zoom" OR "active perception" OR "RLVR")`。
   - 同步记录 OpenReview forum URL、当前状态（Submission / Withdrawn）与一审评分。
2. **CVPR 2027 & CVPR 2026 补漏**：
   - **CVPR 2027**：检索 arXiv 上近期（2026-10 至 2026-11）提交、针对视觉多轮工具 RL / 过程监督 / 视觉证据信用分配的新预印本（若 CVPR 2027 尚未开放 OpenReview 公开页，如实注明覆盖边界）。
   - **CVPR 2026 官方补漏**：当前本地 CVPR 2026 仅覆盖 OpenReview 镜像子集；按需检查 `openaccess.thecvf.com` 是否有遗漏的高相关 CVPR 2026 论文。

---

## 3. 统一逐篇拆解 Schema（每篇必填）

每篇 Tier 1 论文及所有 ICLR 2027 论文，必须按以下 8 个字段核对原文并落盘（**原文未写的标 `未说明`，禁止脑补**）：

| 字段 | 具体核查内容 |
|---|---|
| 1. **基本标识** | 论文简称、完整标题、会议/年份/状态、**OpenReview 链接**（优先）或 arXiv 链接、一审评分（若有） |
| 2. **切入点与否定对象** | 作者认为现有 Outcome-RL 卡在什么具体失败模式？明确否定了哪些旧做法？ |
| 3. **额外监督 / 标注来源** | 是否引入新标注或特权信息（bbox / 文本证据 / 操作数 / 对象键值）？是否用外部 judge / PRM？还是纯零标注探针/反事实？ |
| 4. **Reward Shaping 机制** | 具体奖励/优势公式是什么？信号是给**整轨**还是**局部 token/turn**？是否满足 PBRS（策略不变性）还是显式过程偏好？额外计算/采样开销多大？ |
| 5. **对应 5 个切入点** | 映射到：`[视图绑定 / 证据更新 / 时间信用 / 探索 / STOP 效率]`（可多选，标明主次） |
| 6. **三项硬约束检查** | ① 任务奖为主 (`✓/✗/部分`)；② 不用 judge (`✓/✗/部分`)；③ 过程监督可验证 (`✓/✗/部分`)；另注明视觉塔是否冻结 |
| 7. **实验证据与边界** | 主实验和消融**真正证明了什么**？有没有反向证据（如整轨胜局部、去某项无差异）或作者在附录承认的局限？ |
| 8. **审稿/可借鉴点** | （ICLR 2027 必填）审稿人最认可的点 vs 最主要的拒稿/扣分理由；对我们可借鉴的机制与必须避开的坑 |

---

## 4. 交付产物与输出目录

建议输出到：`personal-derivations/reward-shaping-survey-20261119/`

1. **`papers_matrix.json` 与 `PAPERS_MATRIX.zh.md`**：所有精读与新增检索论文的结构化总表（全量带 OpenReview / arXiv 链接）。
2. **`SIGNAL_TAXONOMY.zh.md`**：按**「额外监督/标注类型 × 5 个切入点」**绘制的方案地图：
   - 每一条路线（零标注对照探针 / 轻量可验证标注 / 外部 PRM-Judge / 记忆与注意力替代）的典型做法、代表论文、正面机制、已知局限与 ICLR 2027 审稿风向。
   - 专门对比 **PBRS 严格守恒路线** vs **非守恒但可验证过程偏好路线** 在同终奖排序上的表现与争议。
3. **`ADVISOR_OPTIONS.zh.md`**：面向导师讨论的 1 页精简版材料（延续 OPO + CAVE + CA-RVT + CodeV/LFPC 脉络），列出 3–4 个可选切入点及其“新增信息 / 标注成本 / 避坑点 / 最小诊断实验”，**不下最终拍板结论**。
4. **`COVERAGE_AND_GAPS.md`**：如实记录实际读完的篇数、补检索命中的篇数、未覆盖的检索盲区（如 CVPR 2027 公开情况）。

---

## 5. 停止点与验收标准

- **验收标准**：
  - 所有论断必须带论文章节号（如 `§4.2`、`Table 3`、`Appendix A.8`）或评审编号，不出现“大概/可能”的猜测式总结。
  - 所有论文优先提供可访问的 **OpenReview 链接**（无 OpenReview 时给 arXiv / CVF 链接）。
  - 明确区分“论文包装的主张”与“消融实验真正支撑的结论”。
- **停止点**：
  - 完成本地通读、增量检索与上述 4 份文档落盘后停止，汇报摘要并交由用户决定下一轮诊断实验和发给导师的版本。
  - 本任务不修改任何训练代码，不发起 GPU 作业或新数据标注。
