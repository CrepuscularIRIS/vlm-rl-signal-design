# Live source drift check — 2026-11-16

Frozen run inputs remain unchanged. This is a later read-only supplement for final interpretation, not a new experiment result.

## [project]/obs/notes/mainline/NOW.zh.md

Current SHA256: 3a944940a1399e9950f5b4d821cb8ec17e102ec9e12bdfbb9f1805250c68e8a6

```diff
--- frozen/NOW.zh.md

+++ [project]/obs/notes/mainline/NOW.zh.md

@@ -81,6 +81,8 @@

 - `PROMPTS.md` + `pdfs/`：14 篇文献、附录 prompt 逐字提取（VGR Table 17/18、ZwZ2 EvidenceConnect B.1–B.10、Rex-Thinker、DS、ProSR、VisReason）与五段式骨架梳理；37 张页图在 `pdfs/pages/`。
 - 先导 90 题（OpenCode；DS 官方两个 key 余额不足）：通过 A 26 / A_obs 23 / B 17（/30），加残片与措辞检查后 59 条；702 次调用、3.02M token。think 与视图一致性不做检查端校验（用户定），生成端规则保留。
 - 代码 `obs/src/formal_v1/sft/{select_zwz2_reloc.py, gen_zwz2_reloc.py}`；运行 `obs/runs/sft_zwz2_reloc_20261116/`。
+- 11-16 简化生成器 `gen_zwz2_prior.py`（DESIGN §7）：先验框程序定裁图，每条轨迹**一次 API 调用**写全部 caption；冒烟 A 1/2、A_obs 2/2、B 0/1、C 3/5；约 8.5k token / 题（逐轮版 33.5k）。C 类第 1 步预期与实际框不一致待定；90 题先导重跑待定。
+- 11-16 后续代码审查（v3，更新上条旧状态）：保留一次多图生成，修复属性颜色误当框颜色、缺引用漏检、教师未带入 REVISE 规则、实际仍用旧 28 对齐渲染；C 当前为部分覆盖后补全。旧结果 506 条缺引用 286 条/595 步；新代码 7 项测试、8 题 CPU 几何/渲染检查通过，未调用新 API。用户计划后续全量 DS 构造，本轮只修代码；规模与正式启动未冻结。详见 `SFT/DESIGN_behavior_coldstart.zh.md` §7.2 和 `obs/runs/sft_zwz2_prior_20261116/codex_audit_v3/REVIEW.zh.md`。
 
 ## 6. 待用户定
 
```

## [project]/lark/Conversation.md

Current SHA256: d4110f9bb197c7964f16a5794d9266b160104aa1876609c99178de22513f1c86

```diff
--- frozen/Conversation.md

+++ [project]/lark/Conversation.md

@@ -411,3 +411,16 @@

 zwz2可以当作主要是rl样本训练吗？除了全是选择题以外，其实这个比deepeyes这种会靠谱很多，visual probe因为开放性的会有一些小的标注问题，MME Realworld就补充一些Full集合（把Lite评测砍掉）就这样去组成一个13k的训练样本
 Pavel
 如果最后13k/14k RL语料的话，zwz2 占 70% 其他两个你自行分配即可
+
+这块是sft语料不平衡导致的，我们打算补充一些样本，然后目前pbrs的构造效果是挺好的，我们针对裁图效率做了优化，但是也稍微降低了探索，这块我们会研究一下。Reward部分有什么要求吗？比如最好要加一个工具reward还是什么的
+Pavel (出差中)
+不好意思这两天在出差 miss了信息
+回复 user123236: 
+目前探索的问题主要是在Visual Probe Hard上面，V*其实基本上刷满了，提升不会太多，PBRS这种势能构造我觉得挺好，但是可能要贴切这个问题工具调用的问题会不会更好一些？比如区分工具奖励后再做，但是这个是不是需要我们去标注，比如ZwZ2是可以利用上标注的，后续就是我们再补充一个Visual Probe和MME的标注，不过可能标注的会不够准确
+@user123236 是的 因为标注提供的是一种外部监督，如果可以在合规的情况下补充标注是完全ok的
+回复 user123236: 
+这块是sft语料不平衡导致的，我们打算补充一些样本，然后目前pbrs的构造效果是挺好的，我们针对裁图效率做了优化，但是也稍微降低了探索，这块我们会研究一下。Reward部分有什么要求吗？比如最好要加一个工具reward还是什么的
+@user123236 [赞]
+至于tool reward其实很简单，主要看你想让模型拥有怎样的行为以及解决什么限制
+举个例子，比如你发现模型在整个长程过程中不怎么调用工具或者调用比较少的工具，你可以给他设定一个reward function for tool usage，比如调用一次奖励+0.1分这样，但是也会存在reward hacking比如模型一直去调用一样的工具就为了一直刷这个0.1分，所以你需要根据具体情况设定一下这个reward function的规则
+也可以考虑调用工具的正确性、调用工具的预算这种额外的reward来做约束，同时设计的时候应该考虑尽可能可以避免reward hacking的问题（当然不必追求尽善尽美，有时候hacking是无法避免的）
```

## Scope interpretation

- NOW adds a behavior-SFT generator and subsequent code/geometry audit; no newly trained SFT checkpoint or new RL result is established by this addition. Same-SFT comparison and separate SFT line remain required.
- Conversation adds a user report of better crop efficiency with reduced exploration, concentrated on Visual Probe Hard, and mentor advice to define tool reward by desired behavior/limitation. A per-call bonus is explicitly an example with reward-hacking concerns, not an instruction to implement that reward.
- Mentor permits compliant annotations in principle; current user task still prefers no new annotation. No label campaign is authorized.
- Keep competing explanations and tool-specific falsification. Do not convert the new conversational efficacy report into verified causal evidence or retrofit the frozen candidate silently.
