# 低清首图与后刀动作似然的历史记录

[现有数据汇总](summary.csv) · [提取脚本](lookup.py) · [固定请求的原始定义](../action_likelihood_20261221/METHOD.zh.md) · [交叉读分与正增益乘积](../evidence_return_20261224/METHOD.zh.md) · [SFT 原数据](../sft_latest_auc_20261225/dev152/sft_slots.csv)

原分辨率与低清图下固定第二刀文本，逐 token 平均 logp 相减。低清图每边缩至约 1/16 后放回。动作来自 actions 列，reader 的 i、d 表示 I51 和 D51 权重重读已有动作。sft 是 SFT 自己的提案。多个读者共用动作，不能相加。第一刀之后没有可删的更早回图。各批的后续读者与终点不完全相同。

- gold_pair 为实际提案中满足 Gold 前平后升的对数。full_positive 和 bbox_positive 分别计整段请求和坐标差大于零。full_blocked 是整段差不大于零的对数。这里只核对正号通过率，未确定“明显提高”的阈值。没有混合组成功、整轨最早命中等训练筛选，不能当作 51 步训练中的实际通过率。
- all 与 direction 直接取旧单请求表。标签来自另一半提案真图减对照的固定读者重答差。前者以正贡献对其余，后者去掉平局。depend 是实际动作似然差，raw_positive 是后刀 Gold 正增益，raw_weighted 是两个正部相乘。均未测按似然差决定是否回拨固定 25% 对训练的效果。
- [训练实现](../../ideaspark_run/condition-continue-credit/pair_credit_20261222_v1_delay/runtime/formal_v1/code_grpo/path_credit.py)和 [I51](../../ideaspark_run/condition-continue-credit/pair_credit_log_20261224/raw/formal_v1_grpo/pair_credit_20261222_v1_immediate/stage_gate.jsonl)、[D51](../../ideaspark_run/condition-continue-credit/pair_credit_log_20261224/raw/formal_v1_grpo/pair_credit_20261222_v1_delay/stage_gate.jsonl) 逐步回执显示，两臂各 51 步均固定 β=1，联合字段，回拨比例分别为 0、0.25。未见低清门控训练臂。
