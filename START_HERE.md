# 从这里开始

**2026-12-19 · SG-Hybrid 后续计划**　[逐刀信用构造与算例](design/sg_hybrid_20261219/METHOD.zh.md) · [K0 与 K1 的训练和验收](design/sg_hybrid_20261219/PLAN.zh.md) · [公式自检](design/sg_hybrid_20261219/check.py)

K0 保留即时差分，K1 拟将部分进展分给相邻前刀。两臂固定分题型 Gold。K0 已启动，K1 与后续消融尚属计划。

**2026-12-19 · SG-NS 历史方案（已暂停）**　[双刀分享、同题标准差下限与实验设计](design/sg_ns_20261219/PLAN.zh.md) · [公式自检](design/sg_ns_20261219/check.py) · [SG51 历史计数](design/sg_ns_20261219/counts.json)

**2026-12-19 · SG51**　[九榜、优势公式与 B0 干扰问题](results/signed_gold_51_20261219/REPORT.zh.md) · [训练曲线](results/signed_gold_51_20261219/figures/training.png) · [分榜对比](results/signed_gold_51_20261219/figures/evaluation.png) · [数据与复算](results/signed_gold_51_20261219/REPRODUCE.zh.md)

同一批 8,296 题，B51 → SG51 的九榜 Macro 从 58.19% 到 56.82%，Micro 从 54.32% 到 53.85%，均裁从 3.100 到 2.268。尚缺单独使用 Signed Gold 的对照。

**2026-12-18 · 逐刀 Gold 差分**　[固定千题与恢复验收](results/signed_gold_20261218/REPORT.zh.md) · [B0、保号 FW 与有符号 SG 公式](results/signed_gold_20261218/METHOD.zh.md) · [训练曲线](results/signed_gold_20261218/figures/training.png) · [数据与复算](results/signed_gold_20261218/REPRODUCE.zh.md)

1. [仓库首页](README.md) 说明当前研究问题与近期五组正式结果。
2. [51 步完整报告](results/step51_comparison_20261213/REPORT.zh.md) 给出正式 B11 的 8,296 题配对、九榜准确率、裁图成本和训练曲线。
3. [Step16 结果](results/step16_comparison_20261213/REPORT.zh.md) 在固定首裁的 152 个家族上读短训结果。对照每组的停训或续训回执。
4. [实验与 Audit 总表](docs/AUDIT_AND_EXPERIMENTS.zh.md) 沿着行为问题找 Testbed、同历史恢复、Gold 可答性和早期实验。 [服务器 Audit](docs/SERVER_TRAINING_AUDIT.zh.md) 记录运行配置、信用写入与训练验收。
5. [历史概览](docs/README_history_through_20261213.zh.md) 保留旧阶段的起点、题池、方法和原始结果入口。

**阅读结果时**，自然 B11 看总体准确率与实际裁图，固定 K8 看同一首裁后的续写，强制作答看特定图栈下的可答性。设计稿说明拟做什么，运行回执说明做到了哪一步。训练 Reward 是训练题终答正确率，Entropy 曲线来自采样 token 的负对数概率字段。 [协议合同](protocol/CAPTION_V51.md) · [外部接口](protocol/EXTERNAL_PROTOCOLS.md) · [复现说明](REPRODUCIBILITY.md)
