# Codex 独立来源核读记录

日期按客户端：2026-11-09。独立检查范围有意限定；网页 Pro 的检索自述另记，不能与此合并为同等阅读深度。

| 原始来源 | 本次实际阅读 | 可支持的核查 | 限制 |
|---|---|---|---|
| Sutton, McAllester, Singh, Mansour, Policy Gradient Methods for Reinforcement Learning with Function Approximation, NIPS 1999，[原文PDF](https://web.eecs.umich.edu/~baveja/Papers/PolicyGradientNIPS99.pdf) | §1的两种目标、Theorem 1与紧随的采样解释；附录起始乘积求导及start-state展开Eq.(7)到结尾 | 固定状态的动作项与后续价值导数同时出现；沿后续状态展开后形成占用加权；真实回报可以估计Q | 未复核兼容函数逼近和收敛部分全部证明；不由此推出clipped或std-normalized GRPO保证 |
| Kakade–Langford, Approximately Optimal Approximate Reinforcement Learning, ICML 2002，[作者论文PDF的大学镜像](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/KakadeLangford-icml2002.pdf)，[出处](https://mlanthology.org/icml/2002/kakade2002icml-approximately/) | 摘要、出处条目；PDF文本提取乱码后改用原页图，实际读PDF第3–4页：§3.2两个失败例、§4的η_μ目标、Eq.(4.1)混合更新、Eq.(4.2)一阶变化与Theorem 4.1陈述 | 原构造明确同时依赖restart、近似greedy chooser及保守策略混合，不能只取一个词就搬用保证 | 核查了Theorem 4.1陈述，不宣称已读后续证明或Theorem 4.3覆盖界全文。§4明确警告受限策略类中restart最优不保证原起点表现 |
| Hoeffding, A Class of Statistics with Asymptotically Normal Distribution, Annals of Mathematical Statistics 19(3),1948,293–325，[期刊目录](https://www.jstor.org/stable/i312755) | 原期刊目录的标题、作者、页码；Project Euclid页面未返回可读全文 | 仅验证出处类型，不能登记其U统计量方差定理已读 | 方差分解若在Pro中出现，仍需逐式解析复核；不以元数据代替定理核读 |

补充：Greensmith、Bartlett、Baxter，NIPS 2001，[正式论文PDF](https://proceedings.neurips.cc/paper_files/paper/2001/file/584b98aac2dddf59ee2cf19ca4ccb75e-Paper.pdf)。独立读了§2的baseline无偏陈述、Theorem 2的上界对象、Lemma 3的二次式、Theorem 4–5的最优baseline和加权差距；短版省略的证明未当成已读。它支持按score加权审查方差，不能直接提供新两层算法的全方差定理。

本次没有独立复核现代近邻论文；相关网页Pro结论先作为模型报告中的有出处主张。
