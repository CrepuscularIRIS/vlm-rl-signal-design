# Claude Fable 5.2 独立重审提示词

2026-11-09，按用户要求准备。**初始交付仅为提示词；随后用户提供了下面两份报告。Codex未调用Claude生成它们。** 目标模型名称沿用用户本次称呼。

## 用户提供的报告与当前对比

- [Fable第一份报告](REPORT.fable.en.md)。
- Agentic/VLM RL Modeling: Independent Reassessment [supporting file retained locally]。
- [两份报告的区别与权衡](COMPARISON.zh.md)：区分补跑与分层采样、Level I与Level II、两层信用和经典理论阅读深度；包含对Level II目标解释的条件性解析检查。
- [来源版本与哈希](COMPARISON.sources.json)。原报告保持原样；本轮先完成对比，新Pro对话尚未提交，未实现算法或实验。

后续用户确认方向后，[三个新Pro经典建模对话](../matched-prefix-pro-20261109/README.md)已于11月10日回收，见[汇总](../matched-prefix-pro-20261109/SUMMARY.zh.md)。上行“尚未提交”记录的是比较完成时的阶段状态。

11月10日补充了面向具备本地文件访问的 Fable 会话的[英文问题发现提示词](PROMPT.good-questions.en.md)。它从导师原话与实际轨迹出发，先核对 Lark 对照，再评估 A–D 与各自的证据，最后提出一个最小核查。

## 原始提示词交付

直接复制[中文完整提示词](PROMPT.zh.md)或[English full prompt](PROMPT.en.md)即可使用。两版均自包含问题、关键推导、完整小例、G01–G31候选登记、近邻文献线索与输出要求，不要求网页端读取本地仓库。

英文版为完整翻译，保留公式、31项登记和18条文献入口；不是压缩摘要。原始推导及SOURCE_MAP仍按原材料语言保存。英文版核对记录见[VALIDATION.en.json](VALIDATION.en.json)。

若Claude所在环境确有本地文件访问，再提供[完整原文来源地图](SOURCE_MAP.zh.md)，按它回查原始推导。来源地图是可选补充，不是把本地路径当成网页已读取的证明。提示词是对关键推导的压缩汇编，不声称逐字包含全部历史Pro回复。

本次重点：

- 允许推翻此前Group→Game／PBRS的优先级，重新独立排序。
- 区分经典解释成立、近邻已有覆盖、具体算法增量和目标领域有效。
- 不预设再做一个“类似势能方程”；先判断还有什么未覆盖的对象、性质、信息或计算入口。
- 包含控制变量、Doob、计划/STOP、支持撤回及状态接口的主要推导；保留全部候选与负对照身份。
- 要求机制家族Top 3、一个主推与一个备选，完整重推最好两个方向；没有代码时不得冒称已做代码门。
- 不提供旧审核分数或项目跑分，减少对旧排名的锚定；文献由目标模型独立核查。

若在可读本地仓库的Claude环境中使用，可直接发送：

> 请先完整读取 personal-derivations/fable-review-20261109/PROMPT.zh.md，再按同目录SOURCE_MAP.zh.md回查相关原始推导。不要把旧分数或旧排序当答案。按PROMPT中的要求独立审查、联网核对最近邻、给出明确排序，并完整重推最好两个方向。只产出研究报告，不运行实验或训练。

来源与完整性检查见[VALIDATION.json](VALIDATION.json)。该检查只证明提示词/索引覆盖与手算一致，不证明新颖性、算法有效或Claude已经接受任务。
