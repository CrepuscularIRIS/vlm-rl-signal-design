# 来源核查边界

Pro 对自己阅读范围的声明保留在各份完整原文；下表只记录 Codex 本轮实际访问，不将二者混为一层。

| 来源 | Codex 独立访问 | 支持范围 |
|---|---|---|
| [Q-Prop](https://arxiv.org/abs/1611.02247) | 原始 arXiv 页面与摘要 | 身份、构造主旨；未完整复核其算法/实验 |
| [Mirage](https://proceedings.mlr.press/v80/tucker18a.html) · [PDF](https://proceedings.mlr.press/v80/tucker18a/tucker18a.pdf) | 会议页面；PDF §2.2、§3、§4.1 相关文本 | 动作相关补偿结构、方差分层、残差与补偿不匹配的归一化问题；未复现实验 |
| [VLM-PBRS 名称匹配候选](https://arxiv.org/abs/2606.27180) · [HTML](https://arxiv.org/html/2606.27180v1) | arXiv 元数据；HTML 摘要及方法背景相关段落 | 候选身份、偏好学习势函数的主线；尚未确认 ICML 2026 归属，也未确认就是用户所指文献 |
| [Ng–Harada–Russell 原稿](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf) | 作者站 PDF，前两页及终止设定相关文本 | 原问题、循环刷奖励实例、变换与边界设定；未逐段复核完整证明。先前 Stanford 地址超时，Toronto 镜像无法访问，不记为成功读取 |
| [Russell–Wefald 1989](https://ijcai.org/proceedings/1989/0053.pdf) | IJCAI 原 PDF，原问题与单步假设相关文本 | 计算选择、计算成本与单步假设局限；不代表已验证本报告的 router |
| [Rota 1964](https://webhomes.maths.ed.ac.uk/~v1ranick/papers/rota1.pdf) | 原论文扫描 PDF，引言与原问题相关文本 | 偏序累计量反演的经典问题定位；未完整复核全部定理 |
| [de Kleer 1986](https://www.dekleer.org/Publications/An%20Assumption-Based%20TMS.pdf) | 作者站 PDF，问题定位与系统分工相关文本 | 假设/依赖管理与领域求解器分工；未独立复现完整 ATMS 实现 |
| [Doob 1971 原刊记录](https://www.tandfonline.com/doi/abs/10.1080/00029890.1971.11992788) | 搜索返回的出版方原刊与目录元数据；直接页面 403，大学托管扫描 PDF 不可访问 | 核对作者、年份、页码；没有记为 Codex 读过原文节选。Pro 实际索引节选的范围保留在第六份原文开头 |

以上访问为文本读取；未宣称对每份 PDF 的全部图片、实验曲线、表格做过视觉审查。未把搜索未检出作为会议身份不存在的证明。

各报告的教学数字、反例和算法候选是本轮模型构造。Codex 对关键表格做了所述算术与逻辑抽查，不能因此将模型报告升级为真实 VLM 行为证据、科学验证或算法收益结论。
