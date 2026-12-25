# 逐题表与复算

[返回报告](REPORT.zh.md)

- [by_question.csv](by_question.csv) 每行对应匿名题号和模型。四组各有一列正确标记和实际裁数。full、full_mask、latest、latest_mask 依次对应报告中的四列。共 272 行，API 16 题，两份 8B 各 128 题。匿名编号与[上一份 B5 表](../latest_full_b5_20261225/DATA.md)一致。
- [pilot.csv](pilot.csv) 含 1,088 条后缀的逐题判分。Y 为严格正确，loose 为宽松正确，valid 为按协议交卷，letter 为严格有效字母，end 是结束类型，n 为总裁数。分母中含失败。I8sft 对应 InternVL3.5 8B，Q8sft 对应 Qwen3-VL 8B。
- [scores.csv](scores.csv) 在 shared16 与 sft128 内分别按模型、条件和榜单汇总，all 表示合并该面板。两个面板重叠，不加总。third、cap5 分别表示执行第三刀和用满五刀的题数。[changes.csv](changes.csv) 记录相对 Full 的转对与转错。
- [full_mask_actions.csv](full_mask_actions.csv) 为 Full 与 Full 遮旧框配对。same_views 比较完整执行框序列，iou 仅在双方均执行第三刀时有值，clean 表示两边均合规。Ydelta 为后者减前者。框改变、文字改变及交卷变化都可能同时出现。
- [qwen8b_full.csv](qwen8b_full.csv) 是独立的 2026-11-23 Qwen 8B SFT Full 全量评测，correct 为正式终局判分，clean 另列，不再追加小样本的协议过滤。温度 0.7，最多 5 次成功裁图，整轨生成上限 8,192。Micro 按题加权，Macro 按九榜等权。[shards.csv](shards.csv) 记录原始分片摘要和行数。[full9.csv](full9.csv) 汇总九榜。此表与小样本按匿名题号可查同一道题，但生成过程不同。
- 小样本从既有单图选择题中按哈希排序、按原图去重，要求至少两次有效裁图，不看最终答案是否正确。以同一实际前缀为起点，剩余预算 3 刀，各条件贪心续写一次。服务器 SFT 每轮上限 640 token，最长 6 轮。GLM 通过本地网关，温度 0，关闭思考，JPEG 质量 95，未设同款 640 上限。第一轮 SFT 后端出现轮号异常，全部排除后统一复测。仅发布匿名指标，不附原题、图片、答案文本、接口回执或主机路径。

在当前目录用 Python 3、pandas、NumPy 复核。脚本检查已记录的分数与聚合关系，不重新判读原始文字或调用模型。

```bash
sha256sum -c SHA256SUMS
python3 reproduce.py
```
