# 4B 视觉轨迹 · 同题对照

[返回完整分析](README.md) · [24 题逐项归类](necessary_24.csv) · [匿名统计明细](rows.csv) · [复算脚本](verify.py)

## 怎样使用双栏回放

下载 [review.html](review.html) 后在浏览器中打开。文件包含 Aperture 中文 580 题和 DocGallery Tool-93 的 93 题，可按题号查看 B51 和 RD51 的裁图路径、提交结果及各口径判分。GitHub 文件预览不会执行页面脚本。

1. 在“典型案例”中选题，按左右两栏各自的“上一轮”或“下一轮”查看。两条轨迹步数可以不同。
2. 绿色框表示标注区域，橙色框表示当前轮执行的裁图，蓝色框标记最近两张回图的位置。末轮没有新裁图时只显示先前的框。
3. 默认使用空白底图。持有数据集时可以选择同名、同尺寸的本机图片叠加。页面在浏览器内读取文件，不上传图片。图中的标注用于分析，未提供给模型。

## 四组图例

### 1. 读出错误 · Aperture zf_0945

![球衣号码对照](figures/aperture-0945.png)

两边都只调用一次工具。原图上 B51 选取 [45, 93, 130, 150]，RD51 选取 [65, 93, 170, 186]。两者覆盖相同号码，提交分别为 45 和 43。

### 2. 错误位置上的循环 · Aperture zf_1221

![错过目标并重复取景](figures/zf_1221.png)

B51 提交 HOBART 和 43。RD51 在错误球员附近的同一框出现 59 次，最终没有提交。

### 3. 文档区域搜索失败 · DG014_Q7

![地层图重复框分析](figures/DG014_Q7.png)

RD51 使用 61 次裁图，只有 7 个不同绝对框。B51 虽然交卷，也没有任何正确字段。停止效率与正确率应分开评价。

### 4. 多轮信息合并成功 · DG101_Q3

![电阻与实测电压](figures/DG101_Q3.png)

RD51 第 4 张回图后写出电阻值，第 7 张回图后结合电压计算正确。B51 最终使用不同的 R17。两条路径的结果可供观察，不能直接当作延迟信用的因果消融。

## 数据来源与口径

- Aperture 中文使用 [ZoomLynx 团队的 Aperture-580](https://huggingface.co/datasets/Skywalker0410/Aperture-580) 标注，原始标注为 CC0。图 1 为本次学术分析中的带框对照截图，照片来自 Objects365，图片权利归原权利人。图 2 仅依照标注与实测裁图坐标绘制。[图片来源及使用说明](https://huggingface.co/datasets/Skywalker0410/Aperture-580/blob/main/SOURCES.md)
- DocGallery 来自 Zhiheng Li 等人的 [DocGallery: Diagnosing Multi-Hop Visual Reasoning in Rich Documents](https://arxiv.org/abs/2612.01118) 及[官方数据集](https://huggingface.co/datasets/inclusionAI/DocGallery)，按 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) 用于非商业研究。图 3 和图 4 对原页做了缩放，并叠加标注区域和实际裁图路径。回放含节选题干、参考答案、坐标及实验结果，仅供评测分析。
- 这是本项目 Caption v5.1 协议下的重评。可见图片为原图和最近两张成功回图，历史 Caption、BBox 和工具回执保留。两榜均没有显式裁图次数限制。跨配置的限制见[五榜说明](../SCORECARD.md)。

## 如何检查统计

在当前目录运行 `python3 verify.py`，使用 Python 标准库。脚本将题目和模型与上一级目录中冻结的判分、裁图数和终止记录逐条对齐，检查重复框、覆盖率分层和 24 题归类。它不能重新判定语义正误。

[rows.csv](rows.csv) 中每行是一条轨迹，uid 为与上一级表一致的散列题号。n 是成功裁图数，sub 是是否提交，y、strict、soft 分别为内容、严格、格式宽松判定。hf 与 nf 是文档正确字段数和全部字段数。fmt 是文档严格评分器分类。unique、repeat、peak 分别为不同框数、重复次数和同一框最多出现次数。prompt0 和 promptlast 为首次与末次生成前的输入 token 数。

regions 是标注框数。all25、all50、all80 标记是否所有参考区域各自至少有一次回图达到相应的面积覆盖比例。cov 是 50% 阈值下覆盖的区域比例。none50 表示没有任何区域达到该阈值。first 是首次覆盖至少一个区域的刀数，0 表示未覆盖。last2 与 last2all 是仅计算末两张成功回图时的比例及全部覆盖标记。框无效时这些列留空。
