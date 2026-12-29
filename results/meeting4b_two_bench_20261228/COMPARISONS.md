# 4B 分榜与子任务增减

**[4B 五榜 · 宽松分与交卷情况](RELAXED.md)** · [分任务得分](relaxed_scores.csv) · [同题改对与改错](relaxed_pairs.csv)

[结论与限制](README.md) · [准确率和均裁](cross_scores.csv) · [逐项配对差](cross_deltas.csv) · [两个新榜的完整分数](SUBTASKS.md)

每列差值为列头所示的前者减后者，单位为百分点。均由同题正确数计算。空线代表缺测。B5 沿用各榜历史评分；Latest2 分开列出内容分和严格分。不同协议不合并。文末的 B5 子任务分数保留重叠切面，不能相加。

## B5 Full · 主榜

A51 为 GRPO，B51 加 B0，I51 和 D51 为固定即时与延迟，PD51 为 Positive Delay，RD51 为 Relative Delay。

|榜单|题数|A51 %|B51 %|I51 %|D51 %|PD51 %|RD51 %|
|---|---:|---:|---:|---:|---:|---:|---:|
|VP-Hard|106|29.25|41.51|35.85|33.96|34.91|43.40|
|V*|191|92.15|91.62|91.62|93.72|87.96|94.76|
|O3-Bench|345|38.26|38.26|37.68|36.81|35.07|35.65|
|TreeBench|405|44.94|47.41|49.14|50.37|46.17|45.68|
|HRBench 4K|800|81.12|80.50|81.88|82.62|81.38|81.50|
|HRBench 8K|800|79.88|83.00|83.38|82.00|81.50|81.75|
|MME Lite|1919|62.32|62.32|61.39|61.59|62.69|62.06|
|MMMU Pro|1730|35.95|36.94|36.13|36.71|35.72|39.71|
|WorldBench|2000|39.30|40.80|39.95|39.60|37.30|39.25|
|ChartQA|2500|79.56|78.84|79.48|80.36|80.08|81.04|
|MMStar|1500|62.27|62.87|61.87|61.73|62.00|64.47|

|榜单|B−A|I−B|D−B|PD−B|RD−B|D−I|RD−A|
|---|---:|---:|---:|---:|---:|---:|---:|
|VP-Hard|+12.26|-5.66|-7.55|-6.60|+1.89|-1.89|+14.15|
|V*|-0.52|+0.00|+2.09|-3.66|+3.14|+2.09|+2.62|
|O3-Bench|+0.00|-0.58|-1.45|-3.19|-2.61|-0.87|-2.61|
|TreeBench|+2.47|+1.73|+2.96|-1.23|-1.73|+1.23|+0.74|
|HRBench 4K|-0.62|+1.38|+2.12|+0.88|+1.00|+0.75|+0.38|
|HRBench 8K|+3.12|+0.38|-1.00|-1.50|-1.25|-1.38|+1.88|
|MME Lite|+0.00|-0.94|-0.73|+0.36|-0.26|+0.21|-0.26|
|MMMU Pro|+0.98|-0.81|-0.23|-1.21|+2.77|+0.58|+3.76|
|WorldBench|+1.50|-0.85|-1.20|-3.50|-1.55|-0.35|-0.05|
|ChartQA|-0.72|+0.64|+1.52|+1.24|+2.20|+0.88|+1.48|
|MMStar|+0.60|-1.00|-1.13|-0.87|+1.60|-0.13|+2.20|

### RelativeDelay51 相对 B51

|榜单|改对|改错|净增|差值 pp|95% 区间|均裁变化|
|---|---:|---:|---:|---:|---:|---:|
|VP-Hard|12|10|+2|+1.89|[-6.60, +10.38]|+0.27|
|V*|10|4|+6|+3.14|[-0.52, +7.33]|+0.20|
|O3-Bench|46|55|-9|-2.61|[-8.53, +3.51]|+0.16|
|TreeBench|32|39|-7|-1.73|[-5.91, +2.44]|+0.43|
|HRBench 4K|53|45|+8|+1.00|[-1.40, +3.44]|+0.07|
|HRBench 8K|48|58|-10|-1.25|[-3.75, +1.33]|+0.04|
|MME Lite|172|177|-5|-0.26|[-2.14, +1.63]|+0.33|
|MMMU Pro|184|136|+48|+2.77|[+0.70, +4.83]|+0.14|
|WorldBench|262|293|-31|-1.55|[-3.80, +0.70]|+0.24|
|ChartQA|175|120|+55|+2.20|—|-0.64|
|MMStar|158|134|+24|+1.60|—|+0.15|

### D51 相对 I51

|榜单|改对|改错|净增|差值 pp|95% 区间|均裁变化|
|---|---:|---:|---:|---:|---:|---:|
|VP-Hard|11|13|-2|-1.89|[-11.32, +7.55]|-0.37|
|V*|11|7|+4|+2.09|[-2.09, +6.28]|-0.47|
|O3-Bench|55|58|-3|-0.87|[-7.25, +5.49]|-0.84|
|TreeBench|45|40|+5|+1.23|[-3.23, +5.88]|-0.47|
|HRBench 4K|41|35|+6|+0.75|[-1.67, +3.22]|-0.53|
|HRBench 8K|45|56|-11|-1.38|[-4.02, +1.32]|-0.46|
|MME Lite|173|169|+4|+0.21|[-1.70, +2.06]|-0.40|
|MMMU Pro|164|154|+10|+0.58|[-1.44, +2.60]|-0.75|
|WorldBench|284|291|-7|-0.35|[-2.65, +2.00]|-0.55|
|ChartQA|182|160|+22|+0.88|—|-1.82|
|MMStar|155|157|-2|-0.13|—|-0.73|

## B5 Latest · 附榜

A51 为 GRPO，B51 加 B0，I51 和 D51 为固定即时与延迟，PD51 为 Positive Delay，RD51 为 Relative Delay。

|榜单|题数|A51 %|B51 %|I51 %|D51 %|PD51 %|RD51 %|
|---|---:|---:|---:|---:|---:|---:|---:|
|VP-Hard|106|33.02|38.68|41.51|36.79|34.91|—|
|V*|191|87.43|95.81|92.67|91.10|92.67|—|
|O3-Bench|345|33.04|36.81|36.81|31.30|35.36|—|
|TreeBench|405|49.14|44.20|43.95|46.91|48.15|—|
|HRBench 4K|800|80.50|80.75|81.62|82.50|79.38|—|
|HRBench 8K|800|78.38|83.75|81.12|82.50|80.38|—|
|MME Lite|1919|61.65|61.07|60.55|62.27|60.81|—|
|MMMU Pro|1730|37.40|36.94|36.76|36.59|36.59|—|
|WorldBench|2000|39.85|38.85|38.65|40.10|37.40|—|
|ChartQA|2500|80.08|78.84|79.08|80.68|79.60|—|
|MMStar|1500|61.47|61.93|61.93|62.93|61.87|—|

|榜单|B−A|I−B|D−B|PD−B|RD−B|D−I|RD−A|
|---|---:|---:|---:|---:|---:|---:|---:|
|VP-Hard|+5.66|+2.83|-1.89|-3.77|—|-4.72|—|
|V*|+8.38|-3.14|-4.71|-3.14|—|-1.57|—|
|O3-Bench|+3.77|+0.00|-5.51|-1.45|—|-5.51|—|
|TreeBench|-4.94|-0.25|+2.72|+3.95|—|+2.96|—|
|HRBench 4K|+0.25|+0.88|+1.75|-1.38|—|+0.88|—|
|HRBench 8K|+5.38|-2.62|-1.25|-3.38|—|+1.38|—|
|MME Lite|-0.57|-0.52|+1.20|-0.26|—|+1.72|—|
|MMMU Pro|-0.46|-0.17|-0.35|-0.35|—|-0.17|—|
|WorldBench|-1.00|-0.20|+1.25|-1.45|—|+1.45|—|
|ChartQA|-1.24|+0.24|+1.84|+0.76|—|+1.60|—|
|MMStar|+0.47|+0.00|+1.00|-0.07|—|+1.00|—|

### D51 相对 I51

|榜单|改对|改错|净增|差值 pp|95% 区间|均裁变化|
|---|---:|---:|---:|---:|---:|---:|
|VP-Hard|10|15|-5|-4.72|[-14.15, +4.72]|-0.42|
|V*|6|9|-3|-1.57|[-5.76, +2.11]|-0.45|
|O3-Bench|44|63|-19|-5.51|[-11.18, +0.29]|-0.91|
|TreeBench|40|28|+12|+2.96|[-0.98, +6.88]|-0.53|
|HRBench 4K|55|48|+7|+0.88|[-1.60, +3.39]|-0.57|
|HRBench 8K|60|49|+11|+1.38|[-1.35, +4.12]|-0.51|
|MME Lite|212|179|+33|+1.72|[-0.31, +3.76]|-0.39|
|MMMU Pro|175|178|-3|-0.17|[-2.32, +1.96]|-0.75|
|WorldBench|296|267|+29|+1.45|[-0.90, +3.80]|-0.56|
|ChartQA|189|149|+40|+1.60|—|-1.85|
|MMStar|158|143|+15|+1.00|—|-0.71|

## 原图与最近两张回图 · 内容分

A51 为 GRPO，B51 加 B0，I51 和 D51 为固定即时与延迟，PD51 为 Positive Delay，RD51 为 Relative Delay。

|榜单|题数|A51 %|B51 %|I51 %|D51 %|PD51 %|RD51 %|
|---|---:|---:|---:|---:|---:|---:|---:|
|Aperture 中文|580|58.10|61.38|59.14|60.52|58.62|57.76|
|DocGallery Tool-93|93|—|1.08|0.00|1.08|—|2.15|

|榜单|B−A|I−B|D−B|PD−B|RD−B|D−I|RD−A|
|---|---:|---:|---:|---:|---:|---:|---:|
|Aperture 中文|+3.28|-2.24|-0.86|-2.76|-3.62|+1.38|-0.34|
|DocGallery Tool-93|—|-1.08|+0.00|—|+1.08|+1.08|—|

### RelativeDelay51 相对 B51

|榜单|改对|改错|净增|差值 pp|95% 区间|均裁变化|
|---|---:|---:|---:|---:|---:|---:|
|Aperture 中文|36|57|-21|-3.62|[-6.90, -0.34]|+2.75|
|DocGallery Tool-93|2|1|+1|+1.08|[-2.22, +4.82]|-1.86|

### D51 相对 I51

|榜单|改对|改错|净增|差值 pp|95% 区间|均裁变化|
|---|---:|---:|---:|---:|---:|---:|
|Aperture 中文|53|45|+8|+1.38|[-1.90, +4.83]|-0.02|
|DocGallery Tool-93|1|0|+1|+1.08|[+0.00, +3.37]|-8.63|

## 原图与最近两张回图 · 严格分

A51 为 GRPO，B51 加 B0，I51 和 D51 为固定即时与延迟，PD51 为 Positive Delay，RD51 为 Relative Delay。

|榜单|题数|A51 %|B51 %|I51 %|D51 %|PD51 %|RD51 %|
|---|---:|---:|---:|---:|---:|---:|---:|
|Aperture 中文|580|30.00|34.31|32.93|33.10|30.69|30.69|
|DocGallery Tool-93|93|—|1.08|0.00|1.08|—|1.08|

|榜单|B−A|I−B|D−B|PD−B|RD−B|D−I|RD−A|
|---|---:|---:|---:|---:|---:|---:|---:|
|Aperture 中文|+4.31|-1.38|-1.21|-3.62|-3.62|+0.17|+0.69|
|DocGallery Tool-93|—|-1.08|+0.00|—|+0.00|+1.08|—|

### RelativeDelay51 相对 B51

|榜单|改对|改错|净增|差值 pp|95% 区间|均裁变化|
|---|---:|---:|---:|---:|---:|---:|
|Aperture 中文|11|32|-21|-3.62|[-5.86, -1.38]|+2.75|
|DocGallery Tool-93|1|1|+0|+0.00|[-3.09, +3.19]|-1.86|

### D51 相对 I51

|榜单|改对|改错|净增|差值 pp|95% 区间|均裁变化|
|---|---:|---:|---:|---:|---:|---:|
|Aperture 中文|24|23|+1|+0.17|[-2.07, +2.41]|-0.02|
|DocGallery Tool-93|1|0|+1|+1.08|[+0.00, +3.37]|-8.63|

## B5 子任务 · 同一任务换协议后的差值

RD−B 仅有 Full 结果。最后两列为 D51 相对 I51 在两种历史图设置下的变化。

### V*

|分类|题数|Full RD−B|Full D−I|Latest D−I|
|---|---:|---:|---:|---:|
|category · direct_attributes|115|+0.00|+2.61|+1.74|
|category · relative_position|76|+7.89|+1.32|-6.58|

### O3-Bench

|分类|题数|Full RD−B|Full D−I|Latest D−I|
|---|---:|---:|---:|---:|
|category · chart|163|-7.98|-7.36|-7.98|
|category · map|182|+2.20|+4.95|-3.30|
|target_count · 1|30|-3.33|-6.67|-10.00|
|target_count · 2|184|-5.43|+1.63|-7.07|
|target_count · 3+|131|+1.53|-3.05|-2.29|

### TreeBench

|分类|题数|Full RD−B|Full D−I|Latest D−I|
|---|---:|---:|---:|---:|
|category · Perception|149|-4.03|-4.03|+3.36|
|category · Reasoning|256|-0.39|+4.30|+2.73|
|topic · Perception / Attributes|29|-3.45|-6.90|+0.00|
|topic · Perception / Material|13|+0.00|+0.00|+0.00|
|topic · Perception / OCR|68|-2.94|-7.35|+7.35|
|topic · Perception / Object Retrieval|16|-6.25|+6.25|-6.25|
|topic · Perception / Physical State|23|-8.70|+0.00|+4.35|
|topic · Reasoning / Comparison|44|-9.09|-2.27|+9.09|
|topic · Reasoning / Contact and Occlusion|41|+2.44|+7.32|-2.44|
|topic · Reasoning / Ordering|57|-1.75|+0.00|-3.51|
|topic · Reasoning / Perspective Transform|85|+2.35|+7.06|+4.71|
|topic · Reasoning / Spatial Containment|29|+3.45|+10.34|+6.90|

### HRBench 4K

|分类|题数|Full RD−B|Full D−I|Latest D−I|
|---|---:|---:|---:|---:|
|category · cross|400|+1.00|+1.25|+2.00|
|category · single|400|+1.00|+0.25|-0.25|
|cycle · 0|200|+5.00|+1.50|+3.50|
|cycle · 1|200|+1.50|+2.00|+0.50|
|cycle · 2|200|-1.50|-1.50|+0.00|
|cycle · 3|200|-1.00|+1.00|-0.50|

### HRBench 8K

|分类|题数|Full RD−B|Full D−I|Latest D−I|
|---|---:|---:|---:|---:|
|category · cross|400|-4.00|-1.50|+0.00|
|category · single|400|+1.50|-1.25|+2.75|
|cycle · 0|200|+0.00|-0.50|+1.50|
|cycle · 1|200|-5.00|+0.00|-1.00|
|cycle · 2|200|+2.50|-3.00|-1.50|
|cycle · 3|200|-2.50|-2.00|+6.50|

### MME Lite

|分类|题数|Full RD−B|Full D−I|Latest D−I|
|---|---:|---:|---:|---:|
|category · Perception|1169|-0.09|+0.86|+2.65|
|category · Reasoning|750|-0.53|-0.80|+0.27|
|topic · Perception / Autonomous_Driving|350|-0.57|-0.86|+3.14|
|topic · Perception / Diagram and Table|100|-6.00|+1.00|+1.00|
|topic · Perception / Monitoring|319|+0.63|-2.51|+3.45|
|topic · Perception / OCR with Complex Context|250|+1.20|+1.20|+0.40|
|topic · Perception / Remote Sensing|150|+1.33|+11.33|+4.67|
|topic · Reasoning / Autonomous_Driving|400|-0.25|+3.25|+0.25|
|topic · Reasoning / Diagram and Table|100|-1.00|-11.00|-4.00|
|topic · Reasoning / Monitoring|150|-2.67|-4.67|+1.33|
|topic · Reasoning / OCR with Complex Context|100|+2.00|-1.00|+3.00|
|subtype · Perception / Autonomous_Driving / attribute_motion_multipedestrians|50|-12.00|+8.00|+4.00|
|subtype · Perception / Autonomous_Driving / attribute_motion_multivehicles|50|-2.00|-6.00|+6.00|
|subtype · Perception / Autonomous_Driving / attribute_motion_pedestrain|50|+8.00|+6.00|+4.00|
|subtype · Perception / Autonomous_Driving / attribute_motion_vehicle|50|+8.00|+2.00|+2.00|
|subtype · Perception / Autonomous_Driving / attribute_visual_trafficsignal|50|+4.00|-8.00|+10.00|
|subtype · Perception / Autonomous_Driving / object_count|50|-2.00|-2.00|-2.00|
|subtype · Perception / Autonomous_Driving / objects_identify|50|-8.00|-6.00|-2.00|
|subtype · Perception / Diagram and Table / diagram|50|-4.00|+2.00|+2.00|
|subtype · Perception / Diagram and Table / table|50|-8.00|+0.00|+0.00|
|subtype · Perception / Monitoring / person/attribute/color|50|+2.00|-8.00|+6.00|
|subtype · Perception / Monitoring / person/attribute/orientation|19|-10.53|+10.53|+15.79|
|subtype · Perception / Monitoring / person/counting|50|-4.00|-10.00|+6.00|
|subtype · Perception / Monitoring / vehicle/attribute/color|50|-6.00|+6.00|+2.00|
|subtype · Perception / Monitoring / vehicle/attribute/orientation|50|+12.00|-4.00|-8.00|
|subtype · Perception / Monitoring / vehicle/counting|50|+12.00|-4.00|+2.00|
|subtype · Perception / Monitoring / vehicle/location|50|-8.00|+0.00|+8.00|
|subtype · Perception / OCR with Complex Context / adver_and_product|50|+0.00|+2.00|+2.00|
|subtype · Perception / OCR with Complex Context / book_map_poster|50|+6.00|+0.00|-6.00|
|subtype · Perception / OCR with Complex Context / license|50|+0.00|+2.00|+2.00|
|subtype · Perception / OCR with Complex Context / phone_and_address|50|+0.00|+2.00|+2.00|
|subtype · Perception / OCR with Complex Context / text_recog|50|+0.00|+0.00|+2.00|
|subtype · Perception / Remote Sensing / color|50|+0.00|+12.00|-4.00|
|subtype · Perception / Remote Sensing / count|50|-4.00|+12.00|+10.00|
|subtype · Perception / Remote Sensing / position|50|+8.00|+10.00|+8.00|
|subtype · Reasoning / Autonomous_Driving / attention_trafficsignal|50|+0.00|-6.00|-6.00|
|subtype · Reasoning / Autonomous_Driving / prediction_intention_ego|50|-4.00|+18.00|+10.00|
|subtype · Reasoning / Autonomous_Driving / prediction_intention_pedestrian|50|-14.00|-2.00|-8.00|
|subtype · Reasoning / Autonomous_Driving / prediction_intention_vehicle|50|-6.00|+12.00|+2.00|
|subtype · Reasoning / Autonomous_Driving / relation_interaction_ego2pedestrain|50|+2.00|-4.00|-2.00|
|subtype · Reasoning / Autonomous_Driving / relation_interaction_ego2trafficsignal|50|+12.00|-4.00|+0.00|
|subtype · Reasoning / Autonomous_Driving / relation_interaction_ego2vehicle|50|+4.00|+6.00|+10.00|
|subtype · Reasoning / Autonomous_Driving / relation_interaction_other2other|50|+4.00|+6.00|-4.00|
|subtype · Reasoning / Diagram and Table / diagram|50|+2.00|-14.00|-10.00|
|subtype · Reasoning / Diagram and Table / table|50|-4.00|-8.00|+2.00|
|subtype · Reasoning / Monitoring / calculate|50|+2.00|-10.00|-6.00|
|subtype · Reasoning / Monitoring / intention|50|-6.00|-4.00|+8.00|
|subtype · Reasoning / Monitoring / property|50|-4.00|+0.00|+2.00|
|subtype · Reasoning / OCR with Complex Context / character identification|50|+6.00|+4.00|+12.00|
|subtype · Reasoning / OCR with Complex Context / scene understanding|50|-2.00|-6.00|-6.00|
|domain · Autonomous_Driving|750|-0.40|+1.33|+1.60|
|domain · Diagram and Table|200|-3.50|-5.00|-1.50|
|domain · Monitoring|469|-0.43|-3.20|+2.77|
|domain · OCR with Complex Context|350|+1.43|+0.57|+1.14|
|domain · Remote Sensing|150|+1.33|+11.33|+4.67|

### MMMU Pro

|分类|题数|Full RD−B|Full D−I|Latest D−I|
|---|---:|---:|---:|---:|
|category · Accounting|58|+13.79|-5.17|-1.72|
|category · Agriculture|60|+5.00|-3.33|+1.67|
|category · Architecture_and_Engineering|60|+1.67|+0.00|+3.33|
|category · Art|53|+0.00|+9.43|+5.66|
|category · Art_Theory|55|+7.27|+3.64|-5.45|
|category · Basic_Medical_Science|52|+3.85|+5.77|-3.85|
|category · Biology|59|+5.08|+6.78|+3.39|
|category · Chemistry|60|+8.33|+3.33|-8.33|
|category · Clinical_Medicine|59|+3.39|+3.39|-3.39|
|category · Computer_Science|60|-5.00|+5.00|-5.00|
|category · Design|60|-10.00|+5.00|+11.67|
|category · Diagnostics_and_Laboratory_Medicine|60|-3.33|-3.33|-3.33|
|category · Economics|59|-11.86|-3.39|-3.39|
|category · Electronics|60|+1.67|+0.00|+3.33|
|category · Energy_and_Power|58|+3.45|-12.07|+3.45|
|category · Finance|60|+11.67|+3.33|+6.67|
|category · Geography|52|+3.85|+0.00|+1.92|
|category · History|56|-3.57|-1.79|+5.36|
|category · Literature|52|+1.92|-9.62|-1.92|
|category · Manage|50|+12.00|-10.00|-2.00|
|category · Marketing|59|-1.69|-3.39|-5.08|
|category · Materials|60|-1.67|+3.33|+8.33|
|category · Math|60|+8.33|+1.67|+1.67|
|category · Mechanical_Engineering|59|+11.86|+8.47|-1.69|
|category · Music|60|+1.67|-3.33|-13.33|
|category · Pharmacy|57|+5.26|+0.00|-8.77|
|category · Physics|60|+6.67|+3.33|+1.67|
|category · Psychology|60|+0.00|+5.00|+8.33|
|category · Public_Health|58|+3.45|-1.72|-6.90|
|category · Sociology|54|+1.85|+5.56|+1.85|
|images · multiple|138|+6.52|-2.90|+3.62|
|images · single|1592|+2.45|+0.88|-0.50|

### WorldBench

|分类|题数|Full RD−B|Full D−I|Latest D−I|
|---|---:|---:|---:|---:|
|category · Academics|228|+0.88|+3.95|+0.88|
|category · Agents|166|-4.22|+8.43|+4.82|
|category · Digital World|248|-3.23|-4.44|+1.21|
|category · Documents, Charts,& Tables|172|+2.91|-8.72|+0.00|
|category · Living Things|245|-8.16|-1.63|-0.82|
|category · Objects|506|-0.79|+1.78|+0.40|
|category · Scenes|435|+0.23|-2.07|+3.68|

### ChartQA

|分类|题数|Full RD−B|Full D−I|Latest D−I|
|---|---:|---:|---:|---:|
|category · augmented_test|1250|+2.80|+1.44|+1.60|
|category · human_test|1250|+1.60|+0.32|+1.60|

### MMStar

|分类|题数|Full RD−B|Full D−I|Latest D−I|
|---|---:|---:|---:|---:|
|category · coarse perception|250|+1.60|-2.40|-3.20|
|category · fine-grained perception|250|-0.80|+4.00|+2.40|
|category · instance reasoning|250|+4.80|-4.40|-1.60|
|category · logical reasoning|250|+0.40|+3.20|+4.40|
|category · math|250|+4.80|-0.80|+4.40|
|category · science & technology|250|-1.20|-0.40|-0.40|
|topic · coarse perception / image emotion|31|-3.23|-6.45|-9.68|
|topic · coarse perception / image scene and topic|141|+2.84|-5.67|-4.96|
|topic · coarse perception / image style & quality|78|+1.28|+5.13|+2.56|
|topic · fine-grained perception / localization|40|+2.50|+0.00|+0.00|
|topic · fine-grained perception / object counting|92|-3.26|+3.26|+3.26|
|topic · fine-grained perception / recognition|118|+0.00|+5.93|+2.54|
|topic · instance reasoning / cross-instance attribute reasoning|89|+7.87|-3.37|+0.00|
|topic · instance reasoning / cross-instance relation reasoning|62|+0.00|-12.90|-4.84|
|topic · instance reasoning / single-instance reasoning|99|+5.05|+0.00|-1.01|
|topic · logical reasoning / code & sequence reasoning|39|-5.13|+2.56|+0.00|
|topic · logical reasoning / common reasoning|101|+0.99|-2.97|+4.95|
|topic · logical reasoning / diagram reasoning|110|+1.82|+9.09|+5.45|
|topic · math / geometry|116|+3.45|+1.72|-1.72|
|topic · math / numeric commonsense and calculation|48|+6.25|-6.25|+12.50|
|topic · math / statistical reasoning|86|+5.81|-1.16|+8.14|
|topic · science & technology / biology & chemistry & physics|146|-2.74|+2.74|+4.79|
|topic · science & technology / electronics & energy & mechanical eng.|46|-6.52|+4.35|-19.57|
|topic · science & technology / geography & earth science & agriculture|58|+6.90|-12.07|+1.72|
|reference · available|1495|+1.54|-0.13|+1.00|
|reference · unavailable|5|+20.00|+0.00|+0.00|
