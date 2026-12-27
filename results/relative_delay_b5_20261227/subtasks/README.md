# B5 · Full 主榜 · 51 步

[Latest 附榜](LATEST.md) · [本榜完整小分与改对改错](full.csv) · [下载离线筛选表](B5.html) · [复算](boards.py)

**Full 保留所有历史回图。** 原始题图、题目参考图、历史文字和框均保留。每题采样一次，最多成功裁图 5 次。11 榜共 12,296 题。

A51 为 GRPO，B51 加入全对组 B0。三个延迟版本依次是固定剂量回拨（Fixed Delay）、正向证据增益回拨（Positive Delay）和低清对照加相对优势回拨（Relative Delay）。不同版本也改变了信用大小或作用范围。

## 五个检查点

| 模型 | Macro % | Micro % | 正确 | 较 B51 净增 | 均裁 | 零裁 | 满 5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A51 | 58.64 | 59.66 | 7336 | -80 | 3.600 | 278 | 4191 |
| B51 | 60.37 | 60.31 | 7416 | 基线 | 2.499 | 1042 | 908 |
| Fixed Delay | 59.95 | 60.24 | 7407 | -9 | 2.226 | 2554 | 902 |
| Positive Delay | 58.62 | 59.49 | 7315 | -101 | 3.218 | 783 | 3332 |
| Relative Delay | 60.84 | 60.97 | 7497 | +81 | 2.530 | 2457 | 1770 |

Macro 是 11 榜准确率的等权平均，Micro 和裁图统计按题汇总。所有增减都以本页 B51 为基准。未作答题计入分母。

**哪些小分决定了差异？** Relative Delay 在原九榜净增 2 题，ChartQA 净增 55 题，MMStar 净增 24 题。ChartQA 人工题和增强题分别净增 20、35 题。MMStar 的实例推理和数学各净增 12 题，其余四类合计持平。

**两套图表题的方向相反。** 下表按同题正确数计算净增，列顺序与后文一致。

| 子任务 | 题数 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|
| ChartQA · human_test | 1250 | +6 | +8 | +20 |
| ChartQA · augmented_test | 1250 | +32 | +23 | +35 |
| O3Bench · chart | 163 | -10 | -11 | -13 |
| O3Bench · map | 182 | +5 | +0 | +4 |

## 分榜准确率（%）

每行最高分加粗，并列全部标出。子任务表不重复加权。不同层级可以包含同一题，不能相加。单次评测的小分差异不代表统计显著。

| 榜单 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| MME-RealWorld Lite | 1919 | 62.32 | 62.32 | 61.59 | **62.69** | 62.06 |
| TreeBench | 405 | 44.94 | 47.41 | **50.37** | 46.17 | 45.68 |
| MMStar | 1500 | 62.27 | 62.87 | 61.73 | 62.00 | **64.47** |
| ChartQA | 2500 | 79.56 | 78.84 | 80.36 | 80.08 | **81.04** |
| V* | 191 | 92.15 | 91.62 | 93.72 | 87.96 | **94.76** |
| O3Bench | 345 | **38.26** | **38.26** | 36.81 | 35.07 | 35.65 |
| HRBench 4K | 800 | 81.12 | 80.50 | **82.62** | 81.38 | 81.50 |
| HRBench 8K | 800 | 79.88 | **83.00** | 82.00 | 81.50 | 81.75 |
| WorldBench | 2000 | 39.30 | **40.80** | 39.60 | 37.30 | 39.25 |
| MMMU Pro | 1730 | 35.95 | 36.94 | 36.71 | 35.72 | **39.71** |
| VisualProbe Hard | 106 | 29.25 | 41.51 | 33.96 | 34.91 | **43.40** |

[MME-RealWorld Lite](#b1) · [TreeBench](#b2) · [MMStar](#b3) · [ChartQA](#b4) · [V*](#b5) · [O3Bench](#b6) · [HRBench 4K](#b7) · [HRBench 8K](#b8) · [WorldBench](#b9) · [MMMU Pro](#b10) · [VisualProbe Hard](#b11)

<a id="b1"></a>

## 1. MME-RealWorld Lite

分别列出感知和推理、9 个任务与场景组合、39 个细类及 5 个场景合计。场景合计跨感知与推理。细类沿用数据集原始拼写。

| 主分类 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| Perception | 1169 | 65.18 | 65.53 | 65.18 | **65.87** | 65.44 |
| Reasoning | 750 | **57.87** | 57.33 | 56.00 | 57.73 | 56.80 |

### Perception

| 二级任务 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| Autonomous_Driving | 350 | 55.14 | **55.43** | 54.00 | 51.71 | 54.86 |
| Diagram and Table | 100 | 87.00 | 92.00 | 89.00 | **93.00** | 86.00 |
| Monitoring | 319 | 49.84 | 50.47 | 47.65 | **51.72** | 51.10 |
| OCR with Complex Context | 250 | **93.60** | 92.00 | **93.60** | 92.40 | 93.20 |
| Remote Sensing | 150 | 59.33 | 59.33 | 65.33 | **66.67** | 60.67 |

### Reasoning

| 二级任务 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| Autonomous_Driving | 400 | 47.25 | 46.50 | **47.75** | 46.00 | 46.25 |
| Diagram and Table | 100 | 85.00 | 81.00 | 75.00 | **86.00** | 80.00 |
| Monitoring | 150 | 54.67 | **56.00** | 52.67 | 55.33 | 53.33 |
| OCR with Complex Context | 100 | 78.00 | 79.00 | 75.00 | 80.00 | **81.00** |

### Perception / Autonomous Driving

| 细分任务 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| attribute_motion_multipedestrians | 50 | **52.00** | 50.00 | 44.00 | 38.00 | 38.00 |
| attribute_motion_multivehicles | 50 | **50.00** | 46.00 | 42.00 | 36.00 | 44.00 |
| attribute_motion_pedestrain | 50 | 52.00 | 50.00 | **58.00** | 54.00 | **58.00** |
| attribute_motion_vehicle | 50 | 48.00 | 46.00 | 50.00 | 48.00 | **54.00** |
| attribute_visual_trafficsignal | 50 | 60.00 | 66.00 | 62.00 | 60.00 | **70.00** |
| object_count | 50 | **60.00** | 58.00 | 56.00 | 58.00 | 56.00 |
| objects_identify | 50 | 64.00 | **72.00** | 66.00 | 68.00 | 64.00 |

### Perception / Diagram and Table

| 细分任务 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| diagram | 50 | **96.00** | 94.00 | 94.00 | 94.00 | 90.00 |
| table | 50 | 78.00 | 90.00 | 84.00 | **92.00** | 82.00 |

### Perception / Monitoring

| 细分任务 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| person/attribute/color | 50 | **62.00** | 58.00 | 58.00 | 52.00 | 60.00 |
| person/attribute/orientation | 19 | **31.58** | 21.05 | 26.32 | 15.79 | 10.53 |
| person/counting | 50 | 40.00 | **42.00** | 28.00 | 34.00 | 38.00 |
| vehicle/attribute/color | 50 | 66.00 | **68.00** | 66.00 | 64.00 | 62.00 |
| vehicle/attribute/orientation | 50 | **46.00** | 30.00 | 34.00 | 44.00 | 42.00 |
| vehicle/counting | 50 | 54.00 | 58.00 | 60.00 | **72.00** | 70.00 |
| vehicle/location | 50 | 38.00 | **58.00** | 48.00 | **58.00** | 50.00 |

### Perception / OCR with Complex Context

| 细分任务 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| adver_and_product | 50 | 92.00 | **94.00** | **94.00** | 90.00 | **94.00** |
| book_map_poster | 50 | **92.00** | 86.00 | 90.00 | 88.00 | **92.00** |
| license | 50 | 98.00 | 98.00 | **100.00** | 98.00 | 98.00 |
| phone_and_address | 50 | **94.00** | **94.00** | **94.00** | 90.00 | **94.00** |
| text_recog | 50 | 92.00 | 88.00 | 90.00 | **96.00** | 88.00 |

### Perception / Remote Sensing

| 细分任务 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| color | 50 | 64.00 | 66.00 | **74.00** | 70.00 | 66.00 |
| count | 50 | 42.00 | 42.00 | 48.00 | **56.00** | 38.00 |
| position | 50 | 72.00 | 70.00 | 74.00 | 74.00 | **78.00** |

### Reasoning / Autonomous Driving

| 细分任务 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| attention_trafficsignal | 50 | 72.00 | 74.00 | 72.00 | **76.00** | 74.00 |
| prediction_intention_ego | 50 | 30.00 | 28.00 | **40.00** | 28.00 | 24.00 |
| prediction_intention_pedestrian | 50 | **68.00** | 64.00 | 60.00 | 60.00 | 50.00 |
| prediction_intention_vehicle | 50 | 48.00 | 46.00 | 48.00 | **52.00** | 40.00 |
| relation_interaction_ego2pedestrain | 50 | 34.00 | 38.00 | 34.00 | 34.00 | **40.00** |
| relation_interaction_ego2trafficsignal | 50 | 34.00 | 24.00 | 18.00 | 32.00 | **36.00** |
| relation_interaction_ego2vehicle | 50 | 26.00 | 32.00 | **38.00** | 26.00 | 36.00 |
| relation_interaction_other2other | 50 | 66.00 | 66.00 | **72.00** | 60.00 | 70.00 |

### Reasoning / Diagram and Table

| 细分任务 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| diagram | 50 | 80.00 | 76.00 | 68.00 | **82.00** | 78.00 |
| table | 50 | **90.00** | 86.00 | 82.00 | **90.00** | 82.00 |

### Reasoning / Monitoring

| 细分任务 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| calculate | 50 | 60.00 | 62.00 | 56.00 | 56.00 | **64.00** |
| intention | 50 | 30.00 | 34.00 | 28.00 | **38.00** | 28.00 |
| property | 50 | **74.00** | 72.00 | **74.00** | 72.00 | 68.00 |

### Reasoning / OCR with Complex Context

| 细分任务 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| character identification | 50 | 80.00 | 76.00 | **82.00** | **82.00** | **82.00** |
| scene understanding | 50 | 76.00 | **82.00** | 68.00 | 78.00 | 80.00 |

| 场景合计 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| Autonomous_Driving | 750 | **50.93** | 50.67 | 50.67 | 48.67 | 50.27 |
| Diagram and Table | 200 | 86.00 | 86.50 | 82.00 | **89.50** | 83.00 |
| Monitoring | 469 | 51.39 | 52.24 | 49.25 | **52.88** | 51.81 |
| OCR with Complex Context | 350 | 89.14 | 88.29 | 88.29 | 88.86 | **89.71** |
| Remote Sensing | 150 | 59.33 | 59.33 | 65.33 | **66.67** | 60.67 |

<a id="b2"></a>

## 2. TreeBench

原始标签分为感知与推理两类，包含 10 个二级任务。

| 主分类 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| Perception | 149 | 66.44 | 68.46 | **70.47** | 67.11 | 64.43 |
| Reasoning | 256 | 32.42 | 35.16 | **38.67** | 33.98 | 34.77 |

### Perception

| 二级任务 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| Attributes | 29 | 58.62 | **68.97** | **68.97** | 62.07 | 65.52 |
| Material | 13 | **69.23** | 46.15 | 61.54 | 61.54 | 46.15 |
| OCR | 68 | 66.18 | 72.06 | **75.00** | 70.59 | 69.12 |
| Object Retrieval | 16 | **81.25** | 68.75 | 68.75 | 68.75 | 62.50 |
| Physical State | 23 | 65.22 | **69.57** | 65.22 | 65.22 | 60.87 |

### Reasoning

| 二级任务 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| Comparison | 44 | 31.82 | 45.45 | **52.27** | 50.00 | 36.36 |
| Contact and Occlusion | 41 | 46.34 | 41.46 | **53.66** | 41.46 | 43.90 |
| Ordering | 57 | 35.09 | **38.60** | 33.33 | 31.58 | 36.84 |
| Perspective Transform | 85 | 12.94 | 12.94 | **16.47** | 12.94 | 15.29 |
| Spatial Containment | 29 | 65.52 | 68.97 | **72.41** | 65.52 | **72.41** |

<a id="b3"></a>

## 3. MMStar

每个主类 250 题，共 18 个二级任务。另列参考图可用性，5 道引用缺失题仍按原判计分。

| 主分类 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| coarse perception | 250 | 67.20 | 68.00 | 64.40 | 64.40 | **69.60** |
| fine-grained perception | 250 | 56.00 | **61.20** | 59.60 | 58.00 | 60.40 |
| instance reasoning | 250 | 65.60 | 65.20 | 62.00 | 62.80 | **70.00** |
| logical reasoning | 250 | 65.60 | 64.80 | 66.80 | **67.20** | 65.20 |
| math | 250 | 74.00 | 71.20 | 71.60 | 73.20 | **76.00** |
| science & technology | 250 | 45.20 | **46.80** | 46.00 | 46.40 | 45.60 |

### coarse perception

| 二级任务 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| image emotion | 31 | 74.19 | 74.19 | 74.19 | **77.42** | 70.97 |
| image scene and topic | 141 | 56.03 | 58.87 | 51.06 | 51.06 | **61.70** |
| image style & quality | 78 | **84.62** | 82.05 | **84.62** | 83.33 | 83.33 |

### fine-grained perception

| 二级任务 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| localization | 40 | **67.50** | 65.00 | 65.00 | **67.50** | **67.50** |
| object counting | 92 | 53.26 | **65.22** | 58.70 | 58.70 | 61.96 |
| recognition | 118 | 54.24 | 56.78 | **58.47** | 54.24 | 56.78 |

### instance reasoning

| 二级任务 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| cross-instance attribute reasoning | 89 | 61.80 | 59.55 | 56.18 | 56.18 | **67.42** |
| cross-instance relation reasoning | 62 | **74.19** | **74.19** | 67.74 | 64.52 | **74.19** |
| single-instance reasoning | 99 | 63.64 | 64.65 | 63.64 | 67.68 | **69.70** |

### logical reasoning

| 二级任务 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| code & sequence reasoning | 39 | 58.97 | **61.54** | 58.97 | 56.41 | 56.41 |
| common reasoning | 101 | 59.41 | 57.43 | 56.44 | **66.34** | 58.42 |
| diagram reasoning | 110 | 73.64 | 72.73 | **79.09** | 71.82 | 74.55 |

### math

| 二级任务 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| geometry | 116 | **75.00** | 70.69 | **75.00** | 69.83 | 74.14 |
| numeric commonsense and calculation | 48 | 60.42 | 60.42 | 56.25 | **68.75** | 66.67 |
| statistical reasoning | 86 | 80.23 | 77.91 | 75.58 | 80.23 | **83.72** |

### science & technology

| 二级任务 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| biology & chemistry & physics | 146 | 42.47 | **47.26** | 45.89 | 43.84 | 44.52 |
| electronics & energy & mechanical eng. | 46 | **58.70** | 54.35 | 54.35 | 54.35 | 47.83 |
| geography & earth science & agriculture | 58 | 41.38 | 39.66 | 39.66 | **46.55** | **46.55** |

| 参考图可用性 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| available | 1495 | 62.27 | 62.94 | 61.74 | 62.01 | **64.48** |
| unavailable | 5 | **60.00** | 40.00 | **60.00** | **60.00** | **60.00** |

<a id="b4"></a>

## 4. ChartQA

按原始 human_test 和 augmented_test 分组。数值允许相对误差 5%，文本忽略大小写及首尾空白。

| 主分类 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| augmented_test | 1250 | 86.48 | 84.64 | 87.20 | 86.48 | **87.44** |
| human_test | 1250 | 72.64 | 73.04 | 73.52 | 73.68 | **74.64** |

<a id="b5"></a>

## 5. V*

direct_attributes 为直接属性，relative_position 为相对位置。

| 主分类 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| direct_attributes | 115 | 96.52 | **98.26** | 96.52 | 93.04 | **98.26** |
| relative_position | 76 | 85.53 | 81.58 | **89.47** | 80.26 | **89.47** |

<a id="b6"></a>

## 6. O3Bench

按图表和地图分组。另按标注目标数分组，3+ 指三个及以上目标。

| 主分类 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| chart | 163 | **42.94** | 42.33 | 36.20 | 35.58 | 34.36 |
| map | 182 | 34.07 | 34.62 | **37.36** | 34.62 | 36.81 |

| 标注目标数 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 30 | 50.00 | **53.33** | 36.67 | 50.00 | 50.00 |
| 2 | 184 | 40.22 | **42.93** | 41.30 | 36.96 | 37.50 |
| 3+ | 131 | **32.82** | 28.24 | 30.53 | 29.01 | 29.77 |

<a id="b7"></a>

## 7. HRBench 4K

4K 和 8K 各有 200 组题，每组四种选项排列，按 800 次作答计分。轮次不是独立问题。

| 主分类 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| cross | 400 | 70.00 | 68.75 | **72.25** | 69.50 | 69.75 |
| single | 400 | 92.25 | 92.25 | 93.00 | **93.25** | **93.25** |

| 选项轮次 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 200 | 82.50 | 78.00 | **83.00** | 82.50 | **83.00** |
| 1 | 200 | 81.00 | 80.50 | 83.50 | **84.00** | 82.00 |
| 2 | 200 | 81.00 | **81.50** | **81.50** | 80.00 | 80.00 |
| 3 | 200 | 80.00 | 82.00 | **82.50** | 79.00 | 81.00 |

<a id="b8"></a>

## 8. HRBench 8K

与 4K 采用相同分组。single 和 cross 为原始任务标签。

| 主分类 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| cross | 400 | 67.00 | **74.75** | 70.00 | 69.75 | 70.75 |
| single | 400 | 92.75 | 91.25 | **94.00** | 93.25 | 92.75 |

| 选项轮次 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 200 | 78.50 | 82.00 | **83.00** | 80.00 | 82.00 |
| 1 | 200 | 79.00 | **83.50** | 82.00 | **83.50** | 78.50 |
| 2 | 200 | 80.50 | 81.50 | 81.50 | 81.50 | **84.00** |
| 3 | 200 | 81.50 | **85.00** | 81.50 | 81.00 | 82.50 |

<a id="b9"></a>

## 9. WorldBench

沿用题单中的七个领域。

| 主分类 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| Academics | 228 | 34.21 | 32.89 | **34.65** | 30.26 | 33.77 |
| Agents | 166 | 43.37 | 43.98 | **48.80** | 37.35 | 39.76 |
| Digital World | 248 | 33.06 | **37.50** | 32.66 | 35.48 | 34.27 |
| Documents, Charts,& Tables | 172 | 37.79 | 31.98 | 33.14 | **38.37** | 34.88 |
| Living Things | 245 | 39.18 | **46.53** | 41.22 | 37.14 | 38.37 |
| Objects | 506 | 38.14 | **42.29** | 39.92 | 37.75 | 41.50 |
| Scenes | 435 | **45.98** | 44.14 | 43.91 | 41.15 | 44.37 |

<a id="b10"></a>

## 10. MMMU Pro

按 30 个学科分组，另列单图与多图。

| 主分类 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| Accounting | 58 | 44.83 | 44.83 | 44.83 | 50.00 | **58.62** |
| Agriculture | 60 | 23.33 | 21.67 | 23.33 | 21.67 | **26.67** |
| Architecture_and_Engineering | 60 | 26.67 | 28.33 | 28.33 | 26.67 | **30.00** |
| Art | 53 | **54.72** | 49.06 | 52.83 | 49.06 | 49.06 |
| Art_Theory | 55 | 45.45 | 49.09 | 52.73 | 49.09 | **56.36** |
| Basic_Medical_Science | 52 | 34.62 | 28.85 | **36.54** | 34.62 | 32.69 |
| Biology | 59 | **28.81** | 18.64 | **28.81** | 22.03 | 23.73 |
| Chemistry | 60 | 18.33 | 23.33 | 26.67 | 25.00 | **31.67** |
| Clinical_Medicine | 59 | **30.51** | 22.03 | 23.73 | 20.34 | 25.42 |
| Computer_Science | 60 | 33.33 | 40.00 | **41.67** | 40.00 | 35.00 |
| Design | 60 | 53.33 | **61.67** | 50.00 | 50.00 | 51.67 |
| Diagnostics_and_Laboratory_Medicine | 60 | 18.33 | **21.67** | 16.67 | 20.00 | 18.33 |
| Economics | 59 | 57.63 | **67.80** | 61.02 | 49.15 | 55.93 |
| Electronics | 60 | 56.67 | 51.67 | 51.67 | **60.00** | 53.33 |
| Energy_and_Power | 58 | 27.59 | 25.86 | 17.24 | **31.03** | 29.31 |
| Finance | 60 | 46.67 | 51.67 | 56.67 | 45.00 | **63.33** |
| Geography | 52 | 34.62 | 32.69 | 30.77 | 28.85 | **36.54** |
| History | 56 | 30.36 | **37.50** | **37.50** | 30.36 | 33.93 |
| Literature | 52 | 59.62 | 65.38 | 55.77 | 55.77 | **67.31** |
| Manage | 50 | 26.00 | 34.00 | 28.00 | 40.00 | **46.00** |
| Marketing | 59 | **47.46** | 40.68 | 35.59 | 40.68 | 38.98 |
| Materials | 60 | 18.33 | **25.00** | 20.00 | 18.33 | 23.33 |
| Math | 60 | 25.00 | 26.67 | **36.67** | 26.67 | 35.00 |
| Mechanical_Engineering | 59 | 30.51 | 32.20 | 37.29 | 42.37 | **44.07** |
| Music | 60 | **20.00** | 15.00 | 11.67 | 11.67 | 16.67 |
| Pharmacy | 57 | **45.61** | 40.35 | 40.35 | 36.84 | **45.61** |
| Physics | 60 | 28.33 | 38.33 | 36.67 | 33.33 | **45.00** |
| Psychology | 60 | 26.67 | **28.33** | **28.33** | 25.00 | **28.33** |
| Public_Health | 58 | 48.28 | 51.72 | 51.72 | **55.17** | **55.17** |
| Sociology | 54 | **42.59** | 38.89 | **42.59** | 38.89 | 40.74 |

| 输入图片数 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| multiple | 138 | 7.25 | 11.59 | 11.59 | 10.87 | **18.12** |
| single | 1592 | 38.44 | 39.13 | 38.88 | 37.88 | **41.58** |

<a id="b11"></a>

## 11. VisualProbe Hard

106 题均来自 Hard，题单没有更细的任务标签，保留整榜。

| 难度 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| Hard | 106 | 29.25 | 41.51 | 33.96 | 34.91 | **43.40** |

## 复核与口径

本榜 CSV 含正确题数、准确率（%）、均裁、零裁、满 5、相对 B51 改对和改错的题数、净增及百分点差。combined11 和 original9 是按题汇总行。原九榜不含 ChartQA 和 MMStar。

使用同一匿名序号连接 [Full 逐题数据](../paired.csv) 与 [子任务标签和 Latest 数据](labels_latest.csv)。原九榜和补测的历史记录在 6 个重叠榜、13,235 对模型与题目上正误和裁图数一致。详见[校验记录](checks.json)。

在此目录运行 `python -B boards.py` 可从逐题记录复算两榜并核对本页和 CSV。无需 GPU 或网络。
