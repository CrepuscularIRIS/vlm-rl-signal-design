# B5 · Latest 附榜 · 51 步

[Full 主榜](README.md) · [本榜完整小分与改对改错](latest.csv) · [下载离线筛选表](B5.html) · [复算](boards.py)

**Latest 仅保留最新一张回图。** Relative Delay 缺测，整列留空，不参与排序。 原始题图、题目参考图、历史文字和框均保留。每题采样一次，最多成功裁图 5 次。11 榜共 12,296 题。

A51 为 GRPO，B51 加入全对组 B0。三个延迟版本依次是固定剂量回拨（Fixed Delay）、正向证据增益回拨（Positive Delay）和低清对照加相对优势回拨（Relative Delay）。不同版本也改变了信用大小或作用范围。

## 五个检查点

| 模型 | Macro % | Micro % | 正确 | 较 B51 净增 | 均裁 | 零裁 | 满 5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A51 | 58.36 | 59.67 | 7337 | +3 | 3.637 | 284 | 4611 |
| B51 | 59.78 | 59.65 | 7334 | 基线 | 2.556 | 1039 | 1088 |
| Fixed Delay | 59.43 | 60.36 | 7422 | +88 | 2.271 | 2565 | 1118 |
| Positive Delay | 58.83 | 59.17 | 7275 | -59 | 3.326 | 785 | 4032 |
| Relative Delay |  |  |  |  |  |  |  |

Macro 是 11 榜准确率的等权平均，Micro 和裁图统计按题汇总。所有增减都以本页 B51 为基准。未作答题计入分母。

## 分榜准确率（%）

每行最高分加粗，并列全部标出。子任务表不重复加权。不同层级可以包含同一题，不能相加。单次评测的小分差异不代表统计显著。

| 榜单 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| MME-RealWorld Lite | 1919 | 61.65 | 61.07 | **62.27** | 60.81 |  |
| TreeBench | 405 | **49.14** | 44.20 | 46.91 | 48.15 |  |
| MMStar | 1500 | 61.47 | 61.93 | **62.93** | 61.87 |  |
| ChartQA | 2500 | 80.08 | 78.84 | **80.68** | 79.60 |  |
| V* | 191 | 87.43 | **95.81** | 91.10 | 92.67 |  |
| O3Bench | 345 | 33.04 | **36.81** | 31.30 | 35.36 |  |
| HRBench 4K | 800 | 80.50 | 80.75 | **82.50** | 79.38 |  |
| HRBench 8K | 800 | 78.38 | **83.75** | 82.50 | 80.38 |  |
| WorldBench | 2000 | 39.85 | 38.85 | **40.10** | 37.40 |  |
| MMMU Pro | 1730 | **37.40** | 36.94 | 36.59 | 36.59 |  |
| VisualProbe Hard | 106 | 33.02 | **38.68** | 36.79 | 34.91 |  |

[MME-RealWorld Lite](#b1) · [TreeBench](#b2) · [MMStar](#b3) · [ChartQA](#b4) · [V*](#b5) · [O3Bench](#b6) · [HRBench 4K](#b7) · [HRBench 8K](#b8) · [WorldBench](#b9) · [MMMU Pro](#b10) · [VisualProbe Hard](#b11)

<a id="b1"></a>

## 1. MME-RealWorld Lite

分别列出感知和推理、9 个任务与场景组合、39 个细类及 5 个场景合计。场景合计跨感知与推理。细类沿用数据集原始拼写。

| 主分类 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| Perception | 1169 | 64.59 | 64.84 | **66.38** | 63.99 |  |
| Reasoning | 750 | **57.07** | 55.20 | 55.87 | 55.87 |  |

### Perception

| 二级任务 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| Autonomous_Driving | 350 | 53.14 | 53.43 | 52.86 | **53.71** |  |
| Diagram and Table | 100 | 89.00 | **90.00** | 88.00 | 88.00 |  |
| Monitoring | 319 | 49.84 | 49.84 | **53.61** | 46.71 |  |
| OCR with Complex Context | 250 | 91.60 | 93.20 | **94.40** | 92.40 |  |
| Remote Sensing | 150 | 61.33 | 59.33 | **64.00** | 61.33 |  |

### Reasoning

| 二级任务 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| Autonomous_Driving | 400 | 44.50 | 43.25 | **45.75** | 44.00 |  |
| Diagram and Table | 100 | **81.00** | **81.00** | 76.00 | 78.00 |  |
| Monitoring | 150 | **59.33** | 55.33 | 54.00 | 58.67 |  |
| OCR with Complex Context | 100 | **80.00** | 77.00 | 79.00 | 77.00 |  |

### Perception / Autonomous Driving

| 细分任务 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| attribute_motion_multipedestrians | 50 | 42.00 | **50.00** | 38.00 | 38.00 |  |
| attribute_motion_multivehicles | 50 | **46.00** | 42.00 | 44.00 | **46.00** |  |
| attribute_motion_pedestrain | 50 | **54.00** | 48.00 | **54.00** | 52.00 |  |
| attribute_motion_vehicle | 50 | 48.00 | 50.00 | **52.00** | 50.00 |  |
| attribute_visual_trafficsignal | 50 | 60.00 | 66.00 | **76.00** | 68.00 |  |
| object_count | 50 | 46.00 | 50.00 | 46.00 | **62.00** |  |
| objects_identify | 50 | **76.00** | 68.00 | 60.00 | 60.00 |  |

### Perception / Diagram and Table

| 细分任务 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| diagram | 50 | 94.00 | 94.00 | 94.00 | **96.00** |  |
| table | 50 | 84.00 | **86.00** | 82.00 | 80.00 |  |

### Perception / Monitoring

| 细分任务 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| person/attribute/color | 50 | 60.00 | 62.00 | **68.00** | 52.00 |  |
| person/attribute/orientation | 19 | 31.58 | 26.32 | 26.32 | **36.84** |  |
| person/counting | 50 | 40.00 | 40.00 | **42.00** | 32.00 |  |
| vehicle/attribute/color | 50 | **68.00** | 60.00 | 66.00 | 50.00 |  |
| vehicle/attribute/orientation | 50 | 34.00 | 32.00 | **42.00** | 32.00 |  |
| vehicle/counting | 50 | 60.00 | 62.00 | 64.00 | **70.00** |  |
| vehicle/location | 50 | 44.00 | **52.00** | 50.00 | 48.00 |  |

### Perception / OCR with Complex Context

| 细分任务 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| adver_and_product | 50 | 92.00 | 94.00 | **96.00** | 90.00 |  |
| book_map_poster | 50 | **88.00** | 86.00 | 86.00 | **88.00** |  |
| license | 50 | 98.00 | **100.00** | **100.00** | 96.00 |  |
| phone_and_address | 50 | 94.00 | 94.00 | **96.00** | 92.00 |  |
| text_recog | 50 | 86.00 | 92.00 | 94.00 | **96.00** |  |

### Perception / Remote Sensing

| 细分任务 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| color | 50 | 66.00 | 66.00 | 66.00 | **76.00** |  |
| count | 50 | 44.00 | 40.00 | **48.00** | 32.00 |  |
| position | 50 | 74.00 | 72.00 | **78.00** | 76.00 |  |

### Reasoning / Autonomous Driving

| 细分任务 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| attention_trafficsignal | 50 | 76.00 | 76.00 | 70.00 | **78.00** |  |
| prediction_intention_ego | 50 | 28.00 | 26.00 | **34.00** | 32.00 |  |
| prediction_intention_pedestrian | 50 | **62.00** | 52.00 | 52.00 | 56.00 |  |
| prediction_intention_vehicle | 50 | **48.00** | 46.00 | 42.00 | 42.00 |  |
| relation_interaction_ego2pedestrain | 50 | 30.00 | **38.00** | 36.00 | **38.00** |  |
| relation_interaction_ego2trafficsignal | 50 | 28.00 | 24.00 | **36.00** | 22.00 |  |
| relation_interaction_ego2vehicle | 50 | 30.00 | 22.00 | **36.00** | 32.00 |  |
| relation_interaction_other2other | 50 | 54.00 | **62.00** | 60.00 | 52.00 |  |

### Reasoning / Diagram and Table

| 细分任务 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| diagram | 50 | 74.00 | **78.00** | 68.00 | **78.00** |  |
| table | 50 | **88.00** | 84.00 | 84.00 | 78.00 |  |

### Reasoning / Monitoring

| 细分任务 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| calculate | 50 | 60.00 | 56.00 | 52.00 | **68.00** |  |
| intention | 50 | 36.00 | **38.00** | 36.00 | 36.00 |  |
| property | 50 | **82.00** | 72.00 | 74.00 | 72.00 |  |

### Reasoning / OCR with Complex Context

| 细分任务 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| character identification | 50 | **84.00** | 72.00 | 82.00 | 76.00 |  |
| scene understanding | 50 | 76.00 | **82.00** | 76.00 | 78.00 |  |

| 场景合计 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| Autonomous_Driving | 750 | 48.53 | 48.00 | **49.07** | 48.53 |  |
| Diagram and Table | 200 | 85.00 | **85.50** | 82.00 | 83.00 |  |
| Monitoring | 469 | 52.88 | 51.60 | **53.73** | 50.53 |  |
| OCR with Complex Context | 350 | 88.29 | 88.57 | **90.00** | 88.00 |  |
| Remote Sensing | 150 | 61.33 | 59.33 | **64.00** | 61.33 |  |

<a id="b2"></a>

## 2. TreeBench

原始标签分为感知与推理两类，包含 10 个二级任务。

| 主分类 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| Perception | 149 | **69.13** | 64.43 | **69.13** | **69.13** |  |
| Reasoning | 256 | **37.50** | 32.42 | 33.98 | 35.94 |  |

### Perception

| 二级任务 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| Attributes | 29 | 55.17 | **62.07** | **62.07** | **62.07** |  |
| Material | 13 | **76.92** | 46.15 | 53.85 | 46.15 |  |
| OCR | 68 | 73.53 | 67.65 | **80.88** | 77.94 |  |
| Object Retrieval | 16 | 75.00 | **81.25** | 56.25 | 62.50 |  |
| Physical State | 23 | 65.22 | 56.52 | 60.87 | **69.57** |  |

### Reasoning

| 二级任务 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| Comparison | 44 | 47.73 | 43.18 | **50.00** | 45.45 |  |
| Contact and Occlusion | 41 | **51.22** | 43.90 | **51.22** | 48.78 |  |
| Ordering | 57 | 31.58 | 31.58 | 22.81 | **38.60** |  |
| Perspective Transform | 85 | **21.18** | 10.59 | 14.12 | 14.12 |  |
| Spatial Containment | 29 | 62.07 | **65.52** | **65.52** | 62.07 |  |

<a id="b3"></a>

## 3. MMStar

每个主类 250 题，共 18 个二级任务。另列参考图可用性，5 道引用缺失题仍按原判计分。

| 主分类 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| coarse perception | 250 | **66.00** | 65.60 | 64.80 | 63.60 |  |
| fine-grained perception | 250 | 56.40 | 56.40 | **61.20** | 57.20 |  |
| instance reasoning | 250 | **66.00** | 64.40 | 64.80 | 65.60 |  |
| logical reasoning | 250 | 60.00 | 67.60 | **69.20** | 67.60 |  |
| math | 250 | 72.00 | 71.20 | 72.80 | **74.40** |  |
| science & technology | 250 | **48.40** | 46.40 | 44.80 | 42.80 |  |

### coarse perception

| 二级任务 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| image emotion | 31 | 70.97 | 70.97 | 67.74 | **77.42** |  |
| image scene and topic | 141 | **55.32** | 53.19 | 53.90 | 48.23 |  |
| image style & quality | 78 | 83.33 | **85.90** | 83.33 | **85.90** |  |

### fine-grained perception

| 二级任务 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| localization | 40 | 65.00 | 65.00 | **67.50** | 65.00 |  |
| object counting | 92 | 56.52 | 58.70 | **64.13** | 54.35 |  |
| recognition | 118 | 53.39 | 51.69 | **56.78** | **56.78** |  |

### instance reasoning

| 二级任务 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| cross-instance attribute reasoning | 89 | 58.43 | 56.18 | 55.06 | **66.29** |  |
| cross-instance relation reasoning | 62 | 72.58 | 74.19 | **75.81** | 59.68 |  |
| single-instance reasoning | 99 | **68.69** | 65.66 | 66.67 | **68.69** |  |

### logical reasoning

| 二级任务 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| code & sequence reasoning | 39 | 51.28 | 58.97 | **64.10** | 53.85 |  |
| common reasoning | 101 | 51.49 | 62.38 | 59.41 | **63.37** |  |
| diagram reasoning | 110 | 70.91 | 75.45 | **80.00** | 76.36 |  |

### math

| 二级任务 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| geometry | 116 | 71.55 | 73.28 | 69.83 | **75.00** |  |
| numeric commonsense and calculation | 48 | **72.92** | 54.17 | 68.75 | 66.67 |  |
| statistical reasoning | 86 | 72.09 | 77.91 | **79.07** | 77.91 |  |

### science & technology

| 二级任务 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| biology & chemistry & physics | 146 | 46.58 | 43.15 | **47.95** | 41.78 |  |
| electronics & energy & mechanical eng. | 46 | 47.83 | **52.17** | 32.61 | 41.30 |  |
| geography & earth science & agriculture | 58 | **53.45** | 50.00 | 46.55 | 46.55 |  |

| 参考图可用性 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| available | 1495 | 61.47 | 61.94 | **62.94** | 61.87 |  |
| unavailable | 5 | **60.00** | **60.00** | **60.00** | **60.00** |  |

<a id="b4"></a>

## 4. ChartQA

按原始 human_test 和 augmented_test 分组。数值允许相对误差 5%，文本忽略大小写及首尾空白。

| 主分类 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| augmented_test | 1250 | 86.32 | 84.56 | 86.56 | **87.20** |  |
| human_test | 1250 | 73.84 | 73.12 | **74.80** | 72.00 |  |

<a id="b5"></a>

## 5. V*

direct_attributes 为直接属性，relative_position 为相对位置。

| 主分类 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| direct_attributes | 115 | 93.91 | 95.65 | **96.52** | 95.65 |  |
| relative_position | 76 | 77.63 | **96.05** | 82.89 | 88.16 |  |

<a id="b6"></a>

## 6. O3Bench

按图表和地图分组。另按标注目标数分组，3+ 指三个及以上目标。

| 主分类 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| chart | 163 | 35.58 | **42.94** | 34.36 | 38.04 |  |
| map | 182 | 30.77 | 31.32 | 28.57 | **32.97** |  |

| 标注目标数 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 30 | 36.67 | **50.00** | 36.67 | **50.00** |  |
| 2 | 184 | 36.96 | **39.13** | 32.61 | 34.78 |  |
| 3+ | 131 | 26.72 | 30.53 | 28.24 | **32.82** |  |

<a id="b7"></a>

## 7. HRBench 4K

4K 和 8K 各有 200 组题，每组四种选项排列，按 800 次作答计分。轮次不是独立问题。

| 主分类 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| cross | 400 | 68.25 | 68.50 | **72.25** | 66.00 |  |
| single | 400 | 92.75 | **93.00** | 92.75 | 92.75 |  |

| 选项轮次 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 200 | 80.50 | 80.50 | **82.00** | 79.00 |  |
| 1 | 200 | 81.00 | 81.50 | **84.00** | 81.50 |  |
| 2 | 200 | 80.50 | 80.50 | **82.50** | 79.50 |  |
| 3 | 200 | 80.00 | 80.50 | **81.50** | 77.50 |  |

<a id="b8"></a>

## 8. HRBench 8K

与 4K 采用相同分组。single 和 cross 为原始任务标签。

| 主分类 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| cross | 400 | 64.00 | **74.25** | 69.25 | 68.50 |  |
| single | 400 | 92.75 | 93.25 | **95.75** | 92.25 |  |

| 选项轮次 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 200 | 75.00 | **85.00** | 80.50 | 80.50 |  |
| 1 | 200 | 78.00 | **85.00** | 81.50 | 81.50 |  |
| 2 | 200 | **82.00** | 81.00 | **82.00** | **82.00** |  |
| 3 | 200 | 78.50 | 84.00 | **86.00** | 77.50 |  |

<a id="b9"></a>

## 9. WorldBench

沿用题单中的七个领域。

| 主分类 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| Academics | 228 | 29.39 | **38.60** | 35.96 | 34.21 |  |
| Agents | 166 | 42.77 | **45.78** | **45.78** | 40.36 |  |
| Digital World | 248 | 34.68 | **35.89** | **35.89** | 33.87 |  |
| Documents, Charts,& Tables | 172 | **43.60** | 31.40 | 38.95 | 35.47 |  |
| Living Things | 245 | 38.37 | 38.37 | **42.45** | 34.69 |  |
| Objects | 506 | **39.92** | 37.15 | 37.35 | 38.54 |  |
| Scenes | 435 | **46.44** | 43.22 | 44.83 | 40.92 |  |

<a id="b10"></a>

## 10. MMMU Pro

按 30 个学科分组，另列单图与多图。

| 主分类 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| Accounting | 58 | 43.10 | **55.17** | 50.00 | 44.83 |  |
| Agriculture | 60 | 25.00 | **28.33** | 25.00 | 26.67 |  |
| Architecture_and_Engineering | 60 | 25.00 | 20.00 | **31.67** | **31.67** |  |
| Art | 53 | 52.83 | **54.72** | 52.83 | 49.06 |  |
| Art_Theory | 55 | 49.09 | **50.91** | 49.09 | 45.45 |  |
| Basic_Medical_Science | 52 | **42.31** | 30.77 | 32.69 | 32.69 |  |
| Biology | 59 | **28.81** | 20.34 | **28.81** | 25.42 |  |
| Chemistry | 60 | 21.67 | **30.00** | 25.00 | 28.33 |  |
| Clinical_Medicine | 59 | 23.73 | 18.64 | 20.34 | **32.20** |  |
| Computer_Science | 60 | 38.33 | **41.67** | 38.33 | **41.67** |  |
| Design | 60 | 50.00 | 55.00 | **58.33** | 48.33 |  |
| Diagnostics_and_Laboratory_Medicine | 60 | **21.67** | 18.33 | 15.00 | 15.00 |  |
| Economics | 59 | 55.93 | 52.54 | **59.32** | 54.24 |  |
| Electronics | 60 | 56.67 | 56.67 | 53.33 | **60.00** |  |
| Energy_and_Power | 58 | **31.03** | 18.97 | 22.41 | 24.14 |  |
| Finance | 60 | 53.33 | 48.33 | **58.33** | 51.67 |  |
| Geography | 52 | **36.54** | **36.54** | 28.85 | 30.77 |  |
| History | 56 | 35.71 | 35.71 | **39.29** | 23.21 |  |
| Literature | 52 | **61.54** | 59.62 | 57.69 | 57.69 |  |
| Manage | 50 | **36.00** | 26.00 | 34.00 | 30.00 |  |
| Marketing | 59 | 42.37 | 42.37 | 35.59 | **47.46** |  |
| Materials | 60 | 18.33 | 21.67 | **23.33** | 13.33 |  |
| Math | 60 | 35.00 | **41.67** | 31.67 | 35.00 |  |
| Mechanical_Engineering | 59 | **37.29** | 23.73 | 28.81 | 35.59 |  |
| Music | 60 | 11.67 | **21.67** | 6.67 | 18.33 |  |
| Pharmacy | 57 | **42.11** | 40.35 | 31.58 | 36.84 |  |
| Physics | 60 | 36.67 | 41.67 | **43.33** | 31.67 |  |
| Psychology | 60 | 26.67 | 28.33 | 31.67 | **35.00** |  |
| Public_Health | 58 | 44.83 | **51.72** | 46.55 | 50.00 |  |
| Sociology | 54 | **46.30** | 40.74 | 42.59 | 44.44 |  |

| 输入图片数 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| multiple | 138 | 12.32 | 14.49 | **18.12** | 13.04 |  |
| single | 1592 | **39.57** | 38.88 | 38.19 | 38.63 |  |

<a id="b11"></a>

## 11. VisualProbe Hard

106 题均来自 Hard，题单没有更细的任务标签，保留整榜。

| 难度 | 题数 | A51 | B51 | Fixed Delay | Positive Delay | Relative Delay |
|---|---:|---:|---:|---:|---:|---:|
| Hard | 106 | 33.02 | **38.68** | 36.79 | 34.91 |  |

## 复核与口径

本榜 CSV 含正确题数、准确率（%）、均裁、零裁、满 5、相对 B51 改对和改错的题数、净增及百分点差。combined11 和 original9 是按题汇总行。原九榜不含 ChartQA 和 MMStar。

使用同一匿名序号连接 [Full 逐题数据](../paired.csv) 与 [子任务标签和 Latest 数据](labels_latest.csv)。原九榜和补测的历史记录在 6 个重叠榜、13,235 对模型与题目上正误和裁图数一致。详见[校验记录](checks.json)。

在此目录运行 `python -B boards.py` 可从逐题记录复算两榜并核对本页和 CSV。无需 GPU 或网络。
