# Qwen3-VL-4B 历史实验、SFT 与 13K RL 原始数值日志汇总（2026-11-28）

**追加行为诊断与正例对照：** [B4/B1 取证与用证汇总、CrossBench-140、全题型切片](B4_B1_BEHAVIOR_REGISTRY.zh.md)。本文件原历史统计不变。

**新增跨基准诊断：** [CrossBench-100：分散视觉证据搜集与整合的可能 Gap](CROSSBENCH_GAP.zh.md)（既有 B5 同题五模型全错样本筛选，不是新评测）。

本次仅归档既有服务器训练、评测和审计结果；没有重训、补测或修改评测器。公开包仅发布去标识的数值日志、来源相对别名及 SHA-256，完整 stdout、逐题轨迹、图片、权重仍留在原服务器。4B 之外的 8B、InternVL 及其他项目不纳入。旧实验别名并非全部自带模型指纹，历史条目仍须对照旧报告确认，不当作现行 13K 实验。

**主线阅读入口：** [设计谱系、协议词义与 Recover](METHODS_AND_RECOVERY.zh.md) · [五模型 B5 关键词、裁图次数与配对表](B5_BEHAVIOR.zh.md)。

**逐个设计标识：** [设计、状态及运行对应表](DESIGNS.zh.md) · [逐来源设计索引 CSV](design_index.csv)。

## 1. SFT 与 RL 设置

- 早期 SFT v2.2、BSFT、旧版坐标实验及 11 月 fv1、fv1c5、fv2prim、fv2beh5k、fv2beh4kch 按各自日志保存；原始步数/epoch 不作人为换算。
- 现行 `fv2beh4kch`：4,000 条轨迹、15,158 个监督轮、620 优化器步；ZwZ2 2,160 条，MME 1,840 条。ZwZ2 的 A=480、A_obs=580、B=560、C=540。
- 现行原始 13K RL 池共 13,000 题（11,958 张图），ZwZ2 合计 9,100（8,020 synthetic SA-1B + 1,080 multi-region VQA）、MME-RealWorld 2,000、VisualProbe 1,900；裁图预算 5。旧 13,057 题 v51 池的 manifest 另存，不能混用。
- 现行主线标准冻结视觉 GRPO、B4 v5、CoordFull、TreeOPO 都有第 51 步训练记录；TreeOPO 的服务器 status 另明确 trainer return code 0、step 51 完成。B4 v4 现有 step 24 三困难集评测；B4 初始及短9等为中间/中止尝试，不当作完整 51 步训练。
- 冻结视觉塔标准 GRPO 的三个 attempt 与原早期 GRPO 分开；B4 v5 原分支、恢复和后续分开画。恢复记录中的局部 step 不假设等于全局完整更新；同编号的原始记录保留，不裁掉失败分支以美化曲线。

![SFT 曲线](sft_training.png)

![13K 和 SFT 数据组成](dataset_composition.png)

## 2. 已有固定评测（同一九项、8,296 题、严格 Micro、Tools B5）

| 方法 | Strict Micro | 平均裁图 | 样本数 |
|---|---:|---:|---:|
| 4K SFT | 49.05% | 2.386 | 8,296 |
| 冻结视觉标准 GRPO | 54.12% | 3.316 | 8,296 |
| B4 v5 | 53.53% | 3.394 | 8,296 |
| CoordFull | 54.01% | 3.648 | 8,296 |
| TreeOPO | 52.48% | 3.657 | 8,296 |

初稿时 TreeOPO B5 尚未定位；2026-11-28 本次复访已经核对评测完成，并逐行回读五个模型 41,480 条 trajectory（385 份分片、同键/benchmark/标答和判分类型一致）。[完整 B5 行为与分源表](B5_BEHAVIOR.zh.md)、[终点表](full9_b5_endpoints.csv)、[B5 源文件 SHA](b5_sources.csv)。原早期汇总 JSON 作为旧快照保留；现行五模型数值以 [b5_behavior.json](b5_behavior.json) 为准。TreeOPO 的训练审计与九项终点评测分别展示。追加 [四组快速混合 B11 独立报告](QUICK_MIXED_B11.zh.md)，不覆盖 B5；现已追加 [Formal B11 严格全量十模型报告](FORMAL_B11.zh.md) 和 [Oracle 1–8 冻结机制诊断](ORACLE_1_8.zh.md)。旧 E1 552×4 和旧实验的固定成绩保留在既有报告，不能直接并入九项对比。案例复用 [B4 v5 既有审查](../ideaspark_b4_b1_b2_20261123/REPORT.zh.md)，本次未新做逐图人审。

![已有固定评测](full9_b5_endpoints.png)

## 3. 训练曲线与日志

### 现行 13K 主线

![冻结视觉 GRPO、B4、TreeOPO](frozen_13k_training.png)

标准冻结视觉 GRPO 和 TreeOPO 的逐步 Runner 字段由服务器 TreeOPO step51 审计中的 `baseline_metric`/`metric` 读取；B4 与 CoordFull 来自各自 stdout。早期未冻结标准 GRPO 及 B4 初始尝试另见 [原始主线 stdout 对照](main_13k_training.png)。`reward.accuracy` 和 `reward.overall` 是训练批日志而非固定评测；`actor.entropy_loss`、`actor.ppo_kl` 按原字段显示，未重新估计真实熵或把 KL 冒称为统一 diff。TreeOPO 执行分叉的 diff 采用既有审计明确分母单列。

![ZwZ2、MME、VisualProbe](source_13k_zwz2.png)

分源曲线用原始 rollout 中 `P2:zwz2/mme/vp` 前缀聚合，包含每步真实记录条数、正确性和裁图等；TreeOPO 是实际 rollout 数值，不是其名义 8 路权重后的准确率。恢复片段使用原始局部 step，不能据此推断同一全局步的公平配对。见 [数值表](by_source.csv) 与 [各来源 SHA](by_source.jsonl)。

![TreeOPO 审计](tree_credit_diagnostics.png)

![TreeOPO 名义叶同题数据对照](tree_nominal_matched.png)

名义叶图以审计 `weighted_correct / nominal` 与基线 `Y_sum / groups` 为分母（裁图同理），与 Runner 原字段和物理 rollout 曲线是不同统计口径。

### 历史全量可读曲线（逐文件而非混合排名）

| 曲线集 | 原始横轴及字段 |
|---|---|
| [Runner stdout PDF](atlas_stdout.pdf) | Runner step；reward、entropy_loss、PPO KL、grad norm、已有 val 点 |
| [Rollout PDF](atlas_rollout.pdf) | logged step；正确性、reward（若有）、裁图、token、记录数 |
| [Updates PDF](atlas_updates.pdf) | update call；非零优势 token 占比、优势绝对均值、组/轨迹数（不自动当 step） |
| [SFT trainer log PDF](atlas_trainer_log.pdf) | 优化器步、loss、eval_loss、learning rate |
| [SFT trainer state PDF](atlas_trainer_state.pdf) | 原始 step 与 loss、learning rate、grad norm |
| [SFT 旧 stdout PDF](atlas_sft_stdout.pdf) | 日志记录 epoch 与 loss 等，不虚构未记录步号 |

### 可追溯日志与复算

- [来源清单](source_inventory.csv)：447 个选择范围内的日志来源，其中 361 个有数值记录；86 个未提取数值（例如空、启动失败或记录格式不匹配）；每文件列路径别名、字节数、SHA-256、时间、解析失败数。该数是日志文件数，不是独立实验数。
- [数值 JSONL](numeric_logs.jsonl) 与 [长表 CSV](metrics_long.csv)：299,304 条字段值；已读取原文件 SHA，保存原始横轴、record 序号，不填补缺失、不消除重启记录、不公开全文。
- [数据和评测汇总](dataset_and_eval_aggregates.json)、[原始汇总提取记录](extra.jsonl)、[文件 SHA](FILES.sha256)；复算脚本 [build.py](build.py) 和 [supplement.py](supplement.py)。在独立输出目录运行：`python build.py <output> numeric_logs.jsonl extra.jsonl`，复制 `by_source.jsonl` 至输出目录，再 `python supplement.py <output>`。重画五模型 B5 终点、关键词与裁图统计需另复制 `b5_behavior.json` 至输出目录，再执行 `python b5_tables.py <output>`。Python 3.10+、matplotlib；不需要训练或访问模型。
- 初次从受控服务器提取使用 [extract.py](extract.py)、[extra.py](extra.py)、[by_source.py](by_source.py)、[by_source_resume.py](by_source_resume.py)，分别提供项目根或其上级目录作为参数；源文件仍由服务器保管。

**缺口**：不是所有历史训练都仍在指定目录留有完整 stdout、显式结束回执和熵/diff 等字段；早期与 formal_v1 的分辨率、工具协议、起点和数据池不同，不能跨组直接排名；各 rank 的记录不是额外独立训练种子；当前日志归档不补齐未测评测、不重新执行视觉审查、不新作科研结论。
