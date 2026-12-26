# 复算与验收

工作目录为本文件所在目录。CPU 复算使用本机默认 Python、pandas、scikit-learn、numpy、matplotlib。按以下顺序重建汇总。views.py 导入 bench.py 并同步重建其输出。峰值计算按 uid、轨迹标识和轮次处理，同图族等权的区间以图族为抽样单位。paired.py 和 summarize.py 重抽 20,000 次，peaks.py 与 peak_check.py 重抽 5,000 次，随机种子 20261219。预测区间对固定折外误差重抽，不重新拟合。

```bash
python -B views.py
python paired.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python peaks.py
python paired_peaks.py
python peak_check.py
python summarize.py
python plot.py
python verify.py
sha256sum -c start.sha256
```

- 原 12 个图族与首窗（本地材料）与原程序（本地材料）提供固定请求、直接交卷和 G4 严格判分。API 用已保存 results 和 ds_resume、glm_resume 按槽位恢复，仅覆盖服务故障。无外部传输。旧报表的几何代理能力指标不作为验收。
- [本地预检及执行代码](sft.py)读取 DATA_ROOT/icml/models_sft/sft_fv2beh4kch_q3vl4b。执行前完整读取 model.safetensors 的 SHA256 为 8091d85020b788bccb88190c0df55e39148d34de771b8cdd9c134d298eba51c7，与旧 SFT 清单一致。先在 CPU 运行 bash local.sh pre，再在独立 tmux 中运行 bash local.sh run。仅在空闲 GPU 1 上用冻结 SFT，时间上限 1200 秒，本次本地运行日志约 288 秒，约 0.08 GPU 小时。两阶段复核原图与首窗文件哈希、实际框、视觉像素、提示 token 与网格摘要。直接 C 的输入摘要与历史一致，历史为 58/96，本次 57/96，同 seed 不能保证不同批次生成完全一致。每臂保留全部 96 条，生成非法计错。相同深度使用相同 seed 规则，以题族配对，未假设 96 道独立题。
- 输入核对（本地材料） · 本地生成（本地材料） · 运行日志（本地材料） · 退出码（本地材料） · 离线核对（本地材料）。本次读分与生成没有修改服务器。原工作区指向的 RESEARCH_OS.md 和 GPU_EXPERIMENT_CHECKLIST.zh.md 绝对或相对入口在本机未找到，沿用仓库现有规范与本地面板程序。未启动正式训练或新一轮服务器评测。
- [原 SG 与 B16 轨迹](../gold_paths_20261219/REPORT.zh.md) · [原冻结中性回放](../neutral_kappa_20261219/REPORT.zh.md) · [原独立重答](../scale_probe_20261219/REPORT.zh.md)。原步骤、题型、最大裁图数各自保留。supply.csv 的 B16 仅一个冻结检查点，mean_per_step 仅在 SG 标签下解释为训练步均值。genuine 或 sub_unique 仅表示未明显创新高且旧峰明显高于起点的回升，不是恢复真值。
