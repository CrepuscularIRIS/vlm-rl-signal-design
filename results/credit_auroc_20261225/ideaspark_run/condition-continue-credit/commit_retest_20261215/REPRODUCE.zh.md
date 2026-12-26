# 冻结 Commit 复测说明

事前记录（本地材料） · 冻结代码校验表（本地材料） · [模板和切词](heads.py) · 评分（本地材料） · 既有轨迹（本地材料） · 汇总（本地材料）

- 本地工作目录为本文件所在目录。原始 B16 K8 和 F4 在上级 b_rc_training_20261206/receipts/headerfix1/step16/eval/baselines/B.jsonl，SHA256 为 d5db31729e4c477db3343bb4807beb0a2723f433b447f50419734b80b657a5b3。panel.json.gz 解压后 SHA256 为 1d8b25a1895db6cb4ce72250822f3c1f083cb7ff034782fbb35e00c1ff0231a7。
- 本地执行 `python check.py` 核对真实 tokenizer 和所有合法交卷文本。执行 `OPENBLAS_NUM_THREADS=1 python test_analysis.py` 对随机占位分数做分析程序维度和旧面板复算测试。临时数据自动清除，未用于报告。
- 冻结运行目录为 GPU_HOST 上 PROJECT_ROOT/evidence/commit_retest_20261215。输入清单在 ../eh_fixed_16_20261215_v1/eval16/panel/protocol.json，sig.json 从 ../potential_group_loo_20261215/supplement/states.csv.gz 的 uid、rep、k 和 sig 列恢复。经授权复测时使用新目录，拷贝 frozen.sha 及其中列出的文件，依次 `bash run.sh check` 和 `bash run.sh gpu`。首次侧重覆盖五来源、最长轨迹，第二次逐状态确认图片哈希、回执、坐标和上下文签名。四进程各自加载 SFT，持有共享锁，检查卡空闲，单次超时 6000 秒，不启动生成或优化器。复算已有结果无需再跑 GPU。
- 取回完毕后，在本目录执行 `sha256sum --quiet -c all.sha`、`sha256sum --quiet -c frozen.sha`、`bash process.sh`。先用 tables.py（本地材料） 合并原始读数。首裁和原图见 shared.py（本地材料）、paired.py（本地材料） 与 sensitivity.py（本地材料）。逐裁与独立后缀对比见 deep.py（本地材料）。bootstrap 使用固定折外预测，未重复拟合折内参数。
- D0 沿用题目原图和初始提示。D1 固定第一刀，D2–D5 保留自然轨迹原貌。neutral 将所有已完成请求改成统一 locate 及注明来源的句子，保留裁图、来源、坐标和回执。G3 保留最后交卷正文，neutral 仅处理中间请求。F/F0 的交卷来自预算清零提示，重放正文时放回正常预算历史。模板只改变离线测量。
- 选择题在 `<answer` 后取每项的 `>字母` 联合 token，对题目真实选项归一化。短答使用指定答案 token 的几何均值，对跨边界合并的内容独立分段编码。wrap 始终按完整标签一次编码。动作概率取 `Step k |` 后第一个 token，0.7 温度，图像占位 token 减 100。另保留温度 1 和五词头归一化读数。均不构造完整多 token 行为枚举。
