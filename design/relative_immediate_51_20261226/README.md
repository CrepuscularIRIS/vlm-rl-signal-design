# Relative Immediate 51

[冻结方案](PLAN.zh.md) · [严格等量公式](runtime/formal_v1/code_grpo/equal_mass.py) · [优势写入](runtime/formal_v1/code_grpo/path_credit.py) · [准入判定](eligibility.py) · [配对统计](eval_queue/decision.py)

本目录提供信用模块、相关读分和掩码代码、测试、历史账本回放、条件检查与统计实现。服务器训练框架、私有数据、检查点、题族清单和运行回执未放入公开仓库。以下测试使用合成输入，需 Python 3.11、PyTorch、Pillow 和 pytest。

```bash
python -m pytest -q test_mass.py test_credit.py test_eligibility.py
```

持有既有 Delay 训练账本时，可在 CPU 上运行以下复算。目录需要包含 cost_steps.jsonl 和 cost_rollouts.jsonl。

```bash
CUDA_VISIBLE_DEVICES="" python replay.py /path/to/delay_ledger
```

[验收摘要](replay_summary.json)记录真实账本上的工程校验。训练是否获准以正式九榜全量结果为准。
