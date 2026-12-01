# Condition Continue：两个独立训练实验的实际设计与公式

日期 2026-11-30 EST。固定评测统一使用 Formal B11，不混用 B5。训练仍为最多 5 次实际裁图；两组从同一 4K SFT 独立开始（不是 Shadow 权重续训），冻结视觉塔，Caption v5.1，G8 保持自然完整根探索，严格终答 Y∈{0,1}，无框/过程标注、无外部 Judge。

| 共用配置 | 值 |
|---|---|
| 基座 SFT | sft_fv2beh4kch_q3vl4b / Qwen3-VL-4B |
| 根组与题流 | 自然 G8；每步256题组；固定 pass order；51步总调度 |
| 学习率与样本 | lr=1e−6，1步warmup，T=1.0，clip low/high=0.2/0.3 |
| 裁图协议 | training budget 5；正式 B11 evaluation 11，固定9榜8296题 |
| 额外分支 | 只用于信用；不参加自然G8均值、不入actor loss |
| 任务区分 | 实验1：继续/停止；实验2：继续时选复查还是回退 |

## 实验 1：Shadow Commit Full-delta LOO-PBRS（51步已完成）

自然 G8 先跑完；有效混合组深轮的每个自然动作前，保留完整已获得的视图与文本，用同策略强制 commit 做一次 greedy 立即作答。合法分数为 S∈{0,1}，非法缺测 NA；根轮人为 S=0，无该轮探针。定义：

```math
\Delta_{i,t}=Y_i-S_{i,t},\quad
 A_i^Y=\frac{Y_i-\bar Y_g}{d_g},\quad d_g=\sigma^{Y}_{g,\mathrm{sample}}+10^{-6}.
```

令 R_{g,t} 是同题同自然轮实际到达的有效轨迹，m=|R|。对混合根组、m≥2 且全员 S 合法的组轮替换整段自然策略优势：

```math
 A^{(1)}_{i,t}=\frac{\Delta_{i,t}-\frac{1}{m-1}\sum_{j\in R,j\ne i}\Delta_{j,t}}{d_g}
 =\frac{m\Delta_{i,t}-\sum_{j\in R}\Delta_{j,t}}{(m-1)d_g}.
```

同分仍参与中心化；纯组零优势、单成员/缺测组轮回落为 stock。根轮也按 LOO（完整 G8 根倍率8/7）。余项保持 stock loss、clip、mask。PBRS 势函数差只解释剩余回报 Y−S 的恒等式；实际并不替换 reward/returns。详见[实际代码与公式](../shadow_commit_loo_b11_20261130/METHOD.zh.md)、[B11结果](../shadow_commit_loo_b11_20261130/FORMAL_B11.zh.md)。

## 实验 2：Paired Continue（训练中，暂定第8步结束）

从独立的同一 4K SFT 起步，不继承实验1权重、Shadow 探针或 LOO。冻结51步调度，实际 stop step=8，保存频率2步、滚动保留两个完整 checkpoint。没有把 schedule 改成8步。当前真实 run 为 paired_continue_gate8_20261201T022834Z。

自然 G8 先完结、筛有效混合组。每题按固定自然槽位取第一个第二轮合法 re_examine 或 fallback 头，至多一条辅助 suffix。复制 **第二轮生成前** 的完整图像历史与视图坐标、回执、token 和剩余预算；辅助枝仅预填相反行为头（re_examine ↔ fallback），让同策略采样描述/框，真实执行第二裁和后续动作直至终局，严格评分。行为词不保证实际取景不同；按真实绝对原图坐标框检查两侧交付与 IoU。

令 I_i=1 当且仅当这条自然轨被选中、两臂均实际合法交付第二视图、两臂终答合法且实际第二框的 IoU<0.9。实际代码的额外项：

```math
 A^{(2)}_{i,t}=A_i^Y+
 \mathbf 1_{t=2} I_i\,
 \frac{Y_i^{nat}-Y_i^{alt}}{2d_g}.
```

自然独胜加 +1/(2d_g)、辅助独胜加 −1/(2d_g)、平局为0；仅改该自然轨第二轮策略 token（行为头、描述、坐标），其他回合，尤其首轮和终末 commit，完全保留标准优势。辅助枝不参加根组统计或 actor loss。根标准差沿用真实有效根组；纯组不分枝，合法性失败或近同窗不加项。与 Shadow 不同，**本机制只增强 stock 符号而非反转它**，由运行代码明确检查。单枝续写仍受推理随机性影响，也未证明行为头是唯一的因果决定因素。

已校验服务器运行源文件 SHA：[paired_credit.py](paired_credit.py) · [paired_rollout.py](paired_rollout.py) · [paired_live.py](paired_live.py) · [实际配置](checkpoint_policy.json) · [适配器 CPU preflight](paired_adapter_preflight.json) · [运行源 SHA](paired_runtime_hashes.json)。
