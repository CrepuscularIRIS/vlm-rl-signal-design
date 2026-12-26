"""Regenerate detailed numbers and confidence intervals from the frozen receipts."""
from pathlib import Path
import json, numpy as np
base=Path('receipts')
data=json.loads((base/'stats.json').read_text())
scale=json.loads((base/'attenuation.json').read_text())
old=json.loads((base/'backend.json').read_text())
tags=['sg9','sg10_16']
def cell(v):
    return f'{v[0]:.4f} [{v[1]:.4f}, {v[2]:.4f}]'
def tab(row):
    print('| '+' | '.join(str(a) for a in row)+' |')
def heading(*a):
    print()
    tab(a)
    tab(['---']*len(a))
def pair(k):
    return [cell(data[t]['scores'][k]) for t in tags]
print('# A 同位置复核详表\n\n[主报告](REPORT.zh.md) · [定义与代码](METHOD.zh.md) · [原始统计](receipts/stats.json)')
print('\n两列分开按原图族等权。方括号为 10,000 次图族 bootstrap 的 95% 区间。主比较为 Joint 的 T−G，其他为探索性指标，未做多重比较校正。')
for f in ['joint','caption','bbox']:
    print('\n## '+f.title())
    heading('表示或配对差','第 9 步','第 10–16 步')
    for z in [*'HXUTPG','T-G','P-G','H-G','X-U','H-T','T-P','T-X','G-U','end-H']:
        tab([z,*pair(f+'_'+z)])
print('\n## 字段配对及历史读数')
heading('读数','第 9 步','第 10–16 步')
for z in ['end','iou','vision']+[f+'_'+k for f in ['caption-bbox','joint-bbox','joint-caption'] for k in 'HXUTPG']:
    tab([z,*pair(z)])
print('\n## 预期项与原始核的关系\n\n以下统计在各自的原始尺度上比较。raw 为去自项的平均内积差，cosTP 为单请求 T 和 P 的余弦均值，ratioGT 为单请求 G 与 T 的范数比均值。')
heading('字段与量','第 9 步','第 10–16 步')
for f in ['joint','caption','bbox']:
    for z in ['raw_T','raw_P','raw_TP','raw_G','raw_T-G','cosTP','ratioGT']:
        tab([f+' '+z,*pair(f+'_'+z)])
print('\n## 同题置换参照\n\n保持每题成功数，重新分配标签，T 和 G 共享置换。以下为置换均值和 95% 参考范围。')
heading('读数','第 9 步','第 10–16 步')
for z in ['joint_T','joint_G','joint_T-G']:
    tab([z,*[cell(data[t]['null'][z]) for t in tags]])
print('\n## 各步与来源\n\n仅描述组均值，不替代图族主统计。来源不足 15 族或 30 对不做推断。')
heading('批次','步骤或来源','题组','Joint T','Joint P','Joint G','T−G','BBox H','BBox P','BBox G')
for axis in ['step','src']:
    for tag in tags:
        for label,v in data[tag][axis].items():
            tab([tag,label,v['groups'],*[f"{v['qmean'][k]:.4f}" for k in ['joint_T','joint_P','joint_G','joint_T-G','bbox_H','bbox_P','bbox_G']]])
print('\n## 事后描述性检查\n\n看到第 9 步结果后增加。使用同一组原始 Gram，沿 $T-cP$ 重新计算余弦与排序。两端与主结果核对。中间值只描述变化形状，不用于选择参数或重复检验。')
heading('批次','字段','c=0','0.25','0.50','0.75','1.00')
for tag in tags:
    for f,v in scale[tag].items():tab([tag,f,*[f'{a[0]:.4f}' for a in v.values()]])
print('\n## 本地与历史服务器后端\n\n旧回放使用 FlashAttention 2 和原生视觉入口。本地使用 SDPA 和等价线性投影。前两列为第 9 步，后两列为跨步复核。')
heading('读数','本地','历史','本地','历史')
for k in old['sg9']:
    tab([k,*[f'{v:.4f}' for tag in tags for v in old[tag][k][:2]]])
print('\n## 数值核验\n\n核误差为对应非对角余弦差绝对值，mean_logp 为每条请求的平均对数概率差绝对值，relative_gram_error 为分解最大绝对误差除以该题该字段 T 核最大值。')
heading('读数','均值','P95','最大值')
for k,v in data['audit'].items():tab([k,*[f'{v[z]:.6g}' for z in ['mean','p95','max']]])
q=data['direct']
print(f"\n完整前向抽检 {len(q)} 条，共 {sum(r['n'] for r in q)} 个 token。最低单 token 余弦 {min(r['cos_min'] for r in q):.6f}，最低请求平均余弦 {min(r['cos_mean'] for r in q):.6f}，按 token 加权的平均绝对 logp 差 {np.average([r['lp_mae'] for r in q],weights=[r['n'] for r in q]):.5f}，最大单 token 绝对差 {max(r['lp_max'] for r in q):.5f}。")
