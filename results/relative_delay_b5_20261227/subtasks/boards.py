"""Regenerate the two B5-only leaderboards from the verified paired records."""
import csv
import io
import sys
from fractions import Fraction
from collections import defaultdict
from verify import BOARDS, ROOT, inputs, read, subsets

MODELS = ('A51','B51','Delay','PositiveDelay','RelativeDelay')
NAMES = ('A51','B51','Fixed Delay','Positive Delay','Relative Delay')
TITLES = dict(zip(BOARDS, ('MME-RealWorld Lite','TreeBench','MMStar','ChartQA','V*',
                          'O3Bench','HRBench 4K','HRBench 8K','WorldBench','MMMU Pro','VisualProbe Hard')))
AXES = {'category':'主分类','topic':'二级任务','subtype':'细分任务','domain':'场景合计',
        'images':'输入图片数','target_count':'标注目标数','reference':'参考图可用性','cycle':'选项轮次'}
NOTES = {
    'mme_lite':'分别列出感知和推理、9 个任务与场景组合、39 个细类及 5 个场景合计。场景合计跨感知与推理。细类沿用数据集原始拼写。',
    'treebench':'原始标签分为感知与推理两类，包含 10 个二级任务。',
    'mmstar':'每个主类 250 题，共 18 个二级任务。另列参考图可用性，5 道引用缺失题仍按原判计分。',
    'chartqa':'按原始 human_test 和 augmented_test 分组。数值允许相对误差 5%，文本忽略大小写及首尾空白。',
    'vstar':'direct_attributes 为直接属性，relative_position 为相对位置。',
    'o3bench':'按图表和地图分组。另按标注目标数分组，3+ 指三个及以上目标。',
    'hrbench_4k':'4K 和 8K 各有 200 组题，每组四种选项排列，按 800 次作答计分。轮次不是独立问题。',
    'hrbench_8k':'与 4K 采用相同分组。single 和 cross 为原始任务标签。',
    'worldbench':'沿用题单中的七个领域。',
    'mmmu_pro':'按 30 个学科分组，另列单图与多图。',
    'visualprobe_hard':'106 题均来自 Hard，题单没有更细的任务标签，保留整榜。'
}


def calculate(mode):
    ref = {(r['benchmark'],r['split'],r['group'],r['model']):r for r in read('scores.csv')}
    out = {}
    for b,axis,group,items in subsets(inputs()):
        key = b,axis,group
        n = len(items)
        scores = out[key] = {}
        tag = '_latest' if mode=='latest' else ''
        base = 'B51'+tag+'_correct'
        for m in MODELS:
            prefix = m+tag
            source = ref[key+(m,)]
            if prefix+'_correct' not in items[0]:
                assert m=='RelativeDelay' and mode=='latest' and not source['latest_correct']
                scores[m] = None
                continue
            y = [r[prefix+'_correct'] for r in items]
            c = [r[prefix+'_crops'] for r in items]
            flips = [a-r[base] for a,r in zip(y,items)]
            correct = sum(y)
            assert correct == int(source[mode+'_correct']) and n==int(source['n'])
            assert abs(sum(c)/n - float(source[mode+'_mean_crops'])) < 1e-6
            assert c.count(5)==int(source[mode+'_full5']) and c.count(0)==int(source[mode+'_zero'])
            scores[m] = dict(n=n, correct=correct, accuracy_pct=round(100*correct/n,6),
                             mean_crops=round(sum(c)/n,6), zero=c.count(0), full5=c.count(5),
                             gain_vs_B51=flips.count(1), loss_vs_B51=flips.count(-1),
                             net_vs_B51=sum(flips), delta_pp=round(100*sum(flips)/n,6))
    return out


def wide(data):
    buf = io.StringIO()
    w = csv.writer(buf,lineterminator='\n')
    fields = list(next(iter(data.values()))['A51'])[1:]
    w.writerow(['benchmark','split','group','n']+[m.replace(' ','')+'_'+k for m in NAMES for k in fields])
    for key,t in data.items():
        w.writerow([*key,t['A51']['n']]+[t[m][k] if t[m] else '' for m in MODELS for k in fields])
    return buf.getvalue()


def table(head, rows):
    return '\n'.join(['| '+' | '.join(head)+' |','|---|'+'---:|'*(len(head)-1)]+
                     ['| '+' | '.join(str(x).replace('|','&#124;') for x in row)+' |' for row in rows])


def scoreline(title,t):
    best = max(s['correct'] for s in t.values() if s)
    row = [title,t['A51']['n']]
    for m in MODELS:
        s=t[m]
        if not s:
            row.append('')
            continue
        score=f"{100*s['correct']/s['n']:.2f}"
        row.append('**'+score+'**' if s['correct']==best else score)
    return row


def markdown(data,mode):
    full = mode=='full'
    other = '[Latest 附榜](LATEST.md)' if full else '[Full 主榜](README.md)'
    title = 'Full 主榜' if full else 'Latest 附榜'
    blocks = ['# B5 · '+title+' · 51 步',
              f'{other} · [本榜完整小分与改对改错]({mode}.csv) · [下载离线筛选表](B5.html) · [复算](boards.py)',
              ('**Full 保留所有历史回图。**' if full else '**Latest 仅保留最新一张回图。** Relative Delay 缺测，整列留空，不参与排序。')+
              ' 原始题图、题目参考图、历史文字和框均保留。每题采样一次，最多成功裁图 5 次。11 榜共 12,296 题。']
    blocks.append('A51 为 GRPO，B51 加入全对组 B0。三个延迟版本依次是固定剂量回拨（Fixed Delay）、正向证据增益回拨（Positive Delay）和低清对照加相对优势回拨（Relative Delay）。不同版本也改变了信用大小或作用范围。')
    blocks.append('## 五个检查点')
    summary=[]
    for m,name in zip(MODELS,NAMES):
        r=data['combined11','micro','All'][m]
        if not r:
            summary.append([name]+['']*7)
            continue
        scores=[data[b,'all','All'][m] for b in BOARDS]
        macro=sum(Fraction(s['correct'],s['n']) for s in scores)*100/11
        summary.append([name,f'{float(macro):.2f}',f"{r['accuracy_pct']:.2f}",r['correct'],
                       f"{r['net_vs_B51']:+d}" if m!='B51' else '基线',
                       f"{r['mean_crops']:.3f}",r['zero'],r['full5']])
    blocks.append(table(['模型','Macro %','Micro %','正确','较 B51 净增','均裁','零裁','满 5'],summary))
    blocks.append('Macro 是 11 榜准确率的等权平均，Micro 和裁图统计按题汇总。所有增减都以本页 B51 为基准。未作答题计入分母。')
    if full:
        blocks.append('**哪些小分决定了差异？** Relative Delay 在原九榜净增 2 题，ChartQA 净增 55 题，MMStar 净增 24 题。ChartQA 人工题和增强题分别净增 20、35 题。MMStar 的实例推理和数学各净增 12 题，其余四类合计持平。')
        blocks.append('**两套图表题的方向相反。** 下表按同题正确数计算净增，列顺序与后文一致。')
        rows=[]
        for b,g in [('chartqa','human_test'),('chartqa','augmented_test'),('o3bench','chart'),('o3bench','map')]:
            t=data[b,'category',g]
            rows.append([TITLES[b]+' · '+g,t['B51']['n']]+[f"{t[m]['net_vs_B51']:+d}" for m in MODELS[2:]])
        blocks.append(table(['子任务','题数',*NAMES[2:]],rows))
    blocks.append('## 分榜准确率（%）')
    blocks.append('每行最高分加粗，并列全部标出。子任务表不重复加权。不同层级可以包含同一题，不能相加。单次评测的小分差异不代表统计显著。')
    blocks.append(table(['榜单','题数',*NAMES],[scoreline(TITLES[b],data[b,'all','All']) for b in BOARDS]))
    blocks.append(' · '.join(f'[{TITLES[b]}](#b{i})' for i,b in enumerate(BOARDS,1)))
    for i,b in enumerate(BOARDS,1):
        blocks.extend([f'<a id="b{i}"></a>',f'## {i}. {TITLES[b]}',NOTES[b]])
        for a,caption in AXES.items():
            items=[(g,t) for (board,axis,g),t in data.items() if b==board and a==axis]
            if not items: continue
            if a in ('subtype','topic'):
                sections=defaultdict(list)
                for g,t in items:
                    path,leaf=g.rsplit(' / ',1)
                    sections[path].append(scoreline(leaf,t))
                for path,lines in sections.items():
                    blocks.extend(['### '+path.replace('_',' '),table([caption,'题数',*NAMES],lines)])
            else:
                lines=[scoreline(g,t) for g,t in items]
                blocks.append(table([caption,'题数',*NAMES],lines))
        if b=='visualprobe_hard':
            blocks.append(table(['难度','题数',*NAMES],[scoreline('Hard',data[b,'all','All'])]))
    blocks.extend(['## 复核与口径',
        '本榜 CSV 含正确题数、准确率（%）、均裁、零裁、满 5、相对 B51 改对和改错的题数、净增及百分点差。combined11 和 original9 是按题汇总行。原九榜不含 ChartQA 和 MMStar。',
        '使用同一匿名序号连接 [Full 逐题数据](../paired.csv) 与 [子任务标签和 Latest 数据](labels_latest.csv)。原九榜和补测的历史记录在 6 个重叠榜、13,235 对模型与题目上正误和裁图数一致。详见[校验记录](checks.json)。',
        '在此目录运行 `python -B boards.py` 可从逐题记录复算两榜并核对本页和 CSV。无需 GPU 或网络。'])
    return '\n\n'.join(blocks)+'\n'


if __name__=='__main__':
    for mode,report in [('full','README.md'),('latest','LATEST.md')]:
        data = calculate(mode)
        for name,text in [(report,markdown(data,mode)),(mode+'.csv',wide(data))]:
            f = ROOT/name
            if '--write' in sys.argv:
                f.write_text(text,encoding='utf8')
            assert f.read_text(encoding='utf8')==text,name
        print(mode,len(data),'groups verified')
