from pathlib import Path
from collections import Counter
import json,re
s=json.load(open('search.json'))
p={i:x for i,x in enumerate(s,1) if i not in [13,14,15,27,29,30,32]}
def esc(x):return str(x or '—').replace('|','／')
lines=['# Probe 在训练中的作用与经典信用分配文献','', '美东 2026-12-18。检索窗口 2024–2026，另追溯经典文献。检索用于识别可能的机制，不是系统综述。','', '## 一　跨库检索原序','', 'arXiv 10，OpenAlex 15，Crossref 15，DBLP 0，OpenReview 0，Semantic Scholar 0。共 40 条，合并 5 条重复，35 篇中排除 7 篇，保留 28 条。按题名和可用摘要人工筛选，缺摘要的记录保留待核。保留检索编号。引用量、刊名与日期来自索引，0 可含缺失。','', '| # | 题名 | 日期 | 来源刊会 | 被引 | 检索分 | 数据库 |','|---|---|---|---|---:|---:|---|']
for i,x in p.items():
 t=('[survey] ' if x.get('is_survey') else '')+x['title']
 lines.append(f"| [{i}]({x['url']}) | {esc(t)} | {x['publication_date'] or x['year']} | {esc(x['venue'])} | {x['citation_count']} | {x['relevance_score']} | {', '.join(x['found_in'])} |")
lines.extend(['','缺摘要的编号为 '+ '、'.join(str(i) for i,x in p.items() if not x['abstract'])+'。20–22 是公开评审与编辑意见，23 是书章，并非独立算法。13 为题目合成，14、15、27、29、30、32 与本问题关联弱。','', '## 二　跨库结果之外的原文补查','', '| 论文 | 年份 | 位置 | 可借鉴之处 |','|---|---|---|---|'])
refs=[
('Horde','https://people.bordeaux.inria.fr/degris/papers/Sutton_Horde_aamas_11.pdf','2011','AAMAS','同时预测不同未来事件，可独立于任务奖励'),
('GAE','1506.02438','2016','§4','折扣残差、势函数和回传距离'),
('UNREAL','1611.05397','2017','辅助任务','奖励预测训练共享表征'),
('Reward Shaping in Episodic Reinforcement Learning','https://www.ifaamas.org/Proceedings/aamas2017/pdfs/p565.pdf','2017','AAMAS','有限轨迹的终端势处理'),
('RUDDER','1806.07857','2019','NeurIPS','回报重分配和预测差'),
('ReProbe','2511.06209','2026','ACL','借助带步骤标注的探针验证中间推理，推理搜索使用'),
('PAIR','2605.17877','2026','§3 和附录','前缀污染下的过程奖励、注意力校正和饱和风险'),
('POISE','2605.07579','2026','§2–3','同题独立轨迹的内部状态用于估计基线'),
('Hidden-Align','2606.03234','2026','方法与消融','同题成功解提交前的隐状态对齐，不需要 Probe'),
('Le Critique','2608.16739','2026','§3.1','允许训练期价值函数看到固定参考答案'),
('ProbePO','2610.24515','2026','§3','稀疏采样只作测量，原轨迹内信用重分配'),
('BELT','2610.30450','2026','§3、§6.4','四种事件分开预测，复用状态学习停止控制'),
('SV-Rescue','2610.40998','2026','§5.1','仅对错误轨迹进行表征方向修正'),
('CARTER','2612.16930','2026','§4、表4','Probe 作训练提示和成功辅助项的开关'),
('SPIRO','2612.20130','2026','§3.2–3.3','分段打分、等长比较、冻结读者')]
for t,url,y,loc,n in refs:
 if not url.startswith('https'):url='https://arxiv.org/pdf/'+url
 lines.append(f'| [{t}]({url}) | {y} | {loc} | {n} |')
lines.extend(['','## 三　检索小结','','**范围**　检索式为 '+ '、'.join(re.findall("'([^']+)'",Path('search.py').read_text().split('qs=')[1].splitlines()[0]))+'。首轮保留 28 条，另表列 15 篇原文。','', '**趋势**　样本偏向近两年的预印本，含 ACL Findings、ICLR、EMNLP、TMLR。跨任务重叠主要在方法设计，未见重复第一作者主导，不能推断领域年度增长。','', '**主题**　内部表征与更新位置见 1、10、11。势差与过程验证见 2、3、6。重采与预算配置见 4、9、18。长程信用见 5、17、24。综述见 33、34、35。','','**题名高频词**','','| 词 | 篇数 |','|---|---:|'])
terms=Counter(w for x in p.values() for w in sorted(set(re.findall('[a-z]+',x['title'].lower()))-set('of a for in the with and to an is from its how on by own through are as it when at not their can do'.split())))
for w,n in terms.most_common(5):lines.append(f'| {w} | {n} |')
lines.extend(['','**有明确刊会字段的研究论文引用前五**　仅按元数据，未据此认证录用。','','| 排名 | 题名 | 年份 | 被引 |','|---|---|---|---:|'])
for j,x in enumerate(sorted([x for i,x in p.items() if x['venue'] and 'arxiv' not in x['venue'].lower() and i!=23],key=lambda x:-x['citation_count'])[:5],1):lines.append(f"| {j} | {x['title']} | {x['year']} | {x['citation_count']} |")
lines.extend(['','**第一作者被引前五**','','| 排名 | 作者 | 篇数 | 被引 |','|---|---|---:|---:|'])
authors=Counter(x['authors'][0] for x in p.values() if x['authors'])
cs=Counter()
for x in p.values():
 if x['authors']:cs[x['authors'][0]]+=x['citation_count']
for j,(a,c) in enumerate(cs.most_common(5),1):lines.append(f'| {j} | {a} | {authors[a]} | {c} |')
lines.extend(['','**阅读顺序**　先读 GAE §4 处理边界，再读 SPAE 对照 Gold，接着看 BELT 的四个标签及消融、Le Critique 的特权基线，最后看 PAIR 中错误前缀对探针的影响。','','**检索限制**　安装版 CLI 缺少 --json，用同一技能的 Python 接口和原始去重排序函数存档。Semantic Scholar 限流，OpenReview 认证失败，DBLP 解析失败，arXiv 一条查询未完成。以下为失败日志原文。','','```text',Path('errors.log').read_text().strip(),'```',''])
Path('INDEX.zh.md').write_text('\n'.join(lines))
