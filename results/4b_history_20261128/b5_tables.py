"""Build public aggregate tables and figures from numeric-only existing B5 ledger extraction."""
import csv,json,pathlib,sys,math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=pathlib.Path(sys.argv[1]);d=json.loads((p/'b5_behavior.json').read_text());ms=['SFT','Standard GRPO','B4 v5','CoordFull','TreeOPO'];ws=['locate','re_examine','fallback','commit','abstain','unparsed'];M={(r['model'],r['benchmark']):r for r in d['metrics']};W={(r['model'],r['benchmark'],r['word']):r for r in d['keywords']};R={m:M[m,'micro'] for m in ms};macro={m:sum(r['correct']/r['n'] for (a,b),r in M.items() if a==m and b!='micro')/9 for m in ms};b5n=8296
assert len(d['source_files'])==385 and all(r['n']==b5n for r in R.values());assert [R[m]['correct'] for m in ms]==[4069,4490,4441,4481,4354]
for m,r in R.items():
 assert sum(r.get('crop_'+str(i),0) for i in range(6))==r['n'];assert sum(i*r.get('crop_'+str(i),0) for i in range(6))==r['crop_total'];assert sum(W[m,'micro',w]['turns'] for w in ws)==r['turns'];assert sum(r.get('post_first_crop_step2_'+w,0) for w in ws)==r['post_first_crop_step2']
for a in d['paired']:
 assert sum(a.get('outcome_'+x,0) for x in ('00','01','10','11'))==a['n']
 assert sum(a.get('crop_'+x,0) for x in ('fewer','equal','more'))==a['n']
for m in ms:
 assert sum(r['n'] for (a,b),r in M.items() if a==m and b!='micro')==b5n

def tocsv(name,rows):
 fields=list(dict.fromkeys(k for r in rows for k in r));
 with (p/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
for name,rows in [('b5_metrics.csv',d['metrics']),('b5_keywords.csv',d['keywords']),('b5_keyword_by_turn.csv',d['steps']),('b5_paired.csv',d['paired']),('b5_sources.csv',d['source_files'])]:tocsv(name,rows)
def table(title,headers,rows):return '\n## '+title+'\n\n| '+' | '.join(headers)+' |\n|'+'|'.join(['---']+['---:']*(len(headers)-1))+'|\n'+'\n'.join('| '+' | '.join(map(str,row))+' |' for row in rows)+'\n'
def pct(a,b):return f'{100*a/b:.2f}%' if b else '—'
def cell(a,b):return f'{a:,} ({pct(a,b)})'
header='''# 4B B5 关键词与实际工具行为全量对照\n\n**2026-11-28，五模型 × 8,296 个同键题目，九项 Benchmark，一次采样，预算 B5。** 当前 TreeOPO 的九项评测已完成。标准对照为冻结视觉塔的 SFT→GRPO step51，而不是早期 54.68% 的 GRPO。五个任务的 385 份轨迹文件全部逐行读取，UID+sample_idx、benchmark、GT、answer_kind 一一核对；本页只发布聚合数值，无题面、答案或标识。记录源及 SHA 见 [b5_sources.csv](b5_sources.csv)。\n\n关键词是 evaluator 的 `turn.parsed.behavior` 字段，不是任意正文字符串；所有记录的生成轮（包含不合法轮）进入分母，缺失或不在五词表写 `unparsed`。实际裁图以 `box_abs` 与 `boxes_abs` 对齐确认；关键词是模型所声明的行动意图，并非恢复成功或真实有效取证的标签。`HOLD / REVISE` 是可选事实维护行，不是五类行为词。`RULE / CALC` 是规则和计算行。源中的严格 scorer 原样复用。\n\n**B11：待独立评测回执**，本页不以 B5 外推 B11，不将不同预算合并；同样的表格字段待有完整 B11 记录后按模型与预算分开填写。\n'''
rows=[]
for m in ms:
 r=R[m];rows.append([m,r['correct'],pct(r['correct'],r['n']),f'{100*macro[m]:.2f}%',f'{r["crop_total"]/b5n:.3f}',pct(r['crop_0'],b5n),pct(r['crop_5'],b5n),pct(r['protocol_clean'],b5n),f'{r["gen_tokens"]/b5n:.1f}',f'{r["prompt_tokens"]/b5n:.1f}'])
s=header+table('1. 固定评测与成本（Micro）',['模型','正确数','严格 Micro','九榜 Macro','裁图/题','零裁率','用满 B5','协议合法率','生成 token/题','处理 prompt token/题'],rows)
s+=table('2. 0–5 次实际裁图分布（轨迹数/百分比）',['模型']+[str(i)+' 裁' for i in range(6)]+['合计'],[[m]+[cell(R[m].get('crop_'+str(i),0),b5n) for i in range(6)]+[b5n] for m in ms]);s+='\n分母均为 8,296，未答和协议错误也保留在总数内。\n'
s+=table('3. 五类行为关键词总频次（次数/全部生成轮占比）',['模型','生成轮总数']+ws,[[m,R[m]['turns']]+[cell(W[m,'micro',w]['turns'],R[m]['turns']) for w in ws] for m in ms]);s+='\n各词占比以**生成轮**为分母，不是题数；不同裁图长度使生成轮数有差异。`abstain` 未出现不代表全部都合法作答。\n'
s+=table('4. 首轮执行 crop 后第 2 个生成轮的决策',['模型','可观察首裁后第二轮数']+ws,[[m,R[m]['post_first_crop_step2']]+[cell(R[m].get('post_first_crop_step2_'+w,0),R[m]['post_first_crop_step2']) for w in ws] for m in ms]);s+='\n在第一生成轮实际执行裁图、且存在第二生成轮的轨迹内统计。不等价于同前缀反事实，因为模型首裁选择不同。\n'
s+=table('5. Recover / re-examine 与真正发出的工具调用（轨迹级及实际 crop）',['模型','含 fallback 轨迹','含 re_examine 轨迹','fallback 执行/声明','fallback 有前窗的实际 crop','其中从原图且新窗≥50%在前窗外','re_examine 执行/声明'],[[m,cell(W[m,'micro','fallback']['trajectories'],b5n),cell(W[m,'micro','re_examine']['trajectories'],b5n),f'{W[m,"micro","fallback"]["executed_crop"]}/{W[m,"micro","fallback"]["turns"]}',W[m,'micro','fallback']['crop_with_predecessor'],cell(W[m,'micro','fallback']['original_switch_ge50'],W[m,'micro','fallback']['crop_with_predecessor']),f'{W[m,"micro","re_examine"]["executed_crop"]}/{W[m,"micro","re_examine"]["turns"]}'] for m in ms]);s+='\n"从原图且新窗≥50%在前窗外"是几何变化代理，分母为本词有前一实际裁图的执行次数。扩大上下文、回到更早且非原图视图也可能是合理 fallback，但不会被这个狭义代理计入；已有事实框不足，不能把换区视为找回证据。\n'
s+=table('6. 实际几何行为、协议与事实维护（每轨均值；可选行另列原始次数）',['模型','嵌套','精确复拍','近似复拍 IoU≥.9','包含式微缩','相邻窗不相交换区','工具拒绝','HOLD','REVISE','RULE','CALC'],[[m]+[f'{R[m].get(k,0)/b5n:.3f}' for k in ('nested','exact_repeat','near_repeat','contained_refinement','disjoint_switch','rejected')]+[R[m].get('update_'+k,0) for k in ('HOLD','REVISE','RULE','CALC')] for m in ms])
s+=table('7. 裁图和答对、答错的关系（描述性）',['模型','答对平均裁图','答错平均裁图','与标准 GRPO 同题新增正确','与标准 GRPO 同题失去正确'],[[m,f'{R[m]["correct_crop_sum"]/R[m]["correct"]:.3f}',f'{R[m]["wrong_crop_sum"]/(b5n-R[m]["correct"]):.3f}',next((x.get('outcome_01',0) for x in d['paired'] if x['model']==m and x['benchmark']=='micro'),'—'),next((x.get('outcome_10',0) for x in d['paired'] if x['model']==m and x['benchmark']=='micro'),'—')] for m in ms]);s+='\n答错时裁得多可能由题目难度、失败搜索和无法停下共同造成；不证明多裁导致失败。\n'
benches=[b for a,b in M if a==ms[0] and b!='micro'];s+=table('8. 分 Benchmark（准确率 / 平均裁图）',['Benchmark','n']+ms,[[b,M[ms[0],b]['n']]+[f'{pct(M[m,b]["correct"],M[m,b]["n"])} / {M[m,b]["crop_total"]/M[m,b]["n"]:.2f}' for m in ms] for b in benches])
s+='\n## 9. 如何使用这些表\n\n- [全部分 Bench 数值、裁图直方图和行为计数](b5_metrics.csv)；[分 Benchmark/关键词/执行统计](b5_keywords.csv)；[每个生成轮关键词](b5_keyword_by_turn.csv)；[同题得失、裁图数量比较](b5_paired.csv)。\n- [Recover 与方法设计谱系](METHODS_AND_RECOVERY.zh.md)：词义、语义恢复与真实操作、历史同前缀诊断。\n- [源文件 SHA](b5_sources.csv)；[聚合原表](b5_behavior.json)，[服务器提取脚本](b5_behavior.py)，[重画及表格脚本](b5_tables.py)。本轮只 CPU 回读已有日志。\n\n![B5 crop distribution and behavior](b5_behavior.png)\n'
(p/'B5_BEHAVIOR.zh.md').write_text(s)
# concise comparison plot, same five colors/method order
plt.rcParams.update({'font.size':9,'axes.grid':True,'grid.alpha':.2,'figure.dpi':140});fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained');colors=plt.cm.tab10.colors
for i,m in enumerate(ms):
 r=R[m];axes[0,0].plot(range(6),[100*r.get('crop_'+str(j),0)/b5n for j in range(6)],marker='o',label=m,color=colors[i]);
axes[0,0].set(title='Executed crop count distribution',xlabel='Crops',ylabel='% trajectories');axes[0,0].legend(fontsize=8)
for a,den,get,title in [(axes[0,1],lambda m:R[m]['turns'],lambda m,w:W[m,'micro',w]['turns'],'Behavior keywords: all logged turns'),(axes[1,0],lambda m:R[m]['post_first_crop_step2'],lambda m,w:R[m].get('post_first_crop_step2_'+w,0),'Second generated turn after executed first crop')]:
 bottom=[0]*len(ms)
 for i,w in enumerate(ws):
  vals=[100*get(m,w)/den(m) for m in ms];a.bar(ms,vals,bottom=bottom,label=w,color=colors[i]);bottom=[v+x for v,x in zip(vals,bottom)]
 a.set(title=title,ylabel='% turns');a.tick_params(axis='x',rotation=16);a.legend(fontsize=7,loc='upper left',bbox_to_anchor=(1,1))
a=axes[1,1];x=range(len(ms));a.bar([v-.18 for v in x],[100*R[m]['crop_0']/b5n for m in ms],width=.36,label='Zero crops');a.bar([v+.18 for v in x],[100*R[m]['crop_5']/b5n for m in ms],width=.36,label='Hit B5');a.set_xticks(list(x),ms,rotation=16);a.set(title='Zero-crop and budget hit',ylabel='% trajectories');a.legend()
fig.suptitle('Matched full-nine B5 | 8,296 per model | observed protocol words are not correctness labels')
for ext in ('png','pdf'):fig.savefig(p/f'b5_behavior.{ext}',bbox_inches='tight')
plt.close(fig)
# update the direct endpoint table to include TreeOPO; derive from exactly same readout rather than stale early summary
end=[dict(method=m,n=b5n,strict_accuracy_pct=100*R[m]['correct']/b5n,mean_crops=R[m]['crop_total']/b5n) for m in ms];tocsv('full9_b5_endpoints.csv',end)
fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
for a,k,label in zip(axes,['strict_accuracy_pct','mean_crops'],['Strict accuracy (%)','Mean crops']):
 vals=[r[k] for r in end];bars=a.bar(ms,vals,color=colors[:len(ms)]);a.bar_label(bars,fmt='%.3f');a.tick_params(axis='x',rotation=15);a.set_ylabel(label);a.set_ylim(0,max(vals)*1.2)
fig.suptitle('Existing full-nine B5 evaluation | n=8,296 per model | paired keys verified')
for ext in ('png','pdf'):fig.savefig(p/f'full9_b5_endpoints.{ext}',bbox_inches='tight')
plt.close(fig)
print('PASS: B5 five-model key-matched aggregates, 385 shards, 41,480 trajectories')
