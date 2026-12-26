"""Write a compact, directly checkable case appendix using the original generated text."""
from pathlib import Path
import json,pandas as pd
D=Path(__file__).resolve().parent
t=pd.read_csv(D/'histories.csv');p=D.parent/'probe'
examples=[('SG51','o3bench:283'),('A51','o3bench:283'),('B51','o3bench:283'),('A51','o3bench:91'),('B51','o3bench:95'),('B51','o3bench:2')]
with open(D/'CASES.zh.md','w') as f:
 def w(x):print(x,file=f)
 w('# 同图换文逐条对读\n\n沿用原重答报告列举的案例。下表为合法选项内部归一化后的百分数，表后为既有重答正文，无新增采样。\n')
 for arm,u in examples:
  item=t[(t.arm==arm)&(t.uid==u)].iloc[0]
  case=next(x for x in json.load(open(p/(arm+'.json'))) if x['case']['uid']==u)
  w(f"## {u} · {arm} · 参考 {item.ref}\n")
  w('~~~text\n'+case['case']['question']+'\n~~~\n')
  rows=[x for x in map(json.loads,open(D/'receipt'/(arm+'.jsonl'))) if x['uid']==u]
  labels=rows[0]['options']
  w('| 条件 | 选对次数 | '+' | '.join(labels)+' |')
  w('|---|---:|'+'---:|'*len(labels))
  for tag,r in zip(['原文','中性','补图'],rows):
   vals=[f'{v*100:.4f}%' if v>.000001 else '<0.0001%' for v in r['probs']]
   j=labels.index(item.ref);vals[j]='**'+vals[j]+'**'
   w(f"| {tag} | {item[r['variant']]}/4 | "+' | '.join(vals)+' |')
  w('\n<details><summary>原历史中的裁图请求</summary>\n')
  for h in case['t']:w('~~~text\n'+h['s']+'\n~~~\n')
  w('</details>\n')
  for tag,r in zip(['原文','中性','补图'],rows):
   w('<details><summary>'+tag+'条件的四次重答</summary>\n')
   for line in map(json.loads,open(p/'receipt'/(arm+'_results.jsonl'))):
    if line['uid']==u and line['variant']==r['variant']:w('~~~text\n'+line['text']+'\n~~~\n')
   w('</details>\n')
