"""One bounded, result-blind source supplement for each first-round CHECK."""
from pathlib import Path
import json,hashlib
B=Path(__file__).resolve().parent
R=Path('[private-home]/icml')
blocks=[
 ('group estimator',R/'external/repos/EasyR1/verl/trainer/core_algos.py',176,216),
 ('PPO loss',R/'external/repos/EasyR1/verl/trainer/core_algos.py',330,385),
 ('actor reduction',R/'external/repos/EasyR1/verl/workers/actor/dp_actor.py',219,300),
 ('terminal task event',R/'obs/src/_archive_probe_20261108/grpo_credit/caption_contracts.py',147,167),
 ('sampled mask',R/'obs/src/_archive_probe_20261108/grpo_credit/caption_contracts.py',116,130),
 ('crop bounds/presentation',R/'obs/src/_archive_probe_20261108/grpo_credit/caption_env.py',18,51),
 ('source transform and transitions',R/'obs/src/_archive_probe_20261108/grpo_credit/caption_env.py',87,135),
 ('rollout full-history entry',R/'obs/src/_archive_probe_20261108/grpo_credit/easyr1_caption.py',180,320),
 ('optional declared closure',R/'obs/src/_archive_probe_20261108/grpo_credit_a/closure_credit.py',1,130),
]
code=[]
for label,path,start,end in blocks:
 lines=path.read_text().splitlines()
 code.append({'label':label,'path':str(path),'start':start,'end':min(end,len(lines)),
 'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
 'excerpt':'\n'.join(f'{i+1}: {s}' for i,s in enumerate(lines[start-1:end],start-1))})
(B/'sources/static_code_material.json').write_text(json.dumps(code,ensure_ascii=False,indent=2)+'\n')
count=0
for p in sorted((B/'soundness').glob('G*.json')):
 d=json.loads(p.read_text())
 if d['verdict']!='CHECK':continue
 cid=p.stem
 lit=[]
 for item in d.get('papers_read',[]):
  if isinstance(item,dict):lit.append({k:item[k] for k in ['id','title','url','sections'] if k in item})
  else:lit.append({'id':str(item)})
 packet={'claim':str(B/'claims'/f'{cid}.json'),
 'scope':'一次材料补充；原claim字节不变。不给旧分数、判决或项目结果。',
 'question_to_resolve':d.get('decisive_unknown'),
 'code_material':str(B/'sources/static_code_material.json'),
 'primary_literature_locations':lit,
 'additional_query_families':['完整历史相同条件下的估计/信息支持','动作与目标函数的可计算支撑份额'],
 'boundaries':['源码快照不是运行结果','硬工具预算不能代替未知的任务相关覆盖率',
 '未实现不判实现保真度；S5不足仍可CHECK，不能伪造数据补2分',
 '这里只做groundedness阶段；不授权训练，不跑整个IdeaSpark']}
 (B/'rechecks'/f'{cid}.materials.json').write_text(json.dumps(packet,ensure_ascii=False,indent=2)+'\n');count+=1
print(json.dumps({'supplements':count,'no_old_scores_or_verdicts_in_packets':True}))
