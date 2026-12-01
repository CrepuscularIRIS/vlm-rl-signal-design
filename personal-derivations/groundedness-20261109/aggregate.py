"""Mechanical soundness aggregation; never edits independent verdicts or scores."""
from pathlib import Path
import json,hashlib,collections,re
B=Path(__file__).resolve().parent
def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')

roles={
 'G01':('固定建模核心','CORE_ACCEPTED_MODEL','主线'),
 'G02':('固定建模核心','CORE_ACCEPTED_MODEL','主线'),
 'G03':('信用参照/反事实定义','SUPPORT','主线构件'),
 'G04':('组比较统计支撑','SUPPORT','主线构件'),
 'G05':('信用：条件参照与残差','KEEP_COMPONENT','主线构件'),
 'G06':('重分配的条件支线','BRANCH','支线'),
 'G07':('信用：精确补偿CV','KEEP_COMPONENT','主线构件'),
 'G08':('完整工具动作/短计划时间抽象','SUPPORT','主线构件'),
 'G09':('合法程序结构；数值信用暂缓','STRUCTURE_ONLY','支撑结构'),
 'G10':('探索：条件短计划与STOP','KEEP_COMPONENT','主线构件'),
 'G11':('判别候选生成约束','SUPPORT','探索构件'),
 'G12':('完整历史/可修订状态定义','SUPPORT','状态构件'),
 'G13':('一致性：来源依赖与计数','KEEP_COMPONENT','主线构件'),
 'G14':('一致性：支持与撤回','KEEP_COMPONENT','主线构件'),
 'G15':('可验证几何对应约束','SUPPORT','一致性构件'),
 'G16':('校准/顺序检验条件','SUPPORT','探索构件'),
 'G17':('有限继续测试状态接口','RESERVE_INTERFACE','支线'),
 'G18':('可结算预测头/合法baseline','SUPPORT','信用构件'),
 'G19':('结果相关surrogate接口','RESERVE_INTERFACE','支线'),
 'G20':('直接BPTT缺可微桥，暂缓入口','PARK_ENTRY','支线'),
 'G21':('更新几何，暂列支线','BRANCH','支线'),
 'G22':('信号激励约束','SUPPORT','构造要求'),
 'G23':('闭环辨识/支持要求','SUPPORT','构造要求'),
 'G24':('访问/读取/使用归因','DIAGNOSTIC','诊断对象'),
 'G25':('原Pro已否定的负对照','NEGATIVE_CONTROL','负对照'),
 'G26':('图景留教学，具体公式已另拆','EXPLANATORY_ONLY','教学图景'),
 'G27':('信息价值的风险比较边界','SUPPORT','构造要求'),
 'G28':('来源/触发/必要性区分','SUPPORT','构造要求'),
 'G29':('探索：无价值头的直接计划PG','KEEP_COMPONENT','主线构件'),
 'G30':('概率交换/成对估计支撑','SUPPORT','主线构件'),
 'G31':('结局差分表示辅助，备用','BRANCH','支线'),
}

errors=[];first=[];final=[];rows=[]
for i in range(1,32):
 cid=f'G{i:02d}';cp=B/'claims'/f'{cid}.json';fp=B/'soundness'/f'{cid}.json'
 assert fp.exists(),f'first review missing: {cid}'
 cl=load(cp);r1=load(fp);first.append(r1)
 finalpath=fp
 if r1['verdict']=='CHECK':
  finalpath=B/'rechecks'/f'{cid}.json'
  assert finalpath.exists(),f'bounded recheck missing: {cid}'
  assert (B/'rechecks'/f'{cid}.materials.json').exists()
 rr=load(finalpath);final.append(rr)
 for label,p,d in [('first',fp,r1),('final',finalpath,rr)]:
  scores={k:d['scores'][k]['score'] for k in ['S1','S2','S3','S4','S5']}
  assert all(x in [0,1,2] for x in scores.values()),(cid,label,scores)
  total=sum(scores.values());assert total==d['total'],(cid,label,total,d['total'])
  assert d['max']==10,(cid,label,'max')
  expected='KILL' if 0 in scores.values() else ('PASS' if all(scores[k]==2 for k in ['S1','S2','S5']) else 'CHECK')
  assert d['verdict']==expected,(cid,label,expected,d['verdict'])
  assert len(d.get('queries',[]))>=4,(cid,label,'queries')
  assert d.get('papers_read'),(cid,label,'papers_read')
  atoms=d.get('atomic_claims',d.get('atoms',[]));assert 1<=len(atoms)<=10,(cid,label,'atoms')
  if d['verdict']=='KILL':assert d.get('kill_reasons'),(cid,label,'kill without concrete reason')
  if d['verdict']=='CHECK':assert d.get('decisive_unknown'),(cid,label,'missing unknown')
 decision,category,relation=roles[cid]
 row={'id':cid,'title':cl['title'],'role':decision,'host_selection':category,
 'host_relation':relation,'first_round':{'verdict':r1['verdict'],'total':r1['total'],'path':str(fp)},
 'last_round':{'verdict':rr['verdict'],'total':rr['total'],'path':str(finalpath)},
 'mainline_relation_as_judged':rr.get('mainline_relation'),'decisive_unknown':rr.get('decisive_unknown'),
 'training_authorized':False,
 'scope_note':'建模保留与机械PASS分开；host不改独立验证器分数；负对照不计被淘汰的正面idea。'}
 rows.append(row)

# Exact source-provenance checks; no proxy or model accuracy checks.
coverage=load(B/'sources/COVERAGE.json')
assert len(coverage['sources'])==24
source_by_index={s['index']:s for s in coverage['sources']}
mapped=set()
for m in coverage['mappings']:
 p=Path(m.get('source_path',source_by_index[m['source_index']]['path']))
 lines=p.read_text().splitlines()
 a,z=m['span'];assert 1<=a<=z<=len(lines),(p,m['span'])
 q=m.get('quote',{})
 if isinstance(q,dict) and q.get('text'):
  assert q['text'] in '\n'.join(lines[a-1:z]),(p,m['span'],'quote mismatch')
 mapped.update(m['claim_ids'])
assert all(f'G{i:02d}' in mapped for i in range(1,32))
for src in coverage['sources']:
 assert sha(Path(src['path']))==src['sha256'],src['path']
versions=load(B/'evidence/input_hashes.json')['hashes']
for p,h in versions.items():assert sha(B/p)==h,p

def relation_rank(x):
 x=str(x or '')
 return 0 if x.startswith('mainline') else 1 if x.startswith('branch') else 2
order=sorted(rows,key=lambda r:(relation_rank(r['mainline_relation_as_judged']),-r['last_round']['total'],r['id']))
out={'schema':'open-scientist-soundness-gap-host-adaptation-v1','level':'gap',
 'scope':'只运行groundedness阶段；不冒称完整IdeaSpark quality_record通过',
 'first_round_counts':dict(collections.Counter(d['verdict'] for d in first)),
 'final_counts':dict(collections.Counter(d['verdict'] for d in final)),
 'independent_calls':len(first)+sum(d['verdict']=='CHECK' for d in first),
 'kept':[r for r in rows if r['last_round']['verdict']=='PASS'],
 'killed':[r for r in rows if r['last_round']['verdict']=='KILL'],
 'unresolved':[r for r in rows if r['last_round']['verdict']=='CHECK'],
 'order':[r['id'] for r in order],
 'all_entries':rows,'user_fixed_core':['G01','G02'],
 'important':'kept是机械PASS；另有建模保留池。CHECK不是非grounded；single_run资格不等于ICML运行授权。'}
dump(B/'soundness_gaps.json',out)
dump(B/'selection.json',{'basis':'用户固定核心+源文完整性+对象/计算入口对应；不修改机械判决',
 'core':['G01','G02'],'credit':['G05','G07'],'exploration':['G29','G10'],
 'consistency':['G13','G14'],'statistical_support':['G04','G30'],
 'reserved_state_interfaces':['G17','G19'],'all_entries':rows,'training_authorized':False})

md=['# 逐项 Groundedness 矩阵','',
 '机械规则：S1–S5各0/1/2。具体0→KILL；无0但S1/S2/S5未全2→CHECK；全2→PASS。分数不是成功概率。',
 '“保留角色”是本次作者侧对象组织，和验证器判决分列，不能互相覆盖。G25为原文已否定命题的负对照。','',
 f"首轮：{out['first_round_counts']}；一次材料补充后：{out['final_counts']}；独立审查调用{out['independent_calls']}次。",'',
 '|ID|原有对象|首轮|补材料后/最终|保留角色|','|---|---|---|---|---|']
for r in rows:
 f=r['first_round'];v=r['last_round']
 md.append(f"|{r['id']}|{r['title']}|[{f['verdict']} {f['total']}/10](soundness/{r['id']}.json)|[{v['verdict']} {v['total']}/10]({Path(v['path']).relative_to(B)})|{r['role']}|")
for r in rows:
 cid=r['id'];rr=load(Path(r['last_round']['path']));q=load(B/'claims'/f'{cid}.json')
 md += ['',f'## {cid} · {r["title"]}','',f"**保留角色：** {r['role']}；**机械结论：** {rr['verdict']} {rr['total']}/10。",'',
 '**原有构造：** '+q['construction'],'','**明确排除的强保证：** '+q['explicit_boundaries'],'',
 '**决定性未知：** '+str(rr.get('decisive_unknown') or '无；详见原始判决的具体理由。'),'',
 '**主要疑点（验证器原文）：** '+str(rr.get('if_wrong','')),'',
 '**原文来源：**']
 seen=set()
 for m in coverage['mappings']:
  if cid not in m['claim_ids']:continue
  p=m.get('source_path',source_by_index[m['source_index']]['path']);a,z=m['span'];ident=(p,a,z)
  if ident in seen:continue
  seen.add(ident);md.append(f'- [{Path(p).name}:{a}–{z}]({p}:{a})：{m["mathematical_object"]}')
 md += ['','**独立分项证据：**']
 for s in ['S1','S2','S3','S4','S5']:
  val=rr['scores'][s];md.append(f'- {s}={val["score"]}：{val.get("evidence","")} 来源：{val.get("source","")}')
 md += ['',f'[完整首轮](soundness/{cid}.json) · [最终判决]({Path(r["last_round"]["path"]).relative_to(B)})','']
(B/'GROUNDING_MATRIX.zh.md').write_text('\n'.join(md)+'\n')

receipt={'status':'PASS_LOCAL_PROTOCOL_AND_SOURCE_CHECK','original_full_ideaspark_validation':False,
 'claims':31,'source_documents':24,'source_mappings':len(coverage['mappings']),
 'independent_first_reviews':31,'bounded_fresh_rechecks':out['independent_calls']-31,
 'total_review_calls':out['independent_calls'],'first_counts':out['first_round_counts'],'final_counts':out['final_counts'],
 'checks':['score arithmetic','mechanical verdict rule','4+ queries/review','1-10 atomic claims/review',
 'CHECK has decisive_unknown','KILL has reasons','all first-CHECK has exactly one fresh material recheck',
 'all31 mapped to original source spans','quotes in source spans','source and claim input hashes unchanged'],
 'limitations':['不是实验效果证明','未核验全部远端运行版本','不同fresh context仍使用同一模型席',
 '不把结构检验通过当每张idea的PASS','检索访问深度以各papers_read记录为准']}
dump(B/'evidence/VALIDATION.json',receipt)
manifest={str(p.relative_to(B)):sha(p) for p in sorted(B.rglob('*')) if p.is_file() and p.name!='SHA256SUMS.json'}
dump(B/'evidence/SHA256SUMS.json',manifest)
print(json.dumps(receipt,ensure_ascii=False))
