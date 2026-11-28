"""Aggregate existing caption-protocol B5 trajectory files; no inference or identifiers emitted."""
from collections import Counter,defaultdict
from pathlib import Path
import hashlib,json,sys,math
root=Path(sys.argv[1]); ev=root/'evidence'
specs={'SFT':('eval_fv2beh4kch_full_equal_b5_20261118','SFT'), 'Standard GRPO':('eval_vitfrozen_qwen4b_full_b0_b5_20261120','SFTGRPO'), 'B4 v5':('B4-v5-step51-full9-B5-20261123','B4V5'), 'CoordFull':('eval_b4_coord_typed_geometry_full_b5_20261126','CoordFull'), 'TreeOPO':('eval_temporal_structural_credit_full_b5_20261128','Tree')}
words=('locate','re_examine','fallback','commit','abstain','unparsed')
def area(a):return (a[2]-a[0])*(a[3]-a[1])
def inter(a,b):return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
def contained(a,b):return b[0]<=a[0] and b[1]<=a[1] and a[2]<=b[2] and a[3]<=b[3]
def word(t):
 w=(t.get('parsed') or {}).get('behavior');return w if w in words[:-1] else 'unparsed'
agg=[]; word_rows=[]; step_rows=[]; source_rows=[]; refs={}; keysref=None; labelsref=None
for model,(dirname,tag) in specs.items():
 files=sorted((ev/dirname/'tasks').glob(tag+'_tools_*/trajectories.jsonl')); assert len(files)==77,(model,len(files))
 groups=defaultdict(Counter); words_by=defaultdict(Counter); step_by=defaultdict(Counter); allrows={}; labels={}
 for f in files:
  h=hashlib.sha256(); nfile=0
  with f.open('rb') as raw:
   for line in raw:
    h.update(line);nfile+=1;r=json.loads(line)
    key=(r['uid'],r['sample_idx']);assert key not in allrows,(model,'duplicate key'); labels[key]=(r['benchmark'],r['gt'],r['answer_kind']);n=r['n_crops'];boxes=r['boxes_abs'];ts=r['turns'];correct=int(r['strict']['correct']);assert n==len(boxes) and 0<=n<=5;assert [t['box_abs'] for t in ts if t.get('box_abs') is not None]==boxes
    allrows[key]=(correct,n); local=Counter(n=1,correct=correct,crop_total=n,gen_tokens=r['gen_tokens'],prompt_tokens=r['prompt_tokens'],protocol_clean=int(bool(r['protocol_clean'])),rejected=r.get('rejected_tool_calls',0),tool_calls=r.get('tool_calls',0),turns=len(ts));local['crop_'+str(n)]+=1; local['end_'+('answer' if r['end']=='answer' else 'non_answer')]+=1;local['correct_crop_sum' if correct else 'wrong_crop_sum']+=n
    seen=set(); localwords=Counter(); localsteps=defaultdict(Counter); prev=None
    for i,t in enumerate(ts,1):
     p=t.get('parsed') or {};w=word(t);b=t.get('box_abs');executed=b is not None; action=p.get('kind'); source=p.get('source');seen.add(w);localwords[w,'turns']+=1;localwords[w,'strict_correct_trajectory_turns']+=correct;localwords[w,'executed_crop']+=int(executed);localwords[w,'answer_action']+=int(action=='answer');localwords[w,'illegal_turn']+=int(bool(t.get('check_errors')));localwords[w,'original_source_crop']+=int(executed and source=='original_image');localwords[w,'observation_source_crop']+=int(executed and isinstance(source,str) and source.startswith('observation_'));localsteps[i]['all_turns']+=1;localsteps[i][w]+=1
     if i==2 and ts[0].get('box_abs') is not None:
      local['post_first_crop_step2']+=1;local['post_first_crop_step2_'+w]+=1
     if executed:
      assert area(b)>0
      if source not in ('','original_image',None):local['nested']+=1
      if prev is not None:
       local['adjacent_pair']+=1;localwords[w,'crop_with_predecessor']+=1
       if inter(b,prev)==0:local['disjoint_switch']+=1
       if source=='original_image' and (area(b)-inter(b,prev))/area(b)>=.5:localwords[w,'original_switch_ge50']+=1
      j=boxes.index(b) if b in boxes else -1
      # actual crop order, including duplicated exact boxes
      prevs=boxes[:local['crop_seen']];local['crop_seen']+=1
      local['exact_repeat']+=int(b in prevs);local['near_repeat']+=int(any(inter(b,a)/(area(b)+area(a)-inter(b,a))>=.9 for a in prevs));local['contained_refinement']+=int(any(contained(b,a) and area(b)<area(a) for a in prevs));prev=b
     for extra in p.get('extra_lines') or []:
      kind=extra.get('kind') if isinstance(extra,dict) else None
      if kind in ('HOLD','REVISE','RULE','CALC'):local['update_'+kind]+=1
     # v3 parser stores HOLD/REVISE under updates, not extra_lines; use set of explicit parsed labels to prevent double counting.
     upd=p.get('updates') or []
     if isinstance(upd,list):
      for u in upd:
       k=u.get('kind') if isinstance(u,dict) else None
       if k in ('HOLD','REVISE'):local['update_'+k]+=1
    for w in seen:localwords[w,'trajectories']+=1;localwords[w,'correct_trajectories']+=correct
    assert local['crop_seen']==n
    for bench in (r['benchmark'],'micro'):
     groups[bench].update(local);words_by[bench].update(localwords)
     for i,c in localsteps.items():step_by[bench,i].update(c)
  source_rows.append(dict(model=model,source=str(f.relative_to(root)),rows=nfile,sha256=h.hexdigest(),bytes=f.stat().st_size))
 assert len(allrows)==8296,(model,len(allrows)); assert len(groups)==10
 if keysref is None: keysref=set(allrows);labelsref=labels
 else:assert set(allrows)==keysref and labels==labelsref,(model,'key/label mismatch')
 refs[model]=allrows
 for bench,c in groups.items():
  assert sum(c['crop_'+str(i)] for i in range(6))==c['n'];assert sum(i*c['crop_'+str(i)] for i in range(6))==c['crop_total'];assert sum(words_by[bench][w,'turns'] for w in words)==c['turns'];assert sum(c['post_first_crop_step2_'+w] for w in words)==c['post_first_crop_step2']
  agg.append(dict(model=model,benchmark=bench,**dict(c)))
  for w in words:word_rows.append(dict(model=model,benchmark=bench,word=w,**{k:words_by[bench][w,k] for k in ('turns','trajectories','correct_trajectories','strict_correct_trajectory_turns','executed_crop','answer_action','illegal_turn','original_source_crop','observation_source_crop','crop_with_predecessor','original_switch_ge50')}))
 for (b,i),c in step_by.items():step_rows.append(dict(model=model,benchmark=b,generated_turn=i,**dict(c)))
# matched strict pairs, one record per benchmark and one micro, no UID publication
paired=[]
for model,entries in refs.items():
 if model=='Standard GRPO':continue
 acc=defaultdict(Counter)
 for k,(correct,n) in entries.items():
  b=labelsref[k][0];base,bc=refs['Standard GRPO'][k]
  for group in (b,'micro'):
   c=acc[group];c['n']+=1;c[f'outcome_{base}{correct}']+=1;c['crop_fewer' if n<bc else 'crop_more' if n>bc else 'crop_equal']+=1
 for b,c in acc.items():paired.append(dict(model=model,benchmark=b,**dict(c)))
print(json.dumps(dict(source_files=source_rows,metrics=agg,keywords=word_rows,steps=step_rows,paired=paired,reference='Standard GRPO',budget=5),separators=(',',':')))
