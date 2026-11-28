import json,csv,pathlib,re,collections,math,hashlib,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
root=pathlib.Path(sys.argv[1]); inp=pathlib.Path(sys.argv[2]); extra=pathlib.Path(sys.argv[3]); root.mkdir(parents=True,exist_ok=True)
# The archive is Qwen3-VL-4B. Legacy aliases not self-identifying are kept as historical project aliases, never asserted as current 13K runs.
exclude=re.compile(r'8b|ivl|internvl|aerialdojo|webagent|mini-o3_.*train|dl_mini|qwen3\.5',re.I)
legacy=re.compile(r'grpo_v[345]|grpo2p2|grpo_m[23]|v52|v53|dtpo|sapo|dapo|gspo|gigpo|dloo|po_(?:ca|sp)|credit_|entry_|sgv|/sg_|/d2_|/e2_|/bev_|/sb_|sft_v22|sft_bsft|k8_|probe4k8|sft.*202610|coord1000|stageA|lossmask',re.I)
current=re.compile(r'q4b|q3vl4b|b4_v5_run|pbrs_step_level3|fv2beh5k|formal_v1_grpo|sft_fv2beh|formal_v1_sft|temporal_structural',re.I)
def scope(s):
 if s.startswith('autodl-runs/') or exclude.search(s):return None
 if current.search(s):return 'formal/current'
 if legacy.search(s):return 'legacy/pre-formal'
 return None
allowed=('step','call','sft_epoch','current_steps','total_steps','epoch','loss','eval_loss','lr','learning_rate','grad_norm','percentage','rollout_count','correct_mean','correct_n','reward_mean','reward_n','crops_mean','crops_n','gen_tokens_mean','gen_tokens_n','policy_tokens_mean','policy_tokens_n','proc_tokens_mean','proc_tokens_n','excluded_mean','excluded_n','last_round_grounding_mean','last_round_grounding_n','n_groups','n_traj','adv_nonzero_token_share','adv_abs_mean')
rows=[]; data=[]; index=[]
for l in inp.open():
 try:d=json.loads(l)
 except:continue
 s=d['source']; group=scope(s)
 if not group:continue
 d['scope']=group
 clean=[]
 for r in d.get('rows',[]):
  x={k:v for k,v in r.items() if k in allowed or (k.startswith(('actor.','critic.','perf.','reward.','val.','timing_s.','timing_per_token_ms.','prompt_length.','response_length.','global_seqlen.','val_prompt_length.','val_response_length.','bbox_credit.','tree_credit.','pbrs.')) and re.fullmatch(r'[A-Za-z0-9_./%-]+',k))}
  if x:clean.append(x)
 d['rows']=clean; data.append(d)
 idx={k:v for k,v in d.items() if k!='rows'}; idx['numeric_rows']=len(clean); idx['max_logged_step']=max((r.get('step',0) for r in clean),default=0) or ''; index.append(idx)
 for i,r in enumerate(clean):
  coord=next(((k,r[k]) for k in ('step','current_steps','sft_epoch','call','epoch') if k in r),('record',i))
  for k,v in r.items():
   if k!=coord[0]:rows.append([s,group,d['kind'],i,coord[0],coord[1],k,v])
with (root/'numeric_logs.jsonl').open('w') as f:
 for d in data:f.write(json.dumps(d,ensure_ascii=False,separators=(',',':'))+'\n')
with (root/'source_inventory.csv').open('w') as f:
 fields=['source','scope','kind','bytes','sha256','lines','malformed','mtime_utc','numeric_rows','max_logged_step','error']; w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(index)
with (root/'metrics_long.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['source','scope','kind','record','x_type','x','metric','value']);w.writerows(rows)
ex=[json.loads(l) for l in extra.open()]; (root/'dataset_and_eval_aggregates.json').write_text(json.dumps(ex,ensure_ascii=False,indent=2))
plt.rcParams.update({'font.size':9,'axes.grid':True,'grid.alpha':.25,'figure.dpi':140})
def save(fig,name):
 fig.savefig(root/(name+'.png'),bbox_inches='tight'); fig.savefig(root/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
def line(ax,d,x,y,label=None,**kwargs):
 p=[(r[x],r[y]) for r in d['rows'] if x in r and y in r and isinstance(r[y],(float,int))]
 if p:ax.plot(*zip(*p),label=label,marker='.' if len(p)<5 else None,linewidth=1.25,**kwargs)
 return bool(p)
def select(fragment,kind='stdout'):
 return [d for d in data if fragment in d['source'] and d['kind']==kind and d['rows']]
# source-segment figures: do not connect restart attempts; final duplicate validation has no train metrics.
main=[('Std GRPO (cropheavy)', 'formal_v1_grpo/q4b_fv2beh4kch_grpo8_pv2/'),('B4 initial','formal_v1_grpo/q4b_fv2beh4kch_grpo8_pruned_20261121_b4/'),('B4 v4','formal_v1_grpo/q4b_fv2beh4kch_grpo8_pruned_20261121_b4_v4/'),('B4 v5 initial','formal_v1_grpo/q4b_fv2beh4kch_grpo8_pruned_20261121_b4_v5/'),('B4 v5 recovery','b4_v5_run_20261121/recovery_'),('B4 v5 continuation','b4_v5_run_20261121/switch_'),('CoordFull','formal_v1_grpo/q4b_b4_coord_typed_geometry_full_20261126/'),('TreeOPO','formal_v1_grpo/q4b_fv2beh4kch_grpo8_tree_exec_20261127/')]
fig,axes=plt.subplots(2,3,figsize=(16,8),layout='constrained'); keys=['reward.accuracy','reward.overall','actor.entropy_loss','actor.ppo_kl','actor.grad_norm','val.accuracy_reward']; colors=plt.cm.tab10.colors
for i,(label,frag) in enumerate(main):
 ds=select(frag); ds=[d for d in ds if d['source'].endswith('/train.log') or d['source'].endswith('/before_train.log')]
 for ax,key in zip(axes.flat,keys):
  for j,d in enumerate(ds):line(ax,d,'step',key,label if j==0 else None,color=colors[i%10],alpha=1 if j==0 else .45)
for ax,key in zip(axes.flat,keys):ax.set(title=key,xlabel='Runner step');ax.legend(fontsize=7,loc='best')
fig.suptitle('4B / 13K: logged training metrics (attempts shown separately; not evaluation accuracy)');save(fig,'main_13k_training')
fig,ax=plt.subplots(2,2,figsize=(12,8),layout='constrained')
sft=[d for d in data if d['kind']=='trainer_log' and d['rows'] and (d['source'].startswith('project/outputs/') and re.search('sft.*(q3vl4b|fv2beh5k)',d['source']))]
for d in sft:
 for a,k in zip(ax.flat,['loss','eval_loss','lr','epoch']):line(a,d,'current_steps',k,d['source'].split('/')[-2].lstrip('_'))
for a,k in zip(ax.flat,['loss','eval_loss','lr','epoch']):a.set(title=k,xlabel='Optimizer step');a.legend(fontsize=8)
fig.suptitle('Qwen3-VL-4B SFT: logged losses and learning rate');save(fig,'sft_training')
# Atlas provides individual source curves for all selected training records, not an illegible overlay.
plot_specs={'stdout':('step',['reward.accuracy','reward.overall','actor.entropy_loss','actor.ppo_kl','actor.grad_norm','val.accuracy_reward']), 'rollout':('step',['correct_mean','reward_mean','crops_mean','gen_tokens_mean','proc_tokens_mean','rollout_count']), 'updates':('call',['adv_nonzero_token_share','adv_abs_mean','n_groups','n_traj']), 'trainer_log':('current_steps',['loss','eval_loss','lr']), 'trainer_state':('step',['loss','eval_loss','learning_rate','grad_norm'])}
for kind,(x,metrics) in plot_specs.items():
 ds=[d for d in data if d['kind']==kind and any(x in r and any(k in r for k in metrics) for r in d['rows'])]
 if not ds:continue
 # compact multipage index; each source occupies one row, metrics columns
 with PdfPages(root/('atlas_'+kind+'.pdf')) as pdf:
  for start in range(0,len(ds),5):
   batch=ds[start:start+5];fig,axes=plt.subplots(len(batch),len(metrics),figsize=(16,max(3,len(batch)*2.6)),squeeze=False,layout='constrained')
   for i,d in enumerate(batch):
    label=d['source'].replace('project/',''); label=label if len(label)<110 else label[-110:]
    for j,k in enumerate(metrics):
     a=axes[i,j];ok=line(a,d,x,k);a.set_title(k,fontsize=8);a.set_xlabel(x,fontsize=7)
     if not ok:a.text(.5,.5,'not logged',transform=a.transAxes,ha='center',color='gray',fontsize=8)
    axes[i,0].set_ylabel(label,fontsize=6,wrap=True)
   fig.suptitle(f'{kind} | sources {start+1}-{start+len(batch)} of {len(ds)} | raw logged coordinates');pdf.savefig(fig);plt.close(fig)
# dataset and benchmark aggregate visual
pool=ex[0]['data'];build=ex[1]['data'];fig,ax=plt.subplots(1,2,figsize=(12,4),layout='constrained');ax[0].barh(list(pool['by_source']),list(pool['by_source'].values()));ax[0].set_title('13K RL pool (13,000 questions)'); vals={k:build['stats'][k]['trajectories'] for k in ('A','A_obs','B','C','mme') if k in build['stats']};ax[1].barh(list(vals),list(vals.values()));ax[1].set_title('4K SFT composition');save(fig,'dataset_composition')
print('selected',len(data),'nonempty',sum(bool(d['rows']) for d in data),'metrics',len(rows),'kind',collections.Counter(d['kind'] for d in data))
# Endpoint comparison: only existing strict B5 results, never synthesize missing TreeOPO evaluation.
coord=[r for r in ex[5]['data'] if r['benchmark']!='micro']; v5=ex[4]['data']; n=sum(int(r['n']) for r in coord)
methods=['SFT','Standard GRPO','B4 v5','CoordFull']; accuracy=[100*sum(int(r[k+'_correct']) for r in coord)/n for k in ('sft','grpo')]+[float(v5[0]['strict_accuracy_pct']),100*sum(int(r['coord_correct']) for r in coord)/n]; crops=[sum(int(r['n'])*float(r[k+'_mean_crops']) for r in coord)/n for k in ('sft','grpo')]+[float(v5[0]['mean_crops']),sum(int(r['n'])*float(r['coord_mean_crops']) for r in coord)/n]
fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
for a,vals,label in zip(axes,[accuracy,crops],['Strict accuracy (%)','Mean crops']):
 bars=a.bar(methods,vals,color=['#8597b0','#3374ad','#d08b43','#5b9b7e']);a.bar_label(bars,fmt='%.3f');a.tick_params(axis='x',rotation=15);a.set_ylabel(label);a.set_ylim(0,max(vals)*1.2)
fig.suptitle(f'Existing full-nine B5 evaluation | n={n}; TreeOPO endpoint not included (no full-nine result located)');save(fig,'full9_b5_endpoints')
with (root/'full9_b5_endpoints.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['method','n','strict_accuracy_pct','mean_crops']);w.writerows(zip(methods,[n]*len(methods),accuracy,crops))
