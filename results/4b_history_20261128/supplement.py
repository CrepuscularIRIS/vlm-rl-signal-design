import csv,json,pathlib,sys,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=pathlib.Path(sys.argv[1]); extra=json.loads((p/'dataset_and_eval_aggregates.json').read_text()); data=[json.loads(l) for l in (p/'numeric_logs.jsonl').open()]; ds=[json.loads(l) for l in (p/'by_source.jsonl').open()]
plt.rcParams.update({'font.size':9,'axes.grid':True,'grid.alpha':.25,'figure.dpi':140})
def save(f,n):
 for suffix in ('png','pdf'):f.savefig(p/f'{n}.{suffix}',bbox_inches='tight')
 plt.close(f)
def plot(a,rows,key,label,color=None,section=None):
 v=[(r['step'],r[section][key] if section else r[key]) for r in rows if 'step' in r and (key in r.get(section,{}) if section else key in r)]
 if v:a.plot(*zip(*v),label=label,color=color,linewidth=1.25,marker='.' if len(v)<5 else None)
fig,axes=plt.subplots(2,3,figsize=(15,7),layout='constrained'); keys=['reward.accuracy','reward.overall','actor.entropy_loss','actor.ppo_kl','actor.grad_norm','perf.time_per_step']; audit=extra[-1]['data']
frags=[('B4 v4','/q4b_fv2beh4kch_grpo8_pruned_20261121_b4_v4/train.log'),('B4 v5 initial','/q4b_fv2beh4kch_grpo8_pruned_20261121_b4_v5/train.log'),('B4 v5 recovery','/b4_v5_run_20261121/recovery_'),('B4 v5 continuation','/b4_v5_run_20261121/switch_'),('CoordFull','/q4b_b4_coord_typed_geometry_full_20261126/train.log')]
for a,key in zip(axes.flat,keys):
 plot(a,audit,key,'Frozen std GRPO (matched audit)','#145a95','baseline_metric');plot(a,audit,key,'TreeOPO','#444444','metric')
 for j,(label,frag) in enumerate(frags):
  for d in data:
   if frag in d['source'] and d['source'].endswith('/train.log') and d['kind']=='stdout':plot(a,d['rows'],key,label,plt.cm.tab10.colors[(j+1)%10])
 a.set(title=key,xlabel='Runner step');a.legend(fontsize=7)
fig.suptitle('Frozen-vision standard GRPO vs B4 and TreeOPO | raw runner fields; B4 restarts separate');save(fig,'frozen_13k_training')
# Source-filtered physical trajectories (not weighted tree mass or fixed evaluation).
fig,axes=plt.subplots(2,3,figsize=(15,7),layout='constrained'); patterns=[('Standard GRPO (original)','grpo_fv1_q4b_fv2beh4kch_grpo8_pv2'),('Frozen GRPO attempts','/q4b_fv2beh4kch_grpo8_pv2_vitfrozen/'),('B4 v4','_b4_v4'),('B4 v5','_b4_v5'),('B4 v5 continuation','b4_v5_run_20261121'),('CoordFull','typed_geometry_full'),('TreeOPO','tree_exec')]
for i,(label,pattern) in enumerate(patterns):
 matches=[d for d in ds if (d['run']==pattern if i==0 else pattern in d['run'])];
 for j,g in enumerate(['zwz2','mme','vp']):
  for k,key in enumerate(['correct_mean','crops_mean']):
   a=axes[k,j]; first=True
   for d in matches:
    r=[r for r in d['rows'] if r['source']==g];plot(a,r,key,label if first else None,plt.cm.tab10.colors[i%10]);first=False
   a.set(title=f'{g}: {key}',xlabel='Logged rollout step')
for a in axes.flat:a.legend(fontsize=7)
fig.suptitle('13K source-specific physical rollout averages | TreeOPO is not nominal-mass weighted');save(fig,'source_13k_zwz2')
with (p/'by_source.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=['run','step','source','n','correct_mean','correct_n','crops_mean','crops_n','gen_tokens_mean','gen_tokens_n']);w.writeheader()
 for d in ds:
  for r in d['rows']:w.writerow({'run':d['run'],**r})
# SFT log-history atlas includes early stdout losses using logged epoch instead of guessed steps.
from matplotlib.backends.backend_pdf import PdfPages
for kind,x,metrics in [('trainer_log','current_steps',['loss','eval_loss','lr']),('trainer_state','step',['loss','eval_loss','learning_rate','grad_norm']),('sft_stdout','sft_epoch',['loss','eval_loss','learning_rate','grad_norm'])]:
 files=[d for d in data if d['kind']==('stdout' if kind=='sft_stdout' else kind) and any(x in r and any(k in r for k in metrics) for r in d['rows'])]
 if not files:continue
 with PdfPages(p/f'atlas_{kind}.pdf') as pdf:
  for d in files:
   fig,axes=plt.subplots(1,len(metrics),figsize=(12,3),layout='constrained')
   for a,k in zip(axes,metrics):
    v=[(r[x],r[k]) for r in d['rows'] if x in r and k in r];a.set(title=k,xlabel=x)
    if v:a.plot(*zip(*v),marker='.' if len(v)<5 else None)
    else:a.text(.5,.5,'not logged',transform=a.transAxes,ha='center',color='gray')
   fig.suptitle(d['source'],fontsize=9);pdf.savefig(fig);plt.close(fig)
# Tree audit: explicitly defined contrasts, distinct from PPO KL or task accuracy.
fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained')
for a,(num,den,title) in zip(axes.flat,[('weighted_correct','valid_mass','Tree nominal-mass weighted correctness'),('actual_correct','valid_actual','Tree physical valid correctness'),('exec_diff_abs_sum','both_exec_valid','Execution contrast: mean absolute diff'),('mixed_cont_pairs','full_cont_pairs','Mixed continuation-pair share')]):
 v=[(r['step'],r['counts'][num]/r['counts'][den]) for r in audit if r['counts'].get(den,0)>0];a.plot(*zip(*v),color='#476b91');a.set(title=title,xlabel='Runner step')
fig.suptitle('TreeOPO: existing step-51 audit metrics (source-defined denominators)');save(fig,'tree_credit_diagnostics')
# Direct same-question Tree audit contrast: nominal leaf-mass and question mean, not physical rows.
fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
for a,num,den,bnum,bden,title in [(axes[0],'weighted_correct','nominal','Y_sum','groups','Training correctness (nominal)'),(axes[1],'mass_crops','nominal','crops_sum','groups','Crops per nominal route')]:
 x=[r['step'] for r in audit];a.plot(x,[r['counts'][num]/r['counts'][den] for r in audit],label='TreeOPO');a.plot(x,[r['baseline'][bnum]/r['baseline'][bden] for r in audit],label='Matched frozen GRPO');a.set(title=title,xlabel='Runner step');a.legend()
fig.suptitle('TreeOPO same-question train-pool audit | matched steps 1-51, not bench scores');save(fig,'tree_nominal_matched')
