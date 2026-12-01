"""Rebuild aggregate-only figures; run from any directory with matplotlib."""
from pathlib import Path
import json,csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

D=Path(__file__).resolve().parent
rows=list(csv.DictReader((D/"training_steps.csv").open()))
steps=np.array([int(r['step']) for r in rows])
def v(k): return np.array([float(r[k]) for r in rows])
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"figure.dpi":130})
fig,axs=plt.subplots(3,2,figsize=(11,10),layout='constrained')
def line(ax,series,labels,title,ylabel):
    for y,label in zip(series,labels):ax.plot(steps,y,lw=1.4,marker='.',ms=3,label=label)
    ax.axvline(16.5,ls='--',lw=1,color='#888',label='Resume after step 16')
    ax.set(xlabel='Completed update step',ylabel=ylabel,title=title,xlim=(1,51));ax.grid(alpha=.2)
    ax.legend(fontsize=8,loc='best')
line(axs[0,0],[100*v('accuracy_exact'),100*v('overall')],['Strict Y / natural rollouts','Rounded runner reward'],'Training outcome (not B11 evaluation)','%')
line(axs[0,1],[v('mean_crops')],['Natural crops / trajectory'],'Natural crop usage during training','Crops')
line(axs[1,0],[100*v('mixed_group_share'),100*v('changed_policy_token_share'),100*v('adv_nonzero_token_share')],['Mixed groups','Rewritten policy tokens','Nonzero advantages'],'Credit coverage','%')
line(axs[1,1],[v('entropy_loss'),v('grad_norm')],['Logged entropy_loss','Gradient norm'],'Runner metrics','Raw logged value')
line(axs[2,0],[v('pg_loss'),v('ppo_kl')],['PG loss','PPO KL'],'Policy optimization','Raw logged value')
line(axs[2,1],[v('step_s')/60,v('gen_s')/60,v('update_actor_s')/60,v('max_probe_seconds')/60],['Step','Generation (includes probe)','Actor update','Max-rank probe time'],'Runtime (probe not additive to generation)','Minutes')
fig.suptitle('Shadow Commit LOO-PBRS | 51 committed training steps',fontsize=15)
for ext in ('png','pdf'):fig.savefig(D/f'training_curves.{ext}',dpi=180)
plt.close(fig)

p=D/'formal_b11_summary.json'
if p.exists():
    a=json.loads(p.read_text())
    by=a['benchmarks']; labels=list(by)
    models=['SFT','SFTGRPO','ShadowCommit']
    names=['4K SFT','Standard GRPO','Shadow Commit LOO']
    colors=['#8296ad','#395c95','#e16a40']
    fig,ax=plt.subplots(2,1,figsize=(13,8),layout='constrained',height_ratios=[2,1])
    x=np.arange(len(labels));w=.25
    for i,(m,name,c) in enumerate(zip(models,names,colors)):
        ax[0].bar(x+(i-1)*w,[100*by[b][m]['accuracy'] for b in labels],width=w,label=name,color=c)
    ax[0].set(xticks=x,xticklabels=labels,ylabel='Strict accuracy (%)',title='Formal B11 | individual benchmarks');ax[0].tick_params(axis='x',rotation=25);ax[0].legend();ax[0].grid(axis='y',alpha=.15)
    ax[1].bar(np.arange(3)-.16,[100*a['micro'][m]['accuracy'] for m in models],width=.32,color=colors,label='Micro')
    ax[1].bar(np.arange(3)+.16,[100*a['macro'][m] for m in models],width=.32,color=colors,alpha=.5,hatch='//',label='Macro')
    ax[1].set(xticks=range(3),xticklabels=names,ylabel='Accuracy (%)',title='Full 8,296 UID / nine-benchmark aggregate');ax[1].set_ylim(0,75);ax[1].legend(loc='upper left',ncol=2)
    for i,m in enumerate(models):
        ax[1].text(i-.16,100*a['micro'][m]['accuracy']+.6,f"{100*a['micro'][m]['accuracy']:.2f}",ha='center',fontsize=9)
        ax[1].text(i+.16,100*a['macro'][m]+.6,f"{100*a['macro'][m]:.2f}",ha='center',fontsize=9)
    for ext in ('png','pdf'):fig.savefig(D/f'formal_b11_accuracy.{ext}',dpi=180)
    plt.close(fig)
    peers=['BaseGRPO','SFT','SFTGRPO','B4V5','CoordFull','Tree','ShadowCommit']
    peer_names=['Base→GRPO','SFT','GRPO','B4 v5','CoordFull','TreeOPO','Shadow LOO']
    x=np.arange(len(peers)); colors=['#95a7bd']*6+['#e16a40']
    fig,ax=plt.subplots(1,3,figsize=(14,4.5),layout='constrained')
    for sub,field,title,units,scale in [
        (ax[0],'mean_crops','Actual crop calls','Calls per question',1),
        (ax[1],'mean_gen_tokens','Output generation cost','Tokens per question',1),
        (ax[2],'full11_rate','Exhausted crop budget','Questions (%)',100),
    ]:
        vals=[a['micro'][m][field]*scale for m in peers]
        sub.bar(x,vals,color=colors);sub.set(xticks=x,xticklabels=peer_names,title=title,ylabel=units);sub.tick_params(axis='x',rotation=35)
        for i,y in enumerate(vals):sub.text(i,y+max(vals)*.015,f'{y:.2f}' if scale==100 or field=='mean_crops' else f'{y:.0f}',ha='center',fontsize=8)
        sub.set_ylim(0,max(vals)*1.17);sub.grid(axis='y',alpha=.15)
    fig.suptitle('Formal B11 comparison | 4B models, same 8,296 questions',fontsize=13)
    for ext in ('png','pdf'):fig.savefig(D/f'formal_b11_cost.{ext}',dpi=180)
    plt.close(fig)
