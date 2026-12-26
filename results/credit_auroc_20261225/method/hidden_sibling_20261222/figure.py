import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
p=Path('receipts')
stats=json.loads((p/'stats.json').read_text())
labels=[('caption','Caption end'),('request','Request end'),('observe','Receipt end'),('image','Returned image in LM'),('vision','Frozen vision tower'),('iou','Bounding box IoU'),('words','Request token counts'),('res_caption','Caption residual'),('res_box','Box residual'),('res_request','Joint residual'),('head','Output head gradient')]
fig,axs=plt.subplots(1,2,figsize=(11.4,6.6),sharey=True)
fig.subplots_adjust(left=.215,right=.98,bottom=.15,top=.78,wspace=.11)
fig.text(.02,.93,'Can a first request separate successful and failed trajectories?',fontsize=16,weight='bold',color='#142d42')
fig.text(.02,.879,'Same-question, leave-two-out AUROC   /   Frozen SG8 reader   /   95% image-family bootstrap intervals',fontsize=10.6,color='#526370')
for ax,k,heading in zip(axs,['sg9','sg10_16'],['Step 9   ·   matched checkpoint','Steps 10–16   ·   fixed reader']):
    st=stats[k]
    ax.set_xlim(.37,.73)
    ax.set_ylim(-.7,len(labels)-.35)
    ax.set_title(f"{heading}   ({st['questions']} groups)",fontsize=10.9,fontweight='bold',loc='left',pad=12,color='#142d42')
    ax.set_xticks([.4,.45,.5,.55,.6,.65])
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.grid(axis='x',color='#d3dfe7',lw=.6,zorder=0)
    ax.axvline(.5,c='#384e5c',lw=1,ls='--')
    ax.axhspan(3.5,6.5,facecolor='#f2f5f7',zorder=-1)
    for ix,(name,label) in enumerate(labels):
        y=len(labels)-1-ix
        x,lo,hi=st['scores'][name]
        c='#006d76' if ix<=3 else ('#627c90' if ix<=6 else '#ad4e25')
        ax.plot([lo,hi],[y,y],lw=1.9,color=c,solid_capstyle='round')
        ax.scatter([x],[y],s=39,color=c,zorder=4,edgecolor='white',lw=.7)
        ax.text(.725,y,f'{x:.3f}',va='center',ha='right',fontsize=10,color=c,weight='bold' if name in ('request','observe','head') else 'normal')
    ax.tick_params(length=0,pad=7,labelcolor='#284055',labelsize=10)
    for s in ax.spines.values():s.set_visible(False)
axs[0].set_yticks(range(len(labels)),[s for _,s in labels][::-1])
fig.text(.02,.038,'0.50 = chance. Later rollouts use different policies. These estimates describe association with final correctness, not causal crop quality.',color='#526370',fontsize=9.4)
fig.savefig('first_crop.png',dpi=160)
