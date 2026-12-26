"""Render the descriptive comparison and benchmark-level paired differences."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

root=Path(__file__).resolve().parent
df=pd.read_csv(root/'summary.csv')
m=list(df.model.unique())
v=list(df['mode'].unique())
cols=['Full','Full − box','Latest','Latest − box']
rows=['A51','B51','Immediate','Delay','Pos. Delay']
ink='#162f47'
cmap=LinearSegmentedColormap.from_list('heat',['#973f1f','#fcf9f3','#01645e'])
plt.rcParams.update({'font.size':10, 'text.color':ink,'xtick.color':ink,'ytick.color':ink,
                     'axes.titleweight':'bold','axes.titlecolor':ink})
fig=plt.figure(figsize=(14,8.4),facecolor='white')
fig.text(.055,.944,'B5  /  How much visual history should the agent keep?',fontsize=21,weight='bold')
fig.text(.055,.902,'8,548 questions per cell   •   9 benchmarks   •   5 frozen checkpoints   •   − box hides only older coordinates and their footprints',fontsize=11)
def grid(ax,vals,labels,columns,title,fmt,bound=None,neg=False):
    if bound:
        u=vals/bound
        pal=cmap
        lo=-1
    else:
        u=(vals-vals.min())/np.ptp(vals)
        if neg:u=1-u
        pal=LinearSegmentedColormap.from_list('single',['#f0f5f9','#a9d6d5','#075d69'])
        lo=0
    ax.imshow(u,cmap=pal,aspect='auto',vmin=lo,vmax=1)
    ax.set_xticks(np.arange(vals.shape[1]),columns,fontsize=9)
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(len(rows)),labels,fontsize=10)
    ax.tick_params(length=0,pad=6)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_title(title,loc='left',pad=12,fontsize=13)
    for (i,j),z in np.ndenumerate(vals):
        ax.add_patch(Rectangle((j-.5,i-.5),1,1,fill=False,edgecolor='white',lw=1.8))
        ax.text(j,i,format(z,fmt),ha='center',va='center',color='white' if abs(u[i,j])>.72 else ink,
                weight='bold' if abs(u[i,j])>.72 else 'normal',size=11)
for j,(key,title) in enumerate([('macro','Macro accuracy (%)'),('micro','Micro accuracy (%)'),('crops','Mean crops per question')]):
    ax=fig.add_axes([.092+j*.305,.552,.288,.247])
    grid(ax,df.pivot(index='model',columns='mode',values=key).loc[m,v].to_numpy(),rows if j==0 else [],cols,title,'.2f',neg=j==2)
p=pd.read_csv(root/'pairs_by_bench.csv')
order=['visualprobe_hard','o3bench','vstar','treebench','hrbench_4k','hrbench_8k','mmstar','chartqa','blink']
values=np.stack([
 p[(p.target==k+'_full_mask')&(p.base==k+'_full')].set_index('bench').loc[order,'delta_hits_pp'].values for k in m])
grid(fig.add_axes([.092,.121,.898,.277]),values,rows,
 ['VP Hard','O3Bench','V*','TreeBench','HR 4K','HR 8K','MMStar','ChartQA','BLINK'],
 'Full − box versus Full   /   change in accuracy by benchmark (percentage points)','+.2f',bound=5)
fig.text(.092,.072,'Teal indicates a gain and rust indicates a loss in the lower panel. Color saturates at ±5 pp. Upper panels use separate scales.',fontsize=10)
fig.text(.092,.04,'BLINK includes multi-image tasks with restricted crop sources. See the report for the eight-benchmark sensitivity analysis.',fontsize=10)
fig.savefig(root/'overview.png',dpi=160)
