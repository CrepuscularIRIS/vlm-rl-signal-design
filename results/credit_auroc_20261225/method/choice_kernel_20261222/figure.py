import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path
d=json.loads(Path('receipts/stats.json').read_text())
fig,axes=plt.subplots(1,2,figsize=(10.2,5.3),sharey=True)
fig.subplots_adjust(left=.16,bottom=.16,top=.76,right=.98,wspace=.15)
fig.text(.03,.93,'First crop   /   What separates successful requests?',fontsize=16,weight='bold',color='#15263d')
fig.text(.03,.867,'Same prediction positions   ·   Frozen SG8   ·   Leave one success and one failure out per comparison',fontsize=10,color='#475569')
colors=['#087d77','#c25c16','#284a91']
rows=['H','X','U','T','P','G']
labels=['H   Context','X   Token','U   Residual','T   Chosen','P   Expected','G   Gradient']
lo,hi=.425,.63
for ax,tag,label in zip(axes,['sg9','sg10_16'],['Step 9','Steps 10–16']):
    v=d[tag]['scores']
    for a,c,f in zip([.21,0,-.21],colors,['caption','bbox','joint']):
        x,l,h=np.array([v[f+'_'+z] for z in rows]).T
        lo=min(lo,l.min()-.01)
        hi=max(hi,h.max()+.01)
        ax.errorbar(x,-np.arange(6)+a,xerr=[x-l,h-x],fmt='o',color=c,ms=4.6,capsize=2,lw=1.35,label=f.title())
    ax.set_yticks(-np.arange(6),labels)
    ax.set_title(f"{label}   /   {d[tag]['families']} image families",fontsize=11,weight='bold',loc='left',pad=10,color='#15263d')
    ax.axvline(.5,c='#69768a',ls='--',lw=1,zorder=0)
    ax.grid(axis='x',color='#edf1f5')
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=6,labelcolor='#334155')
    ax.spines[:].set_visible(False)
    for i in [1,3,5]:
        ax.axhspan(-i-.47,-i+.47,color='#f4f7fa',zorder=-1)
for ax in axes:ax.set_xlim(lo,hi)
fig.legend(*axes[0].get_legend_handles_labels(),ncol=3,loc='lower right',frameon=False)
fig.text(.03,.035,'Paired ranking AUROC   ·   95% image-family bootstrap intervals',fontsize=10,color='#475569')
fig.savefig('comparison.png',dpi=180)
