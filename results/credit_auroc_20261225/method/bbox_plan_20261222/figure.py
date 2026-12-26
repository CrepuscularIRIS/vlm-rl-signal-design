from pathlib import Path
import json,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
p=Path('receipts')
stats,rob=[json.loads((p/f'{f}.json').read_text()) for f in ('stats','robust')]
fig,(a,b)=plt.subplots(1,2,figsize=(12.2,4.15),gridspec_kw={'width_ratios':[1.25,1]})
fig.subplots_adjust(left=.14,bottom=.22,top=.74,right=.965,wspace=.7)
fig.text(.035,.91,'What did the first box add?     /     Can two successful paths differ?',fontsize=16,weight='bold',color='#15263d')
def plot(ax,values,y,c,name):
    x,l,h=np.array(values).T
    ax.errorbar(x,y,xerr=[x-l,h-x],fmt='o',color=c,ms=5,capsize=2,lw=1.6,label=name)
for t,tag in enumerate(['sg9','sg10_16']):
    ks=['pre','T','G','sharedT','sharedG']
    plot(a,[stats[tag]['stats'][k] for k in ks],-np.arange(5)+.095*(1-2*t),['#9c4810','#146b76'][t],['Step 9','Steps 10–16'][t])
a.axvline(.5,c='#61728a',ls='--')
a.set_yticks(-np.arange(5),['Before box','Original T','Original G','Shared plan T','Shared plan G'])
a.set_title('A    First crop  /  paired AUROC',loc='left',weight='bold',fontsize=11,pad=15)
a.legend(frameon=False,loc='lower center',ncol=2,bbox_to_anchor=(.5,-.38))
plot(b,[rob[k]['stats']['std_2x2']for k in ['all','sameY','same_correct','same_wrong','same_correct_equal_cost']],-np.arange(5),'#2f5784','')
b.axvline(0,c='#61728a',ls='--')
b.set_yticks(-np.arange(5),['All pairs','Same outcome','Both correct','Both wrong','Both correct,\nequal cost'])
b.set_title('B    Second crop  /  lift in pp',loc='left',weight='bold',fontsize=11,pad=15)
b.set_xlabel('Disjoint 2+2 repeats  ·  fixed text',labelpad=12)
for ax in (a,b):
    ax.spines[:].set_visible(False);ax.set_axisbelow(True);ax.grid(axis='x',c='#e0e6ee')
    ax.tick_params(length=0,pad=7,labelcolor='#293c51');ax.set_ylim(-4.6,.55)
fig.text(.98,.024,'Separate datasets   ·   95% image-family bootstrap intervals',ha='right',color='#596b7e',fontsize=9)
fig.savefig('results.png',dpi=165)
