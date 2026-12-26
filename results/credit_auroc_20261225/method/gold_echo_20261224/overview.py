from plot import ink,blue,green,grey,plt
import numpy as np,pandas as pd
from pathlib import Path
import sys
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('.')
s=pd.read_csv('k8_noise.csv').query("tag=='B'").set_index('score')
d=pd.read_csv(root/'deep_auc.csv')
f=d[(d.group=='gain')&(d['match']=='uid')].set_index('score')
a=pd.read_csv('k8_auc.csv').query("tag=='B' and kind=='mc' and target=='direction'").set_index('score')
fig=plt.figure(figsize=(12.6,6.1),dpi=136)
fig.text(.034,.918,'什么信号能区分继续裁图是否有收益？',size=18,weight='bold')
fig.text(.034,.850,'B16 选择题    /    主标签为实际续裁成功率高于当前强答成功率    /    分数越高，越倾向预测改善',color=grey)
names=['当前 Gold','不确定性 U','Commit 概率','继续概率','Locate 概率','Hidden 成功头','Horizon']
for pane in range(2):
 left=.135+pane*.487
 ax=fig.add_axes([left,.206,.325,.486])
 ax.set_xlim(.08,.93);ax.set_ylim(6.55,-.55)
 ax.axvline(.5,ls='--',lw=1,c='#A7B7BF')
 ax.set_yticks(range(7));ax.set_yticklabels(names)
 ax.spines[:].set_visible(False)
 ax.set_xticks(np.arange(.2,.9,.1))
 ax.tick_params(length=0,pad=8)
 ax.grid(axis='y',color='#E9EFF0',zorder=0)
 ax.set_axisbelow(True)
 fig.text(left-.095,.757,['固定首裁，跨题  /  92 个历史','同题不同历史  /  %d 对，%d 个图族'%(f.loc['p','pairs'],f.loc['p','families'])][pane],size=13,weight='bold')
 for j,k in enumerate(['G','U','commit','cont','locate','H','horizon']):
    if not pane:
        r=s.loc[k]
        ax.plot([r.q025,r.q975],[j,j],lw=7,solid_capstyle='round',color='#D9E2EB')
        ax.scatter(r.auc,j,c=blue,s=40,zorder=3)
        ax.scatter(a.loc[k,'auc'],j,c='#B85F23',marker='D',s=22,zorder=4)
    else:
        key={'U':'u','G':'p'}.get(k,k)
        if key not in f.index:
            ax.text(.5,j,'无对齐读数',ha='center',va='center',c=grey,backgroundcolor='white',size=10)
            continue
        r=f.loc[key]
        ax.plot([r.lo,r.hi],[j,j],lw=3,color='#8FCBC3')
        ax.scatter(r.auc,j,c=green,s=42,zorder=3)
    ax.text(.91,j,'%.3f'%r.auc,ha='right',va='center',size=10,color=ink)
fig.text(.038,.086,'蓝点为主标签，橙菱形为去平局方向，灰条为可交换零分布的中间 95%。',size=9.5)
fig.text(.526,.086,'绿点为主标签，绿条为图族重抽 95% 区间。两图来自不同面板。',size=9.5)
fig.savefig(root/'value.png')
