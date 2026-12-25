"""Rebuild the training curves from the archived 51-step logs."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).resolve().parent
df=pd.read_csv(D/'training.csv')
assert len(df)==255 and df.groupby('arm').n.sum().eq(103936).all()
plt.rcParams.update({'font.family':'WenQuanYi Micro Hei','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'text.color':'#152d44','xtick.color':'#445971','ytick.color':'#445971'})
fig,axs=plt.subplots(2,2,figsize=(12,7.1))
fig.subplots_adjust(left=.068,right=.972,top=.795,bottom=.13,hspace=.43,wspace=.17)
fig.text(.04,.921,'五组训练曲线   /   Step 1–51',weight='bold',size=19)
lines=[]
for ax,(field,title,scale) in zip(axs.flat,[('reward','训练正确率  (%)',100),('mean_crops','平均裁图次数',1),('entropy_loss','采样负对数似然  (nat)',1),('grad_norm','梯度范数',1)]):
    ax.set_title(title,loc='left',fontsize=12,weight='bold',pad=9)
    ax.grid(axis='y',color='#dfe7ec',lw=.8)
    ax.tick_params(length=0,pad=6)
    ax.set(xlim=(1,51),xticks=[1,10,20,30,40,51])
    for k,c in [('A51','#6b738f'),('B51','#1260a0'),('Immediate','#d35b14'),('Delay','#008471'),('PositiveDelay','#a81d64')]:
        g=df[df.arm==k]
        v=g[field]*scale
        ax.plot(g.step,v,color=c,alpha=.21,lw=.98)
        line,=ax.plot(g.step,v.rolling(5,min_periods=1).mean(),color=c,lw=2,label=k if k!='B51' else 'B51 (B0)')
        if ax is axs[0,0]:lines.append(line)
fig.legend(handles=lines,loc='upper left',bbox_to_anchor=(.03,.905),ncol=5,frameon=False,fontsize=11)
fig.text(.04,.035,'横轴为训练步数。细线为逐步值，粗线为最近 5 步均值，前 4 步按已有步数计算。每组共 103,936 条训练轨迹。',color='#47627a')
fig.savefig(D/'training.png',dpi=160)
fig.savefig(D/'training.pdf',metadata={'CreationDate':None})
plt.close(fig)
plt.rcParams['axes.unicode_minus']=False
fig,axs=plt.subplots(1,2,figsize=(12,5.2))
fig.subplots_adjust(left=.14,right=.975,top=.76,bottom=.16,wspace=.22)
fig.text(.035,.9,'Positive Delay 相对 A51 的逐榜变化',weight='bold',size=18)
fig.text(.035,.828,'同题配对   /   每题一次，最多五裁   /   各榜内按原图分簇重采样 5,000 次，横线为 95% 区间',color='#47627a')
s=pd.read_csv(D/'contrasts.csv').query('reference=="A51"')
labels=dict(visualprobe_hard='VP-Hard',vstar='V*',hrbench_4k='HR-4K',hrbench_8k='HR-8K',mmmu_pro='MMMU-Pro',mme_lite='MME-Lite',treebench='TreeBench',o3bench='O3-Bench',worldbench='WorldBench',Macro='Macro',Micro='Micro')
s=pd.concat([s.iloc[:9].sort_values('pp',ascending=False),s.tail(2)])
for j,(ax,field,title,lim) in enumerate(zip(axs,['pp','crops'],['正确率差（百分点）','每题平均裁图次数差'],[(-12,23),(-.63,.28)])):
    ax.set_title(title,loc='left',fontsize=12,pad=12,weight='bold')
    ax.set(xlim=lim,ylim=(10.6,-.6),yticks=range(11))
    ax.set_yticklabels([labels[k] if not j else '' for k in s.benchmark])
    ax.axhspan(8.5,10.6,color='#edf3f9')
    ax.tick_params(length=0)
    ax.axvline(0,color='#72859a',lw=.9,ls='--')
    for i,(_,r) in enumerate(s.iterrows()):
        col='#1260a0' if j else ('#087d74' if r[field]>0 else '#ae472e')
        ax.hlines(i,r['lo_'+field],r['hi_'+field],lw=2,color=col,alpha=.6)
        ax.plot(r[field],i,'D' if i>=9 else 'o',color=col,ms=5)
        ax.text(.99,i,f'{r[field]:+.2f}',ha='right',va='center',transform=ax.get_yaxis_transform(),color=col)
fig.text(.035,.037,'Macro 对九榜等权，Micro 对题等权。各单榜的正确率差区间都包含零。',color='#47627a')
fig.savefig(D/'benchmarks.png',dpi=160)
fig.savefig(D/'benchmarks.pdf',metadata={'CreationDate':None})
