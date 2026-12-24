"""Rebuild the training curves from the archived 51-step logs."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).resolve().parent
p=D.parent/'pair_credit_51_20261224/data'
cols=['arm','step','n','reward','mean_crops','entropy_loss','grad_norm']
ab=pd.read_csv(D.parent/'step51_comparison_20261213/training_metrics.csv').rename(columns={'rollout/n':'n','rollout/accuracy':'reward','rollout/crops':'mean_crops','actor/entropy_loss':'entropy_loss','actor/grad_norm':'grad_norm'})
ab=ab.loc[ab.arm.isin(['A51','B51']),cols]
new=pd.read_csv(p/'training.csv')[cols]
new.arm=new.arm.str.capitalize()
df=pd.concat([ab,new],ignore_index=True)
for k,g in df.groupby('arm'):
    assert list(g.step)==list(range(1,52)) and g.n.sum()==103936
assert len(df)==204 and not df.isna().any().any()
assert np.allclose(ab[ab.arm=='B51'][cols[2:]].values,pd.read_csv(p/'b0.csv')[cols[2:]].values)
df.to_csv(D/'training.csv',index=False)
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'text.color':'#152d44','xtick.color':'#445971','ytick.color':'#445971'})
fig,axs=plt.subplots(2,2,figsize=(12,7.1))
fig.subplots_adjust(left=.068,right=.972,top=.795,bottom=.13,hspace=.43,wspace=.17)
fig.text(.04,.921,'四组训练曲线   /   Step 1–51',weight='bold',size=19)
lines=[]
for ax,(field,title,scale) in zip(axs.flat,[('reward','训练正确率  (%)',100),('mean_crops','平均裁图次数',1),('entropy_loss','采样负对数似然  (nat)',1),('grad_norm','梯度范数',1)]):
    ax.set_title(title,loc='left',fontsize=12,weight='bold',pad=9)
    ax.grid(axis='y',color='#dfe7ec',lw=.8)
    ax.tick_params(length=0,pad=6)
    ax.set(xlim=(1,51),xticks=[1,10,20,30,40,51])
    for k,c in [('A51','#6b738f'),('B51','#1260a0'),('Immediate','#d35b14'),('Delay','#008471')]:
        g=df[df.arm==k]
        v=g[field]*scale
        ax.plot(g.step,v,color=c,alpha=.21,lw=.98)
        line,=ax.plot(g.step,v.rolling(5,min_periods=1).mean(),color=c,lw=2,label=k if k!='B51' else 'B51 (B0)')
        if ax is axs[0,0]:lines.append(line)
fig.legend(handles=lines,loc='upper left',bbox_to_anchor=(.03,.905),ncol=4,frameon=False,fontsize=11)
fig.text(.04,.035,'横轴为训练步数。细线为逐步值，粗线为最近 5 步均值，前 4 步按已有步数计算。每组共 103,936 条训练轨迹。',color='#47627a')
fig.savefig(D/'training.png',dpi=160)
